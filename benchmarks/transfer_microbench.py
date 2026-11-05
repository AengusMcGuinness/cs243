#!/usr/bin/env python3
"""Measure native local Store, CPU bundles and real pinned/pageable CUDA copies.

No inference runs concurrently. Rates come from directly timed operations,
not from subtracting two serving runs. All payloads are owned CPU bytes.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch
from mooncake.store import MooncakeDistributedStore

from hybrid_cache.core import pack, unpack


def measure(fn, total_bytes, repeats):
    fn()
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        times.append(time.perf_counter() - started)
    return {"seconds": times, "bytes_per_iteration": total_bytes,
            "MB_per_second": total_bytes * repeats / sum(times) / 1e6}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    log = (args.out / "master.log").open("w")
    master = subprocess.Popen([str(Path(sys.executable).with_name("mooncake_master")),
                               "--port", "50064"], stdout=log, stderr=log)
    store = None
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                with socket.create_connection(("127.0.0.1", 50064), .2):
                    break
            except OSError:
                if master.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("microbenchmark Master did not start")
                time.sleep(.1)
        store = MooncakeDistributedStore()
        assert store.setup(socket.gethostbyname(socket.gethostname()), "P2PHANDSHAKE",
                           1 << 30, 256 << 20, "tcp", "", "127.0.0.1:50064") == 0
        result = {"torch": torch.__version__, "mooncake": version("mooncake-transfer-engine-cuda13"),
                  "gpu": torch.cuda.get_device_name(), "torch_cpu_threads": torch.get_num_threads(),
                  "measurements": {}}
        for size in [512 << 10, 32 << 20, 48 << 20]:
            value = bytes([17]) * size
            key = f"raw-{size}"
            assert store.put(key, value) == 0
            def get():
                data = store.get(key)
                assert isinstance(data, bytes) and len(data) == size and data[0] == data[-1] == 17
            result["measurements"][f"native_get_{size}"] = measure(get, size, args.repeats)
            result["measurements"][f"sha256_{size}"] = measure(lambda: hashlib.sha256(value).digest(),
                                                               size, args.repeats)
            parts = [(f"layer{i}", value[i * size // 16:(i + 1) * size // 16]) for i in range(16)]
            encoded = pack(key, parts)
            expected = [(label, len(data)) for label, data in parts]
            result["measurements"][f"unpack_{size}"] = measure(lambda: unpack(key, encoded, expected),
                                                               size, args.repeats)
            for pinned in [False, True]:
                source = torch.empty(size, dtype=torch.uint8, pin_memory=pinned).fill_(17)
                target = torch.empty(size, dtype=torch.uint8, device="cuda")
                def copy():
                    target.copy_(source, non_blocking=pinned)
                    torch.cuda.synchronize()
                result["measurements"][f"h2d_{'pinned' if pinned else 'pageable'}_{size}"] = measure(
                    copy, size, args.repeats)
                assert target[0].item() == target[-1].item() == 17
        keys = [f"small-{i}" for i in range(96)]
        value = bytes([23]) * (512 << 10)
        for key in keys:
            assert store.put(key, value) == 0
        def sequential():
            for key in keys:
                assert len(store.get(key)) == len(value)
        def batched():
            values = store.get_batch(keys)
            assert len(values) == len(keys) and all(isinstance(v, bytes) and len(v) == len(value) for v in values)
        result["measurements"]["native_96_sequential"] = measure(sequential, 96 * len(value), args.repeats)
        if hasattr(store, "get_batch"):
            result["measurements"]["native_96_batched"] = measure(batched, 96 * len(value), args.repeats)
        else:
            result["batch_get_available"] = False
        with ThreadPoolExecutor(max_workers=4) as pool:
            def concurrent():
                assert all(len(v) == len(value) for v in pool.map(store.get, keys))
            result["measurements"]["native_96_threads4"] = measure(concurrent, 96 * len(value), args.repeats)
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v["MB_per_second"] for k, v in result["measurements"].items()}), flush=True)
    finally:
        if store is not None:
            store.close()
        master.terminate()
        try:
            master.wait(timeout=10)
        except subprocess.TimeoutExpired:
            master.kill()
            master.wait()
        log.close()


if __name__ == "__main__":
    main()
