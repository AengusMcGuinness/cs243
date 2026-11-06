#!/usr/bin/env python3
"""Exercise dense CUDA snapshots/restores against a real local Mooncake Store.

Run between serving workloads. This complements model output parity: controlled
corruption and missing-group cases must reject the complete load before writes.
"""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import uuid

import torch
from mooncake.store import MooncakeDistributedStore

from hybrid_cache.connector import HybridConnector, Load, Metadata
from hybrid_cache.core import Catalog, Tier, block_key, digest, status_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--restore-mode", choices=["legacy", "packed"], default="packed")
    parser.add_argument("--port", type=int, default=50064)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    namespace = uuid.uuid4().hex
    master_log = (args.out / "master.log").open("w")
    master = subprocess.Popen([str(Path(os.sys.executable).with_name("mooncake_master")),
                               "--port", str(args.port)], stdout=master_log, stderr=master_log)
    connector = None
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=.2):
                    break
            except OSError:
                if master.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Mooncake Master did not start")
                time.sleep(.1)
        store = MooncakeDistributedStore()
        status = store.setup(socket.gethostbyname(socket.gethostname()), "P2PHANDSHAKE",
                             64 << 20, 16 << 20, "tcp", "", f"127.0.0.1:{args.port}")
        if status != 0:
            raise RuntimeError(f"Mooncake setup failed: {status}")
        connector = object.__new__(HybridConnector)
        connector.model = digest("synthetic-model")
        connector.group_ids, connector.groups = (0, 1), [None, None]
        connector.config = {"staging_bytes_per_engine": 16 << 20, "restore_mode": args.restore_mode}
        connector.catalog = Catalog(args.out / "catalog.sqlite", 32 << 20, namespace)
        connector.tier = Tier(store, connector.catalog, connector.model, 16 << 20)
        connector.received, connector.errors = set(), set()
        connector.page_bytes, connector.page_size = 32768, 2 << 20
        # Each attention layer is strided through neighboring layers. Include
        # recurrent tensors of another dtype in the same checksummed bundle.
        attention = torch.arange(4 * 3 * 32, dtype=torch.bfloat16, device="cuda").reshape(4, 3, 32)
        recurrent = torch.arange(4 * 2 * 8, dtype=torch.float32, device="cuda").reshape(4, 2, 8)
        connector.tensors = {0: [(f"attention{i}", attention[:, i]) for i in range(3)],
                             1: [(f"state{i}", recurrent[:, i]) for i in range(2)]}
        before_attention, before_recurrent = attention.clone(), recurrent.clone()
        key = block_key(namespace, connector.model, b"prefix")
        connector.snapshot({key: [1, 1]}, {"page": [key]})
        deadline = time.monotonic() + 10
        while not connector.catalog.contains([key]):
            if time.monotonic() >= deadline:
                raise RuntimeError("snapshot was not acknowledged by native Store")
            time.sleep(.01)
        metadata = Metadata([Load("restore", [key], ([2], [2]), 0)])
        connector._get_connector_metadata = lambda: metadata
        connector.start_load_kv(None)
        assert not connector.get_block_ids_with_load_errors()
        assert connector.get_finished(set()) == (set(), {"restore"})
        assert torch.equal(attention[2], before_attention[1])
        assert torch.equal(recurrent[2], before_recurrent[1])
        assert torch.equal(attention[[0, 1, 3]], before_attention[[0, 1, 3]])
        assert torch.equal(recurrent[[0, 1, 3]], before_recurrent[[0, 1, 3]])
        restored_attention, restored_recurrent = attention.clone(), recurrent.clone()
        metadata.loads = [Load("null-state", [key], ([2], [0]), 0)]
        connector.start_load_kv(None)
        assert connector.get_block_ids_with_load_errors() == {2}
        assert torch.equal(attention, restored_attention) and torch.equal(recurrent, restored_recurrent)
        other = block_key(namespace, digest("another-model"), b"prefix")
        assert not connector.catalog.contains([other])
        payload = store.get(key)
        status = store.remove(key, force=True)
        assert status_ok(status), f"native remove failed: {status}"
        assert status_ok(store.put(key, payload[:-1] + bytes([payload[-1] ^ 1])))
        metadata.loads = [Load("corrupt", [key], ([2], [2]), 0)]
        connector.start_load_kv(None)
        assert connector.get_block_ids_with_load_errors() == {2}
        assert torch.equal(attention, restored_attention) and torch.equal(recurrent, restored_recurrent)
        metadata.loads = [Load("missing", [other], ([2], [2]), 0)]
        connector.start_load_kv(None)
        assert connector.get_block_ids_with_load_errors() == {2}
        assert torch.equal(attention, restored_attention) and torch.equal(recurrent, restored_recurrent)
        result = {"restore_mode": args.restore_mode, "cuda": torch.cuda.get_device_name(), "vllm": version("vllm"),
                  "mooncake": version("mooncake-transfer-engine-cuda13"),
                  "dense_multi_group_restore": True, "neighbor_blocks_unchanged": True,
                  "null_group_recomputed": True, "corruption_recomputed": True,
                  "missing_object_recomputed": True, "model_isolation": True,
                  "catalog": connector.catalog.snapshot()}
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        if connector is not None and connector.tier is not None:
            connector.tier.close()
        master.terminate()
        try:
            master.wait(timeout=10)
        except subprocess.TimeoutExpired:
            master.kill()
            master.wait()
        master_log.close()


if __name__ == "__main__":
    main()
