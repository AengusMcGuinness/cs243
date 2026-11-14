"""Prepare pinned runtime metadata, measure physical memory, and own server processes."""

import contextlib
import hashlib
import json
import os
import signal
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from benchmarks.prism.workload import ARTIFACTS
from benchmarks.prism.patch_runtime import patch, patch_observability, patch_paper_adapters


def prepare_runtime(prism_root, *, controlled=False):
    """Add local snapshot paths to upstream's required model metadata table."""
    prism_root = Path(prism_root)
    instrumentation = patch(prism_root)
    telemetry_patches = patch_observability(prism_root)
    adapter_patches = patch_paper_adapters(prism_root)
    source = prism_root / "python/sglang/multi_model/utils/model_info.json"
    info = json.loads(source.read_text())
    records = []
    catalog = list(ARTIFACTS["models"].values())
    if controlled:
        candidates = json.loads((Path(__file__).parent / "configs/model-candidates.json").read_text())
        catalog = [{"path": "/models/" + c["repo"].split("/")[-1], "repo": c["repo"],
                    "revision": c["revision"], "kv_bytes_per_token": c["bf16_kv_bytes_per_token"],
                    "shards": {f["name"]: f["sha256"] for f in c["download_files"]
                               if f["name"].endswith(".safetensors")}} for c in candidates["candidates"]
                   if c.get("download_files")]
    for model in catalog:
        root = Path(model["path"])
        config = json.loads((root / "config.json").read_text())
        cell = (2 * config["num_hidden_layers"] * config["num_key_value_heads"] *
                (config["hidden_size"] // config["num_attention_heads"]) * 2)
        if cell != model["kv_bytes_per_token"]:
            raise ValueError(f"Unexpected KV geometry for {root}")
        files = sorted(root.glob("*.safetensors"))
        if not files:
            raise ValueError(f"No weights at {root}")
        # Validate all indexed shards exist before launching real inference.
        index = root / "model.safetensors.index.json"
        if index.exists():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards != {f.name for f in files}:
                raise ValueError(f"Missing or extra weight shards for {root}")
        digests = {}
        for path in files:
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            digests[path.name] = digest.hexdigest()
        if digests != model["shards"]:
            raise ValueError(f"Weights differ from pinned local snapshots: {root}")
        weight_gib = sum(f.stat().st_size for f in files) / (1 << 30)
        info[str(root)] = {"model_size": weight_gib, "cell_size": cell}
        records.append({"path": str(root), "repo": model["repo"], "revision": model["revision"],
                        "instrumentation": instrumentation,
                        "telemetry_patches": telemetry_patches,
                        "paper_adapter_patches": adapter_patches,
                        "shard_sha256": digests, "weight_file_gib": weight_gib,
                        "kv_bytes_per_token": cell, "config": config})
    source.write_text(json.dumps(info, indent=2) + "\n")
    return records


def monitor(path, stop):
    with Path(path).open("w") as sink:
        while not stop.is_set():
            row = {"monotonic_s": time.monotonic(), "wall_s": time.time(), "kv_mapped_bytes": {}}
            query = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10)
            row["gpu_csv"] = query.stdout.strip().splitlines()
            row["gpu_query_exit"] = query.returncode
            for item in Path("/dev/shm").glob("ipc_*"):
                if item.is_file() and item.stat().st_size == 8:
                    try:
                        row["kv_mapped_bytes"][item.name] = struct.unpack("q", item.read_bytes())[0]
                    except FileNotFoundError:
                        pass  # Engine removed the segment between listing and reading it.
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            stop.wait(.5)


@contextlib.contextmanager
def server(args, out, startup_timeout=600, *, env=None):
    """Kill only the process group this context starts, including failed initialization."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "server-command.json").write_text(json.dumps(args, indent=2) + "\n")
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(__file__).parent.glob("*.py")}
    (out / "harness-sha256.json").write_text(json.dumps(sources, indent=2) + "\n")
    port = args[args.index("--port") + 1]
    config_path = Path(args[args.index("--model-config-file") + 1])
    expected_ready = sum(p.get("on", True) for c in json.loads(config_path.read_text())
                         for p in c["init_placements"])
    log = (out / "server.log").open("w")
    process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={**os.environ, "TORCHINDUCTOR_COMPILE_THREADS": "1", **(env or {})})
    (out / "runtime-env.json").write_text(json.dumps({"TORCHINDUCTOR_COMPILE_THREADS": "1", **(env or {})}, indent=2) + "\n")
    stop = threading.Event()
    observer = threading.Thread(target=monitor, args=(out / "memory.jsonl", stop), daemon=True)
    observer.start()
    start = time.monotonic()
    try:
        while time.monotonic() - start < startup_timeout:
            if process.poll() is not None:
                raise RuntimeError(f"Prism initialization exited {process.returncode}; see {out / 'server.log'}")
            content = (out / "server.log").read_text(errors="replace")
            fatal = fatal_initialization_error(content)
            if fatal:
                raise RuntimeError(f"Prism initialization failed: {fatal}; see {out / 'server.log'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                    if response.status == 200:
                        # /health is only HTTP liveness. Require explicit engine warmup completion.
                        if content.count("is fired up and ready to roll!") >= expected_ready:
                            break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(.5)
        else:
            raise TimeoutError("Prism server did not finish engine warmup")
        (out / "startup.json").write_text(json.dumps({"startup_s": time.monotonic() - start,
                                                     "monitor_epoch_s": start}) + "\n")
        yield process
        # Request conservation can still succeed after the HTTP server dies:
        # later requests become connection failures. That is an invalid runtime
        # trial, not evidence about the scheduler's SLO performance.
        if process.poll() is not None:
            raise RuntimeError(f'Prism server exited during measured replay: {process.returncode}')
    finally:
        cleanup = stop_server_group(process)
        (out / "process-cleanup.json").write_text(json.dumps(cleanup, indent=2) + "\n")
        stop.set()
        observer.join(timeout=12)
        log.close()


def fatal_initialization_error(content):
    # Only fatal CUDA exception markers, before readiness. Native decode
    # retraction messages are recoverable and deliberately do not match.
    markers=('torch.OutOfMemoryError:', 'torch.cuda.OutOfMemoryError:',
             'RuntimeError: CUDA out of memory', 'RuntimeError: CUDA error:')
    return next((line.strip() for line in content.splitlines()
                 if any(marker in line for marker in markers)),None)


def stop_server_group(process):
    """Retire this context's isolated group even if its parent exited first.

    A successful parent wait does not imply spawned CUDA workers have exited.
    The server was started with start_new_session=True, so this group is owned
    by this invocation. Never signal unrelated Python or CUDA processes.
    """
    record = {"group": process.pid, "parent_returncode_before": process.poll(),
              "cleanup_started_monotonic_s": time.monotonic(),
              "cleanup_started_wall_s": time.time(),
              "sent_term": False, "sent_kill": False}
    try:
        os.killpg(process.pid, signal.SIGTERM)
        record["sent_term"] = True
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
        record["sent_kill"] = True
    except ProcessLookupError:
        pass
    process.wait(timeout=5)
    record["parent_returncode_after"] = process.returncode
    return record
