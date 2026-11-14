"""Generate real-weight Prism configurations and server commands for L4 GPUs."""

import argparse
import json
import math
import os
import shlex
from pathlib import Path

from benchmarks.prism.workload import ARTIFACTS

MODES = ("static", "elastic", "local", "prism")


def model_key(index, count):
    # Provisional footprint-based mapping: eight slots are two 3B and six 1B.
    # Capacity estimates do not establish matching weight/KV ratios, concurrency,
    # or compute-versus-memory bottlenecks. GPU measurements must test those.
    return "medium" if count <= 2 or index in {0, 3} else "small"


def configuration(models, gpus, mode, usable_gib=19.0, context=4096, *, all_resident=False):
    if models < 1 or not 1 <= gpus <= 4 or mode not in MODES:
        raise ValueError("Invalid model count, GPU count, or mode")
    if usable_gib <= 0 or context < 1:
        raise ValueError("Memory and context must be positive")
    assignments = {g: [] for g in range(gpus)}
    # Deterministic weight-balanced initial placement, common to all modes.
    weights = [ARTIFACTS["models"][model_key(i, models)]["weight_gib"] for i in range(models)]
    for i in sorted(range(models), key=lambda k: (-weights[k], k)):
        g = min(assignments, key=lambda n: (sum(weights[j] for j in assignments[n]), n))
        assignments[g].append(i)
    model_gpu = {i: g for g, ids in assignments.items() for i in ids}
    pools = {}
    for g, ids in assignments.items():
        if not ids:
            continue
        # Charge every model alias its own weights and per-engine working headroom.
        available = usable_gib - sum(weights[i] + 0.6 for i in ids)
        if available < 0.5 * len(ids):
            if mode != "prism" or all_resident:
                raise ValueError(f"GPU {g}: models cannot all remain resident within budget")
        for i in ids:
            pools[i] = max(0.5, available / len(ids)) if mode == "static" else 8.0
    config = []
    for i in range(models):
        spec = ARTIFACTS["models"][model_key(i, models)]
        # Worker pool starts one model per GPU; others are activated by the global controller.
        resident = all_resident or mode != "prism" or i == assignments[model_gpu[i]][0]
        config.append({"model_name": f"model_{i + 1}", "model_path": spec["path"],
                       "tp_size": 1, "init_placements": [{"gpu_ids": [model_gpu[i]],
                       "on": resident, "max_memory_pool_size": pools[i]}]})
    return config


def command(config, gpus, mode, port=30000, usable_gib=19.0, context=4096, *, global_scheduler=None, workers_per_gpu=4, max_running_requests=128):
    if max_running_requests is not None and max_running_requests < 1:
        raise ValueError('max_running_requests must be positive or None for the native default')
    memory_fraction = float(os.environ.get('PRISM_BENCH_MEM_FRACTION_STATIC', '0.85'))
    if not math.isfinite(memory_fraction) or not 0 < memory_fraction < 1:
        raise ValueError('Runtime memory fraction must lie strictly between zero and one')
    args = ["python3", "-m", "sglang.launch_multi_model_server", "--model-config-file", str(config),
            "--host", "127.0.0.1", "--port", str(port), "--num-gpus", str(gpus),
            "--dtype", "bfloat16", "--context-length", str(context), "--random-seed", "243",
            "--disable-cuda-graph", "--disable-radix-cache", "--enable-cpu-share-memory",
            "--mem-fraction-static", str(memory_fraction), "--max-mem-usage", str(usable_gib),
            "--chunked-prefill-size", "1024"]
    if max_running_requests is not None:
        args += ["--max-running-requests", str(max_running_requests)]
    if mode != "static":
        args += ["--enable-elastic-memory", "--use-kvcached-v0"]
    if mode in ("local", "prism"):
        args += ["--enable-gpu-scheduler"]
    if mode == "prism":
        if global_scheduler is not False:
            args += ["--enable-controller", "--policy", "simple-global"]
        args += ["--enable-model-service",
                 "--enable-worker-pool", "--workers-per-gpu", str(workers_per_gpu), "--num-model-service-workers", "4"]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=int, default=8)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--usable-gib", type=float, default=19)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = configuration(args.models, args.gpus, args.mode, args.usable_gib, args.context)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(config, indent=2) + "\n")
    print(shlex.join(command(args.out, args.gpus, args.mode, args.port, args.usable_gib, args.context)))


if __name__ == "__main__":
    main()
