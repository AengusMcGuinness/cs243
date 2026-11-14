"""Figure 10 adaptation: measure real native /activate RPCs from preloaded CPU weights."""

import argparse
import json
import time
import urllib.request
from pathlib import Path

from benchmarks.prism.configure import command
from benchmarks.prism.runtime import prepare_runtime, server
from benchmarks.prism.workload import ARTIFACTS, ROOT


def lifecycle(endpoint, operation, model, gpu=0):
    if operation not in ("activate", "deactivate"):
        raise ValueError("Unknown lifecycle operation")
    payload = json.dumps({"model_name": model, "gpu_id": gpu, "instance_idx": gpu}).encode()
    request = urllib.request.Request(endpoint.rstrip("/")+"/"+operation, payload,
                                     {"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - started
    if result.get("success") is not True:
        raise RuntimeError(f"Native {operation} failed: {result}")
    return elapsed, result


def run(output, repeats=5):
    if repeats < 1:
        raise ValueError("Positive repeat count required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prepare_runtime(ROOT / "prism", controlled=True)
    records = []
    # A fresh serving engine for every activation. This observable interval also
    # includes HTTP setup and warmup, so retain its broader scope explicitly.
    for key,size in (("small",1),("medium",3)):
        for repeat in range(repeats):
            root=output/f"fresh-{size}b-{repeat}";root.mkdir()
            config_path=root/'models.json'
            config_path.write_text(json.dumps([{'model_name':'model_1',
                'model_path':ARTIFACTS['models'][key]['path'],'tp_size':1,
                'init_placements':[{'gpu_ids':[0],'on':True,'max_memory_pool_size':8}]}],indent=2)+'\n')
            with server(command(config_path.resolve(),4,'elastic'),root):
                elapsed=json.loads((root/'startup.json').read_text())['startup_s']
            row={'figure':10,'panel':'activation','series':'Fresh engine + warmup (broader scope)',
                 'x':size,'y':elapsed,'repeat':repeat,'origin':'measured',
                 'source_file':str((root/'startup.json').resolve()),'gpu_host_count':4,
                 'measurement_scope':'Fresh server/engine through completed warmup; local checkpoints may be OS-cached',
                 'excluded':'Not load-only timing and not a measured cold-storage service'}
            records.append(row)
            with (output/'measurements.jsonl').open('a') as sink:sink.write(json.dumps(row)+'\n')
    for parallel in (False, True):
        root = output / ("parallel" if parallel else "preinitialized")
        root.mkdir()
        configs = [{"model_name": f"model_{i+1}", "model_path": ARTIFACTS["models"][key]["path"],
                    "tp_size": 1, "init_placements": [{"gpu_ids": [0], "on": i == 0, "max_memory_pool_size": 8}]}
                   for i, key in enumerate(("small", "medium"))]
        config_path = root / "models.json"
        config_path.write_text(json.dumps(configs, indent=2) + "\n")
        args = command(config_path.resolve(), 4, "prism", global_scheduler=False)
        if not parallel:
            args.remove("--enable-model-service")
        with server(args, root, env={"PRISM_CONFIRM_TRANSITIONS": "1"}):
            current = "model_1"
            for repeat in range(repeats):
                for target, size in (("model_2", 3), ("model_1", 1)):
                    lifecycle("http://127.0.0.1:30000", "deactivate", current)
                    elapsed, result = lifecycle("http://127.0.0.1:30000", "activate", target)
                    current = target
                    row = {"figure": 10, "panel": "activation", "series": "parallel service" if parallel else "pre-initialized pool",
                           "x": size, "y": elapsed, "repeat": repeat, "origin": "measured",
                           "source_file": str((root / "activation.jsonl").resolve()),
                           "measurement_scope": "native HTTP activation including RPC; weights already on pageable CPU",
                           "gpu_host_count": 4, "native_result": result,
                           "excluded": "Cold engine initialization and GPU inference warmup after activation"}
                    records.append(row)
                    with (root / "activation.jsonl").open("a") as sink:
                        sink.write(json.dumps(row) + "\n")
                    with (output / "measurements.jsonl").open("a") as sink:
                        sink.write(json.dumps(row) + "\n")
    (output / "measurements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    run(args.out, args.repeats)


if __name__ == "__main__":
    main()
