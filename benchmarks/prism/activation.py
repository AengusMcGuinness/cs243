"""Figure 10 adaptation: measure real native /activate RPCs from preloaded CPU weights."""

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

from benchmarks.prism.configure import command
from benchmarks.prism.runtime import prepare_runtime, server
from benchmarks.prism.workload import ARTIFACTS, ROOT


def memory_environment(output, models):
    """Use the validated three-page geometry for SmolLM's 384-byte KV cell.

    Keep actual weights (no residency ballast) for activation timing. The
    accounting/allocator adapter is part of the reported timing scope.
    """
    from benchmarks.prism.scaling_proposal import proposal
    catalog = {v['path']: v for v in ARTIFACTS['models'].values()}
    for slot in proposal()['slots']:
        catalog['/models/' + slot['proposed_repo'].split('/')[-1]] = {
            'weight_gib': slot['actual_proposed_bf16_weights_gib'],
            'kv_bytes_per_token': slot['scaled_kv_bytes_per_token']}
    slots = {}
    for i, (_, _, model_path) in enumerate(models):
        model = catalog[model_path]
        slots[f'model_{i+1}'] = {'weight_charge_bytes': math.ceil(model['weight_gib'] * 2**30),
                               'ballast_bytes': 0,
                               'scaled_kv_bytes_per_token': model['kv_bytes_per_token']}
    path = Path(output) / 'controlled-spec.json'
    path.write_text(json.dumps({'schema': 1, 'mode': 'elastic', 'capacity_bytes': 19 * 2**30,
                               'logical_slab_pages': 3, 'slots': slots}, indent=2) + '\n')
    return {'PRISM_CONTROLLED_SPEC': str(path.resolve()),
            'PRISM_MEMORY_LEDGER': str((Path(output) / 'memory-ledger').resolve()),
            'PRISM_BENCH_EVENT_FILE': str((Path(output) / 'events.jsonl').resolve())}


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


def run(output, repeats=5, models=None, gpus=4):
    if repeats < 1:
        raise ValueError("Positive repeat count required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prepare_runtime(ROOT / "prism", controlled=True)
    models = models or [(key, size, ARTIFACTS['models'][key]['path'])
                        for key, size in (('small', 1), ('medium', 3))]
    records = []
    # A fresh serving engine for every activation. This observable interval also
    # includes HTTP setup and warmup, so retain its broader scope explicitly.
    for key,size,model_path in models:
        for repeat in range(repeats):
            root=output/f"fresh-{size}b-{repeat}";root.mkdir()
            config_path=root/'models.json'
            config_path.write_text(json.dumps([{'model_name':'model_1',
                'model_path':model_path,'tp_size':1,
                'init_placements':[{'gpu_ids':[0],'on':True,'max_memory_pool_size':8}]}],indent=2)+'\n')
            env = memory_environment(root, [(key, size, model_path)])
            with server(command(config_path.resolve(),gpus,'elastic'),root,env=env):
                elapsed=json.loads((root/'startup.json').read_text())['startup_s']
            row={'figure':10,'panel':'activation','series':'Fresh engine + warmup (broader scope)',
                 'x':size,'y':elapsed,'repeat':repeat,'origin':'measured',
                 'source_file':str((root/'startup.json').resolve()),'gpu_host_count':gpus,
                 'model_path':model_path,
                 'allocator_scope':'Validated three-page alignment and accounting adapter; actual weights; no ballast',
                 'measurement_scope':'Fresh server/engine through completed warmup; local checkpoints may be OS-cached',
                 'excluded':'Not load-only timing and not a measured cold-storage service'}
            records.append(row)
            with (output/'measurements.jsonl').open('a') as sink:sink.write(json.dumps(row)+'\n')
    for parallel in (False, True):
        root = output / ("parallel" if parallel else "preinitialized")
        root.mkdir()
        configs = [{"model_name": f"model_{i+1}", "model_path": model_path,
                    "tp_size": 1, "init_placements": [{"gpu_ids": [0], "on": i == 0, "max_memory_pool_size": 8}]}
                   for i, (key,size,model_path) in enumerate(models)]
        config_path = root / "models.json"
        config_path.write_text(json.dumps(configs, indent=2) + "\n")
        args = command(config_path.resolve(), gpus, "prism", global_scheduler=False)
        if not parallel:
            args.remove("--enable-model-service")
        env = memory_environment(root, models)
        with server(args, root, env={**env,"PRISM_CONFIRM_TRANSITIONS": "1"}):
            current = "model_1"
            for repeat in range(repeats):
                for i in [*range(1, len(models)), 0]:
                    key,size,model_path = models[i]
                    target = f'model_{i+1}'
                    lifecycle("http://127.0.0.1:30000", "deactivate", current)
                    elapsed, result = lifecycle("http://127.0.0.1:30000", "activate", target)
                    current = target
                    row = {"figure": 10, "panel": "activation", "series": "parallel service" if parallel else "pre-initialized pool",
                           "x": size, "y": elapsed, "repeat": repeat, "origin": "measured",
                           "source_file": str((root / "activation.jsonl").resolve()),
                           "measurement_scope": "native HTTP activation including RPC; weights already on pageable CPU",
                           "gpu_host_count": gpus, "native_result": result, "model_path":model_path,
                           "allocator_scope":"Validated three-page alignment and accounting adapter; actual weights; no ballast",
                           "excluded": "Cold engine initialization and GPU inference warmup after activation"}
                    records.append(row)
                    with (root / "activation.jsonl").open("a") as sink:
                        sink.write(json.dumps(row) + "\n")
                    with (output / "measurements.jsonl").open("a") as sink:
                        sink.write(json.dumps(row) + "\n")
    (output / "measurements.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (output / "complete.json").write_text(json.dumps({"measurements": len(records),
        "repeats": repeats, "models": len(models)}, indent=2) + "\n")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    run(args.out, args.repeats)


if __name__ == "__main__":
    main()
