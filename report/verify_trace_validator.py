#!/usr/bin/env python3
"""Run five reproducible, synthetic-fixture checks of the system validator.

Usage, from any working directory:
    python3 /path/to/cs243/report/verify_trace_validator.py

This is a CPU-only test of the evidence gate, not an experiment or proof of
GPU correctness. Historical, committed geometry/accounting JSON files provide
schema templates. Every test manifest, counter change, and failure injection
is explicitly synthetic and written inside a TemporaryDirectory. Existing
results, frozen runtime source, AWS resources, and Git state are never changed.
Only the Python standard library and this checkout's pure validation helpers
are required. The temporary campaign is deleted when the script exits.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from report.validate_trace_system import GPU_BYTES, LABELS, STORE_BYTES, sha, validate

TEMPLATES = (REPO / 'benchmarks/results/retention_20261105/l4/raw/results/'
             'retention-l4/legacy/r1/targeted')
MODELS = ('llama', 'qwen')


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def require(condition, message):
    # Remain effective when Python is invoked with -O.
    if not condition:
        raise AssertionError(message)


def build_fixture(root):
    """Create twelve synthetic terminal cases using tracked schema templates."""
    static_template = TEMPLATES / 'baseline/burst/multi/baseline'
    adapter_template = TEMPLATES / 'joint/burst/multi/joint'
    fingerprints = read_json(adapter_template / 'model-fingerprints.json')
    sources = {str(path.relative_to(REPO)): sha(path)
               for path in (REPO / 'hybrid_cache').glob('*.py')}
    calibration_path = 'benchmarks/calibration/l4-3b-8k.json'
    sources[calibration_path] = sha(REPO / calibration_path)
    worker_sources = {Path(name).name: digest for name, digest in sources.items()
                      if name.startswith('hybrid_cache/')}
    environment = {
        'BENCH_REPO_ROOT': '/home/ubuntu/cs243',
        'BENCH_STORE_ADMISSION_MODE': 'reclaimable',
        'BENCH_MODEL_FLOOR_BYTES': '0',
        'BENCH_MODEL_STORE_FLOOR_BYTES': str(int(2.4 * 1024**3)),
        'BENCH_RETURN_HORIZON_S': '600',
        'BENCH_GET_TIMEOUT_S': '30',
        'BENCH_MAX_NUM_SEQS': '32',
        'BENCH_MAX_MODEL_LEN': '16416',
        'BENCH_COSTS': '/home/ubuntu/cs243/' + calibration_path,
        'BENCH_LLAMA_LAYOUT': 'BLNHC',
        'BENCH_QWEN_LAYOUT': 'LBNHC',
        'BENCH_LLAMA_MODEL': '/home/ubuntu/weights/Llama-3.2-3B-Instruct',
        'BENCH_QWEN_MODEL': '/home/ubuntu/weights/Qwen2.5-3B-Instruct',
    }
    plans = []
    for window in (1, 2, 3):
        name = f'benchmarks/optimization_20261106/plans/mooncake/window{window}.json'
        path = REPO / name
        plans.append({'window': window, 'path': '/home/ubuntu/cs243/' + name,
                      'sha256': read_json(path)['sha256'], 'file_sha256': sha(path)})
        sources[name] = sha(path)
    created = {'wall_ns': 1, 'monotonic_ns': 1}
    write_json(root / 'CONFIG.json', {
        'schema': 'optimization-trace-campaign-v1', 'seed': 243, 'created': created,
        'labels': list(LABELS), 'plans': plans, 'source_sha256': sources,
        'environment': environment,
    })
    write_json(root / 'HOST.json', {'instance_id': 'i-synthetic-fixture', 'visible_vcpus': 16})
    # A checkpoint failure must remain distinct from actual system evidence.
    write_json(root / 'CAMPAIGN_STATE.json', {'campaign_exit_code': 1})

    cases = []
    for window in (1, 2, 3):
        for label in LABELS:
            pooled = label == 'joint-pooled'
            mode = ('baseline' if label == 'static' else
                    'independent' if label == 'independent' else 'joint')
            cases.append({
                'id': f'w{window}-{label}', 'window': window, 'label': label,
                'mode': mode, 'plan': plans[window - 1]['path'],
                'plan_sha256': plans[window - 1]['sha256'],
                'staging': 'pooled' if pooled else 'fresh',
                'assembly': 'buffer' if pooled else 'numpy',
                'reclaim_order': 'global_first' if pooled else 'local_first',
                'environment': environment.copy(),
            })
    random.Random(243).shuffle(cases)
    for position, case in enumerate(cases, 1):
        case['position'] = position
        directory = root / 'cases' / case['id']
        run = directory / 'multi' / case['mode']
        run.mkdir(parents=True)
        replay = {
            'plan_sha256': case['plan_sha256'], 'label': case['label'],
            'requests': [{'id': 'synthetic-http-failure', 'ok': False, 'status': 'http_error'}],
            'summary': {'offered': 1, 'failed_or_rejected': 1},
        }
        write_json(directory / 'CASE.json', {
            'case': case, 'status': 'completed', 'runner_exit_code': 0,
            'started': {'wall_ns': 100, 'monotonic_ns': 100},
            'ended': {'wall_ns': 1_000_000_100, 'monotonic_ns': 1_000_000_100},
            'runner_elapsed_s': 1.0, 'plan_sha256': case['plan_sha256'],
            'trace_summary': replay['summary'],
        })
        write_json(directory / 'launch.json', case)
        write_json(run / 'trace-replay/result.json', replay)
        plan_path = REPO / f'benchmarks/optimization_20261106/plans/mooncake/window{case["window"]}.json'
        write_json(run / 'trace-plan.json', read_json(plan_path))
        configuration = read_json(adapter_template / 'hybrid-config.json')
        configuration.update({
            'policy': 'joint' if case['mode'] == 'joint' else 'independent',
            'restore_staging_mode': case['staging'], 'restore_assembly_mode': case['assembly'],
            'restore_staging_prewarm_bytes': 0, 'reclaim_order': case['reclaim_order'],
            'return_horizon_s': 600, 'get_timeout_s': 30, 'store_admission_mode': 'reclaimable',
        })
        write_json(run / 'hybrid-config.json', configuration)
        write_json(run / 'model-fingerprints.json', fingerprints)
        commands = []
        for model in MODELS:
            model_path = environment[f'BENCH_{model.upper()}_MODEL']
            identity = fingerprints[model_path]
            kv_cap = GPU_BYTES // 2 if case['mode'] == 'baseline' else GPU_BYTES
            commands.append(
                f'env HYBRID_MODEL_FINGERPRINT={identity} vllm serve {model_path} '
                f'--no-async-scheduling --max-num-seqs 32 --max-model-len 16416 '
                f'--kv-cache-memory-bytes {kv_cap}')
            template = static_template if case['mode'] == 'baseline' else adapter_template
            geometry = read_json(template / f'geometry-{model}.json')
            worker = geometry['results'][0]
            worker['source_sha256'] = worker_sources
            worker['scheduler'] = {'enable_chunked_prefill': True, 'max_num_batched_tokens': 2048,
                                   'max_num_seqs': 32, 'async_scheduling': False}
            worker['worker_cpu'] = {'visible_vcpus': 16, 'allowed_cpus': list(range(16))}
            write_json(run / f'geometry-{model}.json', geometry)
            write_json(run / f'geometry-{model}-after_trace.json', geometry)
        (run / 'command.txt').write_text('\n'.join(commands) + '\n')
        (run / 'gpu_memory_mib.csv').write_text('100,18000\n101,18050\n')
        resource = {'rss_kib': 8_000_000, 'pss_kib': 6_000_000, 'unreadable_pids': [],
                    'gpus': [{'name': 'NVIDIA L4', 'used_mib': 18050, 'total_mib': 23034}]}
        (run / 'resources.jsonl').write_text(json.dumps(resource) + '\n')
        if case['mode'] != 'baseline':
            snapshot = read_json(adapter_template / 'hybrid_metrics_after_return.json')
            snapshot['objects_by_state']['pending'] = 1
            snapshot['active_read_pins'] = 2
            snapshot['commands_by_state']['pending'] = 1
            snapshot['growth_leases'] = [[next(iter(fingerprints.values())), 64]]
            snapshot['counters'][next(iter(fingerprints.values())) + '.staging_bytes'] = 128
            for tag in ('before_trace', 'after_trace'):
                write_json(run / f'hybrid_metrics_{tag}.json', snapshot)
                (run / f'master_metrics_{tag}.prom').write_text(
                    f'master_total_capacity_bytes {STORE_BYTES}\n'
                    'master_allocated_bytes 2000000000\n')
    write_json(root / 'RUN_ORDER.json', {'seed': 243, 'created': created, 'cases': cases})


@contextmanager
def temporarily_replace_json(path, change):
    original = path.read_text()
    changed = deepcopy(json.loads(original))
    change(changed)
    write_json(path, changed)
    try:
        yield
    finally:
        path.write_text(original)


def verify(root):
    good = validate(root)
    if not good['system_comparison_valid']:
        details = {'campaign': good['campaign'],
                   'cases': [{'id': case['case']['id'], 'errors': case['errors'], 'unknowns': case['unknowns']}
                             for case in good['cases'] if case['errors'] or case['unknowns']]}
        raise AssertionError('Valid synthetic fixture rejected:\n' + json.dumps(details, indent=2))
    require(good['http_failed_or_rejected_records'] == 12, 'HTTP failures must remain visible')
    require(bool(good['operational_warnings']), 'Checkpoint failure must remain a separate warning')
    print('PASS 1: twelve terminal cases validate despite HTTP failures, pending work, and a checkpoint warning')

    snapshot = root / 'cases/w1-joint-pooled/multi/joint/hybrid_metrics_after_trace.json'
    def exceed_cap(value):
        value['budget_audit'][0]['peak_committed_bytes'] = GPU_BYTES + 1
    with temporarily_replace_json(snapshot, exceed_cap):
        result = validate(root)
        require(not result['system_comparison_valid'], 'Over-cap native audit must fail closed')
        require(any('peak_committed_bytes' in error for case in result['cases'] for error in case['errors']),
                'Cap failure must identify the violated field')
    print('PASS 2: native peak-commit cap violation fails closed with a precise reason')

    manifest = root / 'cases/w1-static/CASE.json'
    original = manifest.read_text()
    manifest.unlink()
    try:
        result = validate(root)
        require(not result['complete'] and not result['system_comparison_valid'],
                'Existing run artifacts cannot substitute for terminal CASE proof')
    finally:
        manifest.write_text(original)
    print('PASS 3: missing CASE proof prevents a completeness claim')

    geometry = root / 'cases/w1-joint-fresh/multi/joint/geometry-llama-after_trace.json'
    def change_source(value):
        value['results'][0]['source_sha256']['core.py'] = '0' * 64
    with temporarily_replace_json(geometry, change_source):
        require(not validate(root)['system_comparison_valid'], 'Changed worker source must fail closed')
    print('PASS 4: changed inspected worker source prevents comparison validity')

    paths = list((root / 'cases').glob('*/multi/*/geometry-*.json'))
    originals = {path: path.read_text() for path in paths}
    try:
        for path in paths:
            value = json.loads(originals[path])
            value['results'][0].pop('worker_cpu')
            write_json(path, value)
        result = validate(root)
        require(result['all_system_checks_valid'], 'Missing optional CPU metadata must remain unknown')
        require(not result['fully_observed'] and not result['system_comparison_valid'],
                'Unknown CPU metadata must not be invented as a match')
    finally:
        for path, original in originals.items():
            path.write_text(original)
    print('PASS 5: absent CPU metadata remains unknown and blocks a full-comparability claim')


def main():
    with TemporaryDirectory(prefix='cs243-synthetic-validator-fixture-') as scratch:
        root = Path(scratch)
        build_fixture(root)
        verify(root)
    print('All five synthetic-fixture checks passed; no experiment artifacts were changed.')


if __name__ == '__main__':
    main()
