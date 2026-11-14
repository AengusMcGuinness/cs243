"""Fresh Qwen/SmolLM campaign with original SLOs and consistent native limits.

The budget deadline is mandatory. Outcomes never determine the declared grid.
Named baselines remain common-backend ports, not unmodified upstream systems.
"""
import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import random
import tarfile
import time
from pathlib import Path

from benchmarks.prism.adapted_report import read_case
from benchmarks.prism.baseline_campaign import BASELINES, hardware_profile, profile, run_case as run_baseline
from benchmarks.prism.campaign import Case, run_case
from benchmarks.prism.campaign_order import matched_sets
from benchmarks.prism.equivalent_conditions import plan as share_conditions
from benchmarks.prism.figure_campaign import matrix as old_matrix, run_two, two_prefill
from benchmarks.prism.runtime import prepare_runtime
from benchmarks.prism.scaling_proposal import proposal
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ROOT, freeze

METHODS = ('static', 'prism', *BASELINES)
CLIENT_LIMIT = 8192
CHECKPOINT_PREFIX = 'runs/prism-qwen-20261114-reserve86/'


def mechanism_model(native=False):
    slot = next(s for s in proposal()['slots'] if s['slot'] == 'model_2')
    return {'path': '/models/' + slot['proposed_repo'].split('/')[-1],
            'repo': slot['proposed_repo'], 'revision': slot['proposed_revision'],
            'weight_gib': slot['actual_proposed_bf16_weights_gib'] if native else slot['scaled_reference_weights_gib'],
            'kv_bytes_per_token': slot['scaled_kv_bytes_per_token'],
            'ballast_bytes': 0 if native else math.floor(slot['required_residency_ballast_gib'] * 2**30)}


def plan():
    original = [{'name': f'qwen-original-{mode}', 'mode': mode, 'figure': None,
                 'panel': 'original-slo', 'duration': 600, 'slo_scale': 1,
                 'trace_start_s': 0, 'gpus': 2, 'stage': 'original'} for mode in METHODS]
    random.Random(243).shuffle(original)
    figure_cases = [c for c in old_matrix() if c['figure'] == 5]
    figure_cases, aliases = share_conditions(figure_cases)
    figure_cases = [dict(c, stage='figure5') for c in matched_sets(figure_cases)]
    mechanisms = [dict(c, stage='mechanisms') for c in old_matrix() if c['figure'] != 5]
    for c in mechanisms:
        if c.get('two_model'):
            c['model_profile'] = 'qwen-0.5b-two-model-mechanism'
            if c['figure'] in (6, 8):
                # Explicit scaled-memory probe: 3.6 GiB total, 1.2 GiB charged
                # weights per alias. This is not a measured H100-equivalent KVPR.
                c['memory_budget_gib'] = 3.6
            else:
                c['memory_budget_gib'] = 8
                c['physical_usable_gib'] = 8
    # Finish each ablation pair/sweep together. Figures 6/7/8 precede overhead
    # and sensitivity sweeps; no measured performance controls this ordering.
    mechanisms.sort(key=lambda c: ({6: 0, 7: 1, 8: 2, 14: 3, 15: 4}[c['figure']],
                                   c.get('request_rate', 0), c.get('replication', 1),
                                   c.get('slo_scale', 5), c['name']))
    cases = original + figure_cases[:10] + mechanisms + figure_cases[10:]
    return cases, aliases


def protocol():
    cases, aliases = plan()
    design = proposal()
    design['status'] = 'implemented_controlled_mapping_observed_H100_KVPR_equivalence_unverified'
    design['policy'] = 'Use this mapping in the new Qwen campaign; keep fixed per-slot SLOs and request lengths'
    design['design_requirements'] = design.pop('required_implementation')
    return {'campaign': 'qwen-rerun-20261114', 'branch': 'prism-qwen-benchmarks',
            'paper': 'arXiv:2505.04021v3, reread sections 5-7 and Appendix A on 2026-11-14',
            'model_mapping': design, 'mechanism_model': mechanism_model(),
            'max_running_requests': None, 'max_inflight': CLIENT_LIMIT,
            'runtime_memory_fraction': .86, 'runtime_reserve_gib_at_19_gib': 2.128,
            'attempt': 'reserve86', 'logical_weights_plus_kv_gib_per_gpu': 16,
            'local_dispatch_policy': 'accepted_set', 'original_slos_first': True,
            'activation': {'visible_gpus': 4, 'repeats': 5, 'architectures': 3,
                           'logical_slab_pages': 3, 'capacity_gib': 19, 'ballast_bytes': 0,
                           'timing_includes': 'Validated allocator/alignment and accounting adapter',
                           'topology': 'Four L4s connected over PCIe; no H100 NVLink equivalence'},
            'slo_recalibration': False, 'timeout_s': 120,
            'all_failures_retained': True, 'cases': cases, 'shared_conditions': aliases,
            'limitations': ['Single trials; no H100 reference measurements to verify observed KVPR equivalence',
                           'One bundled public trace, not both private paper evaluation traces',
                           'Eight logical instances on 1/2/4 L4s; not the original 18-model GPU sweep',
                           'Two-model Qwen memory/priority probes are declared synthetic adaptations',
                           'Common-backend baseline ports retain the limitations in BASELINES.md',
                           'Figures 9 and 11 require unavailable scale and private production data',
                           'Original figures 1/12/13 cannot be inferred from the bundled ten-minute trace',
                           'Concurrent output parity is audited and never assumed']}


def execute(case, output, root):
    prefill = root / 'preflight/prefill-profile.json'
    baseline = root / 'baseline-batched/profile.json'
    if case.get('two_model'):
        return run_two(case, output, root / 'two-prefill/prefill-profile.json',
                       model=mechanism_model(native=case['figure'] == 14),
                       max_running_requests=None, max_inflight=CLIENT_LIMIT,
                       local_dispatch_policy='accepted_set')
    if case['mode'] in BASELINES:
        return run_baseline(case['mode'], output, baseline, case['duration'],
                            gpus=case.get('gpus', 2), replication=case.get('replication', 1),
                            slo_scale=case.get('slo_scale', 5), figure=case['figure'], panel=case['panel'],
                            ttft_scale=case.get('ttft_scale'), tpot_scale=case.get('tpot_scale'),
                            trace_start_s=case.get('trace_start_s', 0),
                            preempt=case['mode'] == 'qlm-port', use_mps=case['mode'] == 'muxserve-port',
                            controller_interval_s=1, max_running_requests=None, max_inflight=CLIENT_LIMIT)
    values = {k: v for k, v in case.items() if k in {f.name for f in dataclasses.fields(Case)}}
    values.update(models=8, gpus=case.get('gpus', 2), duration_s=case['duration'],
                  model_profile='controlled-pressure', local_dispatch_policy='accepted_set',
                  max_running_requests=None, max_inflight=CLIENT_LIMIT)
    values.setdefault('workers_per_gpu', max(4, math.ceil(8 / values['gpus'])))
    if values['mode'] == 'prism':
        values.setdefault('migration_threshold', .01)
    item = Case(**values)
    rows, meta = freeze(ROOT / 'prism/benchmark/multi-model/real_trace.pkl',
                        start=item.trace_start_s, duration=case['duration'], replication=item.replication)
    return run_case(item, rows, meta, reference_slos(8), output, case['duration'], prefill)


def archive_case(case_path, root, bucket=None):
    archives = root / 'checkpoints'
    archives.mkdir(exist_ok=True)
    path = archives / (case_path.name + '.tar.gz')
    def durable(member):
        parts = Path(member.name).parts
        if 'baseline-state' in parts and 'resume' in parts:
            return None
        if Path(member.name).name.endswith('.tmp'):
            return None
        return member
    with tarfile.open(path, 'w:gz') as tar:
        tar.add(case_path, arcname=case_path.name, filter=durable)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {'case': case_path.name, 'archive': str(path), 'sha256': digest, 'bytes': path.stat().st_size}
    if bucket:
        import boto3
        from botocore.config import Config
        from boto3.s3.transfer import TransferConfig
        client = boto3.client('s3', region_name='us-east-1', config=Config(
            connect_timeout=10, read_timeout=60, retries={'mode': 'standard', 'total_max_attempts': 3}))
        key = f'{CHECKPOINT_PREFIX}cases/{case_path.name}-{digest}.tar.gz'
        client.upload_file(str(path), bucket, key,
                           ExtraArgs={'Metadata': {'sha256': digest}},
                           Config=TransferConfig(max_concurrency=2))
        remote = client.head_object(Bucket=bucket, Key=key)
        if remote['ContentLength'] != record['bytes'] or remote['Metadata'].get('sha256') != digest:
            raise ValueError('Checkpoint verification failed')
        record.update(bucket=bucket, key=key, verified_remote=True)
    with (root / 'checkpoints.jsonl').open('a') as sink:
        sink.write(json.dumps(record) + '\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'profile', 'activation', 'run'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--deadline-utc')
    parser.add_argument('--stage', choices=['all', 'original', 'figure5', 'mechanisms'], default='all')
    parser.add_argument('--checkpoint-bucket')
    parser.add_argument('--continue-on-invalid', action='store_true',
                        help='Preserve invalid trials as gaps and continue independent cases; never count them as complete')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    declared = protocol()
    (args.out / 'protocol.json').write_text(json.dumps(declared, indent=2) + '\n')
    if args.action == 'plan':
        print(json.dumps({'trials': len(declared['cases']), 'aliases': len(declared['shared_conditions']['aliases']),
                          'offered_hours': sum(c['duration'] for c in declared['cases']) / 3600}))
        return
    if not args.deadline_utc:
        parser.error('An explicit fixed budget deadline is required for GPU operations')
    deadline = datetime.datetime.fromisoformat(args.deadline_utc.replace('Z', '+00:00')).timestamp()
    if time.time() + 900 > deadline:
        raise RuntimeError('Insufficient time before the budget stop')
    os.environ['PRISM_BENCH_MEM_FRACTION_STATIC'] = '0.86'
    prepare_runtime(ROOT / 'prism', controlled=True)
    if args.action == 'activation':
        from benchmarks.prism.activation import run as activation
        path = args.out / 'activation'
        if not (path / 'complete.json').exists():
            if path.exists():
                raise RuntimeError(f'Incomplete activation attempt must be preserved and reconciled: {path}')
            activation(path, repeats=5, gpus=4, models=[
                ('smol135m', .135, '/models/SmolLM2-135M'),
                ('qwen05b', .5, '/models/Qwen2.5-0.5B-Instruct'),
                ('qwen15b', 1.5, '/models/Qwen2.5-1.5B-Instruct')])
        archive_case(path, args.out, args.checkpoint_bucket)
        return
    if args.action == 'profile':
        preflight = json.loads((args.out / 'preflight/prefill-profile.json').read_text())
        if not all(c['passed'] and c['common_success_coverage'] == 1 for c in preflight['parity']):
            raise RuntimeError('Architecture/output preflight did not pass')
        if not (args.out / 'baseline-profile/profile.json').exists():
            profile(args.out / 'baseline-profile', args.out / 'preflight')
        if not (args.out / 'baseline-batched/profile.json').exists():
            hardware_profile(args.out / 'baseline-batched', args.out / 'baseline-profile/profile.json')
        if not (args.out / 'two-prefill/prefill-profile.json').exists():
            two_prefill(args.out / 'two-prefill', mechanism_model())
        from benchmarks.prism.cancellation_probe import run as cancellation_probe
        if not (args.out / 'cancellation-probe/validation.json').exists():
            cancellation_probe(args.out / 'cancellation-probe', args.out / 'baseline-batched/profile.json')
        for name in ('preparation', 'preflight', 'baseline-profile', 'baseline-batched', 'two-prefill', 'cancellation-probe'):
            archive_case(args.out / name, args.out, args.checkpoint_bucket)
        return
    if not json.loads((args.out / 'cancellation-probe/validation.json').read_text())['passed']:
        raise RuntimeError('Cancellation validation must pass before comparisons')
    (args.out / 'execution-policy.json').write_text(json.dumps({
        'continue_on_invalid': args.continue_on_invalid,
        'invalid_trials_count_as_complete': False,
        'deadline_utc': args.deadline_utc,
        'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=2) + '\n')
    cases = [c for c in declared['cases'] if args.stage == 'all' or c['stage'] == args.stage]
    destination = args.out / 'cases'
    destination.mkdir(exist_ok=True)
    (destination / 'shared-conditions.json').write_text(json.dumps(declared['shared_conditions'], indent=2) + '\n')
    for case in cases:
        out = destination / case['name']
        if (out / 'invalidation.json').exists():
            if not args.continue_on_invalid:
                raise RuntimeError(f'Invalid prior attempt remains unresolved: {out}')
            invalid = json.loads((out / 'invalidation.json').read_text())
            if invalid.get('status') != 'invalid' or invalid.get('case') != case['name']:
                raise RuntimeError(f'Invalidation record does not match declared case: {out}')
            archive_case(out, args.out, args.checkpoint_bucket)
            print(json.dumps({'preserved_invalid': case['name'], 'error': invalid.get('error')}), flush=True)
            continue
        if (out / 'audit.json').exists():
            read_case(out)
            continue
        if (args.out / 'STOP_AFTER_CASE').exists() or time.time() + case['duration'] + 600 > deadline:
            (args.out / 'budget-boundary.json').write_text(json.dumps({'next_case': case['name'],
                'deadline_utc': args.deadline_utc, 'remaining_s': deadline-time.time(),
                'completed_work_preserved': True}, indent=2) + '\n')
            break
        if out.exists():
            raise RuntimeError(f'Incomplete prior attempt must be preserved and reconciled: {out}')
        started = time.time()
        print(json.dumps({'starting': case['name'], 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}), flush=True)
        try:
            execute(case, out, args.out)
            data = read_case(out)
            if data['audit']['failures'].get('client_overload'):
                raise ValueError('Client concurrency limit bound this trial')
            (out / 'audit.json').write_text(json.dumps(data['audit'], indent=2) + '\n')
            outcome = {'case': case['name'], 'status': 'complete', 'elapsed_s': time.time()-started,
                       'summary': data['summary'], 'audit': data['audit']}
        except Exception as error:
            outcome = {'case': case['name'], 'status': 'invalid', 'elapsed_s': time.time()-started,
                       'error': str(error), 'error_type': type(error).__name__}
            if out.exists():
                (out / 'invalidation.json').write_text(json.dumps(outcome, indent=2) + '\n')
        with (args.out / 'status.jsonl').open('a') as sink:
            sink.write(json.dumps(outcome) + '\n')
        if out.exists():
            archive_case(out, args.out, args.checkpoint_bucket)
        print(json.dumps(outcome), flush=True)
        if outcome['status'] != 'complete' and not args.continue_on_invalid:
            raise RuntimeError(outcome)


if __name__ == '__main__':
    main()
