#!/usr/bin/env python3
"""Derive campaign validity from worker geometry, allocator audits and counters.

This never accepts requested flags as evidence of matching actual capacity.
Read-only inspection artifacts and measured budgets must support each flag.
"""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def geometry(run, model):
    result = read(run / f'geometry-{model}.json')['results']
    if len(result) != 1:
        raise ValueError('one inspected worker required')
    return result[0]


def signature(value):
    # Capacity and physical stride layout differ for static vs elastic pools;
    # actual token/block/group/dtype geometry and dense payload must agree.
    return {key: value[key] for key in ['groups', 'tensors', 'dense_bytes_per_bundle', 'cache_layout']}


def prom(path, name):
    values = [float(line.rsplit(' ', 1)[1]) for line in path.read_text().splitlines()
              if line.startswith(name + ' ') or line.startswith(name + '{')]
    if not values:
        raise ValueError(f'missing metric {name} in {path}')
    return sum(values)


def counter_delta(before, after, suffix, model=None):
    return sum(value - before.get('counters', {}).get(key, 0)
               for key, value in after.get('counters', {}).items()
               if key.endswith('.' + suffix) and (model is None or key.startswith(model + '.')))


def capacity_audit(snapshot, kv_bytes):
    audit = snapshot.get('budget_audit', [])
    return (len(audit) == 1 and 0 < audit[0]['peak_resident_bytes'] <= kv_bytes
            and audit[0]['peak_committed_bytes'] <= kv_bytes
            and not snapshot.get('growth_leases') and not snapshot.get('active_read_pins', 0)
            and not snapshot.get('commands_by_state', {}).get('pending', 0)
            and not snapshot.get('objects_by_state', {}).get('pending', 0)
            and not sum(v for k, v in snapshot.get('counters', {}).items() if k.endswith('.staging_bytes')))


def assess_run(root, case, configuration):
    mode, condition, trial = case['mode'], case['condition'], case['trial']
    run = root / f'r{trial}/targeted/{mode}/{condition}/multi/{mode}'
    reference = root / f'r{trial}/targeted/baseline/{condition}/multi/baseline'
    kv, store = configuration['gpu_kv_bytes'], configuration['store_bytes']
    failures, evidence = [], []
    geometry_ok, budget_ok, reclaimed = False, False, False
    try:
        actual = {model: geometry(run, model) for model in ['llama', 'qwen']}
        expected = {model: geometry(reference, model) for model in ['llama', 'qwen']}
        geometry_ok = (all(signature(actual[m]) == signature(expected[m]) for m in actual)
                       and actual['llama']['source_sha256'] == actual['qwen']['source_sha256']
                       == expected['llama']['source_sha256'] == expected['qwen']['source_sha256'])
        evidence.extend(['geometry-llama.json', 'geometry-qwen.json', str(reference)])
        config = read(run / 'hybrid-config.json')
        if mode == 'baseline':
            budget_ok = sum(g['logical_tensor_bytes'] for g in actual.values()) <= kv
        else:
            snapshots = {name: read(run / f'hybrid_metrics_{name}.json')
                         for name in ['after_warm', 'after_skewed', 'after_return']}
            final = snapshots['after_return']
            budget_ok = (capacity_audit(final, kv) and config.get('hard_gpu_budget') is True
                         and config['gpu_kv_bytes'] == kv
                         and config['store_segment_bytes_total'] == store
                         and config.get('costs_are_calibrated') is True
                         and final['occupied_and_reserved_bytes'] <= final['settings'][0]
                         and prom(run / 'master_metrics_after_return.prom', 'master_total_capacity_bytes') == store
                         and prom(run / 'master_metrics_after_return.prom', 'master_allocated_bytes') <= store)
            fingerprints = read(run / 'model-fingerprints.json')
            model = next(value for path, value in fingerprints.items() if 'Qwen' in path)
            warm, middle = snapshots['after_warm'], snapshots['after_skewed']
            native_warm, native_middle = warm['native_samples'][model], middle['native_samples'][model]
            unmaps = (native_middle['physical_mapping_counters']['unmapped_page_bundles_total']
                      - native_warm['physical_mapping_counters']['unmapped_page_bundles_total'])
            mapped_delta = native_middle['pool']['total_mapped_bytes'] - native_warm['pool']['total_mapped_bytes']
            reclaimed = unmaps > 0 and mapped_delta < 0
            if condition == 'idle':
                if unmaps != 0 or mapped_delta != 0:
                    failures.append('idle control changed warmed Qwen physical residency')
                if counter_delta(middle, final, 'blocks_restored_total', model):
                    failures.append('idle return required a Store restore')
            evidence.extend(['hybrid_metrics_after_warm.json', 'hybrid_metrics_after_skewed.json',
                             'hybrid_metrics_after_return.json', 'master_metrics_after_return.prom'])
        if condition == 'idle':
            data = read(run / 'return-qwen.json')
            block_size = actual['qwen']['groups'][0]['spec']['block_size']
            expected_hits = sum((row['input_tokens'] - 1) // block_size * block_size for row in data['requests'])
            hits = (prom(run / 'qwen_metrics_after_return.prom', 'vllm:prefix_cache_hits_total')
                    - prom(run / 'qwen_metrics_after_skewed.prom', 'vllm:prefix_cache_hits_total'))
            if hits < expected_hits:
                failures.append(f'idle GPU prefix hits {hits} below full working set {expected_hits}')
        if not geometry_ok:
            failures.append('actual geometry or worker runtime differs from baseline')
        if not budget_ok:
            failures.append('actual shared KV/Store budget evidence failed')
        if mode != 'baseline' and condition == 'burst' and not reclaimed:
            failures.append('no measured cross-model physical reclaim')
    except (OSError, KeyError, ValueError, TypeError, StopIteration) as error:
        failures.append(f'missing/invalid actual evidence: {error}')
    validation = {'matched_geometry_verified': geometry_ok,
                  'matched_gpu_and_store_budgets_verified': budget_ok,
                  'cross_model_reclaim_verified': reclaimed,
                  'idle_control_verified': condition != 'idle' or not failures,
                  'valid': not failures, 'failures': failures, 'evidence': evidence}
    if run.is_dir():
        (run / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    return {'case': case, 'run': str(run), **validation}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    a = p.parse_args()
    plan = read(a.root / 'plan.json')
    rows = [assess_run(a.root, case, plan['configuration']) for case in plan['cases']]
    output = {'planned': len(rows), 'valid': sum(row['valid'] for row in rows), 'runs': rows}
    (a.root / 'actual-validation.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'planned': output['planned'], 'valid': output['valid']}))
    if output['valid'] != output['planned']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
