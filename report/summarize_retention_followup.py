#!/usr/bin/env python3
"""Summarize physical retention cases without duplicating shared baselines."""
import argparse
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.evaluate_hybrid import Case, parity, phase_metrics


def read(path):
    return json.loads(path.read_text())


def prompt_sources(path):
    values = {}
    for line in path.read_text().splitlines():
        if line.startswith('vllm:prompt_tokens_by_source_total{'):
            source = re.search(r'source="([^"]+)"', line).group(1)
            values[source] = values.get(source, 0) + float(line.rsplit(' ', 1)[1])
    if not values:
        raise ValueError(f'missing actual prompt-token source metrics: {path}')
    return values


def collect_case(root, variant, case, slo_ms):
    directory = root / case.name
    manifest = read(directory / 'manifest.json')
    run = directory / case.relative_run
    phases, data = {}, {}
    for name in ['both-llama', 'both-qwen', 'warm-qwen', 'skewed-llama', 'return-qwen']:
        path = run / (name + '.json')
        if path.is_file():
            data[name] = read(path)
            phases[name] = phase_metrics(data[name], slo_ms)
            phases[name]['request_window_s'] = data[name]['summary']['wall_s']
    samples = [json.loads(line) for line in (run / 'resources.jsonl').read_text().splitlines()]
    duration = max(row['unix_s'] for row in samples) - min(row['unix_s'] for row in samples)
    cost = duration * manifest['hourly_host_cost_usd'] / 3600
    good = sum(row['slo_good_requests'] for row in phases.values())
    result = {'variant': variant, 'trial': case.trial, 'mode': case.mode, 'condition': case.condition,
              'exit_code': manifest['exit_code'], 'phases': phases,
              'workload_window_s': duration, 'estimated_workload_cost_usd': cost,
              'estimated_full_run_cost_usd': manifest['estimated_host_cost_usd'],
              'slo_good_requests_per_workload_dollar': good / cost if cost else None,
              'slo_good_requests_per_run_dollar': good / manifest['estimated_host_cost_usd'],
              'peak_gpu_mib': max(g['used_mib'] for row in samples for g in row['gpus']),
              'peak_process_tree_pss_mib': max(row['pss_kib'] for row in samples
                                              if row.get('pss_kib') is not None) / 1024,
              'warm_return_exact_parity': parity(data['warm-qwen'], data['return-qwen'])}
    before = prompt_sources(run / 'qwen_metrics_after_skewed.prom')
    after = prompt_sources(run / 'qwen_metrics_after_return.prom')
    sources = {name: value - before.get(name, 0) for name, value in after.items()}
    prompt_tokens = sum(r['input_tokens'] for r in data['return-qwen']['requests'])
    if any(v < 0 for v in sources.values()) or sum(sources.values()) != prompt_tokens:
        raise ValueError(f'prompt-token accounting does not match completed return requests: {run}')
    result.update(qwen_return_prompt_tokens_by_source=sources,
                  qwen_return_computed_prompt_fraction=sources.get('local_compute', 0) / prompt_tokens)
    if case.mode == 'baseline':
        result['qwen_mapped_bytes_after_gap'] = read(run / 'geometry-qwen.json')['results'][0]['logical_tensor_bytes']
        result['qwen_store_ready_bytes_after_gap'] = 0
    if case.mode != 'baseline':
        warm = read(run / 'hybrid_metrics_after_warm.json')
        middle = read(run / 'hybrid_metrics_after_skewed.json')
        final = read(run / 'hybrid_metrics_after_return.json')
        fingerprints = read(run / 'model-fingerprints.json')
        qwen = next(value for path, value in fingerprints.items() if 'Qwen' in path)
        llama = next(value for path, value in fingerprints.items() if 'Llama' in path)

        def delta(before, after, model, name):
            return sum(v - before['counters'].get(k, 0) for k, v in after['counters'].items()
                       if k.startswith(model + '.') and k.endswith('.' + name))

        lengths = {r['input_tokens'] for r in data['warm-qwen']['requests']}
        prefixes = [r for r in middle.get('prefix_survival', [])
                    if r['model'] == qwen and r['prompt_tokens'] in lengths]
        expected_prompts = data['warm-qwen']['summary']['requested']
        native_before, native_after = warm['native_samples'][qwen], middle['native_samples'][qwen]
        result.update(
            qwen_store_ready_bytes_after_gap=sum(r[3] for r in middle['objects_by_owner']
                                                if r[0] == qwen and r[1] == 'ready'),
            qwen_mapped_bytes_after_warm=native_before['pool']['total_mapped_bytes'],
            qwen_mapped_bytes_after_gap=native_after['pool']['total_mapped_bytes'],
            qwen_physical_unmaps_during_gap=(native_after['physical_mapping_counters']['unmapped_page_bundles_total']
                                            - native_before['physical_mapping_counters']['unmapped_page_bundles_total']),
            qwen_return_restored_blocks=delta(middle, final, qwen, 'blocks_restored_total'),
            qwen_return_load_failure_recomputations=delta(middle, final, qwen, 'recomputations_total'),
            llama_bytes_demoted_during_gap=delta(warm, middle, llama, 'bytes_demoted_total'),
            prefix_audit_complete=len(prefixes) == expected_prompts,
            qwen_store_prefix_audit=prefixes,
            qwen_full_store_prefixes_after_gap=(sum(r['expected_blocks'] > 0 and
                r['store_contiguous_prefix_blocks'] == r['expected_blocks'] for r in prefixes)
                if len(prefixes) == expected_prompts else None))
    return result


def collect(root):
    boundary_path = root / 'HOST_BOUNDARY.json'
    host_boundary = read(boundary_path) if boundary_path.is_file() else None
    variants = ([('default', root)] if (root / 'plan.json').is_file() else
                [(name, root / name) for name in ['legacy', 'headroom', 'horizon', 'combined']])
    rows, plans, errors = [], [], []
    valid = True
    for name, directory in variants:
        if not (directory / 'plan.json').is_file():
            valid = False
            continue
        plan = read(directory / 'plan.json')
        plans.append(plan)
        for raw in plan['cases']:
            case = Case(**raw)
            if not (directory / case.name / 'manifest.json').is_file():
                continue
            try:
                rows.append(collect_case(directory, name, case, plan['configuration']['ttft_slo_ms']))
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append({'variant': name, 'case': raw, 'error': str(error)})
        evaluation = directory / 'evaluation.json'
        actual = directory / 'actual-validation.json'
        if not evaluation.is_file() or not actual.is_file():
            valid = False
        else:
            evidence = read(actual)
            valid &= (read(evaluation).get('performance_claim_ready') is True
                      and evidence['valid'] == evidence['planned'] == len(plan['cases']))
    planned = len(plans[0]['cases']) if len(variants) == 1 and plans else 42
    same_source = bool(plans) and all(p['runtime_sha256'] == plans[0]['runtime_sha256'] for p in plans)
    groups = []
    for key in sorted({(r['variant'], r['mode'], r['condition']) for r in rows}):
        selected = [r for r in rows if (r['variant'], r['mode'], r['condition']) == key]
        values = {
            'return_computed_prompt_fraction': [r['qwen_return_computed_prompt_fraction'] for r in selected],
            'return_p95_ttft_ms': [r['phases']['return-qwen']['ttft_p95_ms'] for r in selected],
            'return_slo_good_requests': [r['phases']['return-qwen']['slo_good_requests'] for r in selected],
            'slo_good_requests_per_workload_dollar': [r['slo_good_requests_per_workload_dollar'] for r in selected],
            'slo_good_requests_per_run_dollar': [r['slo_good_requests_per_run_dollar'] for r in selected],
            'peak_gpu_mib': [r['peak_gpu_mib'] for r in selected],
            'peak_process_tree_pss_mib': [r['peak_process_tree_pss_mib'] for r in selected]}
        for field in ['qwen_mapped_bytes_after_gap', 'qwen_store_ready_bytes_after_gap']:
            values[field] = [r[field] for r in selected]
        if key[2] == 'burst':
            values['burst_request_window_s'] = [r['phases']['skewed-llama']['request_window_s'] for r in selected]
        if key[1] != 'baseline':
            for field in ['qwen_store_ready_bytes_after_gap', 'qwen_full_store_prefixes_after_gap',
                          'qwen_return_restored_blocks', 'llama_bytes_demoted_during_gap']:
                values[field] = [r[field] for r in selected if r[field] is not None]
        groups.append({'variant': key[0], 'mode': key[1], 'condition': key[2], 'trials': len(selected),
                       'metrics': {field: {'median': statistics.median(v), 'min': min(v), 'max': max(v),
                                           'all_trials': v} for field, v in values.items() if v}})
    complete = len(rows) == planned and not errors and all(g['trials'] == 3 for g in groups)
    controls_ok = host_boundary is None or host_boundary.get('fresh_controls_validated') is True
    return {'planned_physical_cases': planned, 'completed_physical_cases': len(rows),
            'complete': complete, 'comparison_valid': bool(valid and complete and same_source and controls_ok),
            'physical_host_boundary': host_boundary,
            'same_runtime_across_variants': same_source, 'errors': errors, 'runs': rows, 'groups': groups,
            'limits': ['Three per-trial measurements; medians are not confidence intervals.',
                       'Variant order is blocked; mode order randomized within each trial.',
                       'Static baseline evidence is reused explicitly; it is counted once.',
                       'The longer recency horizon is trace-tuned, not a learned return predictor.',
                       'Prefix survival counts Store-only blocks; GPU-resident blocks are excluded.',
                       'GPU allocations and ready Store bytes may overlap and are not additive.',
                       'GPU memory is sampled at 1 Hz; short temporary allocation peaks may be missed.',
                       'Prompt-token sources measure actual return prefill, local hits and external transfer.',
                       'The load-failure recomputation counter excludes ordinary prefix-cache misses.',
                       'Cost estimates exclude S3, transfer, and instance setup outside each run.']
                      + ([host_boundary['limitation']] if host_boundary else [])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    result = collect(a.root)
    output = a.output or a.root / 'RETENTION_SUMMARY.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['completed_physical_cases', 'planned_physical_cases',
                                           'complete', 'comparison_valid']}))
    for g in result['groups']:
        print(g['variant'], g['mode'], g['condition'], 'n=', g['trials'],
              'return p95 ms=', round(g['metrics']['return_p95_ttft_ms']['median'], 1))


if __name__ == '__main__':
    main()
