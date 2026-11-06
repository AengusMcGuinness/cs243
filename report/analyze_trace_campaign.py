#!/usr/bin/env python3
"""Create a reviewable trace summary without dropping failed requests/cases.

Run only after recovering the complete campaign. Evidence gates are computed
again from the recovered files; previously written pass flags are not trusted.
The sealed runtime and result files remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from benchmarks.trace_compare import compare
from benchmarks.trace_replay import summarize
from benchmarks.validate_campaign import prom
from report.validate_trace_system import validate


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measured_counters(run):
    """Server counters include partial work done for requests clients cancel."""
    result = {}
    for model in ['llama', 'qwen']:
        counters = {}
        for name in ['prompt_tokens_total', 'prompt_tokens_cached_total', 'generation_tokens_total',
                     'num_preemptions_total', 'prefix_cache_queries_total', 'prefix_cache_hits_total']:
            metric = 'vllm:' + name
            before, after = [prom(run / f'{model}_metrics_{when}_trace.prom', metric)
                             for when in ['before', 'after']]
            if after < before:
                raise ValueError(f'counter reset: {run} {model} {metric}')
            counters[name] = after - before
        counters['requests_still_running_after_trace'] = prom(
            run / f'{model}_metrics_after_trace.prom', 'vllm:num_requests_running')
        counters['requests_still_waiting_after_trace'] = prom(
            run / f'{model}_metrics_after_trace.prom', 'vllm:num_requests_waiting')
        result[model] = counters
    if (run / 'hybrid_metrics_after_trace.json').exists():
        before = read(run / 'hybrid_metrics_before_trace.json')
        after = read(run / 'hybrid_metrics_after_trace.json')
        result['adapter_counter_deltas'] = {
            key: value - before.get('counters', {}).get(key, 0)
            for key, value in after['counters'].items() if key.endswith('_total')}
        result['allocation_path_after_trace'] = {
            model: value['allocation_path'] for model, value in after['native_samples'].items()}
        result['pending_work_at_trace_boundary'] = {
            'active_read_pins': after['active_read_pins'],
            'growth_leases': after['growth_leases'],
            'commands_by_state': after['commands_by_state'],
            'objects_by_state': after['objects_by_state'],
            'staging_bytes_by_model': {key: value for key, value in after['counters'].items()
                                     if key.endswith('.staging_bytes')}}
    return result


def analyze(root, runtime, host_record=None):
    root, runtime = Path(root), Path(runtime)
    config = read(root / 'CONFIG.json')
    order = read(root / 'RUN_ORDER.json')['cases']
    system = validate(root, runtime_source=runtime, host_record=host_record)
    evidence = {row['case']['id']: row for row in system['cases']}
    results, cases = [], []
    for case in order:
        directory = root / 'cases' / case['id']
        run = directory / 'multi' / case['mode']
        manifest_error = None
        try:
            manifest = read(directory / 'CASE.json')
        except (OSError, ValueError) as error:
            manifest = {'status': 'manifest_unavailable'}
            manifest_error = str(error)
        row = {'id': case['id'], 'window': case['window'], 'label': case['label'],
               'position': case['position'], 'status': manifest['status'],
               'runner_exit_code': manifest.get('runner_exit_code'),
               'runner_elapsed_s': manifest.get('runner_elapsed_s'),
               'system_valid': evidence.get(case['id'], {}).get('valid', False),
               'system_fully_observed': evidence.get(case['id'], {}).get('fully_observed', False)}
        if manifest_error:
            row['manifest_error'] = manifest_error
        path = run / 'trace-replay/result.json'
        if path.exists():
            replay = read(path)
            results.append(replay)
            summary = replay['summary']
            calculated = summarize(replay['requests'], summary['elapsed_including_drain_s'],
                                   ttft_slo_s=summary['slo_ttft_s'], tpot_slo_s=summary['slo_tpot_s'])
            if summary != calculated:
                raise ValueError(f'reported summary differs from raw records: {case["id"]}')
            row['summary'] = calculated
            row['by_target'] = {target: summarize([r for r in replay['requests'] if r['target'] == target],
                summary['elapsed_including_drain_s'], ttft_slo_s=summary['slo_ttft_s'],
                tpot_slo_s=summary['slo_tpot_s']) for target in ['llama', 'qwen']}
            row['result_sha256'] = digest(path)
            row['plan_sha256'] = replay['plan_sha256']
            try:
                row['server_counters'] = measured_counters(run)
            except (OSError, ValueError, KeyError) as error:
                row['server_counter_errors'] = [str(error)]
            row['observed_resources'] = evidence.get(case['id'], {}).get('sampling', {})
            try:
                row['runner_timings'] = read(run / 'runner_timings.json')
            except (OSError, ValueError) as error:
                row['runner_timing_errors'] = [str(error)]
            rate = config['hourly_host_cost_usd']
            row['estimated_workload_usd'] = rate * summary['elapsed_including_drain_s'] / 3600
            row['slo_good_per_estimated_workload_dollar'] = summary['slo_good'] / row['estimated_workload_usd']
            elapsed = row['runner_elapsed_s']
            row['estimated_runner_usd'] = rate * elapsed / 3600 if elapsed else None
            row['slo_good_per_estimated_runner_dollar'] = (summary['slo_good'] / row['estimated_runner_usd']
                                                         if row['estimated_runner_usd'] else None)
        cases.append(row)
    client = compare(results, config['labels'], expected_plan_hashes=[p['sha256'] for p in config['plans']])
    contrasts = []
    for window in [1, 2, 3]:
        group = {r['label']: r for r in cases if r['window'] == window and 'summary' in r}
        base = group.get('static')
        if base is None:
            continue
        for label, row in group.items():
            a, b = row['summary'], base['summary']
            p95a, p95b = a['arrival_ttft_p95_s_successful'], b['arrival_ttft_p95_s_successful']
            contrasts.append({'window': window, 'label': label,
                'slo_good_difference_from_static': a['slo_good'] - b['slo_good'],
                'completed_difference_from_static': a['completed'] - b['completed'],
                'slo_attainment_percentage_point_difference_from_static':
                    100 * (a['slo_attainment_all_offered'] - b['slo_attainment_all_offered']),
                'successful_only_p95_ratio_to_static': p95a / p95b if p95a is not None and p95b else None,
                'note': 'Successful-only percentiles may cover different populations; SLO counts include all offered.'})
    summary = {'schema': 'optimization-trace-report-v1',
        'source_config_sha256': digest(root / 'CONFIG.json'), 'analyzer_sha256': digest(__file__),
        'host': system.get('host'), 'hourly_host_cost_estimate_usd': config['hourly_host_cost_usd'],
        'client_comparison_valid': client['client_comparison_valid'],
        'system_comparison_valid': system['system_comparison_valid'],
        'comparison_valid': client['client_comparison_valid'] and system['system_comparison_valid'],
        'complete': system['complete'], 'cases': cases, 'contrasts_to_static': contrasts,
        'aggregate_status_counts': {status: sum(
            row.get('summary', {}).get('status_counts', {}).get(status, 0) for row in cases)
            for status in sorted({s for row in cases for s in row.get('summary', {}).get('status_counts', {})})},
        'operational_warnings': system['operational_warnings'],
        'limitations': ['Three different windows, one run per treatment/window; no repeated-trial confidence interval.',
            'Production-derived, sampled, composed, time-compressed, clipped traces on proxy models.',
            'At most 16 HTTP requests in flight; intended arrivals may wait in a bounded client queue.',
            'All offered requests count for SLO; successful-only percentiles are censored by failures.',
            'Full-run cost includes server initialization but excludes host bootstrap, archival, and idle time.',
            'Cost uses a launch-rate estimate including EBS/IPv4, not an AWS invoice.',
            'KV cap excludes weights, runtime buffers, and temporary GPU transfers.',
            'Joint-pooled changes assembly, staging reuse and reclaim ordering together.',
            'Configured cost coefficients come from an earlier 8-vCPU L4 calibration.']}
    return summary, client, system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--runtime-source', type=Path, required=True)
    parser.add_argument('--host-record', type=Path)
    parser.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args()
    summary, client, system = analyze(args.root, args.runtime_source, args.host_record)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for name, value in [('SUMMARY.json', summary), ('CLIENT_COMPARISON.json', client),
                        ('SYSTEM_VALIDATION.json', system)]:
        (args.output_directory / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: summary[k] for k in ['complete', 'comparison_valid', 'aggregate_status_counts']}, indent=2))
    if not summary['comparison_valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
