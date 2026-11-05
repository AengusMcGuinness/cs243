#!/usr/bin/env python3
"""Recompute policy metrics from complete request sets and measured resources."""
import argparse
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def percentile(values, p):
    values = sorted(values)
    position = (len(values) - 1) * p
    a = int(position)
    b = min(a + 1, len(values) - 1)
    return values[a] + (values[b] - values[a]) * (position - a)


def collect(root):
    rows = []
    for manifest_path in sorted(root.glob('r*/targeted/*/*/manifest.json')):
        manifest = read(manifest_path)
        case = manifest['case']
        mode, condition = case['mode'], case['condition']
        run = manifest_path.parent / 'multi' / mode
        phases = {}
        for path in run.glob('*.json'):
            data = read(path)
            if 'requests' not in data or 'summary' not in data:
                continue
            requests = data['requests']
            good = [r for r in requests if r['ok']]
            assert len(requests) == data['summary']['requested']
            phases[path.stem] = {'requested': len(requests), 'succeeded': len(good),
                'failed': len(requests) - len(good),
                'p95_ttft_ms': percentile([r['ttft_s'] * 1000 for r in good], .95) if good else None,
                'slo_good_requests': sum(r['ttft_s'] <= 1 for r in good),
                'request_window_s': data['summary']['wall_s'],
                'output_tokens_per_s': data['summary']['output_tokens_per_s']}
        resources = [json.loads(line) for line in (run / 'resources.jsonl').read_text().splitlines()]
        window = max(r['unix_s'] for r in resources) - min(r['unix_s'] for r in resources)
        full_cost = manifest['estimated_host_cost_usd']
        window_cost = window * manifest['hourly_host_cost_usd'] / 3600
        slo_good = sum(p['slo_good_requests'] for p in phases.values())
        row = {'trial': case['trial'], 'mode': mode, 'condition': condition,
               'manifest': str(manifest_path.relative_to(root)), 'exit_code': manifest['exit_code'],
               'phases': phases, 'estimated_run_cost_usd': full_cost,
               'workload_window_s': window, 'estimated_workload_cost_usd': window_cost,
               'slo_good_requests_per_run_dollar': slo_good / full_cost,
               'slo_good_requests_per_workload_dollar': slo_good / window_cost,
               'peak_gpu_mib': max(g['used_mib'] for r in resources for g in r['gpus']),
               'peak_process_tree_pss_mib': max(r['pss_kib'] for r in resources if r['pss_kib'] is not None) / 1024}
        if mode != 'baseline':
            warm = read(run / 'hybrid_metrics_after_warm.json')
            middle = read(run / 'hybrid_metrics_after_skewed.json')
            final = read(run / 'hybrid_metrics_after_return.json')
            fingerprints = read(run / 'model-fingerprints.json')
            model = next(value for path, value in fingerprints.items() if 'Qwen' in path)
            llama = next(value for path, value in fingerprints.items() if 'Llama' in path)
            def delta(a, b, suffix):
                return sum(v - a['counters'].get(k, 0) for k, v in b['counters'].items()
                           if k.startswith(model + '.') and k.endswith('.' + suffix))
            llama_written = sum(v - warm['counters'].get(k, 0) for k, v in middle['counters'].items()
                                if k.startswith(llama + '.') and k.endswith('.bytes_demoted_total'))
            qwen_retained = sum(row[3] for row in middle['objects_by_owner'] if row[0] == model and row[1] == 'ready')
            a, b = warm['native_samples'][model], middle['native_samples'][model]
            row.update(llama_acknowledged_bytes_demoted_during_gap=llama_written,
                       qwen_store_ready_bytes_after_gap=qwen_retained,
                       qwen_pages_dropped_during_gap=delta(warm, middle, 'pages_dropped_total'),
                       qwen_mapped_after_warm=a['pool']['total_mapped_bytes'],
                       qwen_mapped_after_gap=b['pool']['total_mapped_bytes'],
                       qwen_physical_unmaps_during_gap=b['physical_mapping_counters']['unmapped_page_bundles_total']
                       - a['physical_mapping_counters']['unmapped_page_bundles_total'],
                       qwen_return_restored_blocks=delta(middle, final, 'blocks_restored_total'),
                       qwen_return_restored_bytes=delta(middle, final, 'bytes_restored_total'),
                       qwen_return_recomputations=delta(middle, final, 'recomputations_total'),
                       peak_gpu_kv_bytes=final['budget_audit'][0]['peak_resident_bytes'])
        rows.append(row)
    grouped = []
    for condition in ['burst', 'idle']:
        for mode in ['baseline', 'independent', 'joint']:
            group = [r for r in rows if r['mode'] == mode and r['condition'] == condition]
            if not group:
                continue
            trials = {r['trial'] for r in group}
            assert len(trials) == len(group)
            measures = {
                'return_p95_ttft_ms': [r['phases']['return-qwen']['p95_ttft_ms'] for r in group],
                'return_output_tokens_per_s': [r['phases']['return-qwen']['output_tokens_per_s'] for r in group],
                'return_slo_good_requests': [r['phases']['return-qwen']['slo_good_requests'] for r in group],
                'slo_good_requests_per_run_dollar': [r['slo_good_requests_per_run_dollar'] for r in group],
                'slo_good_requests_per_workload_dollar': [r['slo_good_requests_per_workload_dollar'] for r in group],
                'peak_gpu_mib': [r['peak_gpu_mib'] for r in group],
                'peak_process_tree_pss_mib': [r['peak_process_tree_pss_mib'] for r in group]}
            if condition == 'burst':
                measures['burst_request_window_s'] = [r['phases']['skewed-llama']['request_window_s'] for r in group]
            if mode != 'baseline':
                measures['llama_bytes_demoted_during_gap'] = [r['llama_acknowledged_bytes_demoted_during_gap'] for r in group]
                measures['qwen_store_ready_bytes_after_gap'] = [r['qwen_store_ready_bytes_after_gap'] for r in group]
                measures['qwen_return_restored_blocks'] = [r['qwen_return_restored_blocks'] for r in group]
            grouped.append({'condition': condition, 'mode': mode, 'trials': len(group),
                'metrics': {name: {'median': statistics.median(values), 'min': min(values), 'max': max(values),
                                   'all_trials': values} for name, values in measures.items()}})
    return {'completed_cases': len(rows), 'planned_cases': 18, 'slo_ms': 1000,
            'complete': len(rows) == 18 and all(g['trials'] == 3 for g in grouped),
            'cost_note': 'Host/EBS/IP estimates. Full-run cost includes startup and cleanup; '
                         'workload-window cost uses resource-monitor duration after both servers are ready. '
                         'Both exclude S3 and other instance setup time.',
            'runs': rows, 'groups': grouped}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    a = p.parse_args()
    result = collect(a.root)
    (a.root / 'MEASURED_SUMMARY.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'completed': result['completed_cases'], 'complete': result['complete']}))
    for group in result['groups']:
        print(group['condition'], group['mode'], group['trials'],
              'return p95', round(group['metrics']['return_p95_ttft_ms']['median'], 1))


if __name__ == '__main__':
    main()
