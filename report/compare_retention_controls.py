#!/usr/bin/env python3
"""Check replacement-host controls against the original measured baselines."""
import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.evaluate_hybrid import Case, compare_files, phase_metrics
from benchmarks.validate_campaign import geometry, signature


def read(path):
    return json.loads(path.read_text())


def compare(original, replacement):
    first, second = read(original / 'plan.json'), read(replacement / 'plan.json')
    configuration_fields = ['seed', 'gpu_kv_bytes', 'gpu_total_limit_mib', 'store_bytes', 'ttft_slo_ms']
    configuration_matches = all(first['configuration'][key] == second['configuration'][key]
                                for key in configuration_fields)
    same_source = first['runtime_sha256'] == second['runtime_sha256']
    trace_fields = [key for key in first['benchmark_environment']
                    if key.startswith(('BENCH_WARM_', 'BENCH_BURST_', 'BENCH_MODERATE_'))
                    or key in ['BENCH_MAX_MODEL_LEN', 'BENCH_MAX_NUM_SEQS',
                               'BENCH_LLAMA_LAYOUT', 'BENCH_QWEN_LAYOUT']]
    same_trace = all(first['benchmark_environment'][key] == second['benchmark_environment'].get(key)
                     for key in trace_fields)
    rows, missing = [], []
    for raw in second['cases']:
        case = Case(**raw)
        if case.mode != 'baseline':
            raise ValueError('replacement controls must all be static baselines')
        old = original / case.name / case.relative_run
        new = replacement / case.name / case.relative_run
        if not (replacement / case.name / 'manifest.json').is_file():
            missing.append(case.name)
            continue
        checks = {}
        for model in ['llama', 'qwen']:
            before, after = geometry(old, model), geometry(new, model)
            checks[model + '_geometry'] = signature(before) == signature(after)
            checks[model + '_worker_source'] = before['source_sha256'] == after['source_sha256']
        checks['model_fingerprints'] = read(old / 'model-fingerprints.json') == read(new / 'model-fingerprints.json')
        phases = ['both-llama', 'both-qwen', 'warm-qwen', 'return-qwen']
        if case.condition == 'burst':
            phases.append('skewed-llama')
        for phase in phases:
            checks[phase + '_output_parity'] = compare_files(old / (phase + '.json'), new / (phase + '.json'))
        old_return = phase_metrics(read(old / 'return-qwen.json'), first['configuration']['ttft_slo_ms'])
        new_return = phase_metrics(read(new / 'return-qwen.json'), second['configuration']['ttft_slo_ms'])
        values = dict(original_return_p95_ms=old_return['ttft_p95_ms'],
                      replacement_return_p95_ms=new_return['ttft_p95_ms'])
        if case.condition == 'burst':
            values.update(original_burst_s=read(old / 'skewed-llama.json')['summary']['wall_s'],
                          replacement_burst_s=read(new / 'skewed-llama.json')['summary']['wall_s'])
        rows.append(dict(case=raw, checks=checks, valid=all(checks.values()), **values))
    groups = []
    for condition in ['burst', 'idle']:
        selected = [r for r in rows if r['case']['condition'] == condition]
        if not selected:
            continue
        metrics = {}
        for name in ['return_p95_ms', 'burst_s'] if condition == 'burst' else ['return_p95_ms']:
            before = [r['original_' + name] for r in selected]
            after = [r['replacement_' + name] for r in selected]
            metrics[name] = dict(original_median=statistics.median(before),
                                 replacement_median=statistics.median(after),
                                 replacement_min=min(after), replacement_max=max(after),
                                 relative_median_drift=statistics.median(after) / statistics.median(before) - 1)
        groups.append(dict(condition=condition, trials=len(selected), metrics=metrics))
    complete = not missing and len(rows) == len(second['cases']) == 6
    return dict(complete=complete, all_valid=bool(complete and configuration_matches and same_source and same_trace
                                                 and all(r['valid'] for r in rows)),
                same_sealed_source=same_source, same_configured_budgets_and_slo=configuration_matches,
                same_workload_and_scheduler_settings=same_trace,
                original_root=str(original), replacement_root=str(replacement),
                missing=missing, runs=rows, groups=groups,
                limitation='Matching source, geometry and outputs, and small static timing drift, cannot remove the physical-host/RAM confound for retention variants.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('replacement', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.original, args.replacement)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ['complete', 'all_valid', 'same_sealed_source']}))
    if not result['all_valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
