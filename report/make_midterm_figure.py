#!/usr/bin/env python3
"""Plot the same-host, 18-case L4 cohort for the midterm report."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / 'benchmarks/results/retention_20261105/l4-resume/RETENTION_SUMMARY.json'
    summary = json.loads(source.read_text())
    if not summary['complete'] or not summary['comparison_valid']:
        raise ValueError('a complete, validated source comparison is required')
    runs = [r for r in summary['runs'] if r['variant'] == 'legacy']
    boundary = summary['physical_host_boundary']
    preserved = {(r['variant'], r['case']['trial'], r['case']['mode'], r['case']['condition'])
                 for r in boundary['preserved_cases']}
    if len(runs) != 18 or any((r['variant'], r['trial'], r['mode'], r['condition'])
                             not in preserved for r in runs):
        raise ValueError('all 18 cases must belong to the original physical host')
    groups = {g['mode']: g for g in summary['groups']
              if g['variant'] == 'legacy' and g['condition'] == 'burst'}
    modes = ['baseline', 'independent', 'joint']
    if any(groups[mode]['trials'] != 3 for mode in modes):
        raise ValueError('three trials per plotted policy required')
    plt.rcParams.update({'pdf.use14corefonts': True, 'font.family': 'sans-serif',
                         'font.sans-serif': ['Helvetica', 'DejaVu Sans'], 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.25), layout='constrained')
    colors = ['#666666', '#bd7928', '#326b9d']
    metrics = [('burst_request_window_s', 'Llama burst window (s)', '(a)', 50, 1),
               ('return_p95_ttft_ms', 'Qwen return p95 TTFT (ms)', '(b)', 4200, 0)]
    for ax, (metric, label, panel, ymax, decimals) in zip(axes, metrics):
        values = [groups[m]['metrics'][metric]['median'] for m in modes]
        low = [value - groups[m]['metrics'][metric]['min'] for m, value in zip(modes, values)]
        high = [groups[m]['metrics'][metric]['max'] - value for m, value in zip(modes, values)]
        bars = ax.bar(range(3), values, color=colors, width=.64,
                      yerr=[low, high], capsize=3, error_kw={'linewidth': .9})
        ax.set_xticks(range(3), ['Static', 'Independent', 'Joint'])
        ax.set_ylim(0, ymax)
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        ax.text(.02, .96, panel, transform=ax.transAxes, va='top', fontweight='bold')
        for bar, value, delta in zip(bars, values, high):
            ax.text(bar.get_x() + bar.get_width() / 2, value + delta + ymax * .028,
                    f'{value:,.{decimals}f}', ha='center', fontsize=8)
    axes[1].axhline(1000, color='#a33b35', linestyle='--', linewidth=.9)
    axes[1].text(2.48, 1055, '1 s SLO', color='#a33b35', ha='right', fontsize=8)
    output = root / 'report/figures/midterm_policy.pdf'
    fig.savefig(output)
    fig.savefig(output.with_suffix('.png'), dpi=200)
    plt.close(fig)
    provenance = {'source': str(source.relative_to(root)),
                  'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                  'physical_host': boundary['original_instance'],
                  'scope': 'legacy settings only; no replacement-host cases or pooled cohorts',
                  'physical_cases': 18, 'trials_per_policy_and_condition': 3,
                  'completed_requests': sum(p['succeeded'] for r in runs for p in r['phases'].values()),
                  'error_bars': 'minimum and maximum of three trial values; not confidence intervals',
                  'metrics': {m: groups[m]['metrics'] for m in modes}}
    output.with_suffix('.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Generated {output.name}: 18 same-host cases, {provenance["completed_requests"]} requests.')


if __name__ == '__main__':
    main()
