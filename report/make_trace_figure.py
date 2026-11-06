#!/usr/bin/env python3
"""Plot all primary windows/configurations from independently validated evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['static', 'independent', 'joint-fresh', 'joint-pooled']
NAMES = ['Static', 'Independent', 'Joint/fresh', 'Joint/optimized']
COLORS = ['#666666', '#bf802d', '#608eaa', '#22557e']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'benchmarks/results/optimization_20261106/attempt02/SUMMARY.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'report/figures/trace_primary.pdf')
    args = parser.parse_args()
    data = json.loads(args.source.read_text())
    if not data['complete'] or not data['comparison_valid']:
        raise ValueError('complete client and native system validation is required before plotting')
    rows = {(r['window'], r['label']): r for r in data['cases']}
    if set(rows) != {(window, label) for window in [1, 2, 3] for label in LABELS}:
        raise ValueError('all twelve primary cases must be plotted')
    plt.rcParams.update({'pdf.use14corefonts': True, 'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'DejaVu Sans'], 'font.size': 8,
        'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.6), layout='constrained')
    width = .19
    for label_index, (label, name, color) in enumerate(zip(LABELS, NAMES, COLORS)):
        x = np.arange(3) + (label_index - 1.5) * width
        summaries = [rows[(window, label)]['summary'] for window in [1, 2, 3]]
        good = [100 * value['slo_attainment_all_offered'] for value in summaries]
        axes[0].bar(x, good, width=width, color=color, label=name)
        p95 = [value['arrival_ttft_p95_s_successful'] for value in summaries]
        if any(value is None for value in p95):
            raise ValueError('a case has no successful requests; use a missing-percentile plot explicitly')
        axes[1].bar(x, p95, width=width, color=color)
        for offset, value in zip(x, summaries):
            axes[0].text(offset, 100 * value['slo_attainment_all_offered'] + 1.2,
                         str(value['slo_good']), ha='center', va='bottom', fontsize=6)
    for ax in axes:
        ax.set_xticks(range(3), ['W1 (75)', 'W2 (82)', 'W3 (106)'])
        ax.set_xlabel('Source window (offered requests)')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('All-offered SLO attainment (%)')
    axes[0].set_ylim(0, 105)
    axes[0].set_title('(a) Higher is better; labels count good requests', loc='left', fontsize=8)
    axes[1].set_ylabel('Successful-only p95 TTFT (s)')
    axes[1].set_title('(b) Lower is better; failures excluded', loc='left', fontsize=8)
    axes[1].axhline(5, color='#a33b35', linestyle='--', linewidth=.8)
    axes[1].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False, fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix('.png'), dpi=200)
    plt.close(fig)
    args.output.with_suffix('.json').write_text(json.dumps({
        'source': str(args.source.relative_to(ROOT)) if args.source.is_relative_to(ROOT) else str(args.source),
        'source_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(),
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'physical_host': data['host'], 'case_ids': [r['id'] for r in data['cases']],
        'scope': 'All twelve primary cases; three source windows, no trial confidence intervals.',
        'slo': 'TTFT <=5s and per-response average decode <=100ms/token; every offered request counts.',
        'percentile': 'Arrival-relative TTFT of completed requests only; failures censored.',
        'completion_counts': {f'{w}-{label}': {'completed': row['summary']['completed'],
                              'offered': row['summary']['offered']} for (w,label), row in rows.items()}
    }, indent=2) + '\n')
    print(f'Plotted all twelve validated primary cases: {args.output}')


if __name__ == '__main__':
    main()
