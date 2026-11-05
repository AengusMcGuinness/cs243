#!/usr/bin/env python3
"""Plot every trial plus medians; three trials do not imply a confidence interval."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks/results/l4_profile/campaign01/MEASURED_SUMMARY.json'
MODES = ['baseline', 'independent', 'joint']
LABELS = ['Static baseline', 'Independent', 'Joint']


def main():
    data = json.loads(DATA.read_text())
    if not data['complete']:
        raise SystemExit('All18 cases are required before plotting the policy comparison')
    groups = {(g['condition'], g['mode']): g['metrics'] for g in data['groups']}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0))
    x = np.arange(3)
    colors = ['#777777', '#c65430', '#216cb5']
    for i, mode in enumerate(MODES):
        values = groups['burst', mode]['burst_request_window_s']
        axes[0].bar(i, values['median'], color=colors[i], width=.6, alpha=.8)
        axes[0].scatter(np.linspace(i-.12, i+.12, 3), values['all_trials'], c='black', s=13, zorder=3)
    axes[0].set_ylabel('Llama burst request window (s)')
    axes[0].set_title('Burst completion', loc='left', fontsize=10)
    for offset, condition, color, label in [(-.17, 'burst', '#216cb5', 'After burst'),
                                            (.17, 'idle', '#b9b9b9', 'Matched idle')]:
        vals = [groups[condition, mode]['return_p95_ttft_ms'] for mode in MODES]
        axes[1].bar(x+offset, [v['median']/1000 for v in vals], width=.3,
                    color=color, label=label, alpha=.85)
        for i, v in enumerate(vals):
            axes[1].scatter(np.linspace(i+offset-.05, i+offset+.05, 3),
                            [t/1000 for t in v['all_trials']], c='black', s=10, zorder=3)
    axes[1].axhline(1, color='#c65430', lw=.8, linestyle='--', label='1s TTFT SLO')
    axes[1].set_ylabel('Qwen return p95 TTFT (s)')
    axes[1].set_title('Return latency', loc='left', fontsize=10)
    axes[1].legend(frameon=False, fontsize=7)
    for axis in axes:
        axis.set_xticks(x, LABELS)
        axis.tick_params(labelsize=8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT/'report/figures/hybrid_policy_trials.pdf', bbox_inches='tight',
                metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(ROOT/'report/figures/hybrid_policy_trials.png', dpi=180, bbox_inches='tight')
    print('Saved policy figure with all three trials and their medians.')


if __name__ == '__main__':
    main()
