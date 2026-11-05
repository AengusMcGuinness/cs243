#!/usr/bin/env python3
"""Plot validated medians and trial ranges; never label partial results final."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ORDER = [('legacy', 'baseline'), ('legacy', 'independent'), ('legacy', 'joint'),
         ('headroom', 'independent'), ('headroom', 'joint'),
         ('horizon', 'joint'), ('combined', 'joint')]
LABELS = ['Static', 'Independent\noriginal', 'Joint\noriginal', 'Independent\nadmission fix',
          'Joint\nadmission fix', 'Joint\nlonger horizon', 'Joint\nboth changes']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('summary', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--title', required=True)
    a = p.parse_args()
    data = json.loads(a.summary.read_text())
    if not data['comparison_valid']:
        raise ValueError('refusing a final figure from an incomplete/invalid comparison')
    groups = {(g['variant'], g['mode']): g for g in data['groups'] if g['condition'] == 'burst'}
    if all(('default', mode) in groups for mode in ['baseline', 'independent', 'joint']):
        order = [('default', mode) for mode in ['baseline', 'independent', 'joint']]
        labels = ['Static', 'Independent', 'Joint']
    else:
        order, labels = ORDER, LABELS
    selected = [groups[key] for key in order]
    if any(g['trials'] != 3 for g in selected):
        raise ValueError('three trials required for every plotted group')
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 6.3), sharex=True, constrained_layout=True)
    x = np.arange(len(order))
    colors = ['#666666' if mode == 'baseline' else '#c57d24' if mode == 'independent' else '#326b9d'
              for _, mode in order]
    for ax, metric, scale, title, ylabel in [
        (axes[0], 'burst_request_window_s', 1, 'Llama burst', 'Request window (s)'),
        (axes[1], 'return_p95_ttft_ms', 1, 'Qwen return', 'Trial p95 TTFT (ms)')]:
        values, lo, hi = [], [], []
        for group in selected:
            row = group['metrics'].get(metric)
            if row is None and group['mode'] == 'baseline':
                values.append(0); lo.append(0); hi.append(0)
            else:
                values.append(row['median'] * scale)
                lo.append((row['median'] - row['min']) * scale)
                hi.append((row['max'] - row['median']) * scale)
        ax.bar(x, values, color=colors, width=.72, yerr=[lo, hi], capsize=3,
               error_kw={'linewidth': 1})
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    for metric, offset, color, label in [
        ('qwen_mapped_bytes_after_gap', -.18, '#777777', 'Allocated GPU KV'),
        ('qwen_store_ready_bytes_after_gap', .18, '#70a9cf', 'Ready DRAM objects')]:
        values = [g['metrics'][metric]['median'] / 1024**3 for g in selected]
        low = [(g['metrics'][metric]['median'] - g['metrics'][metric]['min']) / 1024**3 for g in selected]
        high = [(g['metrics'][metric]['max'] - g['metrics'][metric]['median']) / 1024**3 for g in selected]
        axes[2].bar(x + offset, values, width=.34, color=color, label=label,
                    yerr=[low, high], capsize=2, error_kw={'linewidth': 1})
    axes[2].set_title('Qwen after burst: GPU allocation and DRAM objects may overlap', fontsize=9)
    axes[2].set_ylabel('GiB', fontsize=9)
    axes[2].tick_params(axis='y', labelsize=8)
    axes[2].spines[['top', 'right']].set_visible(False)
    axes[2].grid(axis='y', alpha=.2)
    axes[2].set_axisbelow(True)
    axes[2].legend(fontsize=7, loc='upper right')
    axes[1].axhline(1000, color='#aa3333', linestyle='--', linewidth=1)
    axes[1].text(.01, 1000, ' 1 s SLO', transform=axes[1].get_yaxis_transform(),
                 color='#aa3333', fontsize=7, va='bottom')
    axes[2].set_xticks(x, labels, fontsize=7)
    fig.suptitle(a.title + '\nMedians and min–max ranges of three trials', fontsize=10)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output)
    fig.savefig(a.output.with_suffix('.png'), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
