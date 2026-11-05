#!/usr/bin/env python3
"""Rebuild controlled restore figures and validate every retained prefix trial."""
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'benchmarks/results/l4_profile'
SOURCES = [
    ('Llama 1B', BASE / 'sweep04/sweep/independent-llama/sweep.json'),
    ('Llama 3B', BASE / 'large01/llama3b/sweep/independent-llama/sweep.json'),
    ('Qwen 3B', BASE / 'large01/qwen3b/sweep/independent-qwen/sweep.json'),
]
COLORS = {'cold': '#c65430', 'restore': '#216cb5', 'local': '#656565'}
LABELS = {'cold': 'Recompute', 'restore': 'DRAM restore', 'local': 'GPU hit'}


def main():
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.9), sharey=True)
    derived = {}
    for axis, (label, path) in zip(axes, SOURCES):
        data = json.loads(path.read_text())
        for row in data['rows']:
            assert row['exact_output_parity']
            assert all(row[phase]['ok'] for phase in LABELS)
            restored = sum(v for k, v in row['restore_counters'].items() if k.endswith('.blocks_restored_total'))
            assert restored == (len(row['input_token_ids']) - 1) // 16
            assert not sum(v for k, v in row['restore_counters'].items() if k.endswith('.recomputations_total'))
        lengths = sorted({row['input_tokens_requested'] for row in data['rows']})
        summary = []
        for n in lengths:
            rows = [r for r in data['rows'] if r['input_tokens_requested'] == n]
            assert len(rows) == len({r['trial'] for r in rows}) == 3
            stats = {phase: {'median_ms': statistics.median(r[phase]['ttft_s'] * 1000 for r in rows),
                             'min_ms': min(r[phase]['ttft_s'] * 1000 for r in rows),
                             'max_ms': max(r[phase]['ttft_s'] * 1000 for r in rows)} for phase in LABELS}
            summary.append({'input_tokens': n, 'trials': 3, **stats,
                            'restore_speedup': stats['cold']['median_ms'] / stats['restore']['median_ms']})
        derived[label] = {'source': str(path.relative_to(ROOT)), 'cases': len(data['rows']),
                          'full_prefix_restores': True, 'exact_output_parity': True, 'summary': summary}
        for phase in LABELS:
            axis.plot(lengths, [r[phase]['median_ms'] for r in summary], color=COLORS[phase],
                      label=LABELS[phase], marker='o', ms=3, lw=1.4,
                      linestyle='--' if phase == 'local' else '-')
        axis.fill_between(lengths, [r['restore']['min_ms'] for r in summary],
                          [r['restore']['max_ms'] for r in summary], color=COLORS['restore'], alpha=.15)
        axis.set_xscale('log', base=2)
        axis.set_yscale('log')
        ticks = [n for n in [512, 1024, 2048, 4096, 8192, 16384, 32736] if n in lengths]
        axis.set_xticks(ticks, [f'{n/1024:g}K' if n != 32736 else '32K' for n in ticks])
        axis.set_xlabel('Prefix tokens', fontsize=9)
        axis.set_title(label, loc='left', fontsize=10)
        axis.grid(axis='y', alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(labelsize=8)
    axes[0].set_ylabel('Time to first token (ms)', fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = ROOT / 'report/figures'
    fig.savefig(out / 'hybrid_break_even.pdf', bbox_inches='tight',
                metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / 'hybrid_break_even.png', dpi=180, bbox_inches='tight')
    (BASE / 'SWEEP_VALIDATION.json').write_text(json.dumps(derived, indent=2) + '\n')
    print('Validated 51 controlled trials; saved break-even figure and derived summaries.')


if __name__ == '__main__':
    main()
