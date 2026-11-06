#!/usr/bin/env python3
"""Rebuild controlled restore figures and validate every retained prefix trial."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.validate_restore_sweep import validate
BASE = ROOT / 'benchmarks/results/l4_profile'
SOURCES = [
    ('Llama 1B', BASE / 'sweep04/sweep/independent-llama/sweep.json'),
    ('Llama 3B', BASE / 'large01/llama3b/sweep/independent-llama/sweep.json'),
    ('Qwen 3B', BASE / 'large01/qwen3b/sweep/independent-qwen/sweep.json'),
]
COLORS = {'cold': '#c65430', 'restore': '#216cb5', 'local': '#656565'}
LABELS = {'cold': 'Recompute', 'restore': 'DRAM restore', 'local': 'GPU hit'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sweep', action='append', help='LABEL=PATH; repeat for each model')
    p.add_argument('--output-prefix', type=Path, default=ROOT / 'report/figures/hybrid_break_even')
    p.add_argument('--summary', type=Path, default=BASE / 'SWEEP_VALIDATION.json')
    a = p.parse_args()
    sources = [(label, Path(path)) for label, path in (v.split('=', 1) for v in a.sweep)] if a.sweep else SOURCES
    fig, axes = plt.subplots(1, len(sources), figsize=(3.2 * len(sources), 2.9),
                             sharey=True, squeeze=False)
    axes = axes[0]
    derived = {}
    for axis, (label, path) in zip(axes, sources):
        data = json.loads(path.read_text())
        # Historical sweeps explicitly used 16-token blocks. New worker
        # inspection must agree and additionally proves the full payload size.
        validation = validate(path, block_size=16)
        if not validation['valid']:
            raise ValueError(f'incomplete or invalid restore evidence: {path}')
        lengths = sorted({row['input_tokens_requested'] for row in data['rows']})
        summary = []
        for n in lengths:
            rows = [r for r in data['rows'] if r['input_tokens_requested'] == n]
            assert len(rows) == len({r['trial'] for r in rows}) == 3
            stats = {phase: {'median_ms': statistics.median(r[phase]['ttft_s'] * 1000 for r in rows),
                             'min_ms': min(r[phase]['ttft_s'] * 1000 for r in rows),
                             'max_ms': max(r[phase]['ttft_s'] * 1000 for r in rows)} for phase in LABELS}
            summary.append({'input_tokens': n, 'trials': 3, **stats,
                            'restore_speedup': stats['cold']['median_ms'] / stats['restore']['median_ms'],
                            'restored_bytes': statistics.median(sum(v for k, v in r['restore_counters'].items()
                                if k.endswith('.bytes_restored_total')) for r in rows),
                            'effective_restore_MB_per_ttft_second': statistics.median(
                                sum(v for k, v in r['restore_counters'].items()
                                    if k.endswith('.bytes_restored_total')) / r['restore']['ttft_s'] / 1e6
                                for r in rows),
                            'demote_publish_without_stability_wait_ms': statistics.median(
                                max(0, r['demote_and_drain_s'] - r['drain_stability_s']) * 1000
                                for r in rows) if all('drain_stability_s' in r for r in rows) else None})
        derived[label] = {'source': str(path.resolve().relative_to(ROOT)), 'cases': len(data['rows']),
                          'full_prefix_restores': True, 'exact_output_parity': True, 'summary': summary,
                          'first_measured_restore_win_tokens': next((r['input_tokens'] for r in summary
                              if r['restore_speedup'] > 1), None),
                          'block_size_source': validation['block_size_source'],
                          'dense_bytes_per_bundle': validation['dense_bytes_per_bundle']}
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
    a.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output_prefix.with_suffix('.pdf'), bbox_inches='tight',
                metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(a.output_prefix.with_suffix('.png'), dpi=180, bbox_inches='tight')
    a.summary.write_text(json.dumps(derived, indent=2) + '\n')
    print(f'Validated {sum(v["cases"] for v in derived.values())} controlled trials; saved figure and summaries.')


if __name__ == '__main__':
    main()
