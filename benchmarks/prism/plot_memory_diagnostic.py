"""Plot measured smoke GPU memory separately from paper performance figures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def plot(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, output = Path(root), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    provenance = {'claim': 'Measured memory diagnostic; not a paper-figure reproduction',
                  'workload': 'Two 3B BF16 instances on one L4; 26 requests per run',
                  'limitations': ['Smoke uses the historical artifact factor-5 targets',
                                  'Two loaded output sequences differed; serial diagnostics passed',
                                  'No claim of matched weight/KV pressure or SLO improvement'], 'runs': []}
    for mode, color in [('static', '#4053a6'), ('elastic', '#15936f')]:
        run = root / f'smoke-{mode}-r0'
        summary = json.loads((run / 'summary.json').read_text())
        if summary['successful'] != summary['offered']:
            raise ValueError('Memory diagnostic requires all smoke requests to complete')
        epoch = json.loads((run / 'requests.replay.json').read_text())['wall_epoch_s']
        source = run / 'memory.jsonl'
        points = []
        for row in map(json.loads, source.read_text().splitlines()):
            offset = row['wall_s'] - epoch
            if row['gpu_query_exit'] or not 0 <= offset <= 60:
                continue
            gpu = next(x for x in csv.reader(row['gpu_csv'], skipinitialspace=True) if x[0] == '0')
            points.append((offset, float(gpu[2]) / 1024))
        if not points:
            raise ValueError('Missing measured GPU memory')
        ax.plot(*zip(*points), label=mode.capitalize(), color=color, linewidth=2)
        provenance['runs'].append({'mode': mode, 'memory_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                                   'peak_gpu_memory_gib': max(y for x, y in points),
                                   'mean_gpu_memory_gib': sum(y for x, y in points)/len(points),
                                   'samples': len(points), 'successful': summary['successful']})
    ax.set(xlabel='Seconds from first offered arrival', ylabel='GPU memory used (GiB)',
           xlim=(0, 60), ylim=(0, 23), title='Measured L4 smoke memory')
    ax.grid(alpha=.2)
    ax.legend()
    fig.text(.5, .015, '2 × 3B BF16 · one L4 · memory diagnostic, not a PRISM paper reproduction',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output.with_suffix('.'+suffix), dpi=180)
    plt.close(fig)
    output.with_suffix('.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plot(args.results, args.out)
