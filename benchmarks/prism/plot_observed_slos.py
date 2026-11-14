"""Render raw fixed-SLO observations, retaining failed exact-parity checks.

This diagnostic is separate from report.py's validated-figure export. It does
not claim to reproduce a paper figure or establish allocator equivalence.
"""

import argparse
import json
from pathlib import Path

from benchmarks.prism.report import collect, comparisons


def plot(root, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases = collect(root)
    modes = ('static', 'elastic', 'local', 'prism')
    by_mode = {item['case']['mode']: item for item in cases}
    if len(cases) != 4 or set(by_mode) != set(modes):
        raise ValueError('Require all four completed matched cases')
    profiles = {item['case']['model_profile'] for item in cases}
    if len(profiles) != 1 or not profiles <= {'llama-provisional', 'controlled-pressure'}:
        raise ValueError('Require one known model profile; never combine the two experiments')
    profile = profiles.pop()
    for item in cases:
        case = item['case']
        if case['models'] != 8 or case['gpus'] != 2 or case['slo_scale'] != 1:
            raise ValueError('This diagnostic requires eight slots, two GPUs, and unchanged reference SLOs')
    slos = [item['summary']['effective_slos'] for item in cases]
    if any(s != slos[0] for s in slos):
        raise ValueError('Unmatched SLO tables')
    plans = {item['plan']['plan_sha256'] for item in cases}
    if len(plans) != 1:
        raise ValueError('Unmatched request plans')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = ['Static', 'Elastic', 'Elastic + local',
              'Native PRISM' if profile == 'llama-provisional' else 'Adapted PRISM']
    colors = ['#6a7485', '#15936f', '#e49c35', '#4053a6']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, metric, title in zip(axes, ('ttft_attainment', 'tpot_attainment'), ('TTFT', 'TPOT')):
        values = [100 * by_mode[mode]['summary'][metric] for mode in modes]
        bars = axis.bar(labels, values, color=colors)
        axis.bar_label(bars, labels=[f'{v:.1f}%' for v in values], padding=4, fontsize=9)
        axis.set(title=title, ylim=(0, 100), ylabel='Requests meeting reference SLO (%)')
        axis.tick_params(axis='x', labelsize=8)
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    models = ('2 × 3B + 6 × 1B BF16' if profile == 'llama-provisional'
              else '3 × 1.5B + 1 × 0.5B + 4 × 135M BF16')
    fig.suptitle('Observed reference SLOs · 2 active L4s · ' + models, fontsize=11)
    fig.text(.5, .015, 'One trial per mode; output sequences vary with batching. Diagnostic, not a paper-figure reproduction.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .95))
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output.with_suffix('.'+suffix), dpi=180)
    plt.close(fig)
    payload = {
        'classification': 'Raw measured diagnostic; exact loaded-output parity not established',
        'model_profile': profile,
        'source': str(Path(root).resolve()), 'exact_parity': comparisons(cases),
        'cases': [{k: v for k, v in by_mode[m].items() if k != 'requests'} for m in modes],
        'limitations': ['Single trial; no statistical significance claim',
                        'Reference values are from the public artifact, not a verified complete v3 table',
                        'Serial allocator probes passed; repeated static runs also changed output sequences',
                        'No claim of equivalent KVPR, concurrency, or compute/memory bottleneck'],
    }
    output.with_suffix('.json').write_text(json.dumps(payload, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plot(args.results, args.out)
