"""Build a separate, evidence-only report for the fresh Qwen campaign."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.prism.adapted_report import COLORS, LABELS
from benchmarks.prism.qwen_rerun import METHODS, protocol


def originals(audit, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [c for c in audit['cases'] if c['panel'] == 'original-slo']
    by_mode = {c['mode']: c for c in rows}
    record = {'scope': 'Fresh Qwen campaign; original absolute artifact SLOs; no L4 recalibration',
              'missing_methods': [m for m in METHODS if m not in by_mode], 'cases': rows,
              'output_parity': [p for p in audit['output_parity']
                                if p['baseline'].startswith('qwen-original-')],
              'limitations': ['Single trials; all offered requests remain in SLO denominators',
                              'Serial architecture parity does not imply concurrent output parity',
                              'Named baseline ports retain documented implementation differences']}
    (output / 'l4-original-slo-diagnostic.json').write_text(json.dumps(record, indent=2) + '\n')
    if not rows:
        for suffix in ('png', 'pdf', 'svg'):
            (output / ('l4-original-slo-diagnostic.' + suffix)).unlink(missing_ok=True)
        return rows
    modes = [m for m in METHODS if m in by_mode]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in zip(axes, ('completion', 'ttft_attainment', 'tpot_attainment'),
                                ('Request completion', 'TTFT attainment', 'TPOT attainment')):
        values = [100 * (by_mode[m]['summary']['successful'] / by_mode[m]['summary']['offered']
                        if metric == 'completion' else by_mode[m]['summary'][metric]) for m in modes]
        bars = ax.barh(range(len(modes)), values, color=[COLORS[m] for m in modes])
        ax.set(yticks=range(len(modes)), yticklabels=[LABELS[m] for m in modes],
               xlim=(0, 112), xlabel='Percent of all offered requests', title=title)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in values], padding=3, fontsize=8)
        ax.grid(axis='x', alpha=.2)
    fig.suptitle(f'Qwen/SmolLM on two L4 GPUs — original absolute SLOs ({len(rows)}/5 methods measured)')
    fig.text(.5, .01, 'Full bundled 600-second trace • single trials • concurrent output parity audited separately',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .94))
    for ext in ('png', 'pdf', 'svg'):
        metadata = {'CreationDate': None, 'ModDate': None} if ext == 'pdf' else {'Date': None} if ext == 'svg' else {}
        fig.savefig(output / ('l4-original-slo-diagnostic.' + ext), dpi=170, bbox_inches='tight', metadata=metadata)
    plt.close(fig)
    return rows


def build(root, output, pdf=False):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Only this explicit fresh evidence root is consumed; earlier trial trees
    # cannot silently supply missing points.
    subprocess.run([sys.executable, '-m', 'benchmarks.prism.adapted_report', str(root / 'cases'), str(root / 'activation'),
                    '--out', str(output)], check=True)
    audit = json.loads((output / 'l4-diagnostic-audit.json').read_text())
    declared = protocol()
    expected = {c['name'] for c in declared['cases']}
    completed = {c['case'] for c in audit['cases']}
    invalid = {Path(c['path']).parent.name for c in audit['invalid']} & expected
    unattempted = expected - completed - invalid
    unexpected = completed - expected
    if unexpected:
        raise ValueError(f'Evidence root contains undeclared trials: {sorted(unexpected)}')
    original = originals(audit, output)
    campaign = {'campaign': declared['campaign'], 'branch': declared['branch'],
                'completed_inference_trials': len(completed), 'planned_inference_trials': len(expected),
                'attempted_inference_trials': len(completed | invalid),
                'invalid_trial_names': sorted(invalid), 'unattempted': sorted(unattempted),
                'execution_finished': not unattempted,
                'unfinished': sorted(expected - completed), 'invalid': audit['invalid'],
                'full_paper_reproduced': False,
                'profile_note': f'This fresh Qwen/SmolLM campaign has {len(original)}/5 original-SLO comparisons '
                    f'and {len(completed)}/{len(expected)} declared inference trials. Earlier Llama measurements '
                    'are not included. Observed pressure equivalence to the H100 experiment remains unverified.',
                'models': declared['model_mapping'], 'limitations': declared['limitations']}
    (output / 'campaign.json').write_text(json.dumps(campaign, indent=2) + '\n')
    from benchmarks.prism.figures import build as gallery
    coverage = gallery(output)
    comparison = json.loads((output / 'l4-matched-comparisons.json').read_text())
    lines = ['# Fresh Qwen PRISM measurements', '', campaign['profile_note'], '',
             f'Execution status: {len(completed | invalid)}/{len(expected)} trials attempted; '
             f'{len(completed)} valid, {len(invalid)} invalid, {len(unattempted)} not yet attempted. '
             'Invalid conditions remain gaps and do not count as PRISM wins. '
             'Finishing this sweep does not establish a full paper reproduction.', '',
             '[All 15 paper figures and explicit gaps](index.html) · [Completion and latency table](l4-completion-summary.csv)', '',
             'Models: 3× Qwen2.5-1.5B, 1× Qwen2.5-0.5B, 4× SmolLM2-135M, all BF16. '
             'The common logical budget is 16 GiB per GPU, including real weight ballast. '
             'Per-slot arrival scaling targets a conditional analytic KVPR identity; it does not prove matching '
             'observed KVPR, concurrency, or compute/memory bottlenecks. Two-model mechanism probes use Qwen0.5B.', '',
             'Original absolute SLOs are from the pinned public artifact. The paper-v3 per-model table is unavailable. '
             'No L4 calibration is used. Later sweep factors are predeclared; all methods receive the same workload '
             'and resource limits within each matched comparison.', '',
             'The current attempt uses runtime memory fraction 0.86 for every method (2.128 GiB reserved at '
             'the explicit 19 GiB native setting). The logical weights-plus-KV budget remains 16 GiB. '
             'The initial 0.85 attempt stalled during static initialization and is preserved separately; '
             'its QLM measurement is not mixed into these comparisons.', '',
             '## Original SLOs', '',
             '| Method | Completed / offered | TTFT attainment | TPOT attainment | Mean TTFT | Mean TPOT |',
             '|---|---:|---:|---:|---:|---:|']
    by_mode = {c['mode']: c for c in original}
    for mode in METHODS:
        if mode not in by_mode:
            lines.append(f'| {LABELS[mode]} | Not yet measured | — | — | — | — |')
            continue
        s = by_mode[mode]['summary']
        latency = lambda k: f'{1000*s[k]:.2f} ms' if s[k] is not None else 'No successes'
        lines.append(f"| {LABELS[mode]} | {s['successful']}/{s['offered']} | {100*s['ttft_attainment']:.2f}% | "
                     f"{100*s['tpot_attainment']:.2f}% | {latency('mean_ttft_s')} | {latency('mean_tpot_s')} |")
    lines += ['', 'Failures remain in attainment denominators; latency means include successful requests only.', '',
              '## Figure 5 matched comparisons', '',
              'Counts include every measured condition and retain losses. Identical settings reused across panels '
              'count once. These are descriptive single-run results, not statistical significance or exact-output claims.', '',
              '| Baseline | Conditions | PRISM TTFT higher / equal / lower | PRISM TPOT higher / equal / lower | Exact-output, complete pairs |',
              '|---|---:|---:|---:|---:|']
    for mode, counts in sorted(comparison['counts_by_baseline'].items()):
        rates = lambda metric: ' / '.join(str(counts.get(metric + '_' + x, 0)) for x in ('higher', 'equal', 'lower'))
        lines.append(f"| {LABELS[mode]} | {counts.get('matched_conditions',0)} | {rates('ttft_attainment')} | "
                     f"{rates('tpot_attainment')} | {counts.get('complete_exact_output_pairs',0)} |")
    lines += ['', '## Figure coverage', '', '| Figure | Evidence status |', '|---|---|']
    lines += [f"| {f['id']} | {f['status'].replace('_',' ')} |" for f in coverage['figures']]
    lines += ['', 'Raw requests, token clocks, memory samples and policy events are retained in verified S3 checkpoints. '
              'The repository stores the protocol, checkpoint manifest, derived metrics and figures. '
              'Private production traces, production revenue, and multi-node H100 scaling remain unavailable.', '']
    (output / 'README.md').write_text('\n'.join(lines))
    if pdf:
        from benchmarks.prism.atlas import build as atlas
        atlas(output, output / 'prism_qwen_atlas.pdf')
    return campaign


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pdf', action='store_true')
    a = p.parse_args()
    r = build(a.root, a.out, a.pdf)
    print(json.dumps({k:r[k] for k in ('completed_inference_trials', 'planned_inference_trials')}))
