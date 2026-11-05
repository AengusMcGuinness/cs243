#!/usr/bin/env python3
"""Export model-specific per-page costs from retained controlled sweep trials."""
import argparse
import json
from pathlib import Path
import statistics

if __package__:
    from .validate_restore_sweep import validate
else:
    from validate_restore_sweep import validate


def total(counters, suffix):
    return sum(v for k, v in counters.items() if k.endswith('.' + suffix))


def calibrate(path, tokens, block_size=None):
    validation = validate(path, block_size)
    if not validation['valid']:
        raise ValueError('cost calibration requires every full prefix block and zero recomputations')
    data = json.loads(Path(path).read_text())
    rows = [r for r in data['rows'] if r['input_tokens_requested'] == tokens]
    if len(rows) < 3 or any(not r['exact_output_parity'] for r in rows):
        raise ValueError('cost calibration requires three successful identical-output trials')
    costs = []
    for row in rows:
        restored = total(row['restore_counters'], 'bytes_restored_total')
        if restored <= 0 or total(row['restore_counters'], 'recomputations_total'):
            raise ValueError('calibration prefix did not restore cleanly')
        samples = row['snapshots']['after']['native_samples']
        if len(samples) != 1:
            raise ValueError('single-model native geometry required')
        model, sample = next(iter(samples.items()))
        page_bytes = sample['physical_mapping_counters']['page_bundle_bytes']
        pages = restored / page_bytes
        local = row['local']['ttft_s']
        # Reset is the synchronous demotion boundary; Store publication drains
        # separately and is excluded from the critical-path demotion estimate.
        demote = row.get('demote_reset_s', max(0, row['demote_and_drain_s'] - .5))
        costs.append({'prefill_ms_per_page': max(0, row['cold']['ttft_s'] - local) * 1000 / pages,
                      'restore_ms_per_page': max(0, row['restore']['ttft_s'] - local) * 1000 / pages,
                      'demote_ms_per_page': demote * 1000 / pages})
    return model, {k: statistics.median(c[k] for c in costs) for k in costs[0]} | {
        'calibration_input_tokens': tokens, 'calibration_trials': len(rows),
        'calibration_source': str(path), 'page_bundle_bytes': page_bytes,
        'demote_cost_semantics': 'synchronous reset boundary; async write drain excluded'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sweep', action='append', required=True)
    p.add_argument('--input-tokens', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--block-size', type=int, help='explicit fallback for historical uninspected sweeps')
    a = p.parse_args()
    costs = dict(calibrate(path, a.input_tokens, a.block_size) for path in a.sweep)
    a.output.write_text(json.dumps(costs, indent=2) + '\n')
    print(json.dumps(costs, indent=2))


if __name__ == '__main__':
    main()
