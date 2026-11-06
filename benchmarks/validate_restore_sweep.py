#!/usr/bin/env python3
"""Require full prefix restoration before treating a sweep as restore evidence."""
import argparse
import json
from pathlib import Path


def total(counters, name):
    return sum(v for k, v in counters.items() if k.endswith('.' + name))


def validate(path, block_size=None):
    path = Path(path)
    data = json.loads(path.read_text())
    geometry_paths = list(path.parent.glob('geometry-*.json'))
    dense_bytes = None
    source = 'declared'
    if len(geometry_paths) == 1:
        workers = json.loads(geometry_paths[0].read_text())['results']
        if len(workers) != 1:
            raise ValueError('one inspected GPU worker required')
        sizes = {g['spec']['block_size'] for g in workers[0]['groups']}
        if len(sizes) != 1:
            raise ValueError('equal inspected cache block sizes required')
        actual = sizes.pop()
        if block_size is not None and actual != block_size:
            raise ValueError('declared block size disagrees with inspected geometry')
        block_size = actual
        dense_bytes = workers[0]['dense_bytes_per_bundle']
        source = 'worker inspection'
    elif block_size is None:
        raise ValueError('worker geometry required; historical archives may explicitly declare --block-size')
    if type(block_size) is not int or block_size <= 0:
        raise ValueError('positive cache block size required')
    rows = []
    for row in data['rows']:
        failures = []
        phases = [row[p] for p in ['cold', 'local', 'restore']]
        tokens = row['cold']['input_tokens']
        if not all(p.get('ok') is True and p.get('input_tokens') == tokens for p in phases):
            failures.append('failed request or input-token mismatch')
        if (row.get('exact_output_parity') is not True
                or len({p.get('output_sha256') for p in phases}) != 1):
            failures.append('cold/local/restore output mismatch')
        expected = max(0, (tokens - 1) // block_size)
        counters = row['restore_counters']
        restored = total(counters, 'blocks_restored_total')
        if expected <= 0 or restored != expected:
            failures.append(f'restored {restored} blocks; expected all {expected}')
        restored_bytes = total(counters, 'bytes_restored_total')
        if dense_bytes is not None and restored_bytes != expected * dense_bytes:
            failures.append('restored payload bytes disagree with inspected dense geometry')
        for counter in ['recomputations_total', 'get_failures_total', 'store_misses_total']:
            if total(counters, counter):
                failures.append(counter)
        rows.append({'trial': row['trial'], 'input_tokens': tokens, 'expected_blocks': expected,
                     'restored_blocks': restored, 'restored_bytes': restored_bytes,
                     'valid': not failures, 'failures': failures})
    return {'valid': bool(rows) and all(row['valid'] for row in rows), 'rows': rows,
            'block_size': block_size, 'block_size_source': source,
            'dense_bytes_per_bundle': dense_bytes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('sweep', type=Path)
    p.add_argument('--block-size', type=int, help='explicit fallback for historical uninspected sweeps')
    a = p.parse_args()
    result = validate(a.sweep, a.block_size)
    a.sweep.with_name('restore-validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'valid': result['valid'], 'trials': len(result['rows']),
                      'block_size_source': result['block_size_source']}))
    if not result['valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
