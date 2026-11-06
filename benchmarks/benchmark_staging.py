#!/usr/bin/env python3
"""CPU-only paired microbenchmark of owned KV assembly, not GPU/Store latency.

Fresh+numpy reproduces the old packed CPU assembly. Pooled+buffer combines
bounded slab reuse with direct buffer copies. Run on the GPU host as well to
measure pinned allocations; CPU measurements cannot establish CUDA speedups.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybrid_cache.staging import SlabPool, copy_segments


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blocks', type=int, default=128)
    p.add_argument('--groups', type=int, default=32)
    p.add_argument('--segment-bytes', type=int, default=16384)
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--trials', type=int, default=9)
    p.add_argument('--pin-memory', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if min(a.blocks, a.groups, a.segment_bytes, a.trials) <= 0 or a.warmups < 0:
        p.error('positive dimensions/trials and nonnegative warmups required')
    size = a.blocks * a.groups * a.segment_bytes
    if size > 2 * 1024 ** 3:
        p.error('microbenchmark payload must not exceed 2 GiB')
    payloads = [bytes([i % 251]) * (a.groups * a.segment_bytes) for i in range(a.blocks)]
    parts = [[memoryview(body)[g*a.segment_bytes:(g+1)*a.segment_bytes] for body in payloads]
             for g in range(a.groups)]
    expected = hashlib.sha256()
    for group in parts:
        for segment in group:
            expected.update(segment)
    expected = expected.hexdigest()
    variants = ['fresh_numpy', 'pooled_numpy', 'fresh_buffer', 'pooled_buffer']
    pools = {name: SlabPool(size, pin_memory=a.pin_memory) for name in variants if name.startswith('pooled')}

    def assemble(name):
        lease = pools[name].acquire(size) if name in pools else None
        host = lease.tensor if lease else torch.empty(size, dtype=torch.uint8, pin_memory=a.pin_memory)
        try:
            target = host.numpy()
            offset = 0
            for group in parts:
                end = offset + a.blocks * a.segment_bytes
                if name.endswith('buffer'):
                    copy_segments(target[offset:end], group)
                else:
                    for data in group:
                        target[offset:offset + len(data)] = np.frombuffer(data, dtype=np.uint8)
                        offset += len(data)
                offset = end
            return host
        finally:
            if lease:
                lease.release()

    cold = {}
    for name in variants:
        started = time.perf_counter_ns()
        host = assemble(name)
        cold[name] = (time.perf_counter_ns() - started) / 1e6
        assert hashlib.sha256(memoryview(host.numpy())).hexdigest() == expected
        del host
    for _ in range(a.warmups):
        for name in variants:
            assemble(name)
    rows = []
    rng = random.Random(243)
    for trial in range(a.trials):
        order = variants.copy()
        rng.shuffle(order)
        for name in order:
            started = time.perf_counter_ns()
            host = assemble(name)
            elapsed = (time.perf_counter_ns() - started) / 1e6
            assert hashlib.sha256(memoryview(host.numpy())).hexdigest() == expected
            rows.append({'trial': trial, 'variant': name, 'elapsed_ms': elapsed,
                         'output_sha256': expected})
            del host
    summary = {}
    for name in variants:
        values = [row['elapsed_ms'] for row in rows if row['variant'] == name]
        median = statistics.median(values)
        summary[name] = {'median_ms': median, 'min_ms': min(values), 'max_ms': max(values),
                         'decimal_gb_s': size / (median / 1000) / 1e9,
                         'cold_first_ms': cold[name]}
    result = {'scope': 'CPU assembly only; no native Store, CUDA upload/scatter, or end-to-end requests',
              'config': vars(a) | {'output': str(a.output), 'payload_bytes': size},
              'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                              'numpy': np.__version__, 'platform': platform.platform(),
                              'cpu_affinity': sorted(os.sched_getaffinity(0))},
              'summary': summary, 'rows': rows,
              'pools': {name: {'allocations': pool.allocations, 'reuses': pool.reuses,
                               'peak_bytes': pool.peak_bytes} for name, pool in pools.items()}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'payload_bytes': size, 'summary': summary, 'pools': result['pools']}, indent=2))


if __name__ == '__main__':
    main()
