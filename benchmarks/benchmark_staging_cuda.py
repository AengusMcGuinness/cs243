#!/usr/bin/env python3
"""Paired CUDA diagnostic of the real packed restore method, between models.

This times allocation/assembly, H2D, scatter, and completion, not Mooncake GET,
checksum validation, or serving latency. Each variant has its own persistent
CUDA process so a preceding variant cannot warm its pinned-memory allocator.
The default 3B layouts are the inspected BF16 L4 serving geometries. Requested
MiB round down to whole native blocks; paired variants always move equal bytes.
"""
from contextlib import contextmanager
import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import random
import resource
import statistics
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybrid_cache.staging import SlabPool


PROFILES = {
    'llama3b': {'entries': 28, 'shape': (8, 16, 256), 'layout': 'BLNHC'},
    'qwen3b': {'entries': 36, 'shape': (2, 16, 256), 'layout': 'LBNHC'},
}
VARIANTS = ['fresh_numpy', 'pooled_buffer', 'prewarmed_buffer']


def plan_case(profile, target_mib, chunk_mib=None):
    geometry = PROFILES[profile]
    segment_bytes = math.prod(geometry['shape']) * 2  # BF16.
    bundle_bytes = geometry['entries'] * segment_bytes
    blocks = (target_mib << 20) // bundle_bytes
    if blocks < 1:
        raise ValueError('target must hold one full native KV block')
    chunk_blocks = blocks if chunk_mib is None else (chunk_mib << 20) // bundle_bytes
    if chunk_blocks < 1:
        raise ValueError('chunk must hold one full native KV block')
    chunk_blocks = min(blocks, chunk_blocks)
    slots = blocks + math.ceil(blocks / 7) + 3
    candidates = [i for i in range(1, slots - 1) if i % 8]
    indices = candidates[:blocks]
    random.Random(243).shuffle(indices)
    guards = sorted(set(range(slots)) - set(indices))
    return geometry | {'profile': profile, 'target_mib': target_mib, 'blocks': blocks,
                       'slots': slots, 'indices': indices, 'guards': guards,
                       'segment_bytes': segment_bytes, 'bundle_bytes': bundle_bytes,
                       'payload_bytes': blocks * bundle_bytes,
                       'destination_bytes': slots * bundle_bytes,
                       'chunk_blocks': chunk_blocks,
                       'chunk_bytes': chunk_blocks * bundle_bytes}


class StageRecorder:
    enabled = True

    def __init__(self):
        self.stages = {}

    @contextmanager
    def span(self, name, **fields):
        started = time.perf_counter_ns()
        try:
            yield fields
        finally:
            self.stages[name] = self.stages.get(name, 0) + (time.perf_counter_ns() - started) / 1e6


def _worker(pipe, case, variant):
    try:
        from hybrid_cache.connector import HybridConnector, Load
        torch.set_num_threads(1)
        device = torch.device('cuda', 0)
        torch.cuda.set_device(device)
        count, shape = case['entries'], tuple(case['shape'])
        setup_start = time.perf_counter_ns()
        base = torch.arange(math.prod(shape), dtype=torch.int32)
        patterns = [((base + salt) % 251).to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
                    for salt in range(251)]
        payloads = [b''.join(patterns[(block * 3 + j * 17) % 251] for j in range(count))
                    for block in range(case['blocks'])]
        payload_hash = hashlib.sha256()
        for body in payloads:
            payload_hash.update(body)
        templates = [torch.empty(shape, dtype=torch.bfloat16) for _ in range(count)]
        staged = [(templates[j], memoryview(body)[j * case['segment_bytes']:(j + 1) * case['segment_bytes']])
                  for body in payloads for j in range(count)]
        cpu_setup_ms = (time.perf_counter_ns() - setup_start) / 1e6
        setup_start = time.perf_counter_ns()
        if case['layout'] == 'BLNHC':
            backing = torch.empty((case['slots'], count, *shape), dtype=torch.bfloat16, device=device)
            views = [backing[:, j] for j in range(count)]
        else:
            backing = torch.empty((count, case['slots'], *shape), dtype=torch.bfloat16, device=device)
            views = [backing[j] for j in range(count)]
        backing.fill_(-7)
        torch.cuda.synchronize()
        gpu_setup_ms = (time.perf_counter_ns() - setup_start) / 1e6
        connector = object.__new__(HybridConnector)
        connector.group_ids = (0,)
        connector.config = {'restore_assembly_mode': 'numpy' if variant == 'fresh_numpy' else 'buffer'}
        entries = [(0, f'layer{j}', tensor) for j, tensor in enumerate(views)]
        pool = None if variant == 'fresh_numpy' else SlabPool(case['chunk_bytes'], pin_memory=True)
        prewarm_ms = 0
        if variant == 'prewarmed_buffer':
            started = time.perf_counter_ns()
            pool.prewarm(case['chunk_bytes'])
            prewarm_ms = (time.perf_counter_ns() - started) / 1e6

        def verify():
            # Verify every byte while limiting temporary copies to one layer.
            # Distinct block/layer/within-block patterns catch permutation bugs.
            indices = torch.tensor(case['indices'], device=device)
            guards = torch.tensor(case['guards'], device=device)
            for j, tensor in enumerate(views):
                selected = tensor.index_select(0, indices).cpu().view(torch.uint8).numpy().reshape(case['blocks'], -1)
                for block, actual in enumerate(selected):
                    expected = np.frombuffer(patterns[(block * 3 + j * 17) % 251], dtype=np.uint8)
                    if not np.array_equal(actual, expected):
                        raise AssertionError(f'restored bytes differ at layer {j}, block {block}')
                if not bool(tensor.index_select(0, guards).eq(-7).all().item()):
                    raise AssertionError(f'neighboring block changed at layer {j}')
            torch.cuda.synchronize()

        pipe.send({'ready': True, 'variant': variant, 'cpu_payload_setup_ms': cpu_setup_ms,
                   'gpu_destination_setup_ms': gpu_setup_ms, 'startup_prewarm_ms': prewarm_ms,
                   'startup_prewarm_bytes': case['chunk_bytes'] if prewarm_ms else 0,
                   'payload_sha256': payload_hash.hexdigest(),
                   'environment': {'torch': torch.__version__, 'numpy': np.__version__,
                                   'device': torch.cuda.get_device_name(device),
                                   'torch_cpu_threads': torch.get_num_threads()}})
        while True:
            command = pipe.recv()
            if command['command'] == 'stop':
                break
            backing.fill_(-7)
            torch.cuda.synchronize()  # Identical untimed destination setup.
            torch.cuda.reset_peak_memory_stats(device)
            profile = StageRecorder()
            events = []
            total_start = time.perf_counter_ns()
            cuda_h2d_ms = cuda_scatter_ms = 0
            for first in range(0, case['blocks'], case['chunk_blocks']):
                end = min(case['blocks'], first + case['chunk_blocks'])
                size = (end - first) * case['bundle_bytes']
                load = Load('diagnostic', [str(i) for i in range(first, end)],
                            (case['indices'][first:end],), 0)
                lease = None
                host = None
                buffers = None
                fenced = False
                try:
                    with profile.span('staging_acquire'):
                        if pool is not None:
                            lease = pool.acquire(size)
                            host = lease.tensor
                        else:
                            host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                    buffers = connector._restore_packed(
                        load, staged[first * count:end * count], entries, profile, events,
                        host=host)
                    with profile.span('cuda_fence'):
                        torch.cuda.synchronize()
                    fenced = True
                finally:
                    # Retain the source until all enqueued copies and scatters
                    # complete even if a later operation raises.
                    if not fenced:
                        torch.cuda.synchronize()
                    if lease is not None:
                        lease.release()
                    buffers = None
                    host = None
                    lease = None
            elapsed_ms = (time.perf_counter_ns() - total_start) / 1e6
            for begin, transferred, scattered in events:
                cuda_h2d_ms += begin.elapsed_time(transferred)
                cuda_scatter_ms += transferred.elapsed_time(scattered)
            peaks = {'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                     'gpu_reserved_bytes': torch.cuda.memory_reserved(device),
                     'process_high_water_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
            verify_start = time.perf_counter_ns()
            verify()
            pipe.send({'variant': variant, 'phase': command['phase'], 'trial': command['trial'],
                       'end_to_end_ms': elapsed_ms, 'stages_ms': profile.stages,
                       'h2d_cuda_ms': cuda_h2d_ms, 'scatter_cuda_ms': cuda_scatter_ms,
                       'verification_ms_excluded': (time.perf_counter_ns() - verify_start) / 1e6,
                       'full_destination_bytes_equal': True, 'neighbor_blocks_unchanged': True,
                       'pool_allocations': pool.allocations if pool else 0,
                       'pool_reuses': pool.reuses if pool else 0,
                       'pool_live_bytes': pool.capacity_bytes if pool else 0, **peaks})
        if pool is not None:
            pool.close()
        pipe.close()
    except BaseException:
        try:
            pipe.send({'error': traceback.format_exc(), 'variant': variant})
        finally:
            pipe.close()


def receive(pipe, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError(f'CUDA diagnostic worker exceeded {timeout} seconds')
    result = pipe.recv()
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


def summarize(rows):
    result = {}
    for variant in VARIANTS:
        values = [r['end_to_end_ms'] for r in rows if r['phase'] == 'warm' and r['variant'] == variant]
        if not values:
            continue
        cold = next(r for r in rows if r['phase'] == 'cold' and r['variant'] == variant)
        metrics = {'end_to_end_ms': {'median': statistics.median(values), 'min': min(values), 'max': max(values)}}
        names = sorted({name for r in rows if r['variant'] == variant for name in r['stages_ms']})
        for name in names:
            spans = [r['stages_ms'].get(name, 0) for r in rows if r['phase'] == 'warm' and r['variant'] == variant]
            metrics[name + '_ms'] = {'median': statistics.median(spans), 'min': min(spans), 'max': max(spans)}
        result[variant] = {'cold': cold, 'warm_metrics': metrics}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profiles', choices=PROFILES, nargs='+', default=['llama3b'])
    p.add_argument('--mib', type=int, nargs='+', default=[64, 256, 1024])
    p.add_argument('--chunk-mib', type=int)
    p.add_argument('--trials', type=int, default=9)
    p.add_argument('--warmups', type=int, default=2)
    p.add_argument('--timeout-s', type=float, default=600)
    p.add_argument('--max-gpu-working-mib', type=int, default=8192)
    p.add_argument('--max-host-working-mib', type=int, default=8192)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('output already exists; choose a fresh artifact path')
    if a.trials < 1 or a.warmups < 0 or min(a.mib) < 1:
        p.error('positive sizes/trials and nonnegative warmups required')
    if not torch.cuda.is_available():
        p.error('CUDA is required; run between model-serving workloads')
    cases = [plan_case(profile, mib, a.chunk_mib) for profile in a.profiles for mib in a.mib]
    for case in cases:
        # Three isolated variants retain separate destinations and allocator
        # caches. Source verification uses only one layer at a time. Runtime
        # libraries/context allocations are outside these explicit byte caps.
        scratch = 2 * case['blocks'] * case['segment_bytes']
        gpu_working = len(VARIANTS) * (case['destination_bytes'] + case['chunk_bytes']) + scratch
        host_working = len(VARIANTS) * (case['payload_bytes'] + case['chunk_bytes'] + 251 * case['segment_bytes']) + scratch
        if gpu_working > (a.max_gpu_working_mib << 20) or host_working > (a.max_host_working_mib << 20):
            p.error('planned working bytes exceed cap; lower size or use --chunk-mib 256')
        case.update(planned_gpu_working_bytes=gpu_working, planned_host_working_bytes=host_working)
    result = {'scope': 'Pinned assembly plus H2D/scatter/fence diagnostic of HybridConnector._restore_packed; '
                       'excludes Store, checksum validation and request scheduling',
              'complete': False, 'config': vars(a) | {'output': str(a.output)},
              'python': platform.python_version(), 'cases': [],
              'limits': ['CPU/CUDA allocator caches may retain freed buffers outside the live slab budget.',
                         'Stage spans are inclusive and may overlap; do not add them.',
                         'Prewarm is an explicit startup cost, not removed work.',
                         'Optional chunks use multiple real restore calls and fences; report that setting.']}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    def checkpoint():
        a.output.write_text(json.dumps(result, indent=2) + '\n')
    context = mp.get_context('spawn')
    try:
        for case in cases:
            processes, pipes = {}, {}
            current = {'geometry': case, 'workers': {}, 'rows': [], 'summary': {}}
            result['cases'].append(current)
            checkpoint()
            try:
                for variant in VARIANTS:
                    parent, child = context.Pipe()
                    process = context.Process(target=_worker, args=(child, case, variant))
                    process.start()
                    child.close()
                    processes[variant], pipes[variant] = process, parent
                for variant in VARIANTS:
                    current['workers'][variant] = receive(pipes[variant], a.timeout_s)
                hashes = {r['payload_sha256'] for r in current['workers'].values()}
                if len(hashes) != 1:
                    raise AssertionError('variant payloads do not match')
                rng = random.Random(243 + case['target_mib'])
                phases = [('cold', 0)] + [('warmup', i) for i in range(a.warmups)] + [('warm', i) for i in range(a.trials)]
                for phase, trial in phases:
                    order = VARIANTS.copy()
                    rng.shuffle(order)
                    for variant in order:
                        pipes[variant].send({'command': 'run', 'phase': phase, 'trial': trial})
                        row = receive(pipes[variant], a.timeout_s)
                        current['rows'].append(row)
                        checkpoint()
                current['summary'] = summarize(current['rows'])
                checkpoint()
                print(json.dumps({'profile': case['profile'], 'target_mib': case['target_mib'],
                                  'actual_payload_bytes': case['payload_bytes'],
                                  'end_to_end_warm_medians_ms': {k: v['warm_metrics']['end_to_end_ms']['median']
                                                              for k, v in current['summary'].items()}}), flush=True)
            finally:
                for variant, pipe in pipes.items():
                    if processes[variant].is_alive():
                        try:
                            pipe.send({'command': 'stop'})
                        except (BrokenPipeError, EOFError):
                            pass
                for process in processes.values():
                    process.join(timeout=15)
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)
                for pipe in pipes.values():
                    pipe.close()
                gc.collect()
        result['complete'] = True
    except BaseException:
        result['error'] = traceback.format_exc()
        raise
    finally:
        checkpoint()


if __name__ == '__main__':
    main()
