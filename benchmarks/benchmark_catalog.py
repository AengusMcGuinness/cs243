#!/usr/bin/env python3
"""CPU-only, paired catalog and planner benchmark against the pre-change code.

The reference paths below are copied from commit cb747d9. This benchmark does
not exercise CUDA, native Mooncake, actual KV copies, or production requests.
Both catalog paths operate on the same schema/indexes and key counts; setup
and correctness checks are outside timed sections. Use a normal filesystem
for --directory when comparing metadata operations, not tmpfs.
"""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybrid_cache.core import Candidate, Catalog, Decision, choose


class ReferenceCatalog(Catalog):
    def contains(self, keys):
        with self.transaction() as db:
            return {key for key in keys if db.execute(
                "SELECT 1 FROM objects WHERE key=? AND state='ready'", (key,)).fetchone()}

    def pin_many(self, keys, max_bytes):
        if len(set(keys)) != len(keys):
            raise ValueError('duplicate read keys')
        with self.transaction() as db:
            rows = [db.execute("SELECT size FROM objects WHERE key=? AND state='ready'", (key,)).fetchone()
                    for key in keys]
            if any(row is None for row in rows) or sum(row[0] for row in rows) > max_bytes:
                return False
            db.executemany("UPDATE objects SET readers=readers+1,touched=? WHERE key=?",
                           [(time.time(), key) for key in keys])
            return True

    def unpin_many(self, keys):
        with self.transaction() as db:
            db.executemany("UPDATE objects SET readers=readers-1 WHERE key=? AND readers>0",
                           [(key,) for key in keys])
            return [row for key in keys if (row := db.execute(
                "SELECT key,ticket FROM objects WHERE key=? AND state='deleting' AND readers=0",
                (key,)).fetchone())]


def reference_choose(candidates, needed_bytes, store_free_bytes, policy,
                     min_residence_s=0, model_reclaim_limits=None, store_available_by_model=None):
    remaining = dict(model_reclaim_limits or {})
    available = None if store_available_by_model is None else dict(store_available_by_model)
    candidates = [c for c in candidates if not c.pinned and c.age_s >= min_residence_s]
    decisions, released = [], 0
    while candidates and released < needed_bytes:
        ranked = []
        for c in candidates:
            if c.gpu_bytes > remaining.get(c.model, math.inf):
                continue
            worth_saving = c.probability * (c.prefill_ms - c.restore_ms) > c.demote_ms
            space = store_free_bytes if available is None else available.get(c.model, 0)
            action = 'demote' if (c.store_bytes <= space and
                                  (policy == 'independent' or worth_saving)) else 'drop'
            loss = c.probability * (c.restore_ms if action == 'demote' else c.prefill_ms)
            if action == 'demote':
                loss += c.demote_ms
            ranked.append((loss / c.gpu_bytes if policy == 'joint' else -c.age_s,
                           c.model, c.page, c, action))
        if not ranked:
            break
        _, _, _, c, action = min(ranked, key=lambda x: x[:3])
        decisions.append(Decision(c, action))
        candidates.remove(c)
        released += c.gpu_bytes
        if c.model in remaining:
            remaining[c.model] -= c.gpu_bytes
        if action == 'demote':
            store_free_bytes -= c.store_bytes
            if available is not None:
                available = {model: max(0, n - c.store_bytes) for model, n in available.items()}
    return decisions


def verify_planner_equivalence(cases=1000):
    rng = random.Random(243)
    for _ in range(cases):
        pages = [Candidate(rng.choice(['a', 'b', 'c']), str(i), rng.choice([64, 128]),
                           rng.choice([0, 32, 64, 128]), rng.random(), rng.random() * 20,
                           rng.random() * 10, rng.random() * 3, rng.random() * 10,
                           pinned=rng.random() < .1)
                 for i in range(rng.randrange(1, 80))]
        kwargs = dict(needed_bytes=rng.randrange(0, 4096), store_free_bytes=rng.randrange(0, 4096),
                      policy=rng.choice(['independent', 'joint']), min_residence_s=rng.random(),
                      model_reclaim_limits={m: rng.randrange(0, 4096) for m in ['a', 'b', 'c']})
        if rng.random() < .5:
            kwargs['store_available_by_model'] = {m: rng.randrange(0, 4096) for m in ['a', 'b', 'c']}
        assert reference_choose(pages, **kwargs) == choose(pages, **kwargs), kwargs


def stats(samples):
    return {'median_ms': statistics.median(samples), 'min_ms': min(samples), 'max_ms': max(samples),
            'samples_ms': samples}


def paired(functions, trials, warmups=2):
    for _ in range(warmups):
        for function in functions.values():
            function()
    samples = {name: [] for name in functions}
    for trial in range(trials):
        order = list(functions) if trial % 2 == 0 else list(reversed(functions))
        for name in order:
            start = time.perf_counter_ns()
            functions[name]()
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
    result = {name: stats(values) for name, values in samples.items()}
    result['median_speedup'] = result['reference']['median_ms'] / result['optimized']['median_ms']
    return result


def catalog_benchmark(directory, count, trials):
    keys = ['hybrid-v1/' + hashlib.sha256(str(i).encode()).hexdigest() for i in range(count)]
    catalogs = {'reference': ReferenceCatalog(directory / f'ref-{count}.sqlite', count * 1024, 'benchmark'),
                'optimized': Catalog(directory / f'opt-{count}.sqlite', count * 1024, 'benchmark')}
    for catalog in catalogs.values():
        with catalog.transaction() as db:
            db.executemany("INSERT INTO objects VALUES (?, 'model', 512, 'ready', ?, 0, 0)",
                           [(key, key) for key in keys])
    def cycle(catalog):
        catalog.contains(keys)
        catalog.pin_many(keys, count * 512)
        catalog.unpin_many(keys)
    result = paired({name: lambda c=c: cycle(c) for name, c in catalogs.items()}, trials)
    for catalog in catalogs.values():
        assert catalog.contains(keys) == set(keys)
        with catalog.transaction(write=False) as db:
            assert db.execute('SELECT MAX(readers) FROM objects').fetchone()[0] == 0
    return {'keys': count, 'operation': 'contains + pin_many + unpin_many', **result}


def planner_benchmark(count, trials):
    rng = random.Random(count)
    pages = [Candidate(rng.choice(['a', 'b']), str(i), 64 * 1024**2, 64 * 1024**2,
                       rng.random(), rng.uniform(20, 200), rng.uniform(5, 80),
                       rng.uniform(1, 20), rng.uniform(1, 60)) for i in range(count)]
    kwargs = dict(needed_bytes=(count // 2) * 64 * 1024**2, store_free_bytes=(count // 5) * 64 * 1024**2,
                  policy='joint')
    assert reference_choose(pages, **kwargs) == choose(pages, **kwargs)
    return {'candidates': count, 'released_pages': count // 2, **paired({
        'reference': lambda: reference_choose(pages, **kwargs),
        'optimized': lambda: choose(pages, **kwargs)}, trials)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=9)
    args = parser.parse_args()
    if args.trials < 3:
        parser.error('at least three paired trials required')
    args.directory.mkdir(parents=True, exist_ok=True)
    verify_planner_equivalence()
    with tempfile.TemporaryDirectory(prefix='catalog-benchmark-', dir=args.directory) as directory:
        result = {'scope': 'CPU-only metadata and planning; no CUDA/native Store/request latency claims',
                  'reference_commit': 'cb747d9645bba8c5a1190797394c3eb0323454f4',
                  'python': sys.version, 'platform': platform.platform(), 'directory': str(args.directory.resolve()),
                  'source_sha256': {name: hashlib.sha256((Path(__file__).resolve().parents[1] / name)
                                                       .read_bytes()).hexdigest()
                                    for name in ['hybrid_cache/core.py', 'hybrid_cache/control.py',
                                                 'benchmarks/benchmark_catalog.py']},
                  'trials': args.trials, 'warmups': 2, 'paired_order': 'alternating',
                  'randomized_planner_equivalence_cases': 1000,
                  'catalog': [catalog_benchmark(Path(directory), n, args.trials) for n in [512, 2048, 4096]],
                  'planner': [planner_benchmark(n, args.trials) for n in [64, 256, 1024]]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({kind: [{k: row[k] for k in (['keys'] if kind == 'catalog' else ['candidates']) +
                              ['median_speedup']} for row in result[kind]] for kind in ['catalog', 'planner']}, indent=2))


if __name__ == '__main__':
    main()
