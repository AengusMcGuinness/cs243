#!/usr/bin/env python3
"""Controlled cold/local/DRAM trials on one persistent serving process.

Reset happens outside timed requests. Each cold prompt has a fresh identity;
its exact token IDs are reused for local and restored requests. Store writes
must drain before timing a restore. Raw request records and counter deltas are
retained, including failures. This is a request-latency experiment, not a
measurement of amortized demotion cost (that cost is retained separately).
"""
import argparse
import http.client
import json
from pathlib import Path
import statistics
import time

from transformers import AutoTokenizer
from hybrid_metrics import snapshot, wait_until_idle
from serve_compare import CORPUS, request


def reset(host, port):
    conn = http.client.HTTPConnection(host, port, timeout=180)
    try:
        conn.request('POST', '/reset_prefix_cache?reset_external=false')
        reply = conn.getresponse()
        data = json.loads(reply.read())
        if reply.status != 200 or data.get('success') is not True:
            raise RuntimeError(f'prefix reset rejected: {reply.status} {data}')
    finally:
        conn.close()


def counters(catalog):
    return snapshot(catalog) if catalog else {}


def delta(before, after):
    a, b = before.get('counters', {}), after.get('counters', {})
    return {name: b.get(name, 0) - a.get(name, 0) for name in a.keys() | b.keys()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--lengths', type=int, nargs='+', default=[512, 1024, 2048, 4096, 8192, 16384])
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--catalog', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    result = {'config': vars(a) | {'catalog': str(a.catalog) if a.catalog else None,
                                  'output': str(a.output)}, 'rows': []}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    warm = request(a.host, a.port, a.model, 'Kernel warmup. ' * 256, 8, -1)
    if not warm['ok']:
        raise RuntimeError(warm)
    for trial in range(a.trials):
        for n in a.lengths:
            reset(a.host, a.port)
            if a.catalog:
                wait_until_idle(a.catalog, 120)
            prompt = tokenizer.encode(f'Sweep trial {trial} length {n}. ' + CORPUS * (n // 12 + 8),
                                      add_special_tokens=False)[:n]
            row = {'trial': trial, 'input_tokens_requested': n, 'input_token_ids': prompt,
                   'start_wall_ns': time.time_ns()}
            before = counters(a.catalog)
            row['cold'] = request(a.host, a.port, a.model, prompt, 8, trial)
            row['local'] = request(a.host, a.port, a.model, prompt, 8, trial)
            demote_start = time.perf_counter()
            reset(a.host, a.port)
            row['demote_reset_s'] = time.perf_counter() - demote_start
            if a.catalog:
                wait_until_idle(a.catalog, 120)
            row['drain_stability_s'] = .5 if a.catalog else 0
            row['demote_and_drain_s'] = time.perf_counter() - demote_start
            after_demote = counters(a.catalog)
            row['demote_counters'] = delta(before, after_demote)
            restore_start = time.time_ns()
            row['restore'] = request(a.host, a.port, a.model, prompt, 8, trial)
            row['restore_interval_ns'] = [restore_start, time.time_ns()]
            after = counters(a.catalog)
            row['restore_counters'] = delta(after_demote, after)
            row['snapshots'] = {'before': before, 'after_demote': after_demote, 'after': after}
            good = all(row[phase]['ok'] for phase in ['cold', 'local', 'restore'])
            row['exact_output_parity'] = good and len({row[phase]['output_sha256']
                                                    for phase in ['cold', 'local', 'restore']}) == 1
            # Text is redundant with the exact hash, but keep every request.
            for phase in ['cold', 'local', 'restore']:
                row[phase].pop('output_text', None)
            result['rows'].append(row)
            a.output.write_text(json.dumps(result, separators=(',', ':')) + '\n')
            print(json.dumps({k: row[k] for k in ['trial', 'input_tokens_requested', 'exact_output_parity']} |
                             {phase + '_ttft_ms': row[phase].get('ttft_s', 0) * 1000
                              for phase in ['cold', 'local', 'restore']}), flush=True)
            if not row['exact_output_parity']:
                raise RuntimeError('failed request or cold/local/restored output mismatch')
    result['summary'] = []
    for n in a.lengths:
        rows = [r for r in result['rows'] if r['input_tokens_requested'] == n]
        medians = {phase + '_ttft_ms': statistics.median(r[phase]['ttft_s'] * 1000 for r in rows)
                   for phase in ['cold', 'local', 'restore']}
        result['summary'].append({'input_tokens': n, **medians,
                                  'restore_beats_cold': medians['restore_ttft_ms'] < medians['cold_ttft_ms']})
    a.output.write_text(json.dumps(result, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
