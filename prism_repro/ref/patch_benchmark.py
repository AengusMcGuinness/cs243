#!/usr/bin/env python3
"""Reduce the benchmark's per-request HTTP timeout from 6 hours to 600 seconds.

The original AIOHTTP_TIMEOUT of 6 hours lets hung requests (e.g. model_8 tail
hang after all other models deactivate) block the benchmark indefinitely. With
600 s, aiohttp raises TimeoutError, the existing except handler records the
request as failed (success=False), and the benchmark writes results normally.
Timed-out requests count as SLO misses.

Override with BENCH_REQ_TIMEOUT env var (seconds).

Usage: patch_benchmark.py PRISM_RESEARCH_DIR
"""
import sys
from pathlib import Path

bench = Path(sys.argv[1]) / "benchmark/multi-model/benchmark.py"
s = bench.read_text()

old = "AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)"
new = 'AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=int(os.environ.get("BENCH_REQ_TIMEOUT", "600")))'

if old in s:
    s = s.replace(old, new)
    bench.write_text(s)
    print("patched benchmark.py (per-request timeout 600 s)")
elif new in s:
    print("benchmark.py already patched (600 s timeout)")
else:
    print("WARNING: benchmark.py timeout line not found — check manually")
