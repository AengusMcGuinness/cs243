#!/usr/bin/env python3
"""Report per-GPU step-time percentiles, concurrent decodes, and gating time
from step log files produced by PRISM_STEP_LOG=1.

  step_stats.py RESULTS_DIR [--run RUN_NAME]

Reads RESULTS_DIR/<run>_steplog_g*.jsonl.  Each line is:
  {"t": <unix>, "gpu": <int>, "model": <str>, "step": "prefill"|"decode"|"mixed",
   "step_ms": <float>, "batch_size": <int>, "kv_tokens": <int>}

Reports:
  - Per-GPU step-time percentiles (p50, p90, p99) for decode steps
  - Per-GPU concurrent decode batch size percentiles
  - Per-model step-time distribution
  - Timeline of gating events (from tpot_cap shared state, if present)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def load_steps(results_dir, run_name="run"):
    pattern = os.path.join(results_dir, f"{run_name}_steplog_g*.jsonl")
    files = sorted(glob.glob(pattern))
    if not files:
        # Try any steplog file
        pattern = os.path.join(results_dir, "*_steplog_g*.jsonl")
        files = sorted(glob.glob(pattern))
    if not files:
        # Try subdirectories
        pattern = os.path.join(results_dir, "**", "*steplog*.jsonl")
        files = sorted(glob.glob(pattern, recursive=True))
    steps = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        steps.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return steps


def report(steps):
    if not steps:
        print("No step log entries found.")
        return

    gpus = sorted(set(s["gpu"] for s in steps))
    models = sorted(set(s["model"] for s in steps))

    print(f"Total steps: {len(steps)}, GPUs: {gpus}, Models: {models}\n")

    # Per-GPU decode step-time percentiles
    print("## Per-GPU decode step time (ms)\n")
    print("| GPU | steps | p50 | p90 | p95 | p99 | max |")
    print("|---|---|---|---|---|---|---|")
    for g in gpus:
        decode_ms = [s["step_ms"] for s in steps if s["gpu"] == g and s["step"] in ("decode", "mixed")]
        if not decode_ms:
            print(f"| {g} | 0 | - | - | - | - | - |")
            continue
        arr = np.array(decode_ms)
        print(f"| {g} | {len(arr)} | {np.percentile(arr, 50):.1f} | "
              f"{np.percentile(arr, 90):.1f} | {np.percentile(arr, 95):.1f} | "
              f"{np.percentile(arr, 99):.1f} | {arr.max():.1f} |")

    # Per-GPU decode batch size
    print("\n## Per-GPU decode batch size\n")
    print("| GPU | p50 | p90 | p95 | max |")
    print("|---|---|---|---|---|")
    for g in gpus:
        bs = [s["batch_size"] for s in steps if s["gpu"] == g and s["step"] in ("decode", "mixed")]
        if not bs:
            print(f"| {g} | - | - | - | - |")
            continue
        arr = np.array(bs)
        print(f"| {g} | {np.percentile(arr, 50):.0f} | {np.percentile(arr, 90):.0f} | "
              f"{np.percentile(arr, 95):.0f} | {arr.max():.0f} |")

    # Per-GPU KV tokens
    print("\n## Per-GPU decode KV tokens\n")
    print("| GPU | p50 | p90 | p95 | max |")
    print("|---|---|---|---|---|")
    for g in gpus:
        kv = [s["kv_tokens"] for s in steps if s["gpu"] == g and s["step"] in ("decode", "mixed")]
        if not kv:
            print(f"| {g} | - | - | - | - |")
            continue
        arr = np.array(kv)
        print(f"| {g} | {np.percentile(arr, 50):.0f} | {np.percentile(arr, 90):.0f} | "
              f"{np.percentile(arr, 95):.0f} | {arr.max():.0f} |")

    # Per-model step time
    print("\n## Per-model decode step time (ms)\n")
    print("| model | GPU | steps | p50 | p90 | p99 |")
    print("|---|---|---|---|---|---|")
    for m in models:
        ms = [s for s in steps if s["model"] == m and s["step"] in ("decode", "mixed")]
        if not ms:
            continue
        g = ms[0]["gpu"]
        arr = np.array([s["step_ms"] for s in ms])
        print(f"| {m} | {g} | {len(arr)} | {np.percentile(arr, 50):.1f} | "
              f"{np.percentile(arr, 90):.1f} | {np.percentile(arr, 99):.1f} |")

    # Step type breakdown
    print("\n## Step type breakdown\n")
    for stype in ("prefill", "decode", "mixed"):
        n = sum(1 for s in steps if s["step"] == stype)
        if n:
            ms = np.array([s["step_ms"] for s in steps if s["step"] == stype])
            print(f"  {stype}: {n} steps, mean {ms.mean():.1f} ms, p90 {np.percentile(ms, 90):.1f} ms")

    # Timeline summary (10-second buckets)
    print("\n## Timeline (10s buckets, decode steps only)\n")
    decode = [s for s in steps if s["step"] in ("decode", "mixed")]
    if not decode:
        return
    t0 = min(s["t"] for s in decode)
    buckets = {}
    for s in decode:
        b = int((s["t"] - t0) / 10) * 10
        if b not in buckets:
            buckets[b] = {"n": 0, "step_ms": [], "batch_size": []}
        buckets[b]["n"] += 1
        buckets[b]["step_ms"].append(s["step_ms"])
        buckets[b]["batch_size"].append(s["batch_size"])

    print("| t (s) | steps | p90 step_ms | mean batch_size |")
    print("|---|---|---|---|")
    for b in sorted(buckets)[:60]:  # first 10 minutes
        d = buckets[b]
        p90 = np.percentile(d["step_ms"], 90)
        mbs = np.mean(d["batch_size"])
        print(f"| {b} | {d['n']} | {p90:.1f} | {mbs:.1f} |")


def main():
    p = argparse.ArgumentParser(description="Step log analysis")
    p.add_argument("dir", help="Results directory containing steplog files")
    p.add_argument("--run", default="run", help="Run name prefix (default: run)")
    a = p.parse_args()
    steps = load_steps(a.dir, a.run)
    report(steps)


if __name__ == "__main__":
    main()
