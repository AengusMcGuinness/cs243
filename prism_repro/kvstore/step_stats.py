#!/usr/bin/env python3
"""Report per-GPU and per-model metrics from step logs (PRISM_STEP_LOG=1).

  step_stats.py RESULTS_DIR [--run RUN_NAME]

Each log line:
  {"t": <unix>, "gpu": <int>, "model": <str>, "step": "prefill"|"decode"|"mixed",
   "step_ms": <float>, "batch_size": <int>, "kv_tokens": <int>,
   "tpot_ms": <float|null>, "kv_limit": <float|null>}

Reports:
  - Per-GPU decode step-time percentiles
  - Per-GPU decode batch size and KV tokens
  - Per-model experienced TPOT (inter-token time) p50/p90/p99
  - Per-model KV limit over time (when AIMD active)
  - Timeline with experienced TPOT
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
        pattern = os.path.join(results_dir, "*_steplog_g*.jsonl")
        files = sorted(glob.glob(pattern))
    if not files:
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
            continue
        arr = np.array(kv)
        print(f"| {g} | {np.percentile(arr, 50):.0f} | {np.percentile(arr, 90):.0f} | "
              f"{np.percentile(arr, 95):.0f} | {arr.max():.0f} |")

    # Per-model experienced TPOT
    print("\n## Per-model experienced TPOT (ms) — inter-token time\n")
    print("| model | samples | p50 | p90 | p95 | p99 | max |")
    print("|---|---|---|---|---|---|---|")
    for m in models:
        tpot = [s["tpot_ms"] for s in steps if s["model"] == m
                and s.get("tpot_ms") is not None and s["step"] in ("decode", "mixed")]
        if not tpot:
            print(f"| {m} | 0 | - | - | - | - | - |")
            continue
        arr = np.array(tpot)
        print(f"| {m} | {len(arr)} | {np.percentile(arr, 50):.1f} | "
              f"{np.percentile(arr, 90):.1f} | {np.percentile(arr, 95):.1f} | "
              f"{np.percentile(arr, 99):.1f} | {arr.max():.1f} |")

    # Per-model decode step time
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

    # Per-model KV limit (AIMD)
    has_limits = any(s.get("kv_limit") is not None for s in steps)
    if has_limits:
        print("\n## Per-model AIMD KV limit\n")
        print("| model | samples | min | p50 | mean | max | time at limit (s) |")
        print("|---|---|---|---|---|---|---|")
        for m in models:
            limits = [s["kv_limit"] for s in steps if s["model"] == m
                      and s.get("kv_limit") is not None]
            if not limits:
                print(f"| {m} | 0 | unlimited | - | - | - | - |")
                continue
            arr = np.array(limits)
            # Estimate time at limit: count steps where kv_limit is not None
            lim_steps = [s for s in steps if s["model"] == m and s.get("kv_limit") is not None]
            if len(lim_steps) >= 2:
                time_at_limit = lim_steps[-1]["t"] - lim_steps[0]["t"]
            else:
                time_at_limit = 0
            print(f"| {m} | {len(arr)} | {arr.min():.0f} | {np.percentile(arr, 50):.0f} | "
                  f"{arr.mean():.0f} | {arr.max():.0f} | {time_at_limit:.1f} |")

    # Step type breakdown
    print("\n## Step type breakdown\n")
    for stype in ("prefill", "decode", "mixed"):
        n = sum(1 for s in steps if s["step"] == stype)
        if n:
            ms = np.array([s["step_ms"] for s in steps if s["step"] == stype])
            print(f"  {stype}: {n} steps, mean {ms.mean():.1f} ms, p90 {np.percentile(ms, 90):.1f} ms")

    # Timeline (10s buckets) with experienced TPOT
    print("\n## Timeline (10s buckets, decode steps)\n")
    decode = [s for s in steps if s["step"] in ("decode", "mixed")]
    if not decode:
        return
    t0 = min(s["t"] for s in decode)
    buckets = {}
    for s in decode:
        b = int((s["t"] - t0) / 10) * 10
        if b not in buckets:
            buckets[b] = {"n": 0, "step_ms": [], "batch_size": [], "tpot_ms": [], "kv_limit": []}
        buckets[b]["n"] += 1
        buckets[b]["step_ms"].append(s["step_ms"])
        buckets[b]["batch_size"].append(s["batch_size"])
        if s.get("tpot_ms") is not None:
            buckets[b]["tpot_ms"].append(s["tpot_ms"])
        if s.get("kv_limit") is not None:
            buckets[b]["kv_limit"].append(s["kv_limit"])

    print("| t (s) | steps | p90 step_ms | mean batch | p90 tpot_ms | mean kv_limit |")
    print("|---|---|---|---|---|---|")
    for b in sorted(buckets)[:60]:
        d = buckets[b]
        p90_step = np.percentile(d["step_ms"], 90)
        mbs = np.mean(d["batch_size"])
        p90_tpot = np.percentile(d["tpot_ms"], 90) if d["tpot_ms"] else 0
        mkv = np.mean(d["kv_limit"]) if d["kv_limit"] else 0
        kv_str = f"{mkv:.0f}" if mkv > 0 else "-"
        print(f"| {b} | {d['n']} | {p90_step:.1f} | {mbs:.1f} | {p90_tpot:.1f} | {kv_str} |")


def main():
    p = argparse.ArgumentParser(description="Step log analysis")
    p.add_argument("dir", help="Results directory containing steplog files")
    p.add_argument("--run", default="run", help="Run name prefix (default: run)")
    a = p.parse_args()
    steps = load_steps(a.dir, a.run)
    report(steps)


if __name__ == "__main__":
    main()
