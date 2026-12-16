#!/usr/bin/env python3
"""Summarize KV-retention runs: SLO attainment, prefix-cache hits, store activity.

  summarize_kv.py --base base.json RUN_DIR...

Per run: TTFT/TPOT attainment (5x / 2x solo P95), median/mean/P95 TTFT, "stalled"
requests (TTFT > 20 s or failed: almost all are queued behind a model whose activation
waits minutes for memory, a Prism behaviour seen with and without a store), share of prompt
tokens served from cache, Prism deactivations, and the store's counters summed over
worker processes (last kvstats line per process): chunks saved, tokens restored,
restore hits, and time spent saving (on deactivation and on eviction) and restoring.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

STALL_S = 20  # TTFT above this (or a failed request) = stuck behind a Prism activation wait

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from attain import attainment, requests  # noqa: E402


def kvstats(run):
    tot = {}
    for f in glob.glob(os.path.join(run, "kvstats_*.jsonl")):
        lines = [json.loads(l) for l in open(f) if l.strip()]
        if not lines:
            continue
        last = lines[-1]
        for k, v in last.items():
            if isinstance(v, (int, float)) and k not in ("t", "pid"):
                tot[k] = tot.get(k, 0) + v
    return tot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--base", required=True)
    a = p.parse_args()
    b = json.load(open(a.base))
    hdr = ["run", "status", "n", "ttft_att", "tpot_att", "ttft_p50", "ttft_mean", "ttft_p95", "stalled", "cached",
           "deact", "saved_chunks", "restored_tok", "hits", "deact_save_s", "save_s", "restore_s"]
    print("\t".join(hdr))
    for run in a.runs:
        name = os.path.basename(run.rstrip("/"))
        st = open(os.path.join(run, "status.txt")).read().strip() if os.path.exists(os.path.join(run, "status.txt")) else "?"
        try:
            rs = requests(run)
        except SystemExit:
            print(f"{name}\t{st}"); continue
        _, n, t, pt = attainment(run, b, 5, 2)
        ok = [r for r in rs if r["success"]]
        tt = np.array([r["ttft"] for r in ok])
        pt_tok = sum(r.get("prompt_tokens", 0) for r in ok if r.get("prompt_tokens", -1) >= 0)
        ct = sum(r.get("cached_tokens", 0) for r in ok if r.get("prompt_tokens", -1) >= 0)
        act = os.path.join(run, "actions.txt")
        deact = sum("deactivate" in l for l in open(act)) if os.path.exists(act) else -1
        k = kvstats(run)
        print("\t".join(str(x) for x in [
            name, st.split()[0], n, f"{t:.3f}", f"{pt:.3f}", f"{np.median(tt):.3f}", f"{tt.mean():.3f}",
            f"{np.percentile(tt, 95):.3f}", int((tt > STALL_S).sum()) + (n - len(ok)),
            f"{ct / pt_tok:.3f}" if pt_tok else "-", deact,
            k.get("saved_chunks", 0), k.get("restored_tokens", 0), k.get("restore_hits", 0),
            f"{k.get('deact_s', 0):.1f}", f"{k.get('save_s', 0):.1f}", f"{k.get('restore_s', 0):.1f}"]))


if __name__ == "__main__":
    main()
