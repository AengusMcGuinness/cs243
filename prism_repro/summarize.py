#!/usr/bin/env python3
"""Summarize prism_repro runs: per-model latency and, optionally, SLO attainment.

Usage: summarize.py [--ttft-slo S] [--tpot-slo S] [--json OUT] RUN_DIR [RUN_DIR ...]
TTFT = first token - scheduled arrival (includes client-side queueing, as a user sees).
TPOT = (end - first token) / (output tokens - 1).
"""
import argparse
import json
import statistics
from pathlib import Path


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(run):
    lines = (run / "requests.jsonl").read_text().splitlines()
    return json.loads(lines[0]), [json.loads(l) for l in lines[1:]]


def summarize(run, ttft_slo=None, tpot_slo=None):
    head, reqs = load(run)
    mode = (run / "mode.txt").read_text().strip() if (run / "mode.txt").exists() else "?"
    rows = []
    for model in sorted({r["model"] for r in reqs}):
        mine = [r for r in reqs if r["model"] == model]
        ok = [r for r in mine if r.get("ok")]
        ttft = [r["first"] - r["scheduled"] for r in ok]
        tpot = [(r["end"] - r["first"]) / (r["output_tokens"] - 1) for r in ok if r["output_tokens"] > 1]
        span = max(r["end"] for r in ok) - head["start"] if ok else None
        row = {"run": run.name, "mode": mode, "model": model, "requests": len(mine), "ok": len(ok),
               "ttft_mean_s": statistics.mean(ttft) if ttft else None,
               "ttft_p50_s": pct(ttft, 50), "ttft_p95_s": pct(ttft, 95),
               "tpot_mean_ms": 1000 * statistics.mean(tpot) if tpot else None,
               "tpot_p95_ms": 1000 * pct(tpot, 95) if tpot else None,
               "output_tok_per_s": sum(r["output_tokens"] for r in ok) / span if span else None}
        if ttft_slo:
            row["ttft_attain"] = sum(t <= ttft_slo for t in ttft) / len(mine)
        if tpot_slo:
            row["tpot_attain"] = sum(t * 1000 <= tpot_slo for t in tpot) / len(mine)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--ttft-slo", type=float, help="seconds")
    p.add_argument("--tpot-slo", type=float, help="milliseconds")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    rows = [r for run in a.runs for r in summarize(run, a.ttft_slo, a.tpot_slo)]
    cols = list(rows[0])
    print("\t".join(cols))
    for r in rows:
        print("\t".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
