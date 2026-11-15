#!/usr/bin/env python3
"""SLO baselines and attainment from the authors' benchmark outputs.

We recompute attainment from per-request records instead of using benchmark.py's
summary: there, TPOT (seconds) is compared against a TPOT SLO in milliseconds, so
TPOT attainment is always ~1.0.

  attain.py base RUN_DIR... --out base.json
      P95 TTFT (s) and TPOT (ms) per model from solo runs (paper Sec. 7.1).
  attain.py table --base base.json [--ttft-scale 5 --tpot-scale 2] RUN_DIR...
      TTFT / TPOT attainment per run; failed requests count as misses.
  attain.py sweep --base base.json RUN_DIR...
      TTFT attainment at TTFT SLO scales 1-10 (fixed-SLO baselines only: Prism's
      scheduler uses the SLO, so Prism needs one run per scale).
"""
import argparse
import glob
import json
import os

import numpy as np


def requests(run):
    """Per-request records from benchmark.py's *_output_requests.json (a JSON list)."""
    files = sorted(glob.glob(os.path.join(run, "*output_requests*.json")), key=os.path.getmtime)
    if not files:
        raise SystemExit(f"{run}: no per-request output file")
    return json.load(open(files[-1]))


def base(a):
    out = {}
    for run in a.runs:
        rs = [r for r in requests(run) if r["success"]]
        models = {r["model"] for r in rs}
        assert len(models) == 1, f"{run} is not a solo run: {models}"
        m = models.pop()
        out[m] = {"ttft_s": float(np.percentile([r["ttft"] for r in rs], 95)),
                  "tpot_ms": float(np.percentile([r["tpot"] for r in rs if r["output_len"] > 1], 95)) * 1000,
                  "n": len(rs), "run": os.path.basename(run.rstrip("/"))}
        print(f"{m}: P95 TTFT {out[m]['ttft_s']*1000:.1f} ms, P95 TPOT {out[m]['tpot_ms']:.1f} ms (n={len(rs)})")
    json.dump(out, open(a.out, "w"), indent=1)


def attainment(run, b, ts, ps):
    rows = {}
    for r in requests(run):
        m = r["model"]
        t = rows.setdefault(m, [0, 0, 0])
        t[0] += 1
        if r["success"]:
            t[1] += r["ttft"] < ts * b[m]["ttft_s"]
            t[2] += r["tpot"] * 1000 < ps * b[m]["tpot_ms"]
    n = sum(v[0] for v in rows.values())
    return rows, n, sum(v[1] for v in rows.values()) / n, sum(v[2] for v in rows.values()) / n


def table(a):
    b = json.load(open(a.base))
    print("run\tn\tttft_attain\ttpot_attain\tper-model ttft")
    for run in a.runs:
        rows, n, t, p = attainment(run, b, a.ttft_scale, a.tpot_scale)
        per = " ".join(f"{m[6:]}:{v[1]/v[0]:.2f}" for m, v in sorted(rows.items()))
        print(f"{os.path.basename(run.rstrip('/'))}\t{n}\t{t:.3f}\t{p:.3f}\t{per}")


def sweep(a):
    b = json.load(open(a.base))
    scales = [1, 2, 3, 5, 8, 10]
    print("run\t" + "\t".join(f"x{s}" for s in scales))
    for run in a.runs:
        print(os.path.basename(run.rstrip("/")) + "\t" +
              "\t".join(f"{attainment(run, b, s, a.tpot_scale)[2]:.3f}" for s in scales))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("base"); s.add_argument("runs", nargs="+"); s.add_argument("--out", required=True)
    for name in ("table", "sweep"):
        s = sub.add_parser(name); s.add_argument("runs", nargs="+"); s.add_argument("--base", required=True)
        s.add_argument("--ttft-scale", type=float, default=5); s.add_argument("--tpot-scale", type=float, default=2)
    a = p.parse_args()
    {"base": base, "table": table, "sweep": sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
