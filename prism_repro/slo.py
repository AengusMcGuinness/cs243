#!/usr/bin/env python3
"""Prism's SLO attainment (Sec. 7.1).

Base latencies: each model replays its part of the trace alone on a dedicated GPU
("solo" runs); its P95 TTFT and P95 TPOT are the base. A run's SLO at scale s is
s x base; attainment is the fraction of a model's requests that meet it (failed
requests count as misses). Prism reports TTFT and TPOT attainment separately.

  slo.py base SOLO_RUN... --out base.json
  slo.py attain --base base.json --ttft-scale 5 --tpot-scale 2 RUN...
  slo.py sweep  --base base.json RUN...   (attainment over a range of scales)
"""
import argparse
import json
from pathlib import Path


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def requests(run):
    lines = (Path(run) / "requests.jsonl").read_text().splitlines()
    return [json.loads(l) for l in lines[1:]]


def ttft(r):
    return r["first"] - r["scheduled"]


def tpot(r):
    return (r["end"] - r["first"]) / (r["output_tokens"] - 1) if r["output_tokens"] > 1 else None


def base(runs):
    out = {}
    for run in runs:
        reqs = [r for r in requests(run) if r.get("ok")]
        for m in sorted({r["model"] for r in reqs}):
            mine = [r for r in reqs if r["model"] == m]
            tp = [x for x in map(tpot, mine) if x is not None]
            out[m] = {"ttft_p95_s": pct([ttft(r) for r in mine], 95),
                      "tpot_p95_s": pct(tp, 95), "n": len(mine), "run": Path(run).name}
    return out


def attain(run, b, ttft_scale, tpot_scale):
    reqs = requests(run)
    rows = {}
    for m in sorted({r["model"] for r in reqs}):
        mine = [r for r in reqs if r["model"] == m]
        ok = [r for r in mine if r.get("ok")]
        t_ok = sum(ttft(r) <= ttft_scale * b[m]["ttft_p95_s"] for r in ok)
        p_ok = sum((tpot(r) or 0) <= tpot_scale * b[m]["tpot_p95_s"] for r in ok)
        rows[m] = {"n": len(mine), "ttft_attain": t_ok / len(mine), "tpot_attain": p_ok / len(mine)}
    n = sum(v["n"] for v in rows.values())
    rows["all"] = {"n": n,
                   "ttft_attain": sum(v["ttft_attain"] * v["n"] for v in rows.values()) / n,
                   "tpot_attain": sum(v["tpot_attain"] * v["n"] for v in rows.values()) / n}
    return rows


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("base"); pb.add_argument("runs", nargs="+"); pb.add_argument("--out", required=True)
    pa = sub.add_parser("attain"); pa.add_argument("runs", nargs="+"); pa.add_argument("--base", required=True)
    pa.add_argument("--ttft-scale", type=float, default=5); pa.add_argument("--tpot-scale", type=float, default=2)
    ps = sub.add_parser("sweep"); ps.add_argument("runs", nargs="+"); ps.add_argument("--base", required=True)
    a = p.parse_args()
    if a.cmd == "base":
        b = base(a.runs)
        Path(a.out).write_text(json.dumps(b, indent=1) + "\n")
        for m, v in b.items():
            print(f"{m}: P95 TTFT {v['ttft_p95_s']*1000:.0f} ms, P95 TPOT {v['tpot_p95_s']*1000:.1f} ms (n={v['n']})")
        return
    b = json.loads(Path(a.base).read_text())
    if a.cmd == "attain":
        for run in a.runs:
            rows = attain(run, b, a.ttft_scale, a.tpot_scale)
            print(Path(run).name, " ".join(f"{m}:{v['ttft_attain']:.2f}/{v['tpot_attain']:.2f}" for m, v in rows.items()))
    else:
        print("run\t" + "\t".join(f"x{s}" for s in (1, 2, 3, 5, 8, 10)))
        for run in a.runs:
            print(Path(run).name + "\t" + "\t".join(
                f"{attain(run, b, s, s)['all']['ttft_attain']:.2f}" for s in (1, 2, 3, 5, 8, 10)))


if __name__ == "__main__":
    main()
