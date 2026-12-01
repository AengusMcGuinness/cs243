#!/usr/bin/env python3
"""SLO attainment for the 4-GPU colocated / disaggregated / conductor runs (run_pd.sh).

  pd_stats.py RUNS_DIR BASE_JSON [RUN ...]

For each run directory, reads the benchmark's *_output_requests.json and reports
TTFT, TPOT and both-SLO attainment (TTFT <= 5x and TPOT <= 2x solo P95; failed or
rejected requests count as misses), plus median and P90 TPOT of successful requests.

A run whose benchmark never finished has no output file. For those, the proxy's
pd_requests.jsonl gives an upper bound: requests that finished and met both
deadlines, over the number the trace sends (754 per replication).
"""
import glob
import json
import sys

PER_REP = 754


def q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))] if xs else float("nan")


def from_output(path, base):
    rs = json.load(open(path))
    n = len(rs)
    t1 = t2 = both = 0
    tpots = []
    for r in rs:
        b = base[r["model"]]
        ok = r["success"]
        a = ok and r["ttft"] is not None and r["ttft"] < 5 * b["ttft_s"]
        short = (r["output_len"] or 0) <= 1
        c = ok and (short or (r["tpot"] is not None and r["tpot"] * 1000 < 2 * b["tpot_ms"]))
        t1 += a
        t2 += c
        both += a and c
        if ok and r["tpot"]:
            tpots.append(r["tpot"] * 1000)
    return n, t1 / n, t2 / n, both / n, q(tpots, 0.5), q(tpots, 0.9)


def from_proxy(path, base, expected):
    """(lower, upper) bound on both-SLO attainment: unfinished requests counted as
    misses, or as if they had all met both deadlines."""
    both = finished = 0
    for line in open(path):
        r = json.loads(line)
        b = base.get(r.get("model"))
        if r.get("finish") is not None or r.get("rejected"):
            finished += 1  # a rejection is a decided miss
        if not b or r.get("finish") is None or r.get("prefill_first_token") is None:
            continue
        ttft = r["prefill_first_token"] - r["arrival"]
        tpot = r.get("tpot")
        tpot_ok = (r.get("out_len") or 0) <= 1 or (tpot is not None and tpot * 1000 < 2 * b["tpot_ms"])
        both += ttft < 5 * b["ttft_s"] and tpot_ok
    return both / expected, (both + expected - finished) / expected


def main():
    runs_dir, base = sys.argv[1], json.load(open(sys.argv[2]))
    runs = sys.argv[3:] or sorted(p.rstrip("/").split("/")[-1] for p in glob.glob(f"{runs_dir}/*/"))
    print("| Run | Requests | TTFT | TPOT | Both | Median TPOT (ms) | P90 TPOT (ms) |")
    print("|---|---|---|---|---|---|---|")
    for run in runs:
        out = glob.glob(f"{runs_dir}/{run}/*_output_requests.json")
        if out:
            n, a, c, both, p50, p90 = from_output(out[0], base)
            print(f"| {run} | {n} | {a:.3f} | {c:.3f} | {both:.3f} | {p50:.0f} | {p90:.0f} |")
            continue
        proxy = f"{runs_dir}/{run}/pd_requests.jsonl"
        try:
            rep = int(open(f"{runs_dir}/{run}/run.txt").read().split("rep=")[1].split()[0])
            lo, hi = from_proxy(proxy, base, PER_REP * rep)
            print(f"| {run} | {PER_REP * rep} (did not finish) | | | {lo:.3f}–{hi:.3f} | | |")
        except (OSError, IndexError, ValueError):
            print(f"| {run} | no output | | | | | |")


if __name__ == "__main__":
    main()
