#!/usr/bin/env python3
"""Figure for the diagnosis report, from benchmarks/results/diagnosis_l4/summary.json.

(a) Workload 1 (the original warm/burst/return trace): Qwen return p95 TTFT and
    Llama burst time per configuration, median of trials with min/max whiskers.
(b) Workload 2 (8-way burst, 256 output tokens): Llama burst time against Qwen
    return p95 TTFT for each configuration.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "benchmarks/results/diagnosis_l4/summary.json"

W1 = [("Static", ["static", "w1-static-t2", "w1-static-t3"]),
      ("Joint", ["e0-joint", "w1-joint-t2", "w1-joint-t3"]),
      ("Joint +\nretention fixes", ["g2-joint-gf-h600", "w1-joint-fix-t2", "w1-joint-fix-t3"]),
      ("Joint + fixes\n+ lend bound", ["w1-joint-fix-g1-t1", "w1-joint-fix-g1-t2", "w1-joint-fix-g1-t3"])]
W2 = [("Static", ["w2-static", "w2-static-t2", "w2-static-t3"]),
      ("Joint", ["w2-joint", "w2-joint-t2", "w2-joint-t3"]),
      ("Fixes,\nalways lend", ["w2-joint-fix", "w2-joint-fix-t2", "w2-joint-fix-t3"]),
      ("Fixes + bound, g=4", ["w2-joint-fix-g4", "w2-joint-fix-g4-t2", "w2-joint-fix-g4-t3"]),
      ("Fixes + bound, g=1", ["w2-joint-fix-g1"])]


def main():
    rows = {r["run"]: r for r in json.loads(SUMMARY.read_text())}
    plt.rcParams.update({"pdf.use14corefonts": True, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "DejaVu Sans"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.4), layout="constrained",
                               gridspec_kw={"width_ratios": [1.15, 1]})

    labels, med, lo, hi, bursts = [], [], [], [], []
    for label, runs in W1:
        vals = [rows[r]["ret_p95_ms"] for r in runs if r in rows]
        if not vals:
            continue
        m = statistics.median(vals)
        labels.append(label)
        med.append(m)
        lo.append(m - min(vals))
        hi.append(max(vals) - m)
        bursts.append(statistics.median(rows[r]["burst_s"] for r in runs if r in rows))
    x = range(len(labels))
    bars = a.bar(x, med, yerr=[lo, hi], capsize=3, width=.62,
                 color=["#666666", "#bd7928", "#326b9d", "#3c8a4f"][:len(labels)],
                 error_kw={"linewidth": .8})
    a.set_yscale("log")
    a.set_ylim(40, 6000)
    a.set_xticks(list(x), labels)
    a.set_ylabel("Qwen return p95 TTFT (ms)")
    for bar, m, s in zip(bars, med, bursts):
        a.text(bar.get_x() + bar.get_width() / 2, m * 1.9, f"{m:,.0f} ms\nburst {s:.1f} s",
               ha="center", fontsize=6.5)
    a.text(.01, .98, "(a) Workload 1", transform=a.transAxes, va="top", fontweight="bold")

    offsets = {"Static": (4, 4), "Joint": (4, 4), "Fixes,\nalways lend": (-48, -12),
               "Fixes + bound, g=4": (4, 4), "Fixes + bound, g=1": (-70, 4)}
    for label, runs in W2:
        got = [rows[r] for r in runs if r in rows]
        if not got:
            continue
        xs = [r["burst_s"] for r in got]
        ys = [r["ret_p95_ms"] for r in got]
        mx, my = statistics.median(xs), statistics.median(ys)
        color = "#666666" if label == "Static" else "#bd7928" if label == "Joint" else "#326b9d"
        b.errorbar(mx, my, xerr=[[mx - min(xs)], [max(xs) - mx]], yerr=[[my - min(ys)], [max(ys) - my]],
                   fmt="o", ms=4, color=color, elinewidth=.8, capsize=2)
        b.annotate(label, (mx, my), textcoords="offset points", xytext=offsets.get(label, (4, 4)),
                   fontsize=6.5)
    b.set_yscale("log")
    b.set_ylim(40, 6000)
    b.set_xlim(55, 115)
    b.set_xlabel("Llama burst time (s)")
    b.set_ylabel("Qwen return p95 TTFT (ms)")
    b.text(.01, .98, "(b) Workload 2", transform=b.transAxes, va="top", fontweight="bold")

    out = ROOT / "report/figures/diagnosis_results.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
