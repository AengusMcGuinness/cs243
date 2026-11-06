#!/usr/bin/env python3
"""Figure for the diagnosis report, from benchmarks/results/diagnosis_l4/summary.json.

(a) Workload 1: Qwen return p95 TTFT and Llama burst time for the fixed split and
    our system, median of three runs with min/max whiskers.
(b) Workload 2 (8-way burst, 256 output tokens): Llama burst time against Qwen
    return p95 TTFT for the fixed split and our system at two settings of g.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "benchmarks/results/diagnosis_l4/summary.json"

W1 = [("Fixed split", ["static", "w1-static-t2", "w1-static-t3"]),
      ("Ours", ["w1-joint-fix-g1-t1", "w1-joint-fix-g1-t2", "w1-joint-fix-g1-t3"]),
      ("Ours, forced\nto always lend", ["g2-joint-gf-h600", "w1-joint-fix-t2", "w1-joint-fix-t3"])]
W2 = [("Fixed split", ["w2-static", "w2-static-t2", "w2-static-t3"]),
      ("Ours, g=4 (lends)", ["w2-joint-fix-g4", "w2-joint-fix-g4-t2", "w2-joint-fix-g4-t3"]),
      ("Ours, g=1 (declines)", ["w2-joint-fix-g1"])]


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
                 color=["#666666", "#326b9d", "#9bb7d4"][:len(labels)],
                 error_kw={"linewidth": .8})
    a.set_yscale("log")
    a.set_ylim(40, 6000)
    a.set_xticks(list(x), labels)
    a.set_ylabel("Qwen return p95 TTFT (ms)")
    for bar, m, s in zip(bars, med, bursts):
        a.text(bar.get_x() + bar.get_width() / 2, m * 1.9, f"{m:,.0f} ms\nburst {s:.1f} s",
               ha="center", fontsize=6.5)
    a.text(.01, .98, "(a) Lending does not pay", transform=a.transAxes, va="top", fontweight="bold")

    offsets = {"Fixed split": (5, 4), "Ours, g=4 (lends)": (5, 4), "Ours, g=1 (declines)": (-62, 9)}
    for label, runs in W2:
        got = [rows[r] for r in runs if r in rows]
        if not got:
            continue
        xs = [r["burst_s"] for r in got]
        ys = [r["ret_p95_ms"] for r in got]
        mx, my = statistics.median(xs), statistics.median(ys)
        color = "#666666" if label == "Fixed split" else "#326b9d"
        b.errorbar(mx, my, xerr=[[mx - min(xs)], [max(xs) - mx]], yerr=[[my - min(ys)], [max(ys) - my]],
                   fmt="o", ms=4, color=color, elinewidth=.8, capsize=2)
        b.annotate(label, (mx, my), textcoords="offset points", xytext=offsets.get(label, (4, 4)),
                   fontsize=6.5)
    b.set_yscale("log")
    b.set_ylim(40, 6000)
    b.set_xlim(65, 115)
    b.set_xlabel("Llama burst time (s)")
    b.set_ylabel("Qwen return p95 TTFT (ms)")
    b.text(.01, .98, "(b) Lending pays", transform=b.transAxes, va="top", fontweight="bold")

    out = ROOT / "report/figures/diagnosis_results.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
