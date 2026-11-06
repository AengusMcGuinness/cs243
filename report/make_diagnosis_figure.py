#!/usr/bin/env python3
"""Figure for the report, from benchmarks/results/diagnosis_l4/summary.json.

One panel per workload; the fixed-split bars with one run are deterministic to within
1% across repeats. For each configuration, bars give the mean time to first
token of Llama's burst requests and of Qwen's returning requests (median of three
runs, min/max whiskers). The label above each group is the mean over all
requests of both models.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "benchmarks/results/diagnosis_l4/summary.json"

CONFIGS = ["50/50\nsplit", "Best split\n(3/1 GiB)", "Lend,\ndrop cache", "Lend, save\n(ours)",
           "Decline\n(ours)"]
WORKLOADS = [
    ("(a) Light burst", {
        CONFIGS[0]: ["static", "w1-static-t2", "w1-static-t3"],
        CONFIGS[1]: ["sweep-w1-static-0.75"],
        CONFIGS[2]: ["w1-drop-t1", "w1-drop-t2", "w1-drop-t3"],
        CONFIGS[3]: ["w1-joint-fix-g4-t1", "w1-joint-fix-g4-t2", "w1-joint-fix-g4-t3"],
        CONFIGS[4]: ["w1-joint-fix-g1-t1", "w1-joint-fix-g1-t2", "w1-joint-fix-g1-t3"]}),
    ("(b) Medium burst", {
        CONFIGS[0]: ["w3-static-t1", "w3-static-t2", "w3-static-t3"],
        CONFIGS[1]: ["sweep-w2-static-0.75"],
        CONFIGS[2]: ["w3-drop-t1", "w3-drop-t2", "w3-drop-t3"],
        CONFIGS[3]: ["w3-joint-fix-g4-t1", "w3-joint-fix-g4-t2", "w3-joint-fix-g4-t3"]}),
    ("(c) Heavy burst", {
        CONFIGS[0]: ["w2-static", "w2-static-t2", "w2-static-t3"],
        CONFIGS[1]: ["sweep-w3-static-0.75"],
        CONFIGS[2]: ["w2-drop-t1", "w2-drop-t2", "w2-drop-t3"],
        CONFIGS[3]: ["w2-joint-fix-g4", "w2-joint-fix-g4-t2", "w2-joint-fix-g4-t3"],
        CONFIGS[4]: ["w2-joint-fix-g1", "w2-joint-fix-g1-t2", "w2-joint-fix-g1-t3"]}),
    ("(d) Medium burst, Qwen caches 12 prompts", {
        CONFIGS[0]: ["big-static-0.5"],
        CONFIGS[1]: ["big-static-0.75"],
        CONFIGS[2]: ["big-drop-t1", "big-drop-t2", "big-drop-t3"],
        CONFIGS[3]: ["big-save-t1", "big-save-t2", "big-save-t3"]}),
]
LLAMA, QWEN = "#c47a2c", "#326b9d"


def stats(rows, runs, key):
    vals = [rows[r][key] for r in runs if r in rows and rows[r][key] is not None]
    m = statistics.median(vals)
    return m, m - min(vals), max(vals) - m


def main():
    rows = {r["run"]: r for r in json.loads(SUMMARY.read_text())}
    plt.rcParams.update({"pdf.use14corefonts": True, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "DejaVu Sans"], "font.size": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 2, figsize=(6.9, 4.1), layout="constrained", sharey=True)
    axes = grid.ravel()
    width = .36
    for ax, (title, configs) in zip(axes, WORKLOADS):
        names = [c for c in CONFIGS if c in configs]
        for i, name in enumerate(names):
            runs = configs[name]
            for j, (key, color, label) in enumerate((("llama_ttft_mean_s", LLAMA, "Llama (busy)"),
                                                     ("qwen_ttft_mean_s", QWEN, "Qwen (returning)"))):
                m, lo, hi = stats(rows, runs, key)
                ax.bar(i + (j - .5) * width, m, width, yerr=[[lo], [hi]], color=color,
                       capsize=1.5, error_kw={"linewidth": .7}, label=label if i == 0 else None)
            avg, _, _ = stats(rows, runs, "mean_ttft_all_s")
            top = max(stats(rows, runs, "llama_ttft_mean_s")[0], stats(rows, runs, "qwen_ttft_mean_s")[0])
            ax.text(i, top * 1.6, f"avg\n{avg:.1f} s", ha="center", fontsize=6.5)
        ax.set_xticks(range(len(names)), names, fontsize=6.5)
        ax.set_yscale("log")
        ax.set_ylim(.04, 200)
        ax.set_title(title, fontsize=7.5, loc="left")
    for ax in grid[:, 0]:
        ax.set_ylabel("Mean time to first token (s)")
    axes[0].legend(loc="upper left", fontsize=6.5, frameon=False)
    out = ROOT / "report/figures/diagnosis_results.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
