#!/usr/bin/env python3
"""Alternating-burst figure, from benchmarks/results/diagnosis_l4/alternating.json.

Bars: mean time to first token of each model's burst requests. Fixed splits are one
run each; lending is the median of three runs with min/max whiskers. The label above
each group is the mean over both models' burst requests.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/results/diagnosis_l4/alternating.json"
CONFIGS = [("Llama 3 GiB\nQwen 1 GiB", ["alt-static-0.75"]),
           ("Llama 2.5 GiB\nQwen 1.5 GiB", ["alt-static-0.625"]),
           ("50/50 split\n(best fixed)", ["alt-static-0.5"]),
           ("Elastic\nlending", ["alt-lend-t1", "alt-lend-t2", "alt-lend-t3"])]
LLAMA, QWEN = "#c47a2c", "#326b9d"


def stats(rows, runs, key):
    vals = [rows[r][key] for r in runs]
    m = statistics.median(vals)
    return m, m - min(vals), max(vals) - m


def main():
    rows = {r["run"]: r for r in json.loads(DATA.read_text())}
    plt.rcParams.update({"pdf.use14corefonts": True, "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "DejaVu Sans"], "font.size": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.3, 1.75))
    w = 0.36
    for i, (label, runs) in enumerate(CONFIGS):
        for dx, key, color, name in [(-w / 2, "llama_burst_ttft_mean_s", LLAMA, "Llama burst"),
                                     (w / 2, "qwen_burst_ttft_mean_s", QWEN, "Qwen burst")]:
            m, lo, hi = stats(rows, runs, key)
            ax.bar(i + dx, m, w, color=color, label=name if i == 0 else None,
                   yerr=[[lo], [hi]] if len(runs) > 1 else None, capsize=1.5,
                   error_kw={"linewidth": .6})
        avg, _, _ = stats(rows, runs, "burst_ttft_mean_s")
        top = max(stats(rows, runs, "llama_burst_ttft_mean_s")[0],
                  stats(rows, runs, "qwen_burst_ttft_mean_s")[0])
        ax.text(i, top + 1.5, f"avg {avg:.1f} s", ha="center", fontsize=6.5,
                fontweight="bold" if i == len(CONFIGS) - 1 else "normal")
    ax.set_xticks(range(len(CONFIGS)), [c[0] for c in CONFIGS], fontsize=6.3)
    ax.set_ylabel("Mean time to first token (s)")
    ax.set_ylim(0, 56)
    ax.legend(frameon=False, fontsize=6.3, loc="upper right")
    out = ROOT / "report/figures/alternating_results.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
