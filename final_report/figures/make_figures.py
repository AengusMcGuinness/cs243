#!/usr/bin/env python3
"""Generate the evaluation figures for the final report.

Numbers are copied from prism_repro/ref/results/attainment.txt (reproduction of
Prism's Figure 5, authors' code on 2 L4s), experiments/phase2/RESULTS.md (colocated, paired
differences ours - prismfix with 95% t-intervals) and the per-run table in
experiments/phase3/RESULTS.md (disaggregated, both-SLO per seed).

    python3 make_figures.py      # writes repro.pdf, colocated.pdf and pd.pdf next to this file
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})

BLUE, ORANGE, GREY, LIGHT = "#2b6cb0", "#dd6b20", "#8a8a8a", "#c8c8c8"
LOADS = [1, 2, 3, 4]

# ------------------------------------------------------------ reproduction
REPS = [1, 4, 8, 12, 16]
SCALES = [1, 2, 3, 5, 8, 10]
REPRO = {  # label: (TTFT vs load, TPOT vs load, TTFT vs SLO scale at 8x)
    "S-Partition": ([1.000, 0.947, 0.666, 0.389, 0.262], [0.496, 0.359, 0.312, 0.336, 0.315],
                    [0.156, 0.424, 0.555, 0.666, 0.733, 0.757]),
    "kvcached-only": ([0.996, 0.951, 0.563, 0.354, 0.281], [0.497, 0.350, 0.357, 0.357, 0.309],
                      [0.153, 0.374, 0.468, 0.563, 0.618, 0.633]),
    "Prism": ([0.979, 0.952, 0.879, 0.789, 0.714], [0.802, 0.776, 0.678, 0.511, 0.387],
              [0.255, 0.638, 0.772, 0.879, 0.934, 0.957]),
}
REPRO_STYLE = {"S-Partition": ("#a0a0a0", "^"), "kvcached-only": ("#505050", "s"), "Prism": (BLUE, "o")}


def repro():
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.6), sharey=True)
    for name, (ttft, tpot, slo) in REPRO.items():
        color, marker = REPRO_STYLE[name]
        kw = dict(color=color, marker=marker, ms=3.5, lw=1.0, label=name)
        axes[0].plot(REPS, np.array(ttft) * 100, **kw)
        axes[1].plot(REPS, np.array(tpot) * 100, **kw)
        axes[2].plot(SCALES, np.array(slo) * 100, **kw)
    titles = ["(a) TTFT attainment", "(b) TPOT attainment", "(c) TTFT attainment at 8$\\times$ load"]
    xlabels = ["Load (trace replication)", "Load (trace replication)", "TTFT SLO scale"]
    for ax, t, x in zip(axes, titles, xlabels):
        ax.set_title(t)
        ax.set_xlabel(x)
        ax.set_ylim(0, 105)
    for ax in axes[:2]:
        ax.set_xticks(REPS)
    axes[2].set_xticks(SCALES)
    axes[0].set_ylabel("SLO attainment (%)")
    axes[0].legend(frameon=False, loc="lower left", handlelength=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(os.path.join(HERE, "repro.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------- colocated
# (diff, ci_low, ci_high) per load, ours - prismfix
SHORT_BOTH = [(-0.025, -0.094, 0.045), (0.126, 0.022, 0.229), (0.160, 0.065, 0.256), (0.214, 0.111, 0.317)]
LONG_BOTH = [(0.083, 0.046, 0.119), (-0.092, -0.116, -0.068), (0.014, -0.110, 0.138), (-0.013, -0.165, 0.140)]
LONG_TTFT = [(0.002, -0.000, 0.004), (0.060, 0.026, 0.093), (0.120, 0.022, 0.217), (0.038, -0.076, 0.152)]
LONG_TPOT = [(0.082, 0.044, 0.119), (-0.074, -0.099, -0.050), (-0.205, -0.350, -0.059), (-0.139, -0.307, 0.029)]


def series(ax, data, offset, color, marker, label):
    x = np.array(LOADS) + offset
    d = np.array(data) * 100
    ax.errorbar(x, d[:, 0], yerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]], fmt=marker + "-",
                color=color, ms=3.5, lw=1.0, capsize=2, elinewidth=0.8, label=label)


def colocated():
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75), sharey=True)
    for ax in axes:
        ax.axhline(0, color=GREY, lw=0.6, ls="--")
        ax.set_xticks(LOADS)
        ax.set_xticklabels([f"{l}$\\times$" for l in LOADS])
        ax.set_xlabel("Load")
    a, b = axes
    series(a, SHORT_BOTH, -0.08, BLUE, "o", "Short answer")
    series(a, LONG_BOTH, 0.08, ORANGE, "s", "Long output")
    a.set_ylabel("Prism+ret. $-$ patched\n(percentage points)")
    a.set_title("(a) Both SLOs")
    a.legend(frameon=False, loc="lower left", handlelength=1.5)
    series(b, LONG_TTFT, -0.08, BLUE, "o", "TTFT")
    series(b, LONG_TPOT, 0.08, ORANGE, "s", "TPOT")
    b.set_title("(b) Long output, by SLO")
    b.legend(frameon=False, loc="lower left", handlelength=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(os.path.join(HERE, "colocated.pdf"))
    plt.close(fig)


# ------------------------------------------------------------ disaggregated
PD = {
    "S-Partition": {2: [0.326, 0.306, 0.293, 0.318, 0.309, 0.284],
                    4: [0.189, 0.184, 0.196, 0.177, 0.170, 0.158, 0.169, 0.197]},
    "kvcached-only": {2: [0.528, 0.507, 0.525, 0.460, 0.464, 0.318],
                      4: [0.223, 0.195, 0.178, 0.143, 0.215, 0.155]},
    "Prism + retention": {2: [0.605, 0.564, 0.564, 0.525, 0.580, 0.631],
                          4: [0.429, 0.251, 0.362, 0.246, 0.187, 0.274, 0.155, 0.386]},
}
PD_COLORS = [LIGHT, GREY, BLUE]


def pd():
    fig, ax = plt.subplots(figsize=(3.3, 1.75))
    width = 0.26
    rng = np.random.default_rng(0)
    for i, (arm, color) in enumerate(zip(PD, PD_COLORS)):
        for j, load in enumerate([2, 4]):
            vals = np.array(PD[arm][load]) * 100
            x = j + (i - 1) * width
            ax.bar(x, vals.mean(), width * 0.92, color=color, edgecolor="black", lw=0.5,
                   label=arm if j == 0 else None)
            jitter = rng.uniform(-width * 0.22, width * 0.22, len(vals))
            ax.scatter(x + jitter, vals, s=5, color="black", zorder=3, lw=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["2$\\times$ load", "4$\\times$ load"])
    ax.set_ylabel("Both-SLO attainment (%)")
    ax.set_ylim(0, 70)
    ax.legend(frameon=False, loc="upper right", handlelength=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "pd.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    repro()
    colocated()
    pd()
