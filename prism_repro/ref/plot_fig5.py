#!/usr/bin/env python3
"""Fig. 5-style plots from the reference runs.  plot_fig5.py RESULTS_DIR OUT.png"""
import sys, os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attain import attainment

D, out = sys.argv[1], sys.argv[2]
b = json.load(open(f"{D}/base.json"))
reps = [1, 4, 8, 12, 16]; scales = [1, 2, 3, 5, 8, 10]
style = {"static": ("S-Partition", "#888888"), "elastic": ("kvcached only (MuxServe++)", "#4C72B0"),
         "prism": ("Prism", "#C44E52")}
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for mode, (lab, c) in style.items():
    r = [attainment(f"{D}/{mode}-r{n}", b, 5, 2) for n in reps]
    ax[0].plot(reps, [x[2] for x in r], "o-", color=c, label=lab)
    ax[1].plot(reps, [x[3] for x in r], "o-", color=c, label=lab)
    if mode == "prism":  # Prism schedules by the SLO: one run per scale
        runs = {s: f"{D}/prism-r8-slo{s}" for s in scales if s != 5} | {5: f"{D}/prism-r8"}
        y = [attainment(runs[s], b, s, 2)[2] for s in scales]
    else:
        y = [attainment(f"{D}/{mode}-r8", b, s, 2)[2] for s in scales]
    ax[2].plot(scales, y, "o-", color=c, label=lab)
for a, t, x in zip(ax, ["TTFT attainment (SLO = 5x solo P95)", "TPOT attainment (SLO = 2x solo P95)",
                        "TTFT attainment vs SLO scale (8x load)"], ["load (trace replication)"] * 2 + ["TTFT SLO scale"]):
    a.set_title(t, fontsize=10); a.set_xlabel(x); a.set_ylim(0, 1.05); a.grid(alpha=.3)
ax[0].set_ylabel("SLO attainment"); ax[0].legend(fontsize=8)
fig.suptitle("Prism reproduction: 8 models on 2x L4 (authors' code), Arena trace", fontsize=11)
fig.tight_layout(); fig.savefig(out, dpi=150); print(out)
