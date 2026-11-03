#!/usr/bin/env python3
"""Build the report's figures and derived numbers from benchmarks/results/."""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "benchmarks" / "results"
HOST1, HOST2 = RESULTS / "l4", RESULTS / "l4_followup"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"baseline": "#2a78d6", "kvcached": "#eb6834", "mooncake": "#1baf7a", "hybrid": "#52514e"}
LABEL = {"baseline": "Baseline", "kvcached": "kvcached", "mooncake": "Mooncake", "hybrid": "Both enabled"}
CONTROL = "#b9b8b2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": MUTED, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def summary(path, key="summary"):
    return json.loads(Path(path).read_text())[key]


def trace(path):
    with open(path) as f:
        rows = [(int(r[0]), int(r[1])) for r in csv.reader(f) if len(r) == 2 and r[1].strip()]
    return [t - rows[0][0] for t, _ in rows], [m for _, m in rows]


def peak(run):
    return max(trace(run / "gpu_memory_mib.csv")[1])


TRIALS = [HOST2 / "multi", HOST2 / "repeats/r2/multi", HOST2 / "repeats/r3/multi"]
MAIN = ["baseline", "kvcached", "mooncake"]


def joint(run):
    a, b = summary(run / "both-llama.json"), summary(run / "both-qwen.json")
    return 12288 / max(a["wall_s"], b["wall_s"])


def trials(fn):
    return {m: [fn(t / m) for t in TRIALS] for m in MAIN}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# Figure: GPU memory over a two-model run, with the retained-prefix limit raised.
fig, ax = plt.subplots(figsize=(6.5, 2.5))
lines = [
    (HOST2 / "multi/baseline", COLOR["baseline"], "-", "Baseline, static 0.42 + 0.42"),
    (HOST2 / "targeted/cap200k/multi/kvcached", COLOR["kvcached"], "--", "kvcached, 200,000-token limit"),
    (HOST2 / "multi/kvcached", COLOR["kvcached"], "-", "kvcached, default 16,000-token limit"),
]
for run, color, style, label in lines:
    t, m = trace(run / "gpu_memory_mib.csv")
    ax.plot(t, [v / 1024 for v in m], color=color, linestyle=style, linewidth=1.6, label=label)
ax.axhline(23034 / 1024, color=MUTED, linewidth=0.8, linestyle=":")
ax.text(1, 23034 / 1024 - 0.35, "L4 reported total, 22.5 GiB", color=MUTED, va="top", fontsize=7.5)
ax.set(xlabel="Seconds since both engines were ready", ylabel="GPU memory used (GiB)", ylim=(0, 24), xlim=(0, None))
ax.legend(frameon=False, loc="lower right", fontsize=7.5)
save(fig, "memory_trace")

# Figure: memory held against Qwen's return latency.
med_peak = trials(peak)
med_ret = trials(lambda r: summary(r / "return-qwen.json")["ttft_p50_ms"])
points = [
    ("baseline", statistics.median(med_peak["baseline"]), statistics.median(med_ret["baseline"]), "Baseline", (-8, -2)),
    ("mooncake", statistics.median(med_peak["mooncake"]), statistics.median(med_ret["mooncake"]), "Mooncake", (8, 2)),
    ("kvcached", statistics.median(med_peak["kvcached"]), statistics.median(med_ret["kvcached"]), "kvcached default: 16,000-token limit, 0.85 budget", (6, 10)),
    ("kvcached", peak(HOST2 / "targeted/cap200k/multi/kvcached"),
     summary(HOST2 / "targeted/cap200k/multi/kvcached/return-qwen.json")["ttft_p50_ms"], "kvcached: 200,000-token\nlimit, 0.85 budget", (8, 0)),
    ("kvcached", peak(HOST2 / "targeted/cap200k_util65_instrumented/multi/kvcached"),
     summary(HOST2 / "targeted/cap200k_util65_instrumented/multi/kvcached/return-qwen.json")["ttft_p50_ms"], "kvcached: 200,000-token\nlimit, 0.65 budget", (-8, -4)),
    ("hybrid", peak(HOST2 / "multi/hybrid"), summary(HOST2 / "multi/hybrid/return-qwen.json")["ttft_p50_ms"], "Both enabled, no adapter", (-8, -3)),
]
fig, ax = plt.subplots(figsize=(6.5, 3.0))
ax.grid(True, axis="both")
for key, x, y, text, off in points:
    ax.scatter(x / 1024, y, s=55, color=COLOR[key], edgecolor="white", linewidth=1.2, zorder=3)
    ax.annotate(text, (x / 1024, y), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                ha="left" if off[0] > 0 else "right", va="center")
ax.set(xlabel="Peak GPU memory in the two-model sequence (GiB)", ylabel="Qwen return TTFT p50 (ms)", xlim=(8, 23), ylim=(0, 300))
ax.text(8.2, 12, "Better: lower and further left", color=MUTED, fontsize=7.5)
save(fig, "tradeoff")

# Figure: first and second pass under a 1 GiB KV limit.
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), sharey=True)
for ax, (model, title) in zip(axes, [("llama", "Llama-3.2-1B"), ("qwen", "Qwen3.5-0.8B")]):
    starts, ends = [], []
    for m in MAIN:
        data = json.loads((HOST1 / f"pressure/{m}-{model}/reuse.json").read_text())
        y = [data["summary_round1"]["output_tokens_per_s"], data["summary"]["output_tokens_per_s"]]
        ax.plot([0, 1], y, color=COLOR[m], linewidth=2, marker="o", markersize=5)
        starts.append(y[0])
        ends.append((y[1], f"{LABEL[m]} {y[1]:.0f}"))
    # Keep the right-hand labels apart when two systems finish close together.
    last = -1e9
    for y in sorted(starts):
        pos = max(y, last + 13)
        ax.annotate(f"{y:.0f}", (0, pos), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5, color=MUTED)
        last = pos
    ends.sort()
    last = -1e9
    for y, text in ends:
        pos = max(y, last + 13)
        ax.annotate(text, (1, pos), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK, annotation_clip=False)
        last = pos
    ax.set_xticks([0, 1], ["Pass 1", "Pass 2"])
    ax.set_xlim(-0.3, 1.05)
    ax.set_title(title)
axes[0].set_ylabel("Output tokens/s")
axes[0].set_ylim(0, 260)
fig.subplots_adjust(wspace=0.55)
save(fig, "pressure")

# Figure: two-model trials, plus the single run with both systems enabled.
panels = [
    ("Joint concurrent throughput", "Output tokens/s", joint),
    ("Llama burst throughput", "Output tokens/s", lambda r: summary(r / "skewed-llama.json")["output_tokens_per_s"]),
    ("Qwen return TTFT p50", "ms", lambda r: summary(r / "return-qwen.json")["ttft_p50_ms"]),
]
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4))
for ax, (title, unit, fn) in zip(axes, panels):
    vals = trials(fn)
    keys = MAIN + ["hybrid"]
    for i, k in enumerate(keys):
        pts = vals[k] if k in vals else [fn(HOST2 / "multi/hybrid")]
        med = statistics.median(pts)
        ax.bar(i, med, width=0.72, color=COLOR[k], hatch="////" if k == "hybrid" else None, edgecolor="white", linewidth=1.5)
        if len(pts) > 1:
            ax.scatter([i] * len(pts), pts, s=7, color=INK, zorder=3)
        ax.text(i, med * 1.03 + 2, f"{med:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(4), ["Base.", "kvc.", "Moon.", "Both"], fontsize=7.5)
    ax.set_title(title, fontsize=8)
    ax.set_ylabel(unit)
    ax.margins(y=0.14)
    ax.grid(False, axis="x")
fig.tight_layout(w_pad=1.2)
save(fig, "two_model")

# Figure: retained prefixes after a burst and after matched controls.
runs = [
    ("No gap", HOST2 / "targeted/cap200k_util65_control/multi/kvcached", CONTROL),
    ("44 s idle", HOST2 / "targeted/cap200k_util65_idle44/multi/kvcached", CONTROL),
    ("44 s Llama\nburst", HOST2 / "targeted/cap200k_util65_instrumented/multi/kvcached", COLOR["kvcached"]),
]


def counter(path, name):
    return sum(float(l.rsplit(" ", 1)[1]) for l in Path(path).read_text().splitlines() if l.startswith(name))


def hits(run):
    return counter(run / "qwen_metrics_after_return.prom", "vllm:prefix_cache_hits_total") - counter(run / "qwen_metrics_after_skewed.prom", "vllm:prefix_cache_hits_total")


fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2))
for ax, (title, unit, fn, fmt) in zip(axes, [
    ("Qwen prefix-hit tokens on return", "Tokens", hits, "{:,.0f}"),
    ("Qwen return TTFT p50", "ms", lambda r: summary(r / "return-qwen.json")["ttft_p50_ms"], "{:.1f}"),
]):
    for i, (name, run, color) in enumerate(runs):
        v = fn(run)
        ax.bar(i, v, width=0.6, color=color, edgecolor="white", linewidth=1.5)
        ax.annotate(fmt.format(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(3), [r[0] for r in runs])
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.margins(y=0.16)
    ax.grid(False, axis="x")
fig.tight_layout(w_pad=2)
save(fig, "retention")

# Derived numbers quoted in the report.
print("Mooncake break-even (first host, pressure)")
for model in ("llama", "qwen"):
    base = json.loads((HOST1 / f"pressure/baseline-{model}/reuse.json").read_text())
    moon = json.loads((HOST1 / f"pressure/mooncake-{model}/reuse.json").read_text())
    extra = moon["summary_round1"]["wall_s"] - base["summary_round1"]["wall_s"]
    saved = base["summary"]["wall_s"] - moon["summary"]["wall_s"]
    print(f"  {model}: base {base['summary_round1']['wall_s']:.2f}/{base['summary']['wall_s']:.2f}s "
          f"moon {moon['summary_round1']['wall_s']:.2f}/{moon['summary']['wall_s']:.2f}s "
          f"extra {extra:.2f}s saved {saved:.2f}s repeats {extra / saved:.2f}")
print("Peaks", {m: statistics.median(v) for m, v in med_peak.items()}, med_peak)
for name, run, _ in runs:
    print(name, hits(run), peak(run))
print("budget MiB", 0.65 * 23034, 0.85 * 23034)
for name, run in [("kvc default", HOST2 / "multi/kvcached"), ("kvc 200k", HOST2 / "targeted/cap200k/multi/kvcached"), ("baseline", HOST2 / "multi/baseline")]:
    print(name, "final MiB", trace(run / "gpu_memory_mib.csv")[1][-1])
print("two-pass totals", {(m, k): round(json.loads((HOST1 / f"pressure/{m}-{k}/reuse.json").read_text())["summary_round1"]["wall_s"] + json.loads((HOST1 / f"pressure/{m}-{k}/reuse.json").read_text())["summary"]["wall_s"], 2) for m in MAIN for k in ("llama", "qwen")})
print("store MiB per hit", 2139095040 / 320 / 2**20, 3221225472 / 256 / 2**20)
