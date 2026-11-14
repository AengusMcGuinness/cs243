"""Trace statistics for Figures 1, 12 and 13, with explicit observation windows."""

import collections
import dataclasses
import hashlib
import json
import math
from pathlib import Path

from benchmarks.prism.workload import ROOT, read_trace


@dataclasses.dataclass
class Trace:
    identity: str
    events: list
    duration_s: float
    source_sha256: str
    original_production: bool = False
    start_epoch_s: float = 0

    def validate(self):
        if not math.isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError("Trace needs an observed exposure duration")
        if any(not math.isfinite(r["timestamp_s"]) or not 0 <= r["timestamp_s"] <= self.duration_s
               or not isinstance(r["model"], str) for r in self.events):
            raise ValueError("Invalid trace event")
        return self


def load_trace(path):
    path = Path(path)
    raw = path.read_bytes()
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    return Trace(meta["identity"], [json.loads(line) for line in raw.decode().splitlines()],
                 meta["duration_s"], hashlib.sha256(raw).hexdigest(),
                 meta.get("original_production", False), meta.get("start_epoch_s", 0)).validate()


def active_switches(trace, window_s=120):
    if window_s <= 0:
        raise ValueError("Activity window must be positive")
    boundaries = collections.defaultdict(collections.Counter)
    for row in trace.events:
        boundaries[row["timestamp_s"]][row["model"]] += 1
        end = row["timestamp_s"] + window_s
        if end <= trace.duration_s:
            boundaries[end][row["model"]] -= 1
    counts = collections.Counter()
    previous = None
    switches = []
    for instant, changes in sorted(boundaries.items()):
        counts.update(changes)
        current = frozenset(model for model, count in counts.items() if count > 0)
        if previous is not None and current != previous:
            switches.append(instant)
        previous = current
    hours = math.floor(trace.duration_s / 3600)
    full_hour_counts = [sum(hour * 3600 <= t < (hour + 1) * 3600 for t in switches)
                        for hour in range(hours)]
    return {"event_times_s": switches, "full_hour_counts": full_hour_counts,
            "active_window_s": window_s, "initial_activation_counted": False,
            "partial_final_hour_excluded": trace.duration_s % 3600 != 0}


def minute_counts(trace):
    import numpy as np
    n = math.floor(trace.duration_s / 60)
    counts = {model: np.zeros(n, dtype=int) for model in {r["model"] for r in trace.events}}
    for row in trace.events:
        index = int(row["timestamp_s"] // 60)
        if index < n:
            counts[row["model"]][index] += 1
    return counts


def analyze(trace):
    import numpy as np
    trace.validate()
    by_model = collections.defaultdict(list)
    for row in trace.events:
        by_model[row["model"]].append(row["timestamp_s"])
    idle, cvs, zero_mean = {}, {}, []
    for model, arrivals in by_model.items():
        arrivals.sort()
        count = sum(b - a > 10 for a, b in zip(arrivals, arrivals[1:]))
        idle[model] = {"observed_internal_gaps_gt10s": count, "per_hour": count * 3600 / trace.duration_s}
    for model, counts in minute_counts(trace).items():
        if len(counts) == 0 or counts.mean() == 0:
            zero_mean.append(model)
        else:
            cvs[model] = float(counts.std(ddof=0) / counts.mean())
    # Align full days to the trace's UTC epoch, excluding leading/trailing partial days.
    day_start = (-trace.start_epoch_s) % 86400
    full_days = math.floor((trace.duration_s - day_start) / 86400)
    correlations = []
    if full_days >= 2:
        n = full_days * 1440
        for model, arrivals in by_model.items():
            counts = np.zeros(n, dtype=int)
            for t in arrivals:
                index = int((t - day_start) // 60)
                if 0 <= t - day_start < full_days * 86400:
                    counts[index] += 1
            for day in range(full_days - 1):
                a = counts[day * 1440:(day + 1) * 1440]
                b = counts[(day + 1) * 1440:(day + 2) * 1440]
                if a.std() > 0 and b.std() > 0:
                    correlations.append({"model": model, "day": day, "pearson": float(np.corrcoef(a, b)[0, 1])})
    return {"identity": trace.identity, "source_sha256": trace.source_sha256,
            "original_production": trace.original_production, "duration_s": trace.duration_s,
            "requests": len(trace.events), "models": len(by_model), "active_sets": active_switches(trace),
            "idle_intervals": idle, "minute_rate_cv": cvs, "zero_mean_cv_excluded": zero_mean,
            "consecutive_day_correlations": correlations, "complete_days": max(0, full_days),
            "limitations": ["No extrapolated arrivals or repeated days", "Only observed internal idle gaps count",
                            "Incomplete minute/hour/day windows are excluded from corresponding statistics"]}


def save_figure(fig, output, stem):
    import matplotlib.pyplot as plt
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(Path(output) / f"{stem}.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_overview(trace, output, diagnostic=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    popularity = collections.Counter(r["model"] for r in trace.events)
    models = sorted(popularity, key=lambda m: -popularity[m])
    span = min(21600, trace.duration_s)
    bins = np.append(np.arange(0, span, 180), span)
    data = np.array([np.histogram([r["timestamp_s"] for r in trace.events if r["model"] == m], bins=bins)[0]
                     for m in models])
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [1.3, 1.3, 1]})
    labels = [m.replace("dummy-lora-7b-rank-8-", "rank ") for m in models]
    axes[0].pcolormesh(bins, np.arange(len(models)+1)-.5, data > 0, cmap="Blues", shading="flat")
    axes[0].invert_yaxis()
    axes[0].set(yticks=range(len(models)), yticklabels=labels, ylabel="Observed model IDs", xlabel="Time (s)")
    fine_bins = np.linspace(0, min(7200, span), max(2, math.ceil(min(7200, span)/60)+1))
    fine = np.array([np.histogram([r["timestamp_s"] for r in trace.events if r["model"] == m], bins=fine_bins)[0]
                     for m in models])
    denom = np.maximum(fine.max(axis=1, keepdims=True), 1)
    axes[1].imshow(fine/denom, aspect="auto", interpolation="none", cmap="YlGnBu",
                   extent=[0, fine_bins[-1], len(models)-.5, -.5], vmin=0, vmax=1)
    axes[1].set(yticks=range(len(models)), yticklabels=labels, xlabel="Time (s)", ylabel="Per-model normalized rate")
    detail = np.linspace(0, min(300, span), max(2, math.ceil(min(300, span)/5)+1))
    lines = [np.histogram([r["timestamp_s"] for r in trace.events if r["model"] == m], bins=detail)[0]
             for m in models[:2]]
    shared_max = max(1, max(int(v.max()) for v in lines))
    for model, counts in zip(models[:2], lines):
        axes[2].plot(detail[:-1], counts/shared_max, label=model.replace("dummy-lora-7b-rank-8-", "rank "))
    axes[2].set(xlabel="Time (s)", ylabel="Shared-normalized rate"); axes[2].legend()
    for ax in axes[:2]:
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(("BUNDLED-TRACE DIAGNOSTIC — " if diagnostic else "") + "Figure 1 layout\n" + trace.identity)
    fig.tight_layout()
    stem = "figure01-bundled-diagnostic" if diagnostic else "figure01"
    save_figure(fig, output, stem)
    return stem + ".svg"


def plot_distributions(traces, output, diagnostic=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    analyses = [analyze(trace) for trace in traces]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for item in analyses:
        for ax, values in zip(axes, ([v["per_hour"] for v in item["idle_intervals"].values()],
                                     list(item["minute_rate_cv"].values()))):
            values = sorted(values)
            if values:
                ax.plot(np.linspace(0, 1, len(values)), values, label=item["identity"])
    axes[0].set(xlabel="Model fraction", ylabel="Internal gaps >10s / observed hour")
    axes[1].set(xlabel="Model fraction", ylabel="CV of per-minute request counts")
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("Figure 13: " + ("bundled diagnostic, not the four production traces" if diagnostic else "Volatile requests"))
    fig.tight_layout()
    stem = "figure13-bundled-diagnostic" if diagnostic else "figure13"
    save_figure(fig, output, stem)
    if not diagnostic:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for panel, key in enumerate(("switches", "correlations")):
            position = 0
            for item in analyses:
                values = (item["active_sets"]["full_hour_counts"] if key == "switches" else
                          [r["pearson"] for r in item["consecutive_day_correlations"]])
                if not values:
                    continue
                position += 1
                if len(values) > 1 and min(values) != max(values):
                    axes[panel].violinplot(values, positions=[position], showmeans=True)
                else:
                    axes[panel].scatter([position]*len(values), values)
                axes[panel].text(position, min(values), item["identity"], fontsize=7, rotation=25, va="top")
            if position == 0:
                axes[panel].text(.5, .5, "Insufficient complete observation windows", ha="center",
                                 transform=axes[panel].transAxes)
        axes[0].set_ylabel("Active-set switches / complete hour")
        axes[1].set_ylabel("Consecutive-day Pearson correlation")
        fig.tight_layout(); save_figure(fig, output, "figure12")
    return stem + ".svg", analyses


def bundled_diagnostics(output):
    rows, digest = read_trace(ROOT / "prism/benchmark/multi-model/real_trace.pkl")
    trace = Trace("unidentified upstream bundle (600 seconds)",
                  [{"timestamp_s": r.req_time, "model": r.adapter_dir} for r in rows], 600, digest)
    figure1 = plot_overview(trace, output, diagnostic=True)
    figure13, analyses = plot_distributions([trace], output, diagnostic=True)
    (Path(output) / "bundled-trace-statistics.json").write_text(json.dumps(analyses, indent=2) + "\n")
    return {1: figure1, 13: figure13}
