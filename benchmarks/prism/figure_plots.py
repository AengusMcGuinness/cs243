"""Measured-data plot layouts for Prism Figures 2, 5–11, 14 and 15."""

import collections
import json
import math
from pathlib import Path

from benchmarks.prism.metrics import summarize


def required_gpus(measurements, grid, target=.99):
    """Report bounds without treating absent/infeasible runs as measured SLO failures."""
    grid = sorted(set(grid))
    if not grid or any(k not in grid for k in measurements):
        raise ValueError("GPU measurements must lie on the configured nonempty grid")
    met = [g for g, value in measurements.items() if value is not None and value >= target]
    if met:
        best = min(met)
        exact = all(g in measurements and measurements[g] is not None for g in grid if g < best)
        return {"status": "measured_minimum" if exact else "upper_bound", "gpus": best}
    if all(g in measurements and measurements[g] is not None for g in grid):
        return {"status": "right_censored", "gpus": max(grid), "label": f">{max(grid)}"}
    return {"status": "unknown", "gpus": None, "label": "not measured"}


def layouts(number):
    if number == 2:
        return (3, 2), [(f"{method}-{metric}", "Time (s)", ylabel)
                         for metric, ylabel in (("throughput", "Token throughput (tokens/s)"),
                                                 ("memory", "Physical memory fraction"),
                                                 ("violations", "Cumulative SLO violations"))
                         for method in ("time", "space")]
    if number == 5:
        return (3, 4), [(f"{axis}-{trace}-{metric}",
                         {"rate": "Rate scale", "slo": "SLO scale", "gpu": "L4 GPUs"}[axis],
                         f"{metric.upper()} SLO attainment")
                        for axis in ("rate", "slo", "gpu") for trace in ("hyperbolic", "arena-chat")
                        for metric in ("ttft", "tpot")]
    if number == 6:
        return (3, 1), [(p, "Time (s)", y) for p, y in (("rates", "Shared-normalized request rate"),
                               ("kv", "KV bytes / common budget"), ("throughput", "Tokens/s / common reference"))]
    if number == 7:
        return (1, 3), [("attainment", "Rate scale", "SLO attainment"),
                        ("memory-on", "Time (s)", "Available KV at arrival (GiB)"),
                        ("memory-off", "Time (s)", "Available KV at arrival (GiB)")]
    if number == 8:
        return (1, 2), [("attainment", "Model 2 TTFT SLO scale (Model 1 = 8)", "TTFT attainment"),
                        ("queues", "Time (s)", "Waiting requests")]
    if number == 9:
        return (2, 2), [("ttft", "L4 GPUs", "TTFT attainment"), ("tpot", "L4 GPUs", "TPOT attainment"),
                        ("cost-ttft", "TTFT SLO scale", "GPUs for 99% attainment"),
                        ("cost-tpot", "TPOT SLO scale", "GPUs for 99% attainment")]
    if number == 10:
        return (1, 1), [("activation", "Model parameters (billions)", "Activation latency (s)")]
    if number == 11:
        return (1, 2), [("company-a", "Observed time (s)", "Token throughput / GPU (tokens/s)"),
                        ("company-b", "Observed time (s)", "Revenue / GPU (USD)")]
    if number == 14:
        return (1, 2), [("ttft", "Aggregate request rate (req/s)", "Mean TTFT (ms)"),
                        ("tpot", "Aggregate request rate (req/s)", "Mean TPOT (ms)")]
    if number == 15:
        return (1, 2), [("idle", "Idle threshold (s)", "Mean TTFT (ms)"),
                        ("window", "Monitoring window (s)", "Mean TTFT (ms)")]
    raise ValueError(f"No measured-data layout for figure {number}")


def render(number, records, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shape, panels = layouts(number)
    supported = {p[0] for p in panels}
    selected = [r for r in records if r.get("figure") == number]
    if not selected:
        return None
    for row in selected:
        if row["panel"] not in supported or row.get("origin") != "measured":
            raise ValueError("Measured plots require an identified measured source and supported panel")
        if not all(isinstance(row[k], (float, int)) and math.isfinite(row[k]) for k in ("x", "y")):
            raise ValueError("Non-finite plot data")
        if not row.get("source_file") or not Path(row["source_file"]).is_file():
            raise ValueError("Missing measurement provenance")
    if number == 10:
        # Separate the broader fresh-start interval instead of implying that
        # server startup/warmup and CPU-to-GPU activation are identical scopes.
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for ax, fresh in zip(axes, (True, False)):
            groups = collections.defaultdict(lambda: collections.defaultdict(list))
            for row in selected:
                if ('Fresh engine' in row['series']) == fresh:
                    groups[row['series']][row['x']].append(row['y'])
            for index, (series, points) in enumerate(groups.items()):
                x = sorted(points)
                mean = [sum(points[n])/len(points[n]) for n in x]
                errors = [[v-min(points[n]) for n,v in zip(x,mean)],
                          [max(points[n])-v for n,v in zip(x,mean)]]
                positions = [i+(index-(len(groups)-1)/2)*.28 for i in range(len(x))]
                bars = ax.barh(positions, mean, height=.25, xerr=errors, capsize=3,
                               label=series, color=('#4c78a8' if fresh else ('#f58518','#54a24b')[index]))
                ax.bar_label(bars, labels=[f'{v:.3f}s' for v in mean], padding=5, fontsize=8)
                ax.set(yticks=range(len(x)), yticklabels=[f'{n}B' for n in x])
            ax.set(xlabel='Elapsed time (s)', title='Fresh server + engine + warmup' if fresh else 'Acknowledged reusable-engine activation')
            ax.set_xlim(0,ax.get_xlim()[1]*1.22)
            ax.grid(axis='x',alpha=.2)
            if not fresh:ax.legend(fontsize=8,loc='lower right')
        sizes = ', '.join(f'{size:g}B' for size in sorted({r['x'] for r in selected}))
        gpu_counts = ', '.join(str(n) for n in sorted({r.get('gpu_host_count', 4) for r in selected}))
        fig.suptitle(f'Figure 10 adaptation — {gpu_counts} visible L4 GPU(s); {sizes} models')
        fig.text(.5,.01,'Different timing scopes; no fresh-start/loading-only speedup claim. Bars: mean; whiskers: observed min–max; repeat counts are retained in the audit.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.05,1,.96))
        stem = Path(output) / 'figure10-measured'
        for ext in ('svg','pdf','png'):fig.savefig(stem.with_suffix('.'+ext),dpi=170,bbox_inches='tight')
        plt.close(fig)
        return stem.name+'.svg'
    if number == 7:
        fig = plt.figure(figsize=(10, 4))
        grid = fig.add_gridspec(2, 2)
        axes_list = [fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
    else:
        fig, axes = plt.subplots(*shape, figsize=(4.2*shape[1], 2.9*shape[0]), squeeze=False)
        axes_list = list(axes.flat)
    palette = ["#2ca02c", "#9467bd", "#ff7f0e", "#1f77b4", "#d62728"]
    for ax, (panel, xlabel, ylabel) in zip(axes_list, panels):
        groups = collections.defaultdict(lambda: collections.defaultdict(list))
        for row in selected:
            if row["panel"] == panel:
                groups[row["series"]][row["x"]].append(row["y"])
        for index, (series, points) in enumerate(groups.items()):
            x = sorted(points)
            y = [sum(points[n])/len(points[n]) for n in x]
            color = "#9467bd" if "Static" in series else palette[index % len(palette)]
            dashed = "off" in series or "Static" in series
            if number == 10:
                offset = (index - (len(groups)-1)/2) * .22
                ax.barh([v+offset for v in x], y, height=.2, label=series, color=color)
                ax.set(xlabel=ylabel, ylabel=xlabel, yticks=x, yticklabels=[f"{v}B" for v in x])
            else:
                ax.plot(x, y, marker="o", markersize=3, label=series, color=color, linestyle="--" if dashed else "-")
        if number != 10:
            ax.set(xlabel=xlabel, ylabel=ylabel, title=panel)
        if "attainment" in ylabel.lower():
            ax.set_ylim(0, 1.02); ax.axhline(.99, color="gray", linestyle=":", linewidth=.8)
        if not groups:
            ax.text(.5, .5, "Not measured", ha="center", transform=ax.transAxes)
        else:
            ax.legend(fontsize=7)
        ax.grid(alpha=.2)
        if number == 6:
            ax.axvline(20, color="gray", linestyle="--", linewidth=.8)
    fig.suptitle(f"Figure {number} layout — measured L4 adaptation; fixed authors' SLOs")
    fig.tight_layout()
    stem = Path(output) / f"figure{number:02d}-measured"
    for ext in ("svg", "pdf", "png"):
        fig.savefig(stem.with_suffix('.'+ext), dpi=170, bbox_inches="tight")
    plt.close(fig)
    return stem.name + ".svg"


def export_cases(root):
    """Convert completed, auditable native cases to figure rows; never import paper curves."""
    from benchmarks.prism.report import collect, comparisons
    try:
        cases = collect(root)
    except ValueError as exc:
        if "No completed GPU runs" in str(exc):
            return []
        raise
    checks = comparisons(cases)
    validated = {c[key] for c in checks if c["passed"] for key in ("baseline", "candidate")}
    failed = {c[key] for c in checks if not c["passed"] for key in ("baseline", "candidate")}
    output = []
    for item in cases:
        case, requests = item["case"], item["requests"]
        number = case.get("figure")
        if not number:
            continue
        if case["name"] not in validated or case["name"] in failed:
            raise ValueError(f"Figure export requires a matched output-parity check: {case['name']}")
        path = next(p.parent for p in Path(root).rglob("case.json") if json.loads(p.read_text()) == case)
        slos = json.loads((path / "effective-slos.json").read_text())
        if slos.get("_metadata", {}).get("kind") != "authors_reference_absolute":
            raise ValueError("Figure export refuses L4-calibrated targets in the primary comparison")
        summary = summarize(requests, slos, offered_duration=item["plan"]["duration_s"])
        series = {"static": "Static equal partitions (proxy)", "elastic": "Elastic, fixed placement",
                  "local": "Native local scheduler", "prism": "Prism public artifact"}[case["mode"]]
        def add(panel, x, y, label=series):
            if y is not None:
                output.append({"figure": number, "panel": panel, "x": x, "y": y, "series": label,
                               "origin": "measured", "source_file": str((path / "requests.jsonl").resolve()),
                               "case": case["name"], "repeat": case["repeat"],
                               "slo_source": slos["_metadata"], "method_fidelity": "public artifact / scaled proxy"})
        if number == 5:
            axis = case["panel"]
            for metric in ("ttft", "tpot"):
                if axis.startswith("slo-") and axis != "slo-"+metric:
                    continue
                kind = axis.split("-")[0]
                x = case["replication"] if kind == "rate" else case["gpus"] if kind == "gpu" else case[metric+"_scale"]
                add(f"{kind}-{case['workload']}-{metric}", x, summary[metric+"_attainment"])
        elif number == 6:
            normalization_path = Path(root) / "normalization.json"
            if not normalization_path.exists():
                raise ValueError("Figure 6 needs an explicit common normalization.json; per-curve maxima are forbidden")
            normalization = json.loads(normalization_path.read_text())
            for key in ("kv_budget_bytes", "token_tput_reference_per_s"):
                if not isinstance(normalization.get(key), (int, float)) or normalization[key] <= 0:
                    raise ValueError("Invalid common Figure 6 normalization")
            if not normalization.get("measurement_basis"):
                raise ValueError("Figure 6 normalization needs a recorded measurement basis")
            plans = [json.loads(line) for line in (path / "plan.jsonl").read_text().splitlines()]
            duration = item["plan"]["duration_s"]
            rates = collections.Counter((r["model"], int(r["offset_s"]//2)) for r in plans)
            shared_max = max(rates.values())
            for (model, bucket), count in sorted(rates.items()):
                add("rates", bucket*2, count/shared_max, model)
            epoch_path = path / "requests.replay.json"
            epoch = json.loads(epoch_path.read_text())
            tokens = collections.Counter()
            for row in requests:
                if not row.get("ok"):
                    continue
                decode = row.get("server_decode_timestamps", [])
                if len(decode) != row["output_tokens"]-1:
                    raise ValueError("Figure 6 throughput requires complete per-token native timestamps")
                instants = [row["server_timing"]["prefill_finish_timestamp"], *decode]
                tokens.update(int((t-epoch["wall_epoch_s"])//2) for t in instants if 0 <= t-epoch["wall_epoch_s"] < duration)
            for bucket in range(math.ceil(duration/2)):
                width = min(2, duration-bucket*2)
                add("throughput", bucket*2, tokens[bucket]/width/normalization["token_tput_reference_per_s"])
            event_path = path / "events.jsonl"
            if event_path.exists():
                states = {}
                for line in event_path.read_text().splitlines():
                    event = json.loads(line)
                    x = event["monotonic_s"] - epoch["monotonic_epoch_s"]
                    if event["kind"] != "engine_queue" or not 0 <= x <= duration:
                        continue
                    if event["live_token_counter_valid"] is not True:
                        raise ValueError("Invalid live-token accounting; Figure 6 memory curve withheld")
                    states[event["model"]] = event["used_kv_bytes"]
                    if len(states) == case["models"]:
                        add("kv", x, sum(states.values())/normalization["kv_budget_bytes"])
        elif number == 7:
            label = "global on" if case["global_scheduler"] else "global off"
            for metric in ("ttft", "tpot"):
                add("attainment", case["replication"], summary[metric+"_attainment"], metric.upper()+" / "+label)
            event_path, epoch_path = path / "events.jsonl", path / "requests.replay.json"
            if event_path.exists() and epoch_path.exists():
                epoch = json.loads(epoch_path.read_text())["monotonic_epoch_s"]
                for line in event_path.read_text().splitlines():
                    event = json.loads(line)
                    x = event["monotonic_s"] - epoch
                    if event["kind"] == "gpu_arrival" and 0 <= x <= item["plan"]["duration_s"]:
                        add("memory-on" if case["global_scheduler"] else "memory-off", x,
                            event["available_kv_bytes"]/(1<<30), f"GPU {event['gpu']}")
        elif number == 8:
            for model in ("model_1", "model_2"):
                subset = [r for r in requests if r["model"] == model]
                sub = summarize(subset, slos)
                add("attainment", case["ttft_scale"], sub["ttft_attainment"], series+" / "+model)
            event_path, epoch_path = path / "events.jsonl", path / "requests.replay.json"
            if event_path.exists() and epoch_path.exists() and case["ttft_scale"] == 1:
                epoch = json.loads(epoch_path.read_text())["monotonic_epoch_s"]
                # Separate queue layers explicitly; never add samples from different timestamps.
                for line in event_path.read_text().splitlines():
                    row = json.loads(line)
                    x = row["monotonic_s"] - epoch
                    if x < 0 or x > item["plan"]["duration_s"]:
                        continue
                    if row["kind"] == "engine_queue":
                        add("queues", x, row["waiting"], series+" / engine / "+str(row["model"]))
                    elif row["kind"] == "gpu_queue":
                        for model, count in row["local_waiting"].items():
                            add("queues", x, count, series+" / local / "+model)
        elif number == 14:
            for metric in ("ttft", "tpot"):
                value = summary["mean_"+metric+"_s"]
                add(metric, case["request_rate"], value*1000 if value is not None else None)
        elif number == 15:
            key = "idle_threshold_s" if case["panel"] == "idle" else "history_window_s"
            value = summary["mean_ttft_s"]
            add(case["panel"], case[key], value*1000 if value is not None else None, case["workload"])
        # Figure 6 requires a common measured normalization budget, not an inferred maximum.
        # Figures 2/9/10/11 consume explicit measured records via their dedicated adapters.
    return output
