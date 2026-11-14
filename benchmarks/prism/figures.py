"""Inventory all fifteen Prism figures, their inputs, and executable adaptations."""

import argparse
import html
import json
from pathlib import Path

from benchmarks.prism.workload import ROOT

PAPER_SHA256 = "c49dbf2101f5f6bef7e0cc0d98e02cd1ef508f009d9593881c7befea5c281fca"


def catalog():
    figures = [
        dict(id=1, page=4, title="Model-request dynamics", kind="trace", layout=[3, 1],
             panels=["active model groups (180-second bins)", "per-model normalized request rate", "two-model shared-normalization detail"],
             inputs=["Novita timestamp/model trace: 6-hour overview, 2-hour zoom, 5-minute detail"],
             notes=["Caption clock ranges and stated durations disagree; actual trace window must be recorded"]),
        dict(id=2, page=5, title="Pure time sharing vs. pure space sharing", kind="gpu", layout=[3, 2],
             panels=["throughput by model", "weights and KV memory", "SLO violations"],
             inputs=["Figure 1(c) trace", "QLM time-sharing baseline", "static partition baseline", "per-model memory and token events"],
             notes=["QLM is an explicitly labelled common-backend port; elastic sharing is not relabelled as time sharing"]),
        dict(id=3, page=6, title="Prism architecture", kind="diagram", layout=[1, 1],
             panels=["frontend, GPU groups, balloon driver, local arbitration, global placement"], inputs=[], notes=[]),
        dict(id=4, page=7, title="GPU memory ballooning", kind="diagram", layout=[1, 1],
             panels=["per-model virtual reservations mapped onto shared physical pages"], inputs=[], notes=[]),
        dict(id=5, page=12, title="End-to-end SLO attainment", kind="gpu", layout=[3, 4],
             panels=["rate: TTFT/TPOT × Hyperbolic/Arena-Chat", "SLO: TTFT/TPOT × Hyperbolic/Arena-Chat",
                     "GPU count: TTFT/TPOT × Hyperbolic/Arena-Chat"],
             inputs=["Hyperbolic and Arena-Chat traces", "8-model and 18-model catalogs", "five published serving methods"],
             grids={"hyperbolic_rate": list(range(4, 33, 4)), "arena_chat_rate": list(range(6, 21, 2)),
                    "hyperbolic_ttft_scale_ticks": list(range(5, 41, 5)),
                    "hyperbolic_tpot_scale_ticks": [10, 14, 18, 22, 26, 30],
                    "arena_chat_ttft_scale_ticks": list(range(2, 17, 2)),
                    "arena_chat_tpot_scale_ticks": [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5],
                    "paper_gpu_axis": [4, 5, 6, 7, 8], "l4_gpu_axis": [1, 2, 3, 4]},
             notes=["The paper's GPU-supply row uses 18 models; this L4 adaptation uses eight configured models in every row",
                    "Tick labels were read from the PDF; unpublished sampled points/fixed settings are not inferred as exact",
                    "Reference CLI default 5 is an explicit fallback for unreported fixed scales"]),
        dict(id=6, page=12, title="Cross-model memory sharing", kind="gpu", layout=[3, 1],
             panels=["normalized request rate", "normalized total KV size", "normalized aggregate token throughput"],
             inputs=["exact Arena-Chat two-model segment", "static and on-demand memory runs", "fixed normalization denominators"],
             grids={"duration_s": 60, "phase_marker_s": 20},
             notes=["Normalization must use one recorded denominator for both methods; never normalize each curve to its own maximum"]),
        dict(id=7, page=13, title="Global placement ablation", kind="gpu", layout=[1, 2],
             panels=["TTFT/TPOT attainment vs. rate", "available memory per arriving request on each GPU"],
             inputs=["Arena-Chat eight-model trace", "two GPUs", "identical worker pools and initial placements with/without controller"],
             grids={"rate_scale": [6, 8, 10, 12, 14, 16, 18, 20], "time_axis_s": [0, 1200]},
             notes=["Available-KV-at-arrival telemetry is a proxy for the paper's per-request headroom statistic",
                    "Paper-v3 KVPR is implemented in the adapter; the migration threshold and smaller-model mapping are declared adaptations"]),
        dict(id=8, page=13, title="GPU-local request arbitration", kind="gpu", layout=[1, 2],
             panels=["per-model TTFT attainment", "per-model waiting queue length"],
             inputs=["exact two-model priority trace", "native engine and local queue telemetry"],
             grids={"model1_ttft_scale": 8, "model2_ttft_scale": [1, 2, 3, 4, 5], "queue_time_axis_s": [0, 32]},
             notes=["Only Model 2's TTFT scale changes; Model 1 stays at 8",
                    "TPOT is not swept; the primary adapter uses Algorithm 2 admission with one accepted request per model per tick and a late-work fallback",
                    "Full accepted-set dispatch was measured separately; it does not replace these primary curves"]),
        dict(id=9, page=13, title="Large-scale SLO attainment and GPU savings", kind="gpu", layout=[2, 2],
             panels=["TTFT/TPOT vs. GPU count", "GPUs needed for 99% TTFT/TPOT attainment"],
             inputs=["58-model catalog and exact per-model SLOs", "large-scale traces", "five published methods"],
             grids={"paper_gpu_axis": list(range(16, 33, 2)), "l4_proxy_gpu_axis": [1, 2, 3, 4],
                    "ttft_scales": [1, 5, 15, 30, 52, 80], "tpot_scales": [2, 2.5, 3, 3.5, 4]},
             notes=["Four L4s cannot reproduce the 16–32 H100 axis; 18-slot resource-limited diagnostics are separate",
                    "Unmet targets are right-censored as >4 only after measuring all configured GPU counts; missing runs are unknown"]),
        dict(id=10, page=13, title="Model activation latency", kind="activation", layout=[1, 1],
             panels=["naive loading, pre-initialized engine, parallel loading"],
             inputs=["pageable CPU weights", "native lifecycle activation measurements"],
             grids={"paper_model_billions": [1, 3, 8, 14, 70], "available_l4_model_billions": [1, 3]},
             notes=["70B uses TP=8 in the paper and exceeds the four-L4 topology",
                    "HTTP lifecycle timings must be labeled separately from direct CPU-to-GPU load-only timings"]),
        dict(id=11, page=14, title="Production throughput and revenue", kind="production", layout=[1, 2],
             panels=["Company A throughput before/after", "Company B revenue per GPU before/after"],
             inputs=["private paired shadow replay records", "per-model input/output token prices", "GPU counts"],
             notes=["No synthetic revenue or published speedup multiplier may stand in for a measured replay"]),
        dict(id=12, page=19, title="Request pattern shifts", kind="trace", layout=[1, 2],
             panels=["active-set switches per hour", "consecutive-day request-rate Pearson correlation"],
             inputs=["Novita, Hyperbolic, Arena-Battle and Arena-Chat raw timestamp/model traces"],
             grids={"active_window_s": 120, "correlation_bin_s": 60},
             notes=["Process simultaneous expiry/arrival events together; exclude incomplete days from correlation"]),
        dict(id=13, page=19, title="Volatile requests", kind="trace", layout=[1, 2],
             panels=["idle intervals >10s per model per hour", "CV of per-minute request counts"],
             inputs=["four raw production traces with observed exposure durations"],
             grids={"idle_threshold_s": 10, "rate_bin_s": 60},
             notes=["Use per-minute counts including zero bins; count only observed internal gaps, not censored boundaries"]),
        dict(id=14, page=20, title="Constant-rate memory overhead", kind="gpu", layout=[1, 2],
             panels=["mean TTFT (ms)", "mean TPOT (ms)"],
             inputs=["two Llama-3.2-3B instances", "constant aggregate rate", "static and elastic allocation"],
             grids={"request_rates": list(range(4, 33, 4))},
             notes=["Paper uses A100-40G; L4 substitution is explicit", "Prompt/output lengths are unreported; 128/128 is a diagnostic choice"]),
        dict(id=15, page=20, title="Scheduler parameter sensitivity", kind="gpu", layout=[1, 2],
             panels=["mean TTFT vs. idle threshold", "mean TTFT vs. monitoring window"],
             inputs=["Hyperbolic/Arena-Chat traces", "native global scheduler parameters"],
             grids={"idle_threshold_s": [20, 30, 40, 45, 60, 90, 120],
                    "history_window_s": [10, 20, 30, 45, 60, 90, 120]},
             notes=["Default idle threshold 45s and history window 60s follow paper text",
                    "The L4 sweep uses observed admitted-input plus generated-decode rates in the paper's KVPR formula"]),
    ]
    return {"paper": "https://arxiv.org/abs/2505.04021v3", "local_pdf_sha256": PAPER_SHA256,
            "primary_slo_policy": "authors' absolute numeric tables; independent metric/model scales; no L4 recalibration",
            "figures": figures}


def experiment_cases():
    """Native runnable adaptations; original-trace cases remain blocked without their files."""
    cases = []
    def add(figure, panel, mode, x, *, trace="bundled", models=8, gpus=2, **kwargs):
        cases.append(dict(name=f"fig{figure:02d}-{panel}-{trace}-{mode}-{x}", mode=mode, models=models,
                          gpus=gpus, figure=figure, panel=panel, workload=trace, **kwargs))
    spec = catalog()["figures"]
    for trace in ("hyperbolic", "arena-chat"):
        grid = spec[4]["grids"]
        for mode in ("static", "prism"):
            for n in grid["hyperbolic_rate" if trace == "hyperbolic" else "arena_chat_rate"]:
                add(5, "rate", mode, n, trace=trace, replication=n)
            for metric in ("ttft", "tpot"):
                key = ("hyperbolic_" if trace == "hyperbolic" else "arena_chat_") + metric + "_scale_ticks"
                for n in grid[key]:
                    add(5, f"slo-{metric}", mode, n, trace=trace, **{f"{metric}_scale": n})
            for n in grid["l4_gpu_axis"]:
                add(5, "gpu", mode, n, trace=trace, models=18, gpus=n)
    for mode in ("static", "elastic"):
        add(6, "memory", mode, 1, trace="arena-chat", models=2, gpus=1, duration_s=60)
    for enabled in (False, True):
        for n in spec[6]["grids"]["rate_scale"]:
            add(7, "global-on" if enabled else "global-off", "prism", n, trace="arena-chat",
                replication=n, global_scheduler=enabled, all_resident=True, duration_s=1200)
    for mode in ("elastic", "local"):
        for n in spec[7]["grids"]["model2_ttft_scale"]:
            add(8, "arbitration", mode, n, trace="arena-chat", models=2, gpus=1,
                ttft_scale=n, per_model_scales={"model_1": {"ttft": 8}}, duration_s=32)
    # The 58-slot reference SLOs are absent; do not manufacture a reference Figure 9 case.
    for mode in ("static", "elastic"):
        for n in spec[13]["grids"]["request_rates"]:
            add(14, "constant", mode, n, trace="constant", models=2, gpus=1, request_rate=n)
    for trace in ("hyperbolic", "arena-chat"):
        for param in ("idle_threshold_s", "history_window_s"):
            for n in spec[14]["grids"][param]:
                add(15, "idle" if param == "idle_threshold_s" else "window", "prism", n,
                    trace=trace, **{param: n})
    return cases


def build(output, data_root=None, trace_paths=(), measurement_paths=(), gallery_only=False):
    from benchmarks.prism.schematics import draw_schematics
    from benchmarks.prism.trace_figures import bundled_diagnostics
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if gallery_only:
        diagnostics={n:f'figure{n:02d}-bundled-diagnostic.svg' for n in (1,13)
                     if (output/f'figure{n:02d}-bundled-diagnostic.svg').exists()}
    else:
        draw_schematics(output)
        diagnostics = bundled_diagnostics(output)
    if trace_paths:
        from benchmarks.prism.trace_figures import load_trace, plot_overview, plot_distributions
        traces = [load_trace(p) for p in trace_paths]
        if not all(t.original_production for t in traces):
            raise ValueError("External production-trace figures require explicit original_production provenance")
        novita = next((t for t in traces if t.identity.lower() == "novita"), None)
        if novita is not None:
            diagnostics[1] = plot_overview(novita, output)
        plot_distributions(traces, output)
        diagnostics.update({12: "figure12.svg", 13: "figure13.svg"})
    measured = []
    if data_root is not None:
        from benchmarks.prism.figure_plots import export_cases
        measured.extend(export_cases(data_root))
    for path in measurement_paths:
        measured.extend(json.loads(line) for line in Path(path).read_text().splitlines())
    from benchmarks.prism.figure_plots import render
    rendered = {n: render(n, measured, output) for n in (2, 5, 6, 7, 8, 9, 10, 11, 14, 15)}
    manifest = catalog()
    cards = []
    for figure in manifest["figures"]:
        n = figure["id"]
        base = f"figure{n:02d}"
        if n in (3, 4):
            figure.update(status="redrawn_schematic", output=f"{base}.svg")
        elif n in rendered and rendered[n]:
            figure.update(status="measured_adaptation_partial", output=rendered[n],
                          unmet=["Check missing panels/methods and source-vs-paper fidelity before claiming reproduction"])
        elif (output/f'l4-figure{n:02d}-diagnostic.png').exists() and (output/'l4-diagnostic-audit.json').exists():
            figure.update(status='measured_L4_diagnostic_not_full_reproduction',
                          output=f'l4-figure{n:02d}-diagnostic.png',
                          audit='l4-diagnostic-audit.json',
                          unmet=['Concurrent BF16 output parity and exact paper workload equivalence are not established',
                                 'Single repetitions; baseline ports and reduced axes are explicitly documented'])
        elif n==10 and (output/'figure10-measured.svg').exists() and (output/'l4-activation-measurements.json').exists():
            figure.update(status='measured_activation_adaptation_partial',output='figure10-measured.svg',
                          audit='l4-activation-measurements.json',
                          unmet=['Only the architectures and repeat counts recorded in the audit; fresh-engine warmup and reuse RPC timings have different scopes'])
        elif n==12 and (output/'figure12-public-vote-proxy.png').exists() and (output/'public-arena-vote-audit.json').exists():
            figure.update(status='public_vote_timestamp_proxy_not_request_trace',
                          output='figure12-public-vote-proxy.png',audit='public-arena-vote-audit.json',
                          unmet=['Filtered votes are not request arrivals or complete service exposure',
                                 'Dataset revision and window are not the PRISM evaluation traces'])
        elif n in diagnostics:
            bundled = "bundled-diagnostic" in diagnostics[n]
            figure.update(status="bundled_trace_diagnostic_only" if bundled else "production_trace_analysis_partial",
                          output=diagnostics[n], unmet=["Original production trace identities/durations are unavailable"] if bundled
                          else ["Paper's exact sampled windows and complete trace set require verification"])
        else:
            figure.update(status="blocked_missing_measurements", unmet=figure["inputs"])
        preview = (f'<img src="{html.escape(figure["output"])}" alt="Figure {n}">'
                   if "output" in figure else '<p class="missing">No measured data available</p>')
        if n in (14,15) and (output/f'l4-figure{n:02d}-coverage-diagnostic.png').exists():
            preview += ('<p>Latency means include successful requests only; check completion coverage below.</p>'
                        f'<img src="l4-figure{n:02d}-coverage-diagnostic.png" alt="Completion coverage">'
                        '<p><a href="l4-completion-summary.csv">All-case completion and latency table</a></p>')
        if n==7 and (output/'l4-global-ablation.json').exists():
            preview+='<p><a href="l4-global-ablation.json">Matched placement audit and memory-per-request samples</a></p>'
        if n==15 and (output/'l4-figure15-migration-diagnostic.png').exists():
            preview+=('<p>Additional migration-threshold diagnostic, not a panel from the paper:</p>'
                      '<img src="l4-figure15-migration-diagnostic.png" alt="Additional migration sensitivity">')
        if n==5 and (output/'l4-matched-comparisons.json').exists():
            preview+='<p><a href="l4-matched-comparisons.json">Every matched baseline comparison, including losses and parity limits</a></p>'
            preview+='<p>Identical default settings across panels may share one trial; the audit records each reuse, and comparison counts do not count it again.</p>'
        cards.append(f'<article id="figure-{n}"><h2>Figure {n}: {html.escape(figure["title"])}</h2>'
                     f'<p class="status">{html.escape(figure["status"])}</p>{preview}'+
                     (f'<p><a href="{figure["audit"]}">Measurement audit and limitations</a></p>' if figure.get('audit') else '')+
                     '<ul>' + ''.join(f'<li>{html.escape(note)}</li>' for note in figure.get("notes", [])+figure.get('unmet',[])) + '</ul></article>')
    # These raw observations are deliberately outside the paper-figure gate.
    diagnostic_cards = []
    for stem, title in (("l4-smoke-memory", "Measured L4 smoke memory"),
                        ("l4-original-slo-diagnostic", "Observed original-reference SLOs"),
                        ("l4-controlled-slo-diagnostic", "Observed controlled-pressure SLOs")):
        if (output / f"{stem}.png").exists() and (output / f"{stem}.json").exists():
            diagnostic_cards.append(
                f'<article><h2>{title}</h2><p class="status">Raw diagnostic; '
                'exact loaded-output parity is not established. Not a paper-figure reproduction.</p>'
                f'<img src="{stem}.png" alt="{title}"><p><a href="{stem}.json">'
                'Measurement provenance and limitations</a></p></article>')
    manifest["raw_gpu_diagnostics"] = [p.name for p in output.glob("l4-*.json")]
    if (output/'l4-accepted-set-followup.png').exists():
        cards.append('<article><h2>Exploratory full accepted-set dispatch</h2>'
                     '<p class="status">Separate Algorithm 2 follow-up; primary curves remain unchanged.</p>'
                     '<p>The full accepted set improved the adapter at eightfold load, but static serving '
                     'and MuxServe still achieved higher scores. Single trials and differing concurrent '
                     'BF16 outputs limit this comparison.</p>'
                     '<img src="l4-accepted-set-followup.png" alt="Full accepted-set dispatch follow-up">'
                     '<p><a href="l4-accepted-set-followup.json">Matched inputs, metrics and provenance</a></p></article>')
    if (output/'l4-native-limit-followup.png').exists():
        cards.append('<article><h2>Exploratory native concurrency limits</h2>'
                     '<p class="status">Separate static/PRISM pair; primary curves remain unchanged.</p>'
                     '<p>The backend uses its capacity-derived batch limit. The client limit exceeds '
                     'all offered requests; the 120-second intended-arrival timeout remains. '
                     'Both limits change, so their individual effects are not isolated.</p>'
                     '<img src="l4-native-limit-followup.png" alt="Native concurrency-limit comparison">'
                     '<p><a href="l4-native-limit-followup.json">Matched inputs, resource samples and output parity</a></p></article>')
    (output / "coverage.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "figure-cases.json").write_text(json.dumps(experiment_cases(), indent=2) + "\n")
    (output / "index.html").write_text('<!doctype html><html><meta charset="utf-8"><title>Prism figure reproduction</title>'
        '<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;color:#172b4d;background:#f4f6f9}'
        'article{background:white;padding:24px;margin:24px 0;border:1px solid #d8dee8;border-radius:12px}'
        'img{max-width:100%;max-height:680px}.status{font-weight:600;color:#875900}.missing{padding:40px;background:#f4f5f7}'
        'h1,h2{letter-spacing:-.03em}li{margin:7px 0}</style><h1>Prism: all 15 figures</h1>'
        '<p>Figures 3 and 4 are conceptual redraws. Bundled-trace diagnostics are labeled separately. '
        'No GPU performance or production revenue is fabricated. Primary SLOs retain the authors’ reference values.</p>'
        + ''.join(diagnostic_cards) + ''.join(cards) + '</html>')
    # Matplotlib emits trailing spaces in path data; keep generated SVGs clean
    # for the repository's whitespace checks without changing their geometry.
    for path in output.glob("*.svg"):
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("catalog", "build"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--trace", type=Path, action="append", default=[])
    parser.add_argument("--measurements", type=Path, action="append", default=[])
    parser.add_argument("--gallery-only",action="store_true",help="Refresh coverage/HTML while preserving existing trace and schematic assets")
    args = parser.parse_args()
    if args.action == "build":
        result = build(args.out, args.results, args.trace, args.measurements,args.gallery_only)
    else:
        result = catalog()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"figures": len(result["figures"]), "output": str(args.out)}))


if __name__ == "__main__":
    main()
