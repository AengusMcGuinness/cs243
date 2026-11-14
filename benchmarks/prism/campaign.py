"""Execute the native Prism runtime, dedicated calibration, and matched ablations."""

import argparse
import asyncio
import dataclasses
import json
import random
import subprocess
from pathlib import Path

from benchmarks.prism.configure import MODES, command, configuration, model_key
from benchmarks.prism.metrics import calibrate
from benchmarks.prism.replay import materialize, replay, validate_context
from benchmarks.prism.runtime import prepare_runtime, server
from benchmarks.prism.slos import reference_slos, scaled_slos
from benchmarks.prism.workload import ARTIFACTS, ROOT, freeze, write_plan


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    mode: str
    models: int
    gpus: int
    replication: int = 1
    slo_scale: float = 5
    repeat: int = 0
    figure: int | None = None
    panel: str | None = None
    ttft_scale: float | None = None
    tpot_scale: float | None = None
    per_model_scales: dict = dataclasses.field(default_factory=dict)
    workload: str = "bundled"
    request_rate: float | None = None
    global_scheduler: bool | None = None
    all_resident: bool = False
    idle_threshold_s: float = 45
    history_window_s: float = 60
    duration_s: float | None = None
    trace_start_s: float = 0.0
    model_profile: str = "llama-provisional"
    migration_threshold: float = 0.0
    workers_per_gpu: int = 4
    local_dispatch_policy: str = "one_per_model"
    max_running_requests: int | None = 128
    max_inflight: int = 512


def matrix(profile):
    if profile == "pressure":
        return [Case(f"pressure-{mode}-s1", mode, 8, 2, slo_scale=1,
                     model_profile="controlled-pressure") for mode in MODES]
    if profile == "figures":
        from benchmarks.prism.figures import experiment_cases
        return [Case(**case) for case in experiment_cases()]
    if profile == "original-slo":
        # First measure the unchanged absolute table, then the historical
        # artifact's default factor. Both are predeclared; neither uses L4 data.
        return [Case(f"original-{mode}-s{scale}", mode, 8, 2, slo_scale=scale)
                for scale in (1, 5) for mode in MODES]
    if profile == "smoke":
        return [Case(f"smoke-{mode}", mode, 2, 1) for mode in ("static", "elastic")]
    cases = [Case(f"sharing-{mode}", mode, 2, 1) for mode in ("static", "elastic", "local")]
    if profile == "pilot":
        return cases + [Case(f"e2e-{mode}", mode, 8, 2) for mode in MODES]
    for mode in MODES:
        for copies in (1, 2, 3):
            cases.append(Case(f"rate-{mode}-x{copies}", mode, 8, 2, copies))
        for scale in (2, 5, 10):
            cases.append(Case(f"slo-{mode}-s{scale}", mode, 8, 2, 1, scale))
        for gpus in (2, 3, 4):
            cases.append(Case(f"gpu-{mode}-n{gpus}", mode, 8, gpus))
    if profile == "full":
        cases.extend(Case(f"catalog18-{mode}-n4", mode, 18, 4) for mode in MODES)
    return cases


def source_provenance(root):
    return {name: subprocess.check_output(["git", "-C", str(root / folder), "rev-parse", "HEAD"],
                                         text=True).strip() for name, folder in
            (("prism", "prism"), ("allocator", "prism-kvcached"))}


def trace_path(case, trace_dir):
    return Path(trace_dir) / f"figure{case.figure:02d}-{case.workload}-{case.models}.jsonl"


def audit_cases(cases, trace_dir=None):
    result = []
    for case in cases:
        problems = []
        if case.workload not in ("bundled", "constant"):
            if trace_dir is None or not trace_path(case, trace_dir).exists():
                problems.append(f"Missing exact {case.workload} input for Figure {case.figure}, {case.models} model slots")
        try:
            configuration(case.models, case.gpus, case.mode, all_resident=case.all_resident)
        except ValueError as exc:
            problems.append(str(exc))
        result.append({"case": case.name, "figure": case.figure,
                       "status": "blocked_inputs_or_capacity" if problems else "needs_gpu_validation",
                       "reasons": problems, "slo_source": "fixed authors' reference"})
    return result


def run_case(case, rows, metadata, slos, output, duration, prefill_profile=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    validate_context(rows)
    controlled_plan = None
    if case.model_profile == "controlled-pressure":
        from benchmarks.prism.controlled import configuration as controlled_configuration, resample
        config, controlled_plan = controlled_configuration(case.gpus,
            "local" if case.all_resident and case.mode == "prism" else case.mode,
            max_engines_per_gpu=case.workers_per_gpu)
        rows, resampling = resample(rows, controlled_plan["slots"])
        metadata = {**metadata, "requests": len(rows), "controlled_resampling": resampling,
                    "model_profile": case.model_profile}
    else:
        config = configuration(case.models, case.gpus, case.mode, all_resident=case.all_resident)
    slos = scaled_slos(slos, case.ttft_scale if case.ttft_scale is not None else case.slo_scale,
                       case.tpot_scale if case.tpot_scale is not None else case.slo_scale,
                       case.per_model_scales)
    write_plan(rows, metadata, output / "plan.jsonl")
    config_path = output / "models.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    tokens = materialize(rows, config)
    (output / "materialized-plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tokens))
    (output / "case.json").write_text(json.dumps(dataclasses.asdict(case), indent=2) + "\n")
    (output / "effective-slos.json").write_text(json.dumps(slos, indent=2) + "\n")
    runtime_env = {"PRISM_BENCH_EVENT_FILE": str((output / "events.jsonl").resolve()),
                   "PRISM_IDLE_THRESHOLD_SECONDS": str(case.idle_threshold_s),
                   "PRISM_HISTORY_WINDOW_SECONDS": str(case.history_window_s)}
    if controlled_plan:
        from benchmarks.prism.controlled import write_runtime_spec
        spec_path = output / "controlled-spec.json"
        runtime_spec = write_runtime_spec(spec_path, controlled_plan, slos, case.mode,
                           str(Path(prefill_profile).resolve()) if prefill_profile else None)
        runtime_spec["migration_threshold"] = case.migration_threshold
        runtime_spec["local_dispatch_policy"] = case.local_dispatch_policy
        spec_path.write_text(json.dumps(runtime_spec, indent=2) + "\n")
        runtime_env.update(PRISM_CONTROLLED_SPEC=str(spec_path.resolve()),
                           PRISM_MEMORY_LEDGER=str((output / "memory-ledger").resolve()))
        if case.mode in ("local", "prism"):
            if not prefill_profile:
                raise ValueError("Paper scheduling requires measured --prefill-profile; SLOs remain fixed")
            runtime_env["PRISM_POLICY_SPEC"] = str(spec_path.resolve())
    with server(command(config_path.resolve(), case.gpus, case.mode,
                        global_scheduler=case.global_scheduler, workers_per_gpu=case.workers_per_gpu,
                        max_running_requests=case.max_running_requests), output, env=runtime_env):
        summary = asyncio.run(replay(tokens, "http://127.0.0.1:30000", slos, output / "requests.jsonl",
                                     1, duration=duration, max_inflight=case.max_inflight))
    events = output / "events.jsonl"
    if events.exists() and any(json.loads(line).get("kind") == "paper_policy_error"
                               for line in events.read_text().splitlines()):
        raise RuntimeError("Paper policy transition failed; this case is invalid, not an SLO result")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]


def run_calibration(trace, output, duration=600, models=8):
    """Calibrate each logical workload on a dedicated GPU, in batches of four."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    all_rows, metadata = freeze(trace, models=models, duration=duration)
    results = []
    for batch in range((models + 3) // 4):
        selected = [f"model_{i + 1}" for i in range(batch * 4, min(models, batch * 4 + 4))]
        configs = []
        for gpu, name in enumerate(selected):
            index = int(name.split("_")[1]) - 1
            configs.append({"model_name": name, "model_path": ARTIFACTS["models"][model_key(index, models)]["path"],
                            "tp_size": 1, "init_placements": [{"gpu_ids": [gpu], "on": True,
                                                               "max_memory_pool_size": 10}]})
        root = output / f"batch{batch}"
        root.mkdir()
        config_path = root / "models.json"
        config_path.write_text(json.dumps(configs, indent=2) + "\n")
        rows = [r for r in all_rows if r["model"] in selected]
        write_plan(rows, {**metadata, "dedicated": True, "selected": selected}, root / "plan.jsonl")
        tokens = materialize(rows, configs)
        validate_context(rows)
        # Loose deadlines only for collecting dedicated raw latency; never reused as measured SLOs.
        loose = {name: {"ttft_s": 120, "tpot_s": 120} for name in selected}
        with server(command(config_path.resolve(), 4, "static"), root):
            asyncio.run(replay(tokens, "http://127.0.0.1:30000", loose, root / "requests.jsonl", 1, duration=duration))
        results.extend(json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines())
    # Tail models have too few requests in the bundled trace. Do not silently invent their percentiles.
    slos = calibrate(results, minimum=2)
    slos["_metadata"] = {"source": "dedicated GPUs, per logical workload", "minimum_samples": 2, "models": models,
                          "low_sample_models": [m for m, s in slos.items() if s["requests"] < 20],
                          "caution": "P95 for tail models with <20 samples is an exploratory estimate"}
    (output / "slos.json").write_text(json.dumps(slos, indent=2) + "\n")
    return slos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "matrix", "audit", "calibrate", "run"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--profile", choices=["smoke", "original-slo", "pressure", "pilot", "full", "figures"], default="pilot")
    parser.add_argument("--prefill-profile", type=Path, help="Measured prefill service rates; never modifies SLOs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slos", type=Path)
    parser.add_argument("--slos-18", type=Path, help="Separate dedicated calibration for the 18-model trace mapping")
    parser.add_argument("--slo-source", choices=("reference", "diagnostic-l4"), default="reference",
                        help="Primary runs keep the authors' absolute SLO values; L4 calibration is diagnostic only")
    parser.add_argument("--trace-dir", type=Path, help="Identified, per-figure original trace plans and metadata")
    parser.add_argument("--models", type=int, choices=(8, 18), default=8, help="Logical models for calibration")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=243)
    parser.add_argument("--case", action="append", help="Run only these named cases")
    args = parser.parse_args()
    if args.profile in ("original-slo", "pressure") and (args.slo_source != "reference" or args.action == "calibrate"):
        parser.error("original-slo requires fixed reference targets and never performs L4 calibration")
    if args.action == "prepare":
        args.out.mkdir(parents=True, exist_ok=True)
        records = prepare_runtime(args.root / "prism", controlled=args.profile == "pressure")
        (args.out / "models-provenance.json").write_text(json.dumps(records, indent=2) + "\n")
        return
    cases = matrix(args.profile)
    if args.case:
        cases = [c for c in cases if c.name in args.case]
        if not cases or {c.name for c in cases} != set(args.case):
            raise ValueError("Unknown case name")
    cases = [dataclasses.replace(c, repeat=i, name=f"{c.name}-r{i}")
             for i in range(args.repeats) for c in cases]
    random.Random(args.seed).shuffle(cases)
    if args.profile == "original-slo":
        # Keep randomized mode order within each stage, but always finish the
        # unscaled reference stage before the factor-5 diagnostic comparison.
        cases.sort(key=lambda c: c.slo_scale)
    if args.action == "audit":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(audit_cases(cases, args.trace_dir), indent=2) + "\n")
        return
    if args.action == "matrix":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([dataclasses.asdict(c) for c in cases], indent=2) + "\n")
        hours = sum(args.duration or c.duration_s or 600 for c in cases) / 3600
        print(f"{len(cases)} cases, at least {hours:.2f} GPU-host hours plus startup/drain")
        return
    trace = args.root / "prism/benchmark/multi-model/real_trace.pkl"
    if args.action == "calibrate":
        run_calibration(trace, args.out, args.duration or 600, args.models)
        return
    if args.slo_source == "reference":
        if args.slos or args.slos_18:
            parser.error("--slos/--slos-18 requires --slo-source diagnostic-l4; reference targets must remain fixed")
        slos, slos18 = reference_slos(8, args.root), reference_slos(18, args.root)
    else:
        if not args.slos:
            parser.error("diagnostic-l4 requires an explicit --slos file")
        slos = json.loads(args.slos.read_text())
        slos18 = json.loads(args.slos_18.read_text()) if args.slos_18 else None
        if any(c.models == 18 for c in cases) and slos18 is None:
            parser.error("18-model diagnostics require --slos-18")
    for case in cases:
        selected_slos = slos18 if case.models == 18 else slos
        for i in range(case.models):
            if f"model_{i + 1}" not in selected_slos:
                raise ValueError(f"Calibration missing model_{i + 1} for {case.name}")
    args.out.mkdir(parents=True, exist_ok=False)
    provenance = source_provenance(args.root)
    for name in ("prism", "allocator"):
        if provenance[name] != ARTIFACTS[name]["commit"]:
            raise ValueError(f"Unpinned {name} checkout")
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.out / "order.json").write_text(json.dumps([dataclasses.asdict(c) for c in cases], indent=2) + "\n")
    (args.out / "slos.json").write_text(json.dumps(slos, indent=2) + "\n")
    outcomes = []
    for case in cases:
        duration = args.duration or case.duration_s or 600
        if case.workload == "constant":
            from benchmarks.prism.workload import constant_workload
            rows, meta = constant_workload(duration, case.request_rate, case.models)
        elif case.workload == "bundled":
            rows, meta = freeze(trace, case.models, case.replication, duration=duration,
                                input_cap=None, output_cap=None)
        else:
            if args.trace_dir is None:
                raise ValueError(f"Missing original {case.workload} trace; specify --trace-dir")
            from benchmarks.prism.workload import external_plan
            rows, meta = external_plan(trace_path(case, args.trace_dir), case.models, case.replication, duration)
        try:
            run_case(case, rows, meta, slos18 if case.models == 18 else slos,
                     args.out / case.name, duration, args.prefill_profile)
            outcome = {"case": case.name, "status": "completed"}
        except (RuntimeError, TimeoutError, ValueError) as exc:
            outcome = {"case": case.name, "status": "failed", "error": str(exc)}
        outcomes.append(outcome)
        (args.out / "status.json").write_text(json.dumps(outcomes, indent=2) + "\n")
        if outcome["status"] != "completed":
            raise RuntimeError(f"Stopping campaign at invalid case: {outcome}")


if __name__ == "__main__":
    main()
