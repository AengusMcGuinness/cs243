#!/usr/bin/env python3
"""Plan/run repeated prepared-host cases; retain failures and validity evidence.

No AWS provisioning is performed here. Prices must be supplied from the actual
host's billing record. The run cost includes runner startup and cleanup; full
instance-lifetime costs must also be retained by the experiment owner.
"""

import argparse
import hashlib
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

MODES = ("baseline", "kvcached", "mooncake", "independent", "joint")


@dataclass(frozen=True)
class Case:
    trial: int
    suite: str
    mode: str
    model: str = ""
    condition: str = ""

    @property
    def name(self):
        return "/".join(filter(None, [f"r{self.trial}", self.suite, self.model,
                                      self.mode, self.condition]))

    @property
    def relative_run(self):
        if self.suite == "targeted":
            return Path("multi") / self.mode
        scenario = "pressure" if self.suite == "correctness" else "default"
        return Path(scenario) / f"{self.mode}-{self.model}"


def cases(repetitions, seed, suite):
    rng = random.Random(seed)
    result = []
    for trial in range(1, repetitions + 1):
        modes = list(MODES)
        rng.shuffle(modes)
        if suite in {"correctness", "all"}:
            for model in ("llama", "qwen"):
                result.extend(Case(trial, "correctness", mode, model) for mode in modes)
        if suite in {"targeted", "all"}:
            for mode in modes:
                # Measure a treatment's elapsed burst, then use that same gap
                # in a fresh control. Mode order is randomized; pair order is
                # intentionally constrained by this measured-gap dependency.
                result.extend(Case(trial, "targeted", mode, condition=condition)
                              for condition in ("burst", "idle"))
        if suite in {"shared", "all"}:
            result.extend(Case(trial, "shared", mode, "qwen") for mode in modes)
    return result


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def phase_metrics(data, slo_ms):
    rows = data["requests"]
    good = [r for r in rows if r.get("ok")]
    successes = sum(r["ttft_s"] * 1000 <= slo_ms for r in good)
    return {"requested": len(rows), "succeeded": len(good), "failed": len(rows) - len(good),
            "ttft_p95_ms": percentile([r["ttft_s"] * 1000 for r in good], .95),
            "slo_good_requests": successes, "slo_misses": len(rows) - successes,
            "output_tokens_per_s": data["summary"]["output_tokens_per_s"]}


def hashes(data, field="requests"):
    rows = data[field]
    return {r["index"]: r["output_sha256"] for r in rows if r.get("ok")}


def parity(left, right):
    # Failed/missing requests must not disappear through a key intersection.
    a, b = hashes(left), hashes(right)
    expected_a = left["summary"]["requested"]
    expected_b = right["summary"]["requested"]
    return (expected_a == expected_b == len(a) == len(b) and a == b)


def read_json(path):
    return json.loads(path.read_text())


def compare_files(left, right):
    try:
        return parity(read_json(left), read_json(right))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def counter_sum(snapshot, suffix):
    return sum(value for name, value in snapshot.get("counters", {}).items()
               if name.endswith("." + suffix))


def assess(case, root, manifest, slo_ms, gpu_limit_mib):
    run = root / case.name / case.relative_run
    reasons = []
    if not (run / "status.txt").exists() or (run / "status.txt").read_text().strip() != "OK":
        reasons.append("runner did not complete successfully")
    if manifest.get("exit_code") != 0:
        reasons.append("runner process failed")
    phases = {}
    for path in sorted(run.glob("*.json")):
        try:
            data = read_json(path)
            if "requests" in data and "summary" in data:
                phases[path.stem] = phase_metrics(data, slo_ms)
                if phases[path.stem]["failed"]:
                    reasons.append(f"{path.stem}: failed requests")
                if "requests_round1" in data:
                    first = dict(data, requests=data["requests_round1"], summary=data["summary_round1"])
                    phases[path.stem + "_round1"] = phase_metrics(first, slo_ms)
                    if not parity(first, data):
                        reasons.append(f"{path.stem}: cold/restored output mismatch or missing requests")
        except (OSError, ValueError, KeyError) as error:
            reasons.append(f"unreadable result {path.name}: {error}")
    expected = ({"both-llama", "both-qwen", "warm-qwen", "return-qwen"} if case.suite == "targeted"
                else {"reuse", "reuse_round1"} if case.suite == "correctness"
                else {"unique", "shared", "shared_long"})
    if case.condition == "burst":
        expected.add("skewed-llama")
    if expected - phases.keys():
        reasons.append("missing phases: " + ", ".join(sorted(expected - phases.keys())))
    baseline = root / Case(case.trial, case.suite, "baseline", case.model,
                           case.condition).name / Case(case.trial, case.suite, "baseline",
                                                      case.model, case.condition).relative_run
    for name in expected - {"reuse_round1"}:
        here, reference = run / f"{name}.json", baseline / f"{name}.json"
        if here.is_file() and reference.is_file():
            if not compare_files(here, reference):
                reasons.append(f"{name}: baseline output mismatch or missing requests")
        elif case.mode != "baseline":
            reasons.append(f"{name}: missing baseline parity reference")
    if case.suite == "targeted":
        warm, returned = run / "warm-qwen.json", run / "return-qwen.json"
        if warm.is_file() and returned.is_file() and not compare_files(warm, returned):
            reasons.append("Qwen warm/return mismatch or missing requests")
    memory_path = run / "resources.jsonl"
    samples = []
    if memory_path.is_file():
        for line in memory_path.read_text().splitlines():
            try:
                samples.append(json.loads(line))
            except ValueError:
                reasons.append("corrupt process/GPU memory sample")
    used = [g["used_mib"] for sample in samples for g in sample.get("gpus", [])]
    pss = [sample["pss_kib"] for sample in samples if sample.get("pss_kib") is not None]
    if not used:
        reasons.append("missing measured GPU memory")
    elif max(used) > gpu_limit_mib:
        reasons.append("measured GPU memory exceeds stated common budget")
    if not pss:
        reasons.append("missing process-tree PSS memory")
    adapter = None
    if case.mode in {"independent", "joint"}:
        suffix = "after_return" if case.suite == "targeted" else "after"
        path = run / f"hybrid_metrics_{suffix}.json"
        if not path.is_file():
            reasons.append("missing adapter counters")
        else:
            adapter = read_json(path)
            reserved = adapter["occupied_and_reserved_bytes"]
            capacity = adapter["settings"][0]
            if reserved > capacity:
                reasons.append("Store admission budget exceeded")
            if case.suite == "correctness" and counter_sum(adapter, "blocks_restored_total") <= 0:
                reasons.append("pressure case did not restore any Store blocks")
            if adapter.get("objects_by_state", {}).get("pending", 0):
                reasons.append("Store writes still pending at final snapshot")
    # Missing actual geometry/budget evidence cannot be repaired by requested
    # command-line settings. The GPU smoke test must produce this evidence.
    evidence_path = run / "validation.json"
    evidence = read_json(evidence_path) if evidence_path.is_file() else {}
    if evidence.get("matched_geometry_verified") is not True:
        reasons.append("actual matching cache geometry has not been verified")
    if evidence.get("matched_gpu_and_store_budgets_verified") is not True:
        reasons.append("actual matching GPU/Store budgets have not been verified")
    if case.suite == "targeted" and case.condition == "burst" and case.mode in {"independent", "joint"}:
        if evidence.get("cross_model_reclaim_verified") is not True:
            reasons.append("cross-model physical reclaim has not been verified")
    cost = manifest.get("estimated_host_cost_usd")
    good_requests = sum(p["slo_good_requests"] for p in phases.values())
    return {"case": asdict(case), "valid": not reasons, "invalid_reasons": sorted(set(reasons)),
            "phases": phases, "peak_gpu_mib": max(used) if used else None,
            "peak_process_tree_pss_mib": max(pss) / 1024 if pss else None,
            "estimated_host_cost_usd": cost,
            "slo_good_requests_per_dollar": good_requests / cost if cost and cost > 0 else None,
            "adapter": adapter}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def execute(case, args):
    directory = args.output / case.name
    directory.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(BENCH_OUT_ROOT=str(directory.resolve()), BENCH_GPU_KV_BYTES=str(args.gpu_kv_bytes),
               BENCH_STORE_BYTES=str(args.store_bytes), BENCH_SYNC_SCHEDULING="1", BENCH_MATCH_BLOCKS="1",
               BENCH_GPU_UTILIZATION=str(args.gpu_utilization), BENCH_MAX_CACHED_TOKENS="200000",
               BENCH_SKIP_SKEWED="0", BENCH_IDLE_WAIT_S="0")
    if case.suite == "targeted":
        command = ["bash", str(args.runners / "run_multi_remote.sh"), case.mode]
        if case.condition == "idle":
            treatment = args.output / Case(case.trial, case.suite, case.mode, condition="burst").name
            duration_path = treatment / case.relative_run / "skewed_duration_s.txt"
            duration = float(duration_path.read_text())
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("a successful measured burst is required for the idle control")
            env.update(BENCH_SKIP_SKEWED="1", BENCH_IDLE_WAIT_S=str(duration))
    else:
        scenario = "pressure" if case.suite == "correctness" else "default"
        if scenario == "pressure":
            env["BENCH_GPU_KV_BYTES"] = str(1024 ** 3)
        command = ["bash", str(args.runners / "run_one_remote.sh"), case.mode, case.model, scenario]
    started = time.time()
    with (directory / "runner.log").open("x") as log:
        completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    ended = time.time()
    manifest = {"case": asdict(case), "command": command, "exit_code": completed.returncode,
                "started_unix_s": started, "ended_unix_s": ended, "wall_s": ended - started,
                "hourly_host_cost_usd": args.hourly_cost,
                "estimated_host_cost_usd": (ended - started) * args.hourly_cost / 3600,
                "environment": {k: v for k, v in env.items() if k.startswith("BENCH_")}}
    write_json(directory / "manifest.json", manifest)
    checkpoint = env.get("BENCH_CASE_CHECKPOINT")
    if checkpoint:
        subprocess.run([*json.loads(checkpoint), str(directory.resolve())], check=True)
    return completed.returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["plan", "run", "summarize"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runners", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--suite", choices=["correctness", "targeted", "shared", "all"], default="all")
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--seed", type=int, default=243)
    p.add_argument("--gpu-kv-bytes", type=int, required=True)
    p.add_argument("--gpu-total-limit-mib", type=int, required=True)
    p.add_argument("--gpu-utilization", type=float, default=.65)
    p.add_argument("--store-bytes", type=int, default=6 * 1024 ** 3)
    p.add_argument("--hourly-cost", type=float, required=True, help="actual host + EBS + IPv4 hourly estimate")
    p.add_argument("--ttft-slo-ms", type=float, required=True)
    args = p.parse_args()
    if (not all(math.isfinite(v) for v in [args.hourly_cost, args.ttft_slo_ms, args.gpu_utilization])
            or args.repetitions < 3 or min(args.gpu_kv_bytes, args.gpu_total_limit_mib, args.store_bytes,
                                    args.hourly_cost, args.ttft_slo_ms) <= 0
            or not 0 < args.gpu_utilization <= 1):
        p.error("use at least three trials, positive budgets/cost/SLO, and utilization in (0,1]")
    planned = [case for case in cases(args.repetitions, args.seed, args.suite) if case.mode in args.modes]
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "action"}
    source_paths = [*args.runners.glob("*.py"), *args.runners.glob("*.sh"),
                    *(args.runners.parent / "hybrid_cache").glob("*.py"),
                    *args.runners.glob("calibration/*.json")]
    runtime = {str(path.relative_to(args.runners.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(source_paths)}
    plan = {"seed": args.seed, "configuration": configuration, "runtime_sha256": runtime,
            "benchmark_environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("BENCH_")},
            "cases": [asdict(c) for c in planned]}
    plan_path = args.output / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        p.error("existing output has a different experiment plan")
    if args.action == "summarize" and not plan_path.is_file():
        p.error("experiment plan is missing")
    if args.action in {"plan", "run"}:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(plan_path, plan)
        if args.action == "plan":
            print(f"Prepared {len(planned)} cases at {plan_path}; no servers or AWS resources started.")
            return
        for case in planned:
            previous = args.output / case.name / "manifest.json"
            if previous.is_file() and read_json(previous).get("exit_code") == 0:
                print(f"Retaining completed {case.name}", flush=True)
                continue
            print(f"Running {case.name}", flush=True)
            if execute(case, args):
                print("Stopping on failure; retain the failed run and diagnose before resuming.", flush=True)
                raise SystemExit(1)
    results = []
    for case in planned:
        manifest_path = args.output / case.name / "manifest.json"
        if manifest_path.is_file():
            results.append(assess(case, args.output, read_json(manifest_path), args.ttft_slo_ms,
                                  args.gpu_total_limit_mib))
    report = {"planned_cases": len(planned), "completed_cases": len(results), "results": results,
              "performance_claim_ready": len(results) == len(planned) and all(r["valid"] for r in results)}
    write_json(args.output / "evaluation.json", report)
    print(f"Assessed {len(results)}/{len(planned)} cases; performance claim ready: {report['performance_claim_ready']}")


if __name__ == "__main__":
    main()
