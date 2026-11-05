#!/usr/bin/env python3
"""Run a fresh retention ablation on one prepared GPU, with shared controls.

42 physical cases: three trials of baseline, independent (old/new admission),
and joint (four admission/horizon combinations), each burst plus matched idle.
Baseline data are reused across variants explicitly; no duplicate GPU runs are
counted. The longer horizon is a workload assumption, not a trained predictor.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


VARIANTS = [
    ("legacy", "free", False, ["baseline", "independent", "joint"]),
    ("headroom", "reclaimable", False, ["independent", "joint"]),
    ("horizon", "free", True, ["joint"]),
    ("combined", "reclaimable", True, ["joint"]),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run", "summarize"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--costs", type=Path, required=True)
    p.add_argument("--return-horizon-s", type=float, required=True)
    p.add_argument("--gpu-kv-bytes", type=int, required=True)
    p.add_argument("--gpu-total-limit-mib", type=int, required=True)
    p.add_argument("--store-bytes", type=int, required=True)
    p.add_argument("--hourly-cost", type=float, required=True)
    p.add_argument("--ttft-slo-ms", type=float, default=1000)
    p.add_argument("--seed", type=int, default=243)
    a = p.parse_args()
    if not math.isfinite(a.return_horizon_s) or a.return_horizon_s <= 60:
        p.error("the horizon ablation must exceed the 60-second legacy time constant")
    script = Path(__file__).with_name("evaluate_hybrid.py")
    a.output.mkdir(parents=True, exist_ok=True)
    description = {
        "status": "planned" if a.action == "plan" else "running",
        "physical_cases": 42, "repetitions": 3, "seed": a.seed,
        "return_horizon_s": a.return_horizon_s,
        "horizon_semantics": "trace-tuned recency sensitivity; not a learned reuse predictor",
        "variant_order": "blocked; mode order randomized within each trial",
        "variants": [dict(name=n, admission=m, longer_horizon=h, modes=modes)
                     for n, m, h, modes in VARIANTS]}
    manifest = a.output / "EXPERIMENT.json"
    manifest.write_text(json.dumps(description, indent=2) + "\n")
    reference = a.output / "legacy"
    for name, admission, longer, modes in VARIANTS:
        root = a.output / name
        env = os.environ.copy()
        for key, value in {"BENCH_INSPECT": "1", "BENCH_HARD_GPU_BUDGET": "1",
                           "BENCH_RESTORE_MODE": "packed", "BENCH_QWEN_BLOCK_SIZE": "16",
                           "BENCH_AUDIT_PREFIXES": "1"}.items():
            env.setdefault(key, value)
        env.update(BENCH_STORE_ADMISSION_MODE=admission,
                   BENCH_RETURN_HORIZON_S=str(a.return_horizon_s if longer else 60),
                   BENCH_COSTS=str(a.costs.resolve()))
        if name != "legacy" and a.action != "plan":
            for trial in range(1, 4):
                source = reference / f"r{trial}/targeted/baseline"
                if not source.is_dir():
                    raise RuntimeError(f"missing measured baseline: {source}")
                destination = root / f"r{trial}/targeted/baseline"
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    destination.symlink_to(os.path.relpath(source, destination.parent), target_is_directory=True)
            (root / "SHARED_BASELINE.json").write_text(json.dumps({
                "source": "../legacy", "physically_rerun": False,
                "reason": "same source, models, geometry, GPU/Store budgets and request traces; "
                          "retention settings do not affect the static baseline"}, indent=2) + "\n")
        command = [sys.executable, str(script), a.action, "--output", str(root),
                   "--suite", "targeted", "--repetitions", "3", "--seed", str(a.seed),
                   "--modes", *modes, "--gpu-kv-bytes", str(a.gpu_kv_bytes),
                   "--gpu-total-limit-mib", str(a.gpu_total_limit_mib),
                   "--store-bytes", str(a.store_bytes), "--hourly-cost", str(a.hourly_cost),
                   "--gpu-utilization", ".95", "--ttft-slo-ms", str(a.ttft_slo_ms)]
        subprocess.run(command, env=env, check=True)
        if a.action != "plan":
            subprocess.run([sys.executable, str(script.with_name("validate_campaign.py")), str(root)],
                           env=env, check=True)
            command[2] = "summarize"
            subprocess.run(command, env=env, check=True)
            evaluation = json.loads((root / "evaluation.json").read_text())
            if evaluation.get("performance_claim_ready") is not True:
                raise RuntimeError(f"invalid comparison: inspect {root / 'evaluation.json'}")
    description["status"] = "planned" if a.action == "plan" else "validated"
    manifest.write_text(json.dumps(description, indent=2) + "\n")


if __name__ == "__main__":
    main()
