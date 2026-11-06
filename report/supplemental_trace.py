#!/usr/bin/env python3
"""Adaptive half-rate supplement; imports immutable runtime checkpoint primitives.

Only this file and other report/ artifacts are new. The primary runtime and its
12-case protocol stay untouched. Declaring plans and CPU tests call no AWS APIs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from benchmarks.trace_workload import fingerprint, seal, validate_plan
from benchmarks.trace_compare import compare

spec = importlib.util.spec_from_file_location("frozen_trace_checkpoint", REPO / "benchmarks/optimization_20261106/checkpoint.py")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
LABELS = ["static", "joint-pooled"]
DECLARED_UTC = "2026-11-06T03:20:37Z"
OWN_FILES = ["report/supplemental_trace.py", "report/run_supplemental_trace.sh",
             "report/supplemental_trace_plan.json", "report/supplemental_trace_protocol.json",
             "report/SUPPLEMENTAL_TRACE_PROTOCOL.md", "report/test_supplemental_trace.py"]


def instance_id(value):
    return value.get("instance_id", value.get("instanceId", value.get("InstanceId")))


def derive_plan(original):
    validate_plan(original)
    plan = copy.deepcopy(original)
    plan.pop("sha256")
    for request in plan["requests"]:
        request["offset_s"] *= 2
    plan["duration_s"] *= 2
    plan["selection"]["time_scale"] /= 2
    plan["derivation"] = {
        "original_plan_sha256": original["sha256"], "declared_utc": DECLARED_UTC,
        "transform": "offset_s *= 2; duration_s *= 2; time_scale /= 2",
        "unchanged": "all request identities, source rows, models, hashes, token counts, seed, and inclusion rules",
        "design": "adaptive supplement after w3-independent and w1-joint-pooled overload observations",
        "not_primary": True}
    plan["fidelity"]["supplement"] = (
        "Same sampled proxy-model composition at half primary arrival rate; adaptive after initial overload; "
        "not another observed production trace. A separate physical host also confounds cross-cohort load attribution.")
    return validate_plan(seal(plan))


def paired_cases():
    rng, cases = random.Random(243), []
    for repetition in range(1, 4):
        labels = LABELS.copy()
        rng.shuffle(labels)
        for label in labels:
            cases.append({"id": f"r{repetition}-{label}", "repetition": repetition,
                          "window": 2, "label": label,
                          "mode": "baseline" if label == "static" else "joint",
                          "baseline_case_id": f"r{repetition}-static", "reference_alias": "w2-static",
                          "staging": "fresh" if label == "static" else "pooled",
                          "assembly": "numpy" if label == "static" else "buffer",
                          "reclaim_order": "local_first" if label == "static" else "global_first",
                          "position": len(cases)+1})
    return cases


def declare(primary_config, primary_host, original_plan, plan_output, protocol_output):
    config = json.loads(primary_config.read_text())
    host = json.loads(primary_host.read_text())
    original = validate_plan(json.loads(original_plan.read_text()))
    expected = next(p for p in config["plans"] if p["window"] == 2)
    if original["sha256"] != expected["sha256"] or len(original["requests"]) != 82:
        raise ValueError("the fixed 82-request primary middle window is required")
    plan = derive_plan(original)
    protocol = {
        "schema": "adaptive-half-rate-supplement-v1", "declared_utc": DECLARED_UTC,
        "design": "adaptive after initial primary overload cases, before matched static comparison",
        "observed_before_declaration": ["w3-independent", "w1-joint-pooled"],
        "original_primary_plan_sha256": original["sha256"], "derived_plan_sha256": plan["sha256"],
        "primary_config_file_sha256": fingerprint(primary_config),
        "primary_instance_id": instance_id(host), "seed": 243,
        "cases": paired_cases(), "requests_per_case": 82, "arrival_span_s": 600,
        "request_deadline_s": 120, "workers": 16, "max_pending": 64,
        "ttft_slo_s": 5, "tpot_slo_s": .1,
        "process_timeout_s": 900, "case_timeout_s": 1200,
        "execution_preconditions": ["all 12 primary cases terminal", "primary physical instance terminated",
                                    "one new g6.4xlarge host with one L4 and 16 visible vCPUs",
                                    "all six supplemental cases use that same new physical host"],
        "limitations": ["Half-rate point chosen in response to overload, not prespecified with primary",
                        "Three paired repeats share one trace window; do not pool their p95 values",
                        "A new physical host prevents attributing cross-cohort changes solely to arrival rate",
                        "Doubled arrival spacing also doubles prefix-return ages while H=600 stays fixed; "
                        "this can change retention decisions as well as queueing, so it is not a compute-load-only ablation",
                        "Original clipping/sampling/model-composition/prefix-resolution limits remain",
                        "Previous 8-vCPU L4 cost coefficients are reused, not recalibrated for either 16-vCPU host"],
        "analysis": "compare static vs joint-pooled within each matched repetition; retain all failures and parity coverage",
        "native_validator_projection": "Keep actual rN case IDs and CASE.json unchanged. For each repetition, "
            "project cases/rN-static and cases/rN-joint-pooled plus alias cases/w2-static -> actual rN-static. "
            "Call assess_case with the original frozen case, campaign environment/source hashes, and that projection."}
    for output, data in [(plan_output, plan), (protocol_output, protocol)]:
        with output.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    return protocol


def hardware():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.total,driver_version",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10)
    gpus = [dict(zip(["uuid", "name", "total_mib", "driver"], [v.strip() for v in row]))
            for row in csv.reader(io.StringIO(raw))]
    memory = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal:"))
    return {"hostname": platform.node(), "kernel": platform.release(), "gpus": gpus,
            "visible_vcpus": os.cpu_count(), "allowed_cpus": sorted(os.sched_getaffinity(0)),
            "host_mem_total_kib": int(memory.split()[1])}


def initialize(repo, root, primary_config_path, primary_state_path, termination_path,
               host_path, *, hourly_cost, deadline_epoch, observed_hardware=None):
    protocol = json.loads((repo / "report/supplemental_trace_protocol.json").read_text())
    plan_path = repo / "report/supplemental_trace_plan.json"
    plan = validate_plan(json.loads(plan_path.read_text()))
    if plan["sha256"] != protocol["derived_plan_sha256"] or fingerprint(primary_config_path) != protocol["primary_config_file_sha256"]:
        raise ValueError("declared primary config or derived plan differs")
    primary = json.loads(primary_config_path.read_text())
    state = json.loads(primary_state_path.read_text())
    if (state.get("attempted_cases") != 12 or len(state.get("cases", [])) != 12 or
            any(c.get("status") not in {"completed", "failed"} for c in state["cases"])):
        raise ValueError("all 12 primary cases must be terminal before this new cohort")
    termination = json.loads(termination_path.read_text())
    term_state = termination.get("state", termination.get("State", {}).get("Name"))
    if instance_id(termination) != protocol["primary_instance_id"] or term_state != "terminated":
        raise ValueError("observed termination of the primary instance is required")
    supplied_host = json.loads(host_path.read_text())
    identity = instance_id(supplied_host)
    kind = supplied_host.get("instance_type", supplied_host.get("instanceType", supplied_host.get("InstanceType")))
    live = observed_hardware if observed_hardware is not None else hardware()
    if (not isinstance(identity, str) or not identity.startswith("i-") or identity == protocol["primary_instance_id"]
            or kind != "g6.4xlarge" or live["visible_vcpus"] != 16 or len(live["allowed_cpus"]) != 16
            or len(live["gpus"]) != 1 or live["gpus"][0]["name"] not in {"NVIDIA L4", "L4"}):
        raise ValueError("a distinct physical g6.4xlarge / single L4 / 16-vCPU host is required")
    if not math.isfinite(hourly_cost) or hourly_cost <= 0 or deadline_epoch <= frozen.time.time():
        raise ValueError("observed hourly price and future absolute deadline required")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "CONFIG.json").exists():
        raise FileExistsError("refusing to overwrite supplemental evidence")
    env = primary["environment"].copy()
    env.update(BENCH_HOURLY_COST=str(hourly_cost), BENCH_REPO_ROOT=str(repo), BENCH_TRACE_TIMEOUT_S="900")
    source = primary["source_sha256"].copy()
    for name in OWN_FILES:
        source[name] = fingerprint(repo / name)
    created = frozen.clock()
    config = {"schema": "optimization-supplemental-campaign-v1", "cohort": "attempt03-half-primary-rate",
              "created": created, "seed": 243, "labels": LABELS, "environment": env,
              "source_sha256": source, "plans": [{"window": 2, "path": str(plan_path),
                "sha256": plan["sha256"], "file_sha256": fingerprint(plan_path)}],
              "hourly_host_cost_usd": hourly_cost, "absolute_deadline_epoch": deadline_epoch,
              "protocol": protocol, "primary_state_sha256": fingerprint(primary_state_path),
              "primary_termination_sha256": fingerprint(termination_path)}
    cases = copy.deepcopy(protocol["cases"])
    for case in cases:
        case.update(plan=str(plan_path), plan_sha256=plan["sha256"], cohort=config["cohort"])
        case["environment"] = env | {"BENCH_OUT_ROOT": str(root / "cases" / case["id"]),
            "BENCH_TRACE_PLAN": str(plan_path), "BENCH_TRACE_LABEL": case["label"],
            "BENCH_RESTORE_STAGING_MODE": case["staging"], "BENCH_RESTORE_ASSEMBLY_MODE": case["assembly"],
            "BENCH_RECLAIM_ORDER": case["reclaim_order"], "BENCH_RESTORE_STAGING_PREWARM_BYTES": "0"}
        directory = root / "cases" / case["id"]
        directory.mkdir(parents=True, exist_ok=False)
        frozen.write_json(directory / "CASE.json", {"case": case, "status": "planned"})
    frozen.write_json(root / "CONFIG.json", config)
    frozen.write_json(root / "RUN_ORDER.json", {"seed": 243, "created": created, "cases": cases})
    frozen.write_json(root / "HOST.json", supplied_host | live | {"instance_id": identity, "instance_type": kind})
    proofs = root / "declaration-and-primary-proof"
    proofs.mkdir()
    for name, path in [("PRIMARY_CONFIG.json", primary_config_path), ("PRIMARY_FINAL_STATE.json", primary_state_path),
                       ("PRIMARY_TERMINATION.json", termination_path)]:
        shutil.copyfile(path, proofs / name)
    frozen.verify(repo, root)
    return cases


def verify(repo, root):
    config = frozen.verify(repo, root)
    host = json.loads((root / "HOST.json").read_text())
    live = hardware()
    if (live["hostname"] != host["hostname"] or live["gpus"] != host["gpus"] or
            live["visible_vcpus"] != host["visible_vcpus"] or live["allowed_cpus"] != host["allowed_cpus"]):
        raise ValueError("physical host/CPU/GPU changed within supplemental cohort")
    return config


def summary(root, exit_code=None):
    config = json.loads((root / "CONFIG.json").read_text()) if (root / "CONFIG.json").exists() else None
    cases = [json.loads(path.read_text()) for path in sorted((root / "cases").glob("*/CASE.json"))]
    comparisons = []
    if config:
        for repetition in range(1, 4):
            values = []
            for case in cases:
                if case["case"]["repetition"] == repetition:
                    file = root / "cases" / case["case"]["id"] / "multi" / case["case"]["mode"] / "trace-replay/result.json"
                    if file.exists():
                        values.append(json.loads(file.read_text()))
            comparisons.append({"repetition": repetition, **compare(values, LABELS,
                                expected_plan_hashes=[config["plans"][0]["sha256"]])})
    now = frozen.clock()
    result = {"cohort": "attempt03-half-primary-rate", "updated": now, "campaign_exit_code": exit_code,
              "expected_cases": 6, "cases": cases, "attempted_cases": sum(c["status"] != "planned" for c in cases),
              "terminal_cases": sum(c["status"] in {"completed", "failed"} for c in cases),
              "completed_runner_cases": sum(c["status"] == "completed" for c in cases),
              "failed_runner_cases": sum(c["status"] == "failed" for c in cases),
              "paired_client_comparisons": comparisons,
              "client_comparison_valid": len(comparisons) == 3 and all(c["client_comparison_valid"] for c in comparisons),
              "verified_case_checkpoints": [p.stem for p in sorted((root / "checkpoints").glob("*.json"))]}
    if config:
        elapsed = (now["monotonic_ns"]-config["created"]["monotonic_ns"])/1e9
        result.update(campaign_elapsed_s=elapsed, hourly_host_cost_usd=config["hourly_host_cost_usd"],
                      estimated_campaign_cost_usd=elapsed*config["hourly_host_cost_usd"]/3600)
    frozen.write_json(root / "CAMPAIGN_STATE.json", result)
    return result


def full_archive(path, results_parent, repo, config):
    with tarfile.open(path, "w:gz", compresslevel=1) as bundle:
        for item in sorted(results_parent.rglob("*")):
            if item.is_file() and "__pycache__" not in item.relative_to(results_parent).parts:
                bundle.add(item, arcname=str(Path("results") / item.relative_to(results_parent)), recursive=False)
        for relative in config.get("source_sha256", {}):
            item = repo / relative
            bundle.add(item, arcname=str(Path("runtime-source") / relative), recursive=False)
        for item in sorted((repo / "kvcache").rglob("*")):
            rel = item.relative_to(repo)
            if (item.is_file() and not any(p in {".git", "__pycache__", "build", "dist", ".venv"} for p in rel.parts)
                    and item.suffix not in {".so", ".a", ".o", ".pyc"}):
                bundle.add(item, arcname=str(Path("runtime-source") / rel), recursive=False)


def upload(root, repo, *, case_id, exit_code, results_parent, bucket, prefix):
    client, transfer = frozen.s3_client()
    if case_id:
        frozen.finish_case(root, case_id, exit_code)
    summary(root, None if case_id else exit_code)
    frozen.upload_verified(client, root / "CAMPAIGN_STATE.json", bucket, f"{prefix}/CAMPAIGN_STATE.json", transfer)
    with tempfile.TemporaryDirectory(prefix="cs243-supplement-") as scratch:
        archive = Path(scratch) / "evidence.tar.gz"
        if case_id:
            frozen.make_archive(archive, results_root=root / "cases" / case_id)
        else:
            config = json.loads((root / "CONFIG.json").read_text()) if (root / "CONFIG.json").exists() else {}
            full_archive(archive, results_parent, repo, config)
        key = f"{prefix}/cases/{case_id}.tar.gz" if case_id else f"{prefix}/final.tar.gz"
        receipt = frozen.upload_verified(client, archive, bucket, key, transfer)
    if case_id:
        (root / "checkpoints").mkdir(exist_ok=True)
        target = root / "checkpoints" / f"{case_id}.json"
    else:
        target = root / "FINAL_CHECKPOINT.json"
    frozen.write_json(target, receipt)
    if not case_id:
        frozen.upload_verified(client, target, bucket, f"{prefix}/FINAL_CHECKPOINT.json", transfer)
    else:
        summary(root)
        frozen.upload_verified(client, root / "CAMPAIGN_STATE.json", bucket, f"{prefix}/CAMPAIGN_STATE.json", transfer)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["declare", "init", "start", "case", "final"])
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--root", type=Path)
    p.add_argument("--primary-config", type=Path)
    p.add_argument("--primary-host", type=Path)
    p.add_argument("--primary-state", type=Path)
    p.add_argument("--primary-termination", type=Path)
    p.add_argument("--host-record", type=Path)
    p.add_argument("--hourly-cost", type=float)
    p.add_argument("--deadline-epoch", type=float)
    p.add_argument("--case-id")
    p.add_argument("--exit-code", type=int, default=0)
    p.add_argument("--bucket", default="cs243-hybrid-060795944533-us-east-1")
    p.add_argument("--key-prefix", default="runs/optimization-20261106/attempt03")
    p.add_argument("--results-parent", type=Path, default=Path("/home/ubuntu/results"))
    a = p.parse_args()
    if a.action == "declare":
        result = declare(a.primary_config, a.primary_host,
                         a.repo / "benchmarks/optimization_20261106/plans/mooncake/window2.json",
                         a.repo / "report/supplemental_trace_plan.json", a.repo / "report/supplemental_trace_protocol.json")
    elif a.action == "init":
        result = initialize(a.repo, a.root, a.primary_config, a.primary_state, a.primary_termination,
                            a.host_record, hourly_cost=a.hourly_cost, deadline_epoch=a.deadline_epoch)
    elif a.action == "start":
        verify(a.repo, a.root)
        result = frozen.start_case(a.repo, a.root, a.case_id)
    else:
        result = upload(a.root, a.repo, case_id=a.case_id if a.action == "case" else None,
                        exit_code=a.exit_code, results_parent=a.results_parent, bucket=a.bucket, prefix=a.key_prefix)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
