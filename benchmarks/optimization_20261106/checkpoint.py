#!/usr/bin/env python3
"""Freeze the trace campaign and checkpoint case/final evidence to private S3.

S3 credentials come from the disposable host's instance profile. Uploads use
bounded SDK retries/timeouts, and the caller adds an absolute process timeout.
No AWS operations occur in init/start/verify or in the CPU unit tests.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import tempfile
import time

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from benchmarks.trace_workload import canonical, fingerprint, validate_plan
from benchmarks.trace_compare import compare


LABELS = ["static", "independent", "joint-fresh", "joint-pooled"]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+".new")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def clock():
    return {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(),
            "utc": datetime.now(timezone.utc).isoformat()}


def source_fingerprints(repo):
    files = []
    for name in ["hybrid_cache", "benchmarks", "tests"]:
        for path in (repo / name).rglob("*"):
            relative = path.relative_to(repo)
            if (path.is_file() and "__pycache__" not in relative.parts and
                    relative.parts[:2] != ("benchmarks", "results") and
                    path.suffix in {".py", ".sh", ".json", ".md"}):
                files.append(path)
    return {str(path.relative_to(repo)): fingerprint(path) for path in sorted(files)}


def initialize(repo, root, *, hourly_cost, deadline_epoch):
    if not math.isfinite(hourly_cost) or hourly_cost <= 0:
        raise ValueError("a positive observed hourly host-cost estimate is required")
    if not math.isfinite(deadline_epoch) or deadline_epoch <= time.time():
        raise ValueError("the existing absolute host deadline must be in the future")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "CONFIG.json").exists() or (root / "RUN_ORDER.json").exists():
        raise FileExistsError("refusing to replace a frozen campaign")
    plans = []
    for window in range(1, 4):
        path = repo / f"benchmarks/optimization_20261106/plans/mooncake/window{window}.json"
        plan = validate_plan(json.loads(path.read_text()))
        plans.append({"window": window, "path": str(path), "sha256": plan["sha256"],
                      "file_sha256": fingerprint(path), "statistics": plan["statistics"]})
    environment = {
        "BENCH_GPU_KV_BYTES": str(4*1024**3), "BENCH_STORE_BYTES": str(6*1024**3),
        "BENCH_STAGING_BYTES": str(2*1024**3), "BENCH_MODEL_STORE_FLOOR_BYTES": str(int(2.4*1024**3)),
        "BENCH_MODEL_FLOOR_BYTES": "0", "BENCH_RETURN_HORIZON_S": "600",
        "BENCH_STORE_ADMISSION_MODE": "reclaimable", "BENCH_SYNC_SCHEDULING": "1",
        "BENCH_MAX_MODEL_LEN": "16416", "BENCH_MAX_NUM_SEQS": "32", "BENCH_MATCH_BLOCKS": "1",
        "BENCH_LLAMA_LAYOUT": "BLNHC", "BENCH_QWEN_LAYOUT": "LBNHC", "BENCH_QWEN_BLOCK_SIZE": "16",
        "BENCH_LLAMA_CONTIGUOUS_LAYOUT": "true", "BENCH_INSPECT": "1", "BENCH_HARD_GPU_BUDGET": "1",
        "BENCH_AUDIT_PREFIXES": "1", "BENCH_PROFILE": "0", "BENCH_RESTORE_MODE": "packed",
        "BENCH_RESTORE_STAGING_PREWARM_BYTES": "0", "BENCH_GET_TIMEOUT_S": "30",
        "BENCH_GPU_UTILIZATION": "0.85", "BENCH_MAX_CACHED_TOKENS": "200000",
        "BENCH_TRACE_WORKERS": "16", "BENCH_TRACE_MAX_PENDING": "64",
        "BENCH_TRACE_DEADLINE_S": "120", "BENCH_TRACE_TIMEOUT_S": "600",
        "BENCH_LLAMA_MODEL": "/home/ubuntu/weights/Llama-3.2-3B-Instruct",
        "BENCH_QWEN_MODEL": "/home/ubuntu/weights/Qwen2.5-3B-Instruct",
        "BENCH_COSTS": str(repo / "benchmarks/calibration/l4-3b-8k.json"),
        "BENCH_HOURLY_COST": str(hourly_cost), "BENCH_REPO_ROOT": str(repo),
    }
    cases = []
    for window in range(1, 4):
        for label in LABELS:
            cases.append({"id": f"w{window}-{label}", "window": window, "label": label,
                          "mode": "baseline" if label == "static" else "independent" if label == "independent" else "joint",
                          "plan": plans[window-1]["path"], "plan_sha256": plans[window-1]["sha256"],
                          "staging": "pooled" if label == "joint-pooled" else "fresh",
                          "assembly": "buffer" if label == "joint-pooled" else "numpy",
                          "reclaim_order": "global_first" if label == "joint-pooled" else "local_first"})
    random.Random(243).shuffle(cases)
    for position, case in enumerate(cases, 1):
        case["position"] = position
        case["environment"] = environment | {
            "BENCH_OUT_ROOT": str(root / "cases" / case["id"]), "BENCH_TRACE_PLAN": case["plan"],
            "BENCH_TRACE_LABEL": case["label"], "BENCH_RESTORE_STAGING_MODE": case["staging"],
            "BENCH_RESTORE_ASSEMBLY_MODE": case["assembly"], "BENCH_RECLAIM_ORDER": case["reclaim_order"]}
    created = clock()
    config = {"schema": "optimization-trace-campaign-v1", "created": created, "seed": 243,
              "hourly_host_cost_usd": hourly_cost, "absolute_deadline_epoch": deadline_epoch,
              "plans": plans, "environment": environment, "labels": LABELS,
              "source_sha256": source_fingerprints(repo),
              "runtime_archive_scope": "new results plus own Python/shell/tests and native kvcached source; weights and credentials excluded",
              "limitations": ["Three prespecified source windows, not repeated trials of the same workload",
                              "Cases run on one physical host with source frozen before first primary outcome",
                              "Root bootstrap/host-launch cost requires separate instance provenance"]}
    write_json(root / "CONFIG.json", config)
    write_json(root / "RUN_ORDER.json", {"seed": 243, "created": created, "cases": cases})
    for case in cases:
        directory = root / "cases" / case["id"]
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "CASE.json", {"case": case, "status": "planned"})
    return cases


def verify(repo, root):
    config = json.loads((root / "CONFIG.json").read_text())
    for name, expected in config["source_sha256"].items():
        if not (repo / name).is_file() or fingerprint(repo / name) != expected:
            raise ValueError(f"source changed after campaign freeze: {name}")
    for plan in config["plans"]:
        if fingerprint(plan["path"]) != plan["file_sha256"]:
            raise ValueError("a prespecified plan changed after freeze")
    return config


def start_case(repo, root, case_id):
    verify(repo, root)
    path = root / "cases" / case_id / "CASE.json"
    manifest = json.loads(path.read_text())
    if manifest["status"] != "planned":
        raise ValueError("case already attempted; use a fresh campaign")
    manifest.update(status="running", started=clock())
    write_json(path, manifest)
    return manifest["case"]


def finish_case(root, case_id, exit_code):
    path = root / "cases" / case_id / "CASE.json"
    manifest = json.loads(path.read_text())
    ended = clock()
    manifest.update(status="completed" if exit_code == 0 else "failed", ended=ended,
                    runner_exit_code=exit_code)
    if manifest.get("started"):
        manifest["runner_elapsed_s"] = (ended["monotonic_ns"]-manifest["started"]["monotonic_ns"])/1e9
    result = path.parent / "multi" / manifest["case"]["mode"] / "trace-replay/result.json"
    if result.exists():
        replay = json.loads(result.read_text())
        manifest["trace_summary"] = replay["summary"]
        manifest["plan_sha256"] = replay["plan_sha256"]
    write_json(path, manifest)
    return manifest


def summary(root, *, campaign_exit_code=None):
    config_path = root / "CONFIG.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else None
    cases = [json.loads(path.read_text()) for path in sorted((root / "cases").glob("*/CASE.json"))]
    results = []
    for case in cases:
        path = root / "cases" / case["case"]["id"] / "multi" / case["case"]["mode"] / "trace-replay/result.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
    now = clock()
    result = {"updated": now, "campaign_exit_code": campaign_exit_code,
              "cases": cases, "expected_cases": 12, "attempted_cases": sum(c["status"] != "planned" for c in cases),
              "completed_runner_cases": sum(c["status"] == "completed" for c in cases),
              "failed_runner_cases": sum(c["status"] == "failed" for c in cases),
              "never_started_cases": [c["case"]["id"] for c in cases if c["status"] == "planned"],
              "verified_case_checkpoints": [p.stem for p in sorted((root / "checkpoints").glob("*.json"))]}
    if config:
        elapsed = (now["monotonic_ns"]-config["created"]["monotonic_ns"])/1e9
        result.update(campaign_elapsed_s=elapsed, hourly_host_cost_usd=config["hourly_host_cost_usd"],
                      estimated_campaign_cost_usd=elapsed*config["hourly_host_cost_usd"]/3600)
        client_check = compare(results, config["labels"], expected_plan_hashes=[p["sha256"] for p in config["plans"]])
        write_json(root / "CLIENT_COMPARISON.json", client_check)
        result["client_comparison_valid"] = client_check["client_comparison_valid"]
        result["client_comparison_errors"] = client_check["errors"]
    write_json(root / "CAMPAIGN_STATE.json", result)
    return result


def _archive_file(bundle, path, name):
    bundle.add(path, arcname=name, recursive=False)


def make_archive(destination, *, results_root, runtime_repo=None):
    """Archive actual result files and explicitly bounded runtime source roots."""
    with tarfile.open(destination, "w:gz", compresslevel=1) as bundle:
        for path in sorted(results_root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.relative_to(results_root).parts:
                _archive_file(bundle, path, str(Path("results") / path.relative_to(results_root)))
        if runtime_repo:
            for name in ["hybrid_cache", "benchmarks", "tests", "kvcache"]:
                for path in sorted((runtime_repo / name).rglob("*")):
                    relative = path.relative_to(runtime_repo)
                    if (not path.is_file() or any(p in {".git", "__pycache__", "build", "dist", ".venv"} for p in relative.parts)
                            or relative.parts[:2] == ("benchmarks", "results")
                            or path.suffix in {".so", ".a", ".o", ".pyc"}):
                        continue
                    _archive_file(bundle, path, str(Path("runtime-source") / relative))
    return {"sha256": fingerprint(destination), "bytes": Path(destination).stat().st_size}


def s3_client():
    import boto3
    from botocore.config import Config
    from boto3.s3.transfer import TransferConfig
    client = boto3.client("s3", region_name="us-east-1", config=Config(
        retries={"mode": "standard", "total_max_attempts": 3},
        connect_timeout=5, read_timeout=25, max_pool_connections=2))
    transfer = TransferConfig(max_concurrency=2, multipart_threshold=16*1024**2,
                              multipart_chunksize=16*1024**2, use_threads=True)
    return client, transfer


def upload_verified(client, path, bucket, key, transfer=None):
    digest = fingerprint(path)
    kwargs = {"ExtraArgs": {"Metadata": {"sha256": digest}, "ServerSideEncryption": "AES256",
                            "ChecksumAlgorithm": "SHA256"}}
    if transfer is not None:
        kwargs["Config"] = transfer
    client.upload_file(str(path), bucket, key, **kwargs)
    head = client.head_object(Bucket=bucket, Key=key)
    if head["ContentLength"] != Path(path).stat().st_size or head.get("Metadata", {}).get("sha256") != digest:
        raise ValueError("S3 uploaded size/checksum metadata mismatch")
    return {"bucket": bucket, "key": key, "bytes": head["ContentLength"], "sha256": digest,
            "etag": head.get("ETag"), "verified_at": clock()}


def checkpoint_case(root, repo, case_id, exit_code, *, bucket, prefix, client, transfer=None):
    finish_case(root, case_id, exit_code)
    (root / "checkpoints").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cs243-case-checkpoint-") as scratch:
        archive = Path(scratch) / f"{case_id}.tar.gz"
        make_archive(archive, results_root=root / "cases" / case_id)
        receipt = upload_verified(client, archive, bucket, f"{prefix}/cases/{case_id}.tar.gz", transfer)
    write_json(root / "checkpoints" / f"{case_id}.json", receipt)
    summary(root)
    upload_verified(client, root / "CAMPAIGN_STATE.json", bucket, f"{prefix}/CAMPAIGN_STATE.json", transfer)
    return receipt


def checkpoint_final(root, repo, results_parent, exit_code, *, bucket, prefix, client, transfer=None):
    summary(root, campaign_exit_code=exit_code)
    upload_verified(client, root / "CAMPAIGN_STATE.json", bucket, f"{prefix}/CAMPAIGN_STATE.json", transfer)
    with tempfile.TemporaryDirectory(prefix="cs243-final-checkpoint-") as scratch:
        archive = Path(scratch) / "final.tar.gz"
        make_archive(archive, results_root=results_parent, runtime_repo=repo)
        receipt = upload_verified(client, archive, bucket, f"{prefix}/final.tar.gz", transfer)
    write_json(root / "FINAL_CHECKPOINT.json", receipt)
    upload_verified(client, root / "FINAL_CHECKPOINT.json", bucket, f"{prefix}/FINAL_CHECKPOINT.json", transfer)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["init", "verify", "start", "case", "final"])
    p.add_argument("--repo", type=Path, default=REPO)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--hourly-cost", type=float)
    p.add_argument("--deadline-epoch", type=float)
    p.add_argument("--case-id")
    p.add_argument("--exit-code", type=int, default=0)
    p.add_argument("--bucket", default="cs243-hybrid-060795944533-us-east-1")
    p.add_argument("--key-prefix", default="runs/optimization-20261106/trace")
    p.add_argument("--results-parent", type=Path, default=Path("/home/ubuntu/results"))
    a = p.parse_args()
    if a.action == "init":
        if a.hourly_cost is None or a.deadline_epoch is None:
            p.error("init requires observed --hourly-cost and existing --deadline-epoch")
        result = initialize(a.repo, a.root, hourly_cost=a.hourly_cost, deadline_epoch=a.deadline_epoch)
    elif a.action == "verify":
        result = {"source_unchanged": bool(verify(a.repo, a.root))}
    elif a.action == "start":
        result = start_case(a.repo, a.root, a.case_id)
    else:
        client, transfer = s3_client()
        if a.action == "case":
            result = checkpoint_case(a.root, a.repo, a.case_id, a.exit_code, bucket=a.bucket,
                                     prefix=a.key_prefix, client=client, transfer=transfer)
        else:
            result = checkpoint_final(a.root, a.repo, a.results_parent, a.exit_code,
                                      bucket=a.bucket, prefix=a.key_prefix, client=client, transfer=transfer)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
