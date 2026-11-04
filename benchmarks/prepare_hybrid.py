#!/usr/bin/env python3
"""Prepare per-run Store configuration and content-based model fingerprints."""

import argparse
import hashlib
import json
from pathlib import Path
import uuid


def fingerprint(path):
    root = Path(path).resolve()
    weights = sorted(root.glob("*.safetensors"))
    config = [p for p in root.glob("*") if p.is_file() and p.suffix in {".json", ".jinja", ".model", ".txt"}]
    if not weights or not (root / "config.json").is_file():
        raise ValueError(f"not a safetensors model snapshot: {root}")
    digest = hashlib.sha256()
    for file in sorted(set(weights + config)):
        digest.update(file.name.encode() + b"\0")
        with file.open("rb") as source:
            while chunk := source.read(8 * 1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--store-bytes", type=int, required=True, help="aggregate segment contribution across engines")
    p.add_argument("--engines", type=int, default=2)
    p.add_argument("--gpu-kv-bytes", type=int, required=True)
    p.add_argument("--policy", choices=["independent", "joint"], required=True)
    p.add_argument("--model-floor-bytes", type=int, default=0)
    p.add_argument("--staging-bytes", type=int, default=256 * 1024 * 1024)
    p.add_argument("--model", action="append", required=True)
    args = p.parse_args()
    if min(args.store_bytes, args.engines, args.gpu_kv_bytes, args.staging_bytes) <= 0:
        p.error("budgets and engine count must be positive")
    if args.store_bytes % args.engines:
        p.error("Store budget must divide evenly across engine contributions")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "hybrid-config.json").exists():
        p.error("refusing to reuse a run catalog/namespace")
    mooncake = {"metadata_server": "P2PHANDSHAKE", "master_server_address": "127.0.0.1:50063",
                "global_segment_size": args.store_bytes // args.engines,
                "local_buffer_size": args.staging_bytes, "protocol": "tcp", "device_name": ""}
    (args.out / "mooncake.json").write_text(json.dumps(mooncake, indent=2) + "\n")
    config = {"namespace": uuid.uuid4().hex, "catalog": str((args.out / "hybrid.sqlite").resolve()),
              "policy": args.policy, "gpu_kv_bytes": args.gpu_kv_bytes,
              "store_segment_bytes_total": args.store_bytes,
              # Reserve fragmentation/allocator headroom in the native Store.
              "store_admission_bytes": args.store_bytes * 4 // 5,
              "staging_bytes_per_engine": args.staging_bytes, "get_timeout_s": 1,
              "model_floor_bytes": args.model_floor_bytes, "return_horizon_s": 60,
              "prefill_ms_per_page": 10, "restore_ms_per_page": 2, "demote_ms_per_page": 1,
              "costs_are_calibrated": False, "mooncake": mooncake}
    (args.out / "hybrid-config.json").write_text(json.dumps(config, indent=2) + "\n")
    hashes = {str(Path(model).resolve()): fingerprint(model) for model in args.model}
    (args.out / "model-fingerprints.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
