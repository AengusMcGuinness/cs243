#!/usr/bin/env python3
"""Prepare per-run Store configuration and content-based model fingerprints."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import uuid


def validate_snapshot(path):
    """Check complete tensor payloads/shards without importing a model runtime.

    Structural checks detect truncated transfers. The full fingerprint below
    also rejects files changed while hashing; it is not an upstream checksum
    unless compared against the source snapshot's manifest.
    """
    root = Path(path).resolve()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError(f"missing model config: {config_path}")
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict) or not config.get("model_type"):
        raise ValueError(f"invalid model config: {config_path}")
    if not (root / "tokenizer_config.json").is_file() or not any(
            (root / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
        raise ValueError(f"tokenizer files are incomplete: {root}")
    index_path = root / "model.safetensors.index.json"
    weight_map = None
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("weight index has no tensor-to-shard map")
        names = set(weight_map.values())
        if any(not isinstance(name, str) or Path(name).name != name
               or not name.endswith(".safetensors") for name in names):
            raise ValueError("weight index contains an unsupported shard path")
        weights = [root / name for name in sorted(names)]
    else:
        weights = sorted(root.glob("*.safetensors"))
        if len(weights) != 1:
            raise ValueError("expected one safetensors file or a complete shard index")
    dtype_bits = {"BOOL": 8, "U8": 8, "I8": 8, "U16": 16, "I16": 16,
                  "U32": 32, "I32": 32, "U64": 64, "I64": 64,
                  "BF16": 16, "F16": 16, "F32": 32, "F64": 64,
                  "F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8}
    found, total_bytes = {}, 0
    for file in weights:
        if not file.is_file():
            raise ValueError(f"missing weight shard: {file.name}")
        size = file.stat().st_size
        with file.open("rb") as source:
            prefix = source.read(8)
            if len(prefix) != 8:
                raise ValueError(f"truncated safetensors prefix: {file.name}")
            header_size, = struct.unpack("<Q", prefix)
            if not 2 <= header_size <= min(100_000_000, size - 8):
                raise ValueError(f"incomplete safetensors header: {file.name}")
            header = json.loads(source.read(header_size))
        if not isinstance(header, dict):
            raise ValueError(f"invalid safetensors header: {file.name}")
        ranges = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if name in found or not isinstance(tensor, dict):
                raise ValueError("duplicate or malformed tensor entry")
            offsets, shape, dtype = tensor.get("data_offsets"), tensor.get("shape"), tensor.get("dtype")
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(n) is not int or n < 0 for n in offsets)
                    or offsets[1] < offsets[0] or dtype not in dtype_bits
                    or not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)):
                raise ValueError(f"invalid tensor geometry: {name}")
            expected = (math.prod(shape) * dtype_bits[dtype] + 7) // 8
            if offsets[1] - offsets[0] != expected:
                raise ValueError(f"tensor byte size disagrees with shape: {name}")
            ranges.append(tuple(offsets))
            found[name] = file.name
        cursor = 0
        for start, end in sorted(ranges):
            if start != cursor:
                raise ValueError(f"tensor payload has holes or overlaps: {file.name}")
            cursor = end
        if not ranges or size != 8 + header_size + cursor:
            raise ValueError(f"truncated or extra safetensors payload: {file.name}")
        total_bytes += size
    if weight_map is not None and found != weight_map:
        raise ValueError("weight index disagrees with the tensors in its shards")
    return {"model_type": config["model_type"], "shards": [file.name for file in weights],
            "tensor_count": len(found), "weight_bytes": total_bytes}


def fingerprint(path):
    root = Path(path).resolve()
    validate_snapshot(root)
    weights = sorted(root.glob("*.safetensors"))
    config = [p for p in root.glob("*") if p.is_file() and p.suffix in {".json", ".jinja", ".model", ".txt"}]
    files = sorted(set(weights + config))
    before = {file: (file.stat().st_size, file.stat().st_mtime_ns, file.stat().st_ino) for file in files}
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode() + b"\0")
        with file.open("rb") as source:
            while chunk := source.read(8 * 1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    after = {file: (file.stat().st_size, file.stat().st_mtime_ns, file.stat().st_ino) for file in files}
    if before != after:
        raise ValueError("snapshot changed while fingerprinting; wait for rsync to finish")
    return digest.hexdigest()


def measured_costs(path, model_hashes):
    if path is None:
        return {}
    costs = json.loads(path.read_text())
    required = ("prefill_ms_per_page", "restore_ms_per_page", "demote_ms_per_page")
    for model in model_hashes:
        row = costs.get(model)
        if (not isinstance(row, dict) or any(k not in row or isinstance(row[k], bool)
                or not isinstance(row[k], (float, int)) or not math.isfinite(row[k]) or row[k] < 0
                for k in required) or row.get("calibration_trials", 0) < 3
                or row.get("page_bundle_bytes", 0) <= 0):
            raise ValueError(f"missing or invalid measured costs for model {model}")
    return costs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--store-bytes", type=int, required=True, help="aggregate segment contribution across engines")
    p.add_argument("--get-timeout-s", type=float, default=5)
    p.add_argument("--costs", type=Path, help="measured model fingerprint to per-page cost mapping")
    p.add_argument("--hard-gpu-budget", action="store_true")
    p.add_argument("--audit-prefixes", action="store_true")
    p.add_argument("--restore-mode", choices=["legacy", "packed"], default="packed")
    p.add_argument("--restore-staging-mode", choices=["fresh", "pooled"], default="pooled")
    p.add_argument("--restore-assembly-mode", choices=["numpy", "buffer"], default="buffer")
    p.add_argument("--restore-staging-prewarm-bytes", type=int, default=0)
    p.add_argument("--reclaim-order", choices=["local_first", "global_first"], default="local_first")
    p.add_argument("--store-admission-mode", choices=["free", "reclaimable"], default="reclaimable")
    p.add_argument("--return-horizon-s", type=float, default=60,
                   help="recency time constant; a workload assumption, not a learned return probability")
    p.add_argument("--engines", type=int, default=2)
    p.add_argument("--gpu-kv-bytes", type=int, required=True)
    p.add_argument("--policy", choices=["independent", "joint"], required=True)
    p.add_argument("--model-floor-bytes", type=int, default=0)
    p.add_argument("--model-store-floor-bytes", type=int, default=None,
                   help="protect each model's retained DRAM share; default: admission budget / engines")
    p.add_argument("--staging-bytes", type=int, default=256 * 1024 * 1024)
    p.add_argument("--model", action="append", required=True)
    args = p.parse_args()
    if min(args.store_bytes, args.engines, args.gpu_kv_bytes, args.staging_bytes) <= 0:
        p.error("budgets and engine count must be positive")
    if not math.isfinite(args.return_horizon_s) or args.return_horizon_s <= 0:
        p.error("return horizon must be finite and positive")
    if not math.isfinite(args.get_timeout_s) or args.get_timeout_s <= 0:
        p.error("GET timeout must be finite and positive")
    if not 0 <= args.restore_staging_prewarm_bytes <= args.staging_bytes:
        p.error("restore staging prewarm must fit within the staging budget")
    if args.restore_staging_prewarm_bytes and (args.restore_mode != "packed"
                                              or args.restore_staging_mode != "pooled"):
        p.error("restore staging prewarm requires packed restore with pooled staging")
    if args.store_bytes % args.engines:
        p.error("Store budget must divide evenly across engine contributions")
    admission = args.store_bytes * 4 // 5
    store_floor = admission // args.engines if args.model_store_floor_bytes is None else args.model_store_floor_bytes
    if store_floor < 0 or store_floor * args.engines > admission:
        p.error("per-model Store floors must fit within aggregate admission capacity")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "hybrid-config.json").exists():
        p.error("refusing to reuse a run catalog/namespace")
    # Validate and hash before publishing configuration for a partially copied model.
    hashes = {str(Path(model).resolve()): fingerprint(model) for model in args.model}
    costs = measured_costs(args.costs, hashes.values())
    mooncake = {"metadata_server": "P2PHANDSHAKE", "master_server_address": "127.0.0.1:50063",
                "global_segment_size": args.store_bytes // args.engines,
                "local_buffer_size": args.staging_bytes, "protocol": "tcp", "device_name": ""}
    (args.out / "mooncake.json").write_text(json.dumps(mooncake, indent=2) + "\n")
    config = {"namespace": uuid.uuid4().hex, "catalog": str((args.out / "hybrid.sqlite").resolve()),
              "policy": args.policy, "restore_mode": args.restore_mode,
              "restore_staging_mode": args.restore_staging_mode,
              "restore_assembly_mode": args.restore_assembly_mode,
              "restore_staging_prewarm_bytes": args.restore_staging_prewarm_bytes,
              "reclaim_order": args.reclaim_order,
              "hard_gpu_budget": args.hard_gpu_budget, "gpu_kv_bytes": args.gpu_kv_bytes,
              "audit_prefixes": args.audit_prefixes,
              "store_segment_bytes_total": args.store_bytes,
              # Reserve fragmentation/allocator headroom in the native Store.
              "store_admission_bytes": admission,
              "model_store_floor_bytes": store_floor,
              "staging_bytes_per_engine": args.staging_bytes, "get_timeout_s": args.get_timeout_s,
              "model_floor_bytes": args.model_floor_bytes, "return_horizon_s": args.return_horizon_s,
              "store_admission_mode": args.store_admission_mode,
              "prefill_ms_per_page": 10, "restore_ms_per_page": 2, "demote_ms_per_page": 1,
              "costs_are_calibrated": bool(args.costs),
              "model_costs": costs, "mooncake": mooncake}
    (args.out / "hybrid-config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.out / "model-fingerprints.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
