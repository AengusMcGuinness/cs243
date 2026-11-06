"""Sealed, explicitly scoped production-trace replay plans (no GPU required).

Mooncake supplies 512-token prefix hashes, not text or model identities. We can
preserve that observed equality while synthesizing token contents for proxy
models. BurstGPT supplies arrivals/model labels/lengths, but no prefix identity.
Neither adapter claims to reproduce the original models or response semantics.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import random


SCHEMA = "hybrid-trace-plan-v1"
MOONCAKE_REVISION = "d750cddafa4b62387ca135949595008c51e05815"
BURSTGPT_REVISION = "d895a53bb7b8ec137d0d2fe203b335835a78c10a"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"invalid {name}: {value!r}")
    return int(value)


def seal(plan):
    body = {k: v for k, v in plan.items() if k != "sha256"}
    return body | {"sha256": hashlib.sha256(canonical(body)).hexdigest()}


def validate_plan(plan):
    if plan.get("schema") != SCHEMA or seal(plan)["sha256"] != plan.get("sha256"):
        raise ValueError("plan schema/hash mismatch")
    _positive(plan["duration_s"], "replay duration")
    ids = set()
    previous = -1.0
    for row in plan["requests"]:
        arrival = row["offset_s"]
        if not math.isfinite(arrival) or not previous <= arrival < plan["duration_s"]:
            raise ValueError("request arrivals must be ordered and inside the window")
        if row["id"] in ids:
            raise ValueError("duplicate request identity")
        ids.add(row["id"])
        previous = arrival
        if plan["model_mapping"].get(row["source"]) != row["target"]:
            raise ValueError("request model mapping differs from sealed mapping")
        _integer(row["input_tokens"], "input tokens", minimum=1)
        _integer(row["output_tokens"], "output tokens", minimum=1)
        if row.get("hash_ids") is not None and len(row["hash_ids"]) != math.ceil(row["input_tokens"] / 512):
            raise ValueError("prefix hash geometry does not cover effective prompt")
    return plan


def _settings(start_s, duration_s, time_scale, input_cap, output_cap, sample_modulus):
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("window start must be finite and nonnegative")
    _positive(duration_s, "window duration")
    _positive(time_scale, "time scale")
    _integer(sample_modulus, "sampling modulus", minimum=1)
    for name, value in [("input cap", input_cap), ("output cap", output_cap)]:
        if value is not None:
            _integer(value, name, minimum=1)
    return {"source_window_start_s": start_s, "source_window_duration_s": duration_s,
            "time_scale": time_scale, "input_cap": input_cap, "output_cap": output_cap,
            "sample_modulus": sample_modulus}


def _finish(requests, *, sources, mapping, settings, counters, seed, kind, fidelity):
    requests.sort(key=lambda row: (row["offset_s"], row["source"], row["source_line"]))
    if not requests:
        raise ValueError("selection produced no replayable requests")
    counts = collections.Counter(row["target"] for row in requests)
    seen = set()
    reused = total = 0
    for row in requests:
        for block in (row.get("hash_ids") or [])[:row["input_tokens"] // 512]:
            key = (row["source"], row["target"], block)
            reused += key in seen
            seen.add(key)
            total += 1
    stats = dict(counters) | {"requests": len(requests), "by_target": dict(counts),
                             "effective_input_tokens": sum(r["input_tokens"] for r in requests),
                             "effective_output_tokens": sum(r["output_tokens"] for r in requests),
                             "observed_full_512_token_blocks": total,
                             "previously_seen_full_512_token_blocks": reused,
                             "observed_block_reuse_fraction": reused / total if total else None}
    stats.update(retained_request_fraction=len(requests)/counters["source_window_requests"],
                 input_clipped_fraction=counters.get("input_clipped_requests", 0)/len(requests),
                 output_clipped_fraction=counters.get("output_clipped_requests", 0)/len(requests),
                 selected_source_input_tokens=sum(r["source_input_tokens"] for r in requests),
                 selected_source_output_tokens=sum(r["source_output_tokens"] for r in requests))
    return validate_plan(seal({"schema": SCHEMA, "kind": kind, "sources": sources,
                              "model_mapping": mapping, "selection": settings, "seed": seed,
                              "duration_s": settings["source_window_duration_s"] / settings["time_scale"],
                              "fidelity": fidelity, "statistics": stats, "requests": requests}))


def mooncake_plan(paths, mapping, *, start_s, duration_s, time_scale=1.0, seed=243,
                  input_cap=None, output_cap=None, sample_modulus=1,
                  upstream_revision=MOONCAKE_REVISION):
    """Compose named traces into explicitly assigned proxy model streams.

    Sampling hashes each observed leading (up to two) block-ID tuple, keeping
    the entire selected group in the window. This is a derived prefix group,
    not an observed session ID. All omitted/clipped requests are counted.
    """
    if set(paths) != set(mapping) or not paths or any(not v for v in mapping.values()):
        raise ValueError("every source needs exactly one nonempty model mapping")
    settings = _settings(start_s, duration_s, time_scale, input_cap, output_cap, sample_modulus)
    settings["sampling"] = "SHA256(seed, source, first up to two hash IDs) mod modulus == 0"
    counters, requests, sources = collections.Counter(), [], []
    for source, path in sorted(paths.items()):
        path = Path(path)
        parents = {}
        nrows = 0
        with path.open() as f:
            for line, text in enumerate(f, 1):
                raw = json.loads(text)
                timestamp = float(raw["timestamp"]) / 1000
                if not math.isfinite(timestamp) or timestamp < 0:
                    raise ValueError(f"invalid timestamp in {source}:{line}")
                n = _integer(raw["input_length"], "source input tokens", minimum=1)
                out = _integer(raw["output_length"], "source output tokens")
                hashes = raw["hash_ids"]
                if len(hashes) != math.ceil(n / 512):
                    raise ValueError(f"prefix hash length mismatch in {source}:{line}")
                parent = None
                for depth, block in enumerate(hashes):
                    _integer(block, "hash ID")
                    identity = (depth, parent)
                    if block in parents and parents[block] != identity:
                        raise ValueError(f"inconsistent prefix hash parent in {source}:{line}")
                    parents[block] = identity
                    parent = block
                nrows += 1
                if not start_s <= timestamp < start_s + duration_s:
                    continue
                counters["source_window_requests"] += 1
                if out == 0:
                    counters["source_zero_output_excluded"] += 1
                    continue
                group = [seed, source, hashes[:2]]
                if int(hashlib.sha256(canonical(group)).hexdigest(), 16) % sample_modulus:
                    counters["prefix_group_sample_excluded"] += 1
                    continue
                effective_n = min(n, input_cap) if input_cap else n
                effective_out = min(out, output_cap) if output_cap else out
                counters["input_clipped_requests"] += effective_n != n
                counters["output_clipped_requests"] += effective_out != out
                counters["input_tokens_removed"] += n - effective_n
                counters["output_tokens_removed"] += out - effective_out
                requests.append({"id": f"{source}:{line}", "source": source,
                                 "target": mapping[source], "source_line": line,
                                 "offset_s": (timestamp - start_s) / time_scale,
                                 "source_timestamp_s": timestamp, "source_input_tokens": n,
                                 "source_output_tokens": out, "input_tokens": effective_n,
                                 "output_tokens": effective_out,
                                 "hash_ids": hashes[:math.ceil(effective_n / 512)]})
        sources.append({"name": source, "sha256": fingerprint(path), "rows_in_file": nrows,
                        "filename": path.name, "upstream_revision": upstream_revision,
                        "url": f"https://github.com/kvcache-ai/Mooncake/blob/{upstream_revision}/"
                               f"FAST25-release/traces/{path.name}"})
    fidelity = {
        "arrivals": "observed timestamps, common window and explicit time scaling",
        "models": "two source streams composed and assigned to proxy models; not observed multi-model routing",
        "lengths": "observed token counts with every explicit cap recorded",
        "prefixes": "observed equality preserved at 512-token block boundaries; token contents synthesized",
        "unknown": ["original model identities", "original prompt text/token IDs", "sub-512-token sharing",
                    "cross-stream production correlation", "original model-dependent inference cost"],
        "selection": "prefix-group sampling changes traffic and reuse; omitted counts recorded; not a full trace replay"}
    return _finish(requests, sources=sources, mapping=mapping, settings=settings,
                   counters=counters, seed=seed, kind="mooncake-trace-composition", fidelity=fidelity)


def burstgpt_plan(path, mapping, *, start_s, duration_s, time_scale=1.0, seed=243,
                  input_cap=None, output_cap=None, upstream_revision=BURSTGPT_REVISION):
    settings = _settings(start_s, duration_s, time_scale, input_cap, output_cap, 1)
    counters, requests = collections.Counter(), []
    nrows = 0
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        required = {"Timestamp", "Model", "Request tokens", "Response tokens"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("BurstGPT CSV is missing required columns")
        for line, raw in enumerate(reader, 2):
            timestamp = float(raw["Timestamp"])
            if not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError(f"invalid timestamp on source line {line}")
            n, out = int(raw["Request tokens"]), int(raw["Response tokens"])
            if n < 0 or out < 0:
                raise ValueError("negative source lengths")
            nrows += 1
            if not start_s <= timestamp < start_s + duration_s:
                continue
            counters["source_window_requests"] += 1
            if not n or not out:
                counters["source_unsuccessful_or_empty_excluded"] += 1
                continue
            source = raw["Model"]
            if source not in mapping:
                raise ValueError(f"unmapped source model {source!r}")
            effective_n = min(n, input_cap) if input_cap else n
            effective_out = min(out, output_cap) if output_cap else out
            counters["input_clipped_requests"] += effective_n != n
            counters["output_clipped_requests"] += effective_out != out
            counters["input_tokens_removed"] += n - effective_n
            counters["output_tokens_removed"] += out - effective_out
            requests.append({"id": f"burstgpt:{line}", "source": source, "target": mapping[source],
                             "source_line": line, "offset_s": (timestamp - start_s) / time_scale,
                             "source_timestamp_s": timestamp, "source_input_tokens": n,
                             "source_output_tokens": out, "input_tokens": effective_n,
                             "output_tokens": effective_out, "log_type": raw.get("Log Type"),
                             "hash_ids": None})
    sources = [{"name": "BurstGPT_1", "sha256": fingerprint(path), "rows_in_file": nrows,
                "upstream_revision": upstream_revision, "license": "CC-BY-4.0",
                "local_filename": Path(path).name,
                "url": f"https://github.com/HPMLL/BurstGPT/blob/{upstream_revision}/data/BurstGPT_1.csv",
                "attribution": "Wang et al., BurstGPT, KDD 2025, doi:10.1145/3711896.3737413"}]
    fidelity = {"arrivals": "observed timestamps, common window and explicit time scaling",
                "models": "observed ChatGPT/GPT-4 labels explicitly mapped to proxy models",
                "lengths": "observed token counts with every explicit cap recorded",
                "prefixes": "unique synthetic prompts; production reuse is unknown and not reconstructed",
                "unknown": ["prompt text", "prefix hashes", "original model-dependent inference cost"]}
    return _finish(requests, sources=sources, mapping=mapping, settings=settings,
                   counters=counters, seed=seed, kind="burstgpt-arrival-length", fidelity=fidelity)


def prompt_tokens(row, valid_token_ids, seed):
    """Reconstruct only published prefix equality; never invent reuse in BurstGPT."""
    if len(valid_token_ids) < 64:
        raise ValueError("at least 64 valid non-special token IDs required")
    parts = []
    for position in range(math.ceil(row["input_tokens"] / 512)):
        block = row["hash_ids"][position] if row.get("hash_ids") is not None else [row["id"], position]
        block_seed = int(hashlib.sha256(canonical([seed, row["source"], row["target"], block])).hexdigest(), 16)
        rng = random.Random(block_seed)
        parts.extend(rng.choices(valid_token_ids, k=512))
    return parts[:row["input_tokens"]]


def write_plan(path, plan):
    validate_plan(plan)
    with Path(path).open("x") as f:
        json.dump(plan, f, indent=2, allow_nan=False)
        f.write("\n")
