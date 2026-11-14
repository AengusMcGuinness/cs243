"""Freeze upstream arrivals and lengths without executing arbitrary pickle globals."""

import argparse
import collections
import hashlib
import json
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = json.loads((Path(__file__).parent / "artifacts.json").read_text())
EIGHT_RANKS = [2, 14, 3, 10, 5, 19, 23, 24]
EIGHTEEN_RANKS = [5, 10, 4, 17, 2, 10, 23, 2, 10, 14, 19, 14, 18, 14, 21, 2, 6, 19]


class TraceRecord:
    """Data-only stand-in for the historical trace's Request class."""


class TraceReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module in {"__main__", "trace"} and name == "Request":
            return TraceRecord
        raise pickle.UnpicklingError(f"Unsupported trace global: {module}.{name}")


def read_trace(path):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != ARTIFACTS["trace_sha256"]:
        raise ValueError("Trace hash differs from pinned upstream artifact")
    with Path(path).open("rb") as source:
        _, requests = TraceReader(source).load()
    return requests, digest


def freeze(path, models=8, replication=1, time_scale=1.0, start=0.0, duration=600.0,
           input_cap=None, output_cap=None):
    if models not in (1, 2, 8, 18) or replication < 1:
        raise ValueError("models must be 1, 2, 8 or 18; replication must be positive")
    if not all(math.isfinite(x) for x in (time_scale, start, duration)) or time_scale <= 0 or duration <= 0:
        raise ValueError("time scale and duration must be positive and finite")
    if any(x is not None and x < 1 for x in (input_cap, output_cap)):
        raise ValueError("Token caps must be positive")
    requests, digest = read_trace(path)
    ranks = EIGHTEEN_RANKS if models == 18 else EIGHT_RANKS[:models]
    rows = []
    for index, req in enumerate(requests):
        if not start <= req.req_time < start + duration:
            continue
        rank = int(req.adapter_dir.rsplit("-", 1)[1])
        for model_index, selected in enumerate(ranks):
            if rank != selected:
                continue
            for copy in range(replication):
                rows.append({
                    "id": f"r{index}-m{model_index + 1}-c{copy}",
                    "model": f"model_{model_index + 1}",
                    "offset_s": (req.req_time - start) * time_scale,
                    "prompt": req.prompt,
                    "input_tokens": min(req.prompt_len, input_cap) if input_cap else req.prompt_len,
                    "output_tokens": min(req.output_len, output_cap) if output_cap else req.output_len,
                    "source_input_tokens": req.prompt_len,
                    "source_output_tokens": req.output_len,
                    "source_rank": rank,
                })
    rows.sort(key=lambda r: (r["offset_s"], r["id"]))
    if not rows:
        raise ValueError("No requests in selected source window")
    metadata = {
        "source_sha256": digest, "source_identity": ARTIFACTS["trace_identity"],
        "models": models, "selected_ranks": ranks, "replication": replication,
        "time_scale": time_scale, "start_s": start, "source_duration_s": duration,
        "duration_s": duration * time_scale, "input_cap": input_cap, "output_cap": output_cap,
        "requests": len(rows), "per_model": dict(collections.Counter(r["model"] for r in rows)),
        "deviations": [
            "Original model identities mapped to smaller independent model instances",
            "Prompt token IDs are materialized with each proxy tokenizer before replay",
            "18-model mapping reuses upstream ranks, without upstream's extra +/-10s offsets",
            "Bundled trace has dummy prompts; Hyperbolic/Arena-Chat provenance is unverified",
        ],
    }
    return rows, metadata


def write_plan(rows, metadata, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    output.write_text(raw)
    metadata = {**metadata, "plan_sha256": hashlib.sha256(raw.encode()).hexdigest()}
    output.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def constant_workload(duration=600, request_rate=4, models=2, input_tokens=128, output_tokens=128):
    """Figure 14 adaptation: constant aggregate rate, alternating independent 3B instances."""
    if not all(math.isfinite(x) and x > 0 for x in (duration, request_rate)) or models < 1:
        raise ValueError("Positive duration, rate and model count required")
    rows = [{"id": f"constant-{i}", "model": f"model_{i % models + 1}",
             "offset_s": i / request_rate, "prompt": "Hello " * input_tokens,
             "input_tokens": input_tokens, "output_tokens": output_tokens}
            for i in range(math.ceil(duration * request_rate)) if i / request_rate < duration]
    return rows, {"source_identity": "controlled constant-rate diagnostic; lengths not specified in paper",
                  "requests": len(rows), "duration_s": duration, "request_rate": request_rate,
                  "models": models, "input_tokens": input_tokens, "output_tokens": output_tokens,
                  "deviations": ["L4 replaces paper A100-40G", "128/128 lengths are an explicit diagnostic choice"]}


def external_plan(path, models, replication, duration, input_cap=None, output_cap=None):
    """Read an explicitly identified paper trace; preserve timing and record every cap."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    if meta.get("original_production") is not True or meta.get("slot_count") != models:
        raise ValueError("Original trace identity and matching slot_count are required")
    if meta["duration_s"] < duration:
        raise ValueError("Source observation is shorter than the figure's requested exposure")
    raw = path.read_bytes()
    source = [json.loads(line) for line in raw.decode().splitlines()]
    if len({r["id"] for r in source}) != len(source):
        raise ValueError("Duplicate source request IDs")
    rows = []
    for row in source:
        if row["model"] not in {f"model_{i+1}" for i in range(models)}:
            raise ValueError("Trace has an unmapped model slot")
        if not math.isfinite(row["offset_s"]) or row["offset_s"] < 0:
            raise ValueError("Invalid source arrival")
        if row["offset_s"] >= duration:
            continue
        if row["input_tokens"] < 1 or row["output_tokens"] < 1:
            raise ValueError("Invalid token lengths")
        for copy in range(replication):
            rows.append({**row, "id": f"{row['id']}-c{copy}",
                         "source_input_tokens": row["input_tokens"], "source_output_tokens": row["output_tokens"],
                         "input_tokens": min(input_cap, row["input_tokens"]) if input_cap else row["input_tokens"],
                         "output_tokens": min(output_cap, row["output_tokens"]) if output_cap else row["output_tokens"]})
    if not rows:
        raise ValueError("No offered requests in figure window")
    return sorted(rows, key=lambda r: (r["offset_s"], r["id"])), {
        **meta, "source_identity": meta["identity"], "source_sha256": hashlib.sha256(raw).hexdigest(),
        "duration_s": duration, "requests": len(rows), "replication": replication,
        "input_cap": input_cap, "output_cap": output_cap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=ROOT / "prism/benchmark/multi-model/real_trace.pkl")
    parser.add_argument("--models", type=int, default=8)
    parser.add_argument("--replication", type=int, default=1)
    parser.add_argument("--time-scale", type=float, default=1)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--input-cap", type=int)
    parser.add_argument("--output-cap", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, meta = freeze(args.trace, args.models, args.replication, args.time_scale,
                        args.start, args.duration, args.input_cap, args.output_cap)
    print(json.dumps(write_plan(rows, meta, args.out), indent=2))


if __name__ == "__main__":
    main()
