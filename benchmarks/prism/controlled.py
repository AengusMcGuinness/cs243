"""Opt-in controlled pressure experiment; distinct from the requested Llama mix."""

import collections
import hashlib
import json
import math
from pathlib import Path

from benchmarks.prism.scaling_proposal import proposal


def configuration(gpus=2, mode="static", model_root="/models", alpha=.2, reference_capacity_gib=80, *, max_engines_per_gpu=4):
    if not 1 <= max_engines_per_gpu <= 8 or not 1 <= gpus <= 4 or mode not in ("static", "elastic", "local", "prism"):
        raise ValueError("Invalid controlled configuration")
    plan = proposal(alpha, reference_capacity_gib)
    slots = plan["slots"]
    assignments = {g: [] for g in range(gpus)}
    for slot in sorted(slots, key=lambda s: (-s["scaled_reference_weights_gib"], s["slot"])):
        possible = [g for g in assignments if len(assignments[g]) < max_engines_per_gpu]
        if not possible:
            raise ValueError("Controlled profile exceeds the configured engine slots")
        gpu = min(possible, key=lambda g: (sum(s["scaled_reference_weights_gib"] for s in assignments[g]), g))
        assignments[gpu].append(slot)
    capacity = alpha * reference_capacity_gib
    configs = []
    for gpu, resident in assignments.items():
        cache = capacity - sum(s["scaled_reference_weights_gib"] for s in resident)
        if resident and cache <= 0:
            raise ValueError("No shared KV capacity")
        for index, slot in enumerate(resident):
            configs.append({"model_name": slot["slot"],
                            "model_path": str(Path(model_root) / slot["proposed_repo"].split("/")[-1]),
                            "tp_size": 1, "init_placements": [{"gpu_ids": [gpu],
                            "on": mode != "prism" or index == 0,
                            "max_memory_pool_size": cache / len(resident) if mode == "static" else capacity}]})
    return sorted(configs, key=lambda c: c["model_name"]), plan


def resample(rows, slots, seed=243):
    """Seeded Bernoulli thinning + integer copies at unchanged arrival times.

The expectation matches the analytic offered-rate factors. Never described as
observed-rate matching: queueing and execution alter the rates used by KVPR.
No prompt/output lengths, SLOs, or timestamps are shortened.
"""
    factors = {s["slot"]: s["rate_multiplier"] for s in slots}
    if any(not math.isfinite(v) or v <= 0 for v in factors.values()):
        raise ValueError("Invalid rate factors")
    output = []
    for row in rows:
        factor = factors[row["model"]]
        uniform = int.from_bytes(hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()[:8], "big") / 2**64
        copies = math.floor(factor) + (uniform < factor % 1)
        output.extend({**row, "id": f"{row['id']}-pressure{copy}", "source_id": row["id"]}
                      for copy in range(copies))
    counts = collections.Counter(r["model"] for r in output)
    return output, {"method": "seeded Bernoulli thinning plus integer copies at original timestamps",
                    "seed": seed, "target_offered_rate_factors": factors,
                    "counts": {m: counts[m] for m in factors},
                    "low_sample_slots": [m for m in factors if counts[m] < 20],
                    "caveat": "Offered rates only; preserves lengths/SLOs but changes popularity and active groups"}


def write_runtime_spec(path, plan, slos, mode, prefill_profile=None):
    spec = {"schema": 1, "capacity_bytes": int(plan["alpha"] * plan["reference_capacity_gib"] * 2**30),
            "mode": mode, "logical_slab_pages": 3,
            "slots": {s["slot"]: {**s, "weight_charge_bytes": math.ceil(s["scaled_reference_weights_gib"] * 2**30),
                                   "ballast_bytes": math.floor(s["required_residency_ballast_gib"] * 2**30),
                                   "tpot_s": slos[s["slot"]]["tpot_s"]} for s in plan["slots"]},
            "migration_threshold": 0.0,
            "threshold_provenance": "Explicit adaptation; numeric tau not supplied by paper/artifact",
            "prefill_profile": prefill_profile,
            "reference_capacity_caveat": plan["capacity_caveat"]}
    Path(path).write_text(json.dumps(spec, indent=2) + "\n")
    return spec
