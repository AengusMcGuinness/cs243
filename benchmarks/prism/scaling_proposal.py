"""Analytic memory/rate scaling proposal; never configures or runs the GPU server.

The reference is the historical eight-slot artifact, not a verified complete
paper-v3 workload. Observed token rates, runtime overhead, and usable reference
GPU capacity still require measurements. Numeric identities here are conditional
on those inputs and do not establish matching latency or execution traces.
"""

import argparse
import itertools
import json
from pathlib import Path

from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ROOT


REFERENCE_SIZES = (8, 3, 1, 8, 8, 1, 1, 1)
REFERENCE_REPOS = {8: "meta-llama/Llama-3.1-8B", 3: "meta-llama/Llama-3.2-3B",
                   1: "meta-llama/Llama-3.2-1B"}
PROPOSED_REPOS = {8: "Qwen/Qwen2.5-1.5B-Instruct", 3: "Qwen/Qwen2.5-0.5B-Instruct",
                  1: "HuggingFaceTB/SmolLM2-135M"}


def pressure(rows, shared_kv_gib, *, proposed=False):
    """Paper's KVPR formula for supplied token rates; this is not a trace replay."""
    if shared_kv_gib <= 0:
        raise ValueError("Shared KV capacity must be positive")
    return sum(r["token_rate"] * (r["scaled_kv_bytes_per_token"] * r["rate_multiplier"]
                                  if proposed else r["reference_kv_bytes_per_token"])
               / r["tpot_slo_s"] for r in rows) / (shared_kv_gib * 2**30)


def proposal(alpha=.2, reference_capacity_gib=80, runtime_gib_per_engine=.6):
    if not 0 < alpha <= 1 or reference_capacity_gib <= 0 or runtime_gib_per_engine < 0:
        raise ValueError("Invalid design inputs")
    catalog = json.loads((Path(__file__).parent / "configs/model-candidates.json").read_text())
    candidates = {r["repo"]: r for r in catalog["candidates"]}
    info_path = ROOT / "prism/python/sglang/multi_model/utils/model_info.json"
    reference = json.loads(info_path.read_text())
    slos = reference_slos(8)
    slots = []
    for i, size in enumerate(REFERENCE_SIZES):
        name = f"model_{i + 1}"
        original = reference[REFERENCE_REPOS[size]]
        scaled = candidates[PROPOSED_REPOS[size]]
        weight_charge = alpha * original["model_size"]
        ballast = weight_charge - scaled["bf16_weight_gib"]
        if ballast < 0:
            raise ValueError(f"{name}: actual BF16 weights exceed scaled reference weight charge")
        slots.append({"slot": name, "original_repo": REFERENCE_REPOS[size],
                      "proposed_repo": scaled["repo"], "proposed_revision": scaled["revision"],
                      "reference_weights_gib": original["model_size"],
                      "actual_proposed_bf16_weights_gib": scaled["bf16_weight_gib"],
                      "scaled_reference_weights_gib": weight_charge,
                      "required_residency_ballast_gib": ballast,
                      "reference_kv_bytes_per_token": original["cell_size"],
                      "scaled_kv_bytes_per_token": scaled["bf16_kv_bytes_per_token"],
                      "rate_multiplier": alpha * original["cell_size"] / scaled["bf16_kv_bytes_per_token"],
                      "ttft_slo_s": slos[name]["ttft_s"], "tpot_slo_s": slos[name]["tpot_s"]})
    # A four-model-per-GPU illustration, not the unknown original placement.
    # The pressure identity also holds for other matching resident sets.
    left = min(itertools.combinations(range(8), 4), key=lambda ids:
               (max(sum(slots[i]["reference_weights_gib"] for i in ids),
                    sum(slots[i]["reference_weights_gib"] for i in range(8) if i not in ids)), ids))
    placements = [left, tuple(i for i in range(8) if i not in left)]
    budgets = []
    for gpu, indices in enumerate(placements):
        old_weights = sum(slots[i]["reference_weights_gib"] for i in indices)
        reference_kv = reference_capacity_gib - old_weights
        if reference_kv <= 0:
            raise ValueError("Reference resident set has no KV capacity")
        budgets.append({"gpu": gpu, "slots": [slots[i]["slot"] for i in indices],
                        "reference_shared_kv_gib": reference_kv,
                        "scaled_shared_kv_target_gib": alpha * reference_kv,
                        "scaled_weight_charge_gib": alpha * old_weights,
                        "estimated_total_with_engine_overhead_gib":
                            alpha * reference_capacity_gib + len(indices) * runtime_gib_per_engine})
    return {"status": "conditional_analytic_proposal_not_deployed_or_GPU_validated",
            "reference_scope": "Historical eight-slot artifact; not verified full paper-v3 mapping",
            "alpha": alpha, "reference_capacity_gib": reference_capacity_gib,
            "capacity_caveat": "80 GiB is an illustrative design input, not a measured usable H100 budget; replace it and source weight metadata with measured reference values for an empirical match",
            "runtime_gib_per_engine_estimate": runtime_gib_per_engine,
            "slots": slots, "illustrative_two_gpu_placement": budgets,
            "actual_weights_total_gib": sum(r["actual_proposed_bf16_weights_gib"] for r in slots),
            "ballast_total_gib": sum(r["required_residency_ballast_gib"] for r in slots),
            "scaled_weight_charge_total_gib": sum(r["scaled_reference_weights_gib"] for r in slots),
            "identity": "b'_m*t'_m/s_m = alpha*b_m*t_m/s_m; K'_g = alpha*K_g; therefore KVPR'_g = KVPR_g",
            "required_implementation": [
                "Enforce one aggregate physical KV budget per GPU consistently in every compared mode",
                "Allocate explicitly labeled memory ballast per resident model so weight charge equals alpha times reference weight; load/free it with model residency",
                "Reserve runtime overhead outside the logical model-plus-KV budget and measure it",
                "Implement and validate paper-v3 KVPR scheduling; pinned global policy is an older heuristic",
                "Match observed admitted-input plus generated-decode rates, not merely offered request counts",
                "Document non-integer load scaling and altered relative popularity; use enough trace exposure to retain tail statistics"],
            "not_established": ["Exact original production-trace reproduction", "Compute/bandwidth equivalence",
                                "Matching concurrency or latency", "Same SLO attainment", "CUDA compatibility of proposed model mix"],
            "policy": "Keep absolute per-slot TTFT/TPOT SLOs and request lengths; keep calibrated runs separate; no primary configuration change made"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=.2)
    parser.add_argument("--reference-capacity-gib", type=float, default=80)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = proposal(args.alpha, args.reference_capacity_gib)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"actual_weights_gib": result["actual_weights_total_gib"],
                      "ballast_gib": result["ballast_total_gib"],
                      "gpu_budgets": result["illustrative_two_gpu_placement"]}, indent=2))


if __name__ == "__main__":
    main()
