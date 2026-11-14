"""Read the authors' numeric SLO tables without importing their GPU runtime."""

import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path

from benchmarks.prism.workload import ARTIFACTS, ROOT

FUNCTIONS = {8: "generate_e2e_benchmark_reqs", 18: "generate_e2e_benchmark_reqs_18m"}
REFERENCE_SOURCE_SHA256 = "f7f033183a39361c05ba586ce6662d4546d7cf663d70b4d508d463706388a267"


def reference_slos(models=8, root=ROOT):
    if models == 2:
        models = 8
    if models not in FUNCTIONS:
        raise ValueError("Reference SLO tables exist only for the 8- and 18-slot mappings")
    path = Path(root) / "prism/benchmark/multi-model/trace.py"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SOURCE_SHA256:
        raise ValueError("Reference SLO source differs from the pinned authors' artifact")
    tree = ast.parse(raw)
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                  and node.name == FUNCTIONS[models])
    tables = {}
    for node in method.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {
                    "model_ttft_slo_baseline_p95", "model_tpot_slo_baseline_p95"}:
                    tables[target.id] = ast.literal_eval(node.value)
    ttft = tables["model_ttft_slo_baseline_p95"]
    tpot = tables["model_tpot_slo_baseline_p95"]
    expected = {f"model_{i+1}" for i in range(models)}
    if set(ttft) != expected or set(tpot) != expected:
        raise ValueError("Incomplete reference SLO table")
    result = {name: {"ttft_s": ttft[name], "tpot_s": tpot[name] / 1000}
              for name in sorted(ttft, key=lambda n: int(n.split("_")[1]))}
    result["_metadata"] = {
        "kind": "authors_reference_absolute", "models": models,
        "source": "prism/benchmark/multi-model/trace.py", "source_method": FUNCTIONS[models],
        "source_commit": ARTIFACTS["prism"]["commit"], "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_line": method.lineno, "units": {"ttft_source": "seconds", "tpot_source": "milliseconds",
                                                  "normalized": "seconds"},
        "l4_recalibrated": False, "paper_v3_numeric_match": "not verified",
        "caveat": ("Source comment says P99 although table variables and paper say P95" if models == 18
                   else "Historical artifact values; paper v3 gives ranges rather than a complete per-model table"),
    }
    return result


def scaled_slos(base, ttft_scale=1, tpot_scale=1, per_model=None):
    per_model = per_model or {}
    if any(model not in base or model.startswith("_") for model in per_model):
        raise ValueError("Scale override references an unknown model slot")
    result = {}
    scales = {}
    for name, values in base.items():
        if name.startswith("_"):
            continue
        local = per_model.get(name, {})
        a = local.get("ttft", ttft_scale)
        b = local.get("tpot", tpot_scale)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0
                   for v in (a, b, values["ttft_s"], values["tpot_s"])):
            raise ValueError("SLO values and scales must be positive and finite")
        result[name] = {"ttft_s": values["ttft_s"] * a, "tpot_s": values["tpot_s"] * b}
        scales[name] = {"ttft": a, "tpot": b}
    result["_metadata"] = {**copy.deepcopy(base.get("_metadata", {})), "applied_scales": scales,
                           "base_thresholds": {k: copy.deepcopy(v) for k, v in base.items() if not k.startswith("_")}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=int, choices=(8, 18), default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reference_slos(args.models), indent=2) + "\n")


if __name__ == "__main__":
    main()
