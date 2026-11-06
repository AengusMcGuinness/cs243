#!/usr/bin/env python3
"""Check trace replay comparability and report every mode's failures/coverage.

This verifies client-side plans, models, prompts, deadlines and common outputs.
It does not replace native GPU cap/geometry validation or establish cache
correctness for requests that fail in one mode and succeed in another.
"""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.trace_replay import summarize
from benchmarks.trace_workload import validate_plan


def compare(results, required_labels, baseline_label="static", expected_plan_hashes=None):
    if baseline_label not in required_labels or len(set(required_labels)) != len(required_labels):
        raise ValueError("distinct required labels must include the baseline")
    groups = {}
    errors = []
    for result in results:
        key = result.get("plan_sha256")
        label = result.get("label")
        if not key or label not in required_labels:
            errors.append("missing plan hash or unexpected policy label")
            continue
        group = groups.setdefault(key, {})
        if label in group:
            errors.append(f"duplicate case for {key}:{label}")
        group[label] = result
    if expected_plan_hashes is not None and set(groups) != set(expected_plan_hashes):
        errors.append("result windows differ from the prespecified plan matrix")
    comparisons = []
    for key, modes in sorted(groups.items()):
        missing = sorted(set(required_labels)-set(modes))
        if missing:
            errors.append(f"missing policy cases for {key}: {missing}")
            continue
        base = modes[baseline_label]
        base_rows = {r["id"]: r for r in base["requests"]}
        for label, result in sorted(modes.items()):
            rows = {r["id"]: r for r in result["requests"]}
            if len(rows) != len(result["requests"]):
                errors.append(f"duplicate request records for {key}:{label}")
            if set(rows) != set(base_rows) or set(rows) != set(result.get("prompt_hashes", {})):
                errors.append(f"request population differs for {key}:{label}")
            for field in ["client", "model_tokenizers", "prompt_hashes", "fidelity"]:
                if field not in result or result[field] != base.get(field):
                    errors.append(f"{field} differs for {key}:{label}")
            for field in ["slo_ttft_s", "slo_tpot_s"]:
                if result["summary"][field] != base["summary"][field]:
                    errors.append(f"SLO thresholds differ for {key}:{label}")
            summary = result["summary"]
            recalculated = summarize(result["requests"], summary["elapsed_including_drain_s"],
                                    ttft_slo_s=summary["slo_ttft_s"], tpot_slo_s=summary["slo_tpot_s"])
            if summary != recalculated:
                errors.append(f"summary differs from request records for {key}:{label}")
            common = [rid for rid in set(rows)&set(base_rows) if rows[rid]["ok"] and base_rows[rid]["ok"]]
            mismatches = [rid for rid in common if rows[rid].get("output_sha256") != base_rows[rid].get("output_sha256")
                          or not rows[rid].get("output_sha256")]
            if mismatches:
                errors.append(f"common-success output mismatch for {key}:{label}")
            comparisons.append({"plan_sha256": key, "label": label, "summary": summary,
                                "common_successes_with_baseline": len(common),
                                "common_success_output_mismatches": mismatches,
                                "common_success_parity_coverage": len(common)/len(base_rows) if base_rows else 0,
                                "same_success_population_as_baseline":
                                    {rid for rid, r in rows.items() if r["ok"]} ==
                                    {rid for rid, r in base_rows.items() if r["ok"]}})
    return {"schema": "hybrid-trace-comparison-v1", "client_comparison_valid": bool(groups) and not errors,
            "errors": errors, "required_labels": required_labels, "planned_windows": len(groups),
            "cases": comparisons,
            "limitations": ["No native geometry or physical GPU budget audit is implied by this client check",
                            "Output parity covers common successful requests only; failed populations are reported",
                            "p95 excludes failed requests, while SLO attainment includes every offered request",
                            "These are source windows, not repeated independent trials of one workload"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--required-labels", nargs="+", required=True)
    p.add_argument("--baseline-label", default="static")
    p.add_argument("--plans", type=Path, nargs="+", required=True,
                   help="all prespecified plans, so a wholly missing window cannot disappear")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    plans = [validate_plan(json.loads(path.read_text())) for path in a.plans]
    result = compare([json.loads(path.read_text()) for path in a.results], a.required_labels,
                     a.baseline_label, [plan["sha256"] for plan in plans])
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"valid": result["client_comparison_valid"], "errors": result["errors"]}, indent=2))
    if not result["client_comparison_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
