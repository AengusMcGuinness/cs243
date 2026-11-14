"""Failure-inclusive SLO metrics with separate wall-clock and active-time rates."""

import math


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p
    low = math.floor(index)
    high = math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def union_duration(intervals):
    end = None
    total = 0.0
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("Negative service interval")
        total += max(0.0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


def summarize(rows, base_slos, scale=1.0, offered_duration=0.0):
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("SLO scale must be positive")
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError("Duplicate result IDs")
    for row in rows:
        for metric in ("ttft_s", "tpot_s"):
            if row.get("ok") and (row.get(metric) is None and metric == "ttft_s"):
                raise ValueError("Successful request has no TTFT")
            if row.get(metric) is not None and (not math.isfinite(row[metric]) or row[metric] < 0):
                raise ValueError("Invalid latency")
        if row["model"] not in base_slos:
            raise ValueError(f"Missing dedicated calibration for {row['model']}")
    ok = [r for r in rows if r.get("ok")]
    met_ttft = [r for r in ok if r["ttft_s"] <= base_slos[r["model"]]["ttft_s"] * scale]
    met_tpot = [r for r in ok if r.get("tpot_s") is not None and
                r["tpot_s"] <= base_slos[r["model"]]["tpot_s"] * scale]
    both = set(r["id"] for r in met_ttft) & set(r["id"] for r in met_tpot)
    count = len(rows)
    elapsed = max([offered_duration] + [r.get("end_s", 0.0) for r in rows])
    active = union_duration((r["sent_s"], r["end_s"]) for r in ok)
    tokens = sum(r["output_tokens"] for r in ok)
    return {
        "offered": count, "successful": len(ok), "failed": count - len(ok),
        "ttft_attainment": len(met_ttft) / count if count else None,
        "tpot_attainment": len(met_tpot) / count if count else None,
        "joint_attainment": len(both) / count if count else None,
        "tpot_undefined_successes": sum(r.get("tpot_s") is None for r in ok),
        "slo_scale": scale,
        "slo_provenance": base_slos.get("_metadata", {}),
        "effective_slos": {k: {m: v[m] * scale for m in ("ttft_s", "tpot_s")}
                           for k, v in base_slos.items() if not k.startswith("_")},
        "mean_ttft_s": sum(r["ttft_s"] for r in ok) / len(ok) if ok else None,
        "mean_tpot_s": (sum(r["tpot_s"] for r in ok if r.get("tpot_s") is not None) /
                        sum(r.get("tpot_s") is not None for r in ok))
                       if any(r.get("tpot_s") is not None for r in ok) else None,
        "p50_ttft_s": percentile([r["ttft_s"] for r in ok], .5),
        "p95_ttft_s": percentile([r["ttft_s"] for r in ok], .95),
        "p99_ttft_s": percentile([r["ttft_s"] for r in ok], .99),
        "p95_tpot_s": percentile([r["tpot_s"] for r in ok if r.get("tpot_s") is not None], .95),
        "generated_tokens": tokens, "wall_duration_s": elapsed,
        "wall_tokens_per_s": tokens / elapsed if elapsed else None,
        "wall_requests_per_s": len(ok) / elapsed if elapsed else None,
        "active_duration_s": active,
        "active_tokens_per_s": tokens / active if active else None,
        "active_time_definition": "union of successful HTTP service intervals, including their queue time",
    }


def calibrate(rows, minimum=20):
    models = {r["model"] for r in rows}
    out = {}
    for model in sorted(models):
        offered = [r for r in rows if r["model"] == model]
        valid = [r for r in offered if r.get("ok") and r.get("tpot_s") is not None]
        if len(valid) < minimum or len(valid) != len(offered):
            raise ValueError(f"Insufficient clean dedicated measurements for {model}: {len(valid)}/{len(offered)}")
        out[model] = {"ttft_s": percentile([r["ttft_s"] for r in valid], .95),
                      "tpot_s": percentile([r["tpot_s"] for r in valid], .95),
                      "requests": len(valid), "percentile": 95}
    return out


def parity(left, right):
    left = {r["id"]: r for r in left}
    right = {r["id"]: r for r in right}
    common = sorted(k for k in left.keys() & right.keys() if left[k].get("ok") and right[k].get("ok"))
    mismatches = [k for k in common if left[k].get("output_ids") != right[k].get("output_ids")]
    missing = [k for k in common if not left[k].get("output_ids") or not right[k].get("output_ids")]
    return {"offered_ids_match": left.keys() == right.keys(), "common_success": len(common),
            "common_success_coverage": len(common) / len(left) if left else 0,
            "mismatches": mismatches, "missing_token_ids": missing,
            "passed": left.keys() == right.keys() and bool(common) and not mismatches and not missing}
