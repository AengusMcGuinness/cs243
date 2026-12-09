#!/usr/bin/env python3
"""Generate Phase 2 RESULTS.md from synced phase2_results data.

Scoring (same as Phase 3):
  - TTFT pass: ttft < 5x base ttft_s
  - TPOT pass: output_len <= 1 OR tpot*1000 < 2x base tpot_ms
  - Both pass: TTFT pass AND TPOT pass
  - Failed requests (success=False): miss on all metrics
  - Expected = 754 x rep

For each workload (long-context, short-answer) and load (1x-4x):
  - Per-seed attainment for prismfix and ours
  - Means over seeds 0-3
  - Paired difference (ours - prismfix) with 95% CI
  - Win count (ours > prismfix) out of 4

Usage: python3 generate_results.py RUNS_DIR > RESULTS.md
  RUNS_DIR should contain base_long.json, base_short.json, and run dirs like
  lc60-{prismfix,ours}-r{1..4}-s{0..3}/, sa-{...}-r{...}-s{...}/
"""
import json, os, sys, glob, math
from collections import defaultdict

PER_REP = 754

def score_run(output_file, base):
    """Score a single run. Returns (ttft_pass, tpot_pass, both_pass, total)."""
    data = json.load(open(output_file))
    ttft_pass = tpot_pass = both_pass = 0
    for r in data:
        model = r.get("model")
        b = base.get(model)
        if not b or not r.get("success", False):
            continue
        ttft_ok = r["ttft"] < 5 * b["ttft_s"]
        out_len = r.get("output_len", 0)
        tpot_ok = out_len <= 1 or (r.get("tpot") is not None and r["tpot"] * 1000 < 2 * b["tpot_ms"])
        ttft_pass += ttft_ok
        tpot_pass += tpot_ok
        both_pass += (ttft_ok and tpot_ok)
    return ttft_pass, tpot_pass, both_pass, len(data)


def find_output_file(run_dir):
    """Find the *_output_requests.json file in a run directory."""
    candidates = glob.glob(os.path.join(run_dir, "*_output_requests.json"))
    if candidates:
        return candidates[0]
    return None


def ci95(diffs):
    """Paired t-interval. Returns (mean, lo, hi)."""
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return mean, float('-inf'), float('inf')
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    # t critical value for 95% CI, df = n-1
    # Using scipy if available, else hardcoded for n=4 (df=3): t=3.182
    try:
        from scipy.stats import t as tdist
        tc = tdist.ppf(0.975, n - 1)
    except ImportError:
        t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
        tc = t_table.get(n - 1, 2.0)
    return mean, mean - tc * se, mean + tc * se


def main():
    runs_dir = sys.argv[1]

    base_long = json.load(open(os.path.join(runs_dir, "base_long.json")))
    base_short = json.load(open(os.path.join(runs_dir, "base_short.json")))

    workloads = [
        ("Long-context", "lc60", base_long),
        ("Short-answer", "sa", base_short),
    ]

    seeds = [0, 1, 2, 3]
    reps = [1, 2, 3, 4]
    arms = ["prismfix", "ours"]

    # Collect all scores: scores[wl_prefix][arm][rep][seed] = (ttft_att, tpot_att, both_att)
    scores = {}
    for wl_name, wl_prefix, base in workloads:
        scores[wl_prefix] = {}
        for arm in arms:
            scores[wl_prefix][arm] = {}
            for rep in reps:
                scores[wl_prefix][arm][rep] = {}
                for seed in seeds:
                    run_name = f"{wl_prefix}-{arm}-r{rep}-s{seed}"
                    run_dir = os.path.join(runs_dir, run_name)
                    expected = PER_REP * rep
                    out_file = find_output_file(run_dir)
                    if out_file is None:
                        scores[wl_prefix][arm][rep][seed] = (0, 0, 0)
                        continue
                    ttft_p, tpot_p, both_p, total = score_run(out_file, base)
                    scores[wl_prefix][arm][rep][seed] = (
                        ttft_p / expected,
                        tpot_p / expected,
                        both_p / expected,
                    )

    # Print
    print("# Phase 2 Results")
    print()
    print("Generated from `~/cs243-runs/20261209-dylan-phase2/`.")
    print()
    print("Scoring: TTFT < 5x solo baseline, TPOT < 2x solo baseline (or output_len <= 1).")
    print("Failed/timed-out requests = misses. Expected = 754 x load.")
    print()
    print("> **1x note:** all 1x runs include 2 timed-out model_8 requests (benchmark")
    print("> idle-deactivation bug), scored as misses in both arms. Seeds 0-1 were")
    print("> retried with the 600s per-request timeout; seeds 2-3 hit the original timeout.")

    for wl_name, wl_prefix, base in workloads:
        print()
        print(f"## {wl_name}")
        print()

        # Per-seed table
        print("### Per-seed attainment")
        print()
        print("| Load | Seed | Arm | TTFT-SLO | TPOT-SLO | Both-SLO |")
        print("|---|---|---|---|---|---|")
        for rep in reps:
            for seed in seeds:
                for arm in arms:
                    t, p, b = scores[wl_prefix][arm][rep][seed]
                    print(f"| {rep}x | {seed} | {arm} | {t:.3f} | {p:.3f} | {b:.3f} |")

        # Means and paired comparison
        print()
        print("### Means and paired comparison (ours - prismfix)")
        print()

        metrics = [("Both-SLO", 2), ("TTFT-SLO", 0), ("TPOT-SLO", 1)]

        for metric_name, metric_idx in metrics:
            print(f"#### {metric_name}")
            print()
            print(f"| Load | prismfix | ours | Diff | 95% CI | Wins |")
            print("|---|---|---|---|---|---|")
            for rep in reps:
                pf_vals = [scores[wl_prefix]["prismfix"][rep][s][metric_idx] for s in seeds]
                ours_vals = [scores[wl_prefix]["ours"][rep][s][metric_idx] for s in seeds]
                diffs = [o - p for o, p in zip(ours_vals, pf_vals)]
                wins = sum(1 for d in diffs if d > 0)

                pf_mean = sum(pf_vals) / len(pf_vals)
                ours_mean = sum(ours_vals) / len(ours_vals)
                mean, lo, hi = ci95(diffs)

                print(f"| {rep}x | {pf_mean:.3f} | {ours_mean:.3f} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {wins}/4 |")
            print()

    # Notes
    print("## Notes")
    print()
    print("- **1x model_8 timeouts**: benchmark idle-deactivation bug causes 2 model_8")
    print("  requests to hang at 1x. Seeds 2-3 have 2 model_8 misses per arm (both")
    print("  arms identical). Seeds 0-1 retried with 600s timeout fix: 0 failures.")
    print("- **DEGRADED runs**: 4x long-context prismfix (all seeds), sa-ours-r1-s2")
    print("  (37 model_3 failures), sa-prismfix-r2-s3 (48 failures). Failed = misses.")
    print("- **Paired design**: prismfix and ours run concurrently on the same box")
    print("  (GPU pairs 0,1 / 2,3), alternating pair assignment by seed for fairness.")


if __name__ == "__main__":
    main()
