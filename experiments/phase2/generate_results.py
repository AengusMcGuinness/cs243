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
  - Means over all available seeds
  - Paired difference (ours - prismfix) with 95% CI
  - Win count (ours > prismfix)

Usage: python3 generate_results.py --primary RUNS_DIR [--extra DIR ...] [--override DIR ...] [--out FILE]
  --primary: main results dir (seeds 0-3, loads 1x-4x), must contain base_long.json/base_short.json
  --extra: additional dirs with extra seed runs (looked up by run name)
  --override: dirs whose runs override same-named runs from --primary or --extra
  --out: output file (default: stdout)

Example:
  python3 generate_results.py \\
    --primary ~/cs243-runs/final/phase2_results \\
    --extra ~/cs243-runs/final/night4_results \\
    --override ~/cs243-runs/final/followon_results \\
    --out experiments/phase2/RESULTS.md
"""
import json, os, sys, glob, math, argparse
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
    try:
        from scipy.stats import t as tdist
        tc = tdist.ppf(0.975, n - 1)
    except ImportError:
        t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
        tc = t_table.get(n - 1, 2.0)
    return mean, mean - tc * se, mean + tc * se


def resolve_run_dir(run_name, search_dirs):
    """Find run_name in search_dirs (last match wins = override priority)."""
    result = None
    for d in search_dirs:
        candidate = os.path.join(d, run_name)
        if os.path.isdir(candidate):
            result = candidate
    return result


def main():
    parser = argparse.ArgumentParser(description="Generate Phase 2 RESULTS.md")
    parser.add_argument("--primary", required=True, help="Primary results dir (has base jsons)")
    parser.add_argument("--extra", nargs="*", default=[], help="Extra seed dirs")
    parser.add_argument("--override", nargs="*", default=[], help="Override dirs (take precedence)")
    parser.add_argument("--out", default=None, help="Output file (default: stdout)")
    # Support legacy positional arg: python3 generate_results.py RUNS_DIR
    parser.add_argument("legacy_dir", nargs="?", default=None)
    args = parser.parse_args()

    if args.legacy_dir and not args.primary:
        args.primary = args.legacy_dir

    primary_dir = args.primary
    # Search order: primary, extra..., override... (last wins in resolve_run_dir)
    search_dirs = [primary_dir] + args.extra + args.override

    base_long = json.load(open(os.path.join(primary_dir, "base_long.json")))
    base_short = json.load(open(os.path.join(primary_dir, "base_short.json")))

    workloads = [
        ("Long-context", "lc60", base_long),
        ("Short-answer", "sa", base_short),
    ]

    all_seeds = [0, 1, 2, 3, 4, 5]
    reps = [1, 2, 3, 4]
    arms = ["prismfix", "ours"]

    # Collect all scores: scores[wl_prefix][arm][rep][seed] = (ttft_att, tpot_att, both_att) or None
    scores = {}
    # Track which seeds actually have data per (wl, rep)
    available_seeds = {}  # (wl_prefix, rep) -> sorted list of seeds

    for wl_name, wl_prefix, base in workloads:
        scores[wl_prefix] = {}
        for arm in arms:
            scores[wl_prefix][arm] = {}
            for rep in reps:
                scores[wl_prefix][arm][rep] = {}
                for seed in all_seeds:
                    run_name = f"{wl_prefix}-{arm}-r{rep}-s{seed}"
                    run_dir = resolve_run_dir(run_name, search_dirs)
                    if run_dir is None:
                        scores[wl_prefix][arm][rep][seed] = None
                        continue
                    expected = PER_REP * rep
                    out_file = find_output_file(run_dir)
                    if out_file is None:
                        scores[wl_prefix][arm][rep][seed] = None
                        continue
                    ttft_p, tpot_p, both_p, total = score_run(out_file, base)
                    scores[wl_prefix][arm][rep][seed] = (
                        ttft_p / expected,
                        tpot_p / expected,
                        both_p / expected,
                    )

    # Determine available seeds: a seed is available for a (wl, rep) if BOTH arms have data
    for wl_name, wl_prefix, base in workloads:
        for rep in reps:
            seeds_ok = []
            for seed in all_seeds:
                if (scores[wl_prefix]["prismfix"][rep][seed] is not None and
                    scores[wl_prefix]["ours"][rep][seed] is not None):
                    seeds_ok.append(seed)
            available_seeds[(wl_prefix, rep)] = seeds_ok

    # Output
    out = open(args.out, "w") if args.out else sys.stdout
    def p(s=""):
        print(s, file=out)

    p("# Phase 2 Results")
    p()
    p("Generated from `~/cs243-runs/final/{phase2_results,night4_results,followon_results}`.")
    p()
    p("Scoring: TTFT < 5x solo baseline, TPOT < 2x solo baseline (or output_len <= 1).")
    p("Failed/timed-out requests = misses. Expected = 754 x load.")
    p()
    p("> **1x note:** all 1x runs include 2 timed-out model_8 requests (benchmark")
    p("> idle-deactivation bug), scored as misses in both arms. Seeds 0-1 were")
    p("> retried with the 600s per-request timeout; seeds 2-3 hit the original timeout.")

    # Seed availability section
    p()
    p("## Seed availability")
    p()
    p("| Workload | Load | Seeds | n |")
    p("|---|---|---|---|")
    for wl_name, wl_prefix, base in workloads:
        for rep in reps:
            seeds_list = available_seeds[(wl_prefix, rep)]
            seeds_str = ", ".join(str(s) for s in seeds_list)
            p(f"| {wl_name} | {rep}x | {seeds_str} | {len(seeds_list)} |")

    for wl_name, wl_prefix, base in workloads:
        p()
        p(f"## {wl_name}")
        p()

        # Per-seed table
        p("### Per-seed attainment")
        p()
        p("| Load | Seed | Arm | TTFT-SLO | TPOT-SLO | Both-SLO |")
        p("|---|---|---|---|---|---|")
        for rep in reps:
            for seed in available_seeds[(wl_prefix, rep)]:
                for arm in arms:
                    t, tp, b = scores[wl_prefix][arm][rep][seed]
                    p(f"| {rep}x | {seed} | {arm} | {t:.3f} | {tp:.3f} | {b:.3f} |")

        # Means and paired comparison
        p()
        p("### Means and paired comparison (ours - prismfix)")
        p()

        metrics = [("Both-SLO", 2), ("TTFT-SLO", 0), ("TPOT-SLO", 1)]

        for metric_name, metric_idx in metrics:
            p(f"#### {metric_name}")
            p()
            p(f"| Load | n | prismfix | ours | Diff | 95% CI | Wins |")
            p("|---|---|---|---|---|---|---|")
            for rep in reps:
                seeds_here = available_seeds[(wl_prefix, rep)]
                n = len(seeds_here)
                pf_vals = [scores[wl_prefix]["prismfix"][rep][s][metric_idx] for s in seeds_here]
                ours_vals = [scores[wl_prefix]["ours"][rep][s][metric_idx] for s in seeds_here]
                diffs = [o - pf for o, pf in zip(ours_vals, pf_vals)]
                wins = sum(1 for d in diffs if d > 0)

                pf_mean = sum(pf_vals) / n
                ours_mean = sum(ours_vals) / n
                mean, lo, hi = ci95(diffs)

                p(f"| {rep}x | {n} | {pf_mean:.3f} | {ours_mean:.3f} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {wins}/{n} |")
            p()

    # Notes
    p("## Notes")
    p()
    p("- **Seeds 0-3** at loads 1x-4x from `phase2_results/`; **seeds 4-5** at 2x-3x")
    p("  from `night4_results/`; **lc60 3x s5** re-run from `followon_results/`.")
    p("- **1x model_8 timeouts**: benchmark idle-deactivation bug causes 2 model_8")
    p("  requests to hang at 1x. Seeds 2-3 have 2 model_8 misses per arm (both")
    p("  arms identical). Seeds 0-1 retried with 600s timeout fix: 0 failures.")
    p("- **DEGRADED runs**: 4x long-context prismfix (all seeds), sa-ours-r1-s2")
    p("  (37 model_3 failures), sa-prismfix-r2-s3 (48 failures). Failed = misses.")
    p("- **Paired design**: prismfix and ours run concurrently on the same box")
    p("  (GPU pairs 0,1 / 2,3), alternating pair assignment by seed for fairness.")

    if args.out:
        out.close()


if __name__ == "__main__":
    main()
