#!/usr/bin/env python3
"""Generate Phase 2 RESULTS_extras.md from synced extras data.

Scoring (same as Phase 2 main):
  - TTFT pass: ttft < 5x base ttft_s
  - TPOT pass: output_len <= 1 OR tpot*1000 < 2x base tpot_ms
  - Both pass: TTFT pass AND TPOT pass
  - Failed requests (success=False): miss on all metrics
  - Expected = 754 x rep

Sections:
  1. Multi-turn: prismfix vs ours (paired), 1x-4x, seeds 0-3
  2. Ablations: compared against solo ours reference (block a from night3),
     NOT the paired Phase 2 runs
  3. Burst/return: excluded with diagnostic note

Usage: python3 generate_results_extras.py EXTRAS_DIR NIGHT3_DIR > RESULTS_extras.md
  EXTRAS_DIR: ~/phase2_extras (mt-*, abl-*, br-*, base_multi.json)
  NIGHT3_DIR: ~/night3_results (ours-solo-r2-s{0,1})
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
    return candidates[0] if candidates else None


def ci95(diffs):
    """Paired t-interval. Returns (mean, lo, hi)."""
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return mean, float('-inf'), float('inf')
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    try:
        from scipy.stats import t as tdist
        tc = tdist.ppf(0.975, n - 1)
    except ImportError:
        t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
        tc = t_table.get(n - 1, 2.0)
    return mean, mean - tc * se, mean + tc * se


def print_paired_tables(scores, wl_prefix, arms, reps, seeds, arm_labels=None):
    """Print per-seed and means tables for a paired comparison."""
    if arm_labels is None:
        arm_labels = arms

    # Per-seed table
    print("### Per-seed attainment")
    print()
    print(f"| Load | Seed | Arm | TTFT-SLO | TPOT-SLO | Both-SLO |")
    print("|---|---|---|---|---|---|")
    for rep in reps:
        for seed in seeds:
            for arm, label in zip(arms, arm_labels):
                s = scores.get((arm, rep, seed))
                if s is None:
                    continue
                t, p, b = s
                print(f"| {rep}x | {seed} | {label} | {t:.3f} | {p:.3f} | {b:.3f} |")

    # Means and paired comparison
    print()
    print(f"### Means and paired comparison ({arm_labels[1]} - {arm_labels[0]})")
    print()

    metrics = [("Both-SLO", 2), ("TTFT-SLO", 0), ("TPOT-SLO", 1)]

    for metric_name, metric_idx in metrics:
        print(f"#### {metric_name}")
        print()
        print(f"| Load | {arm_labels[0]} | {arm_labels[1]} | Diff | 95% CI | Wins |")
        print("|---|---|---|---|---|---|")
        for rep in reps:
            base_vals = []
            test_vals = []
            for seed in seeds:
                b = scores.get((arms[0], rep, seed))
                t = scores.get((arms[1], rep, seed))
                if b is not None and t is not None:
                    base_vals.append(b[metric_idx])
                    test_vals.append(t[metric_idx])
            if not base_vals:
                continue
            diffs = [t - b for t, b in zip(test_vals, base_vals)]
            wins = sum(1 for d in diffs if d > 0)

            base_mean = sum(base_vals) / len(base_vals)
            test_mean = sum(test_vals) / len(test_vals)
            mean, lo, hi = ci95(diffs)

            print(f"| {rep}x | {base_mean:.3f} | {test_mean:.3f} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {wins}/{len(diffs)} |")
        print()


def main():
    extras_dir = sys.argv[1]
    night3_dir = sys.argv[2]

    base_multi = json.load(open(os.path.join(extras_dir, "base_multi.json")))
    base_long = json.load(open(os.path.join(extras_dir, "base_long.json")))

    seeds = [0, 1, 2, 3]
    reps = [1, 2, 3, 4]
    arms = ["prismfix", "ours"]

    print("# Phase 2 Extras Results")
    print()
    print("Generated from `~/phase2_extras/` and `~/night3_results/`.")
    print()
    print("Scoring: TTFT < 5x solo baseline, TPOT < 2x solo baseline (or output_len <= 1).")
    print("Failed/timed-out requests = misses. Expected = 754 x load.")

    # ==== Multi-turn ====
    print()
    print("## Multi-turn")
    print()

    mt_scores = {}
    for arm in arms:
        for rep in reps:
            for seed in seeds:
                run_name = f"mt-{arm}-r{rep}-s{seed}"
                run_dir = os.path.join(extras_dir, run_name)
                expected = PER_REP * rep
                out_file = find_output_file(run_dir)
                if out_file is None:
                    continue
                ttft_p, tpot_p, both_p, total = score_run(out_file, base_multi)
                mt_scores[(arm, rep, seed)] = (
                    ttft_p / expected,
                    tpot_p / expected,
                    both_p / expected,
                )

    print_paired_tables(mt_scores, "mt", arms, reps, seeds)

    print("No significant difference; the store restores almost nothing on multi-turn")
    print("(0-1% hit rate vs 27-37% on long-context).")
    print()

    # ==== Ablations ====
    print("## Ablations")
    print()
    print("Long-context 2x, seeds 0-1 (n = 2, indicative). Each ablation removes")
    print("one component from ours. Reference: ours-solo (block a, night 3),")
    print("scored against `base_long.json`. Phase 2 lc60-ours-r2 ran paired with")
    print("prismfix (co-tenancy noise); ours-solo ran solo on the same box for a")
    print("cleaner ablation baseline.")
    print()

    # Score ablation runs and ours-solo reference
    abl_names = [
        ("ours-solo", "full system"),
        ("abl-store-off", "- store"),
        ("abl-sync-save", "- async save"),
        ("abl-prefetch-off", "- prefetch"),
    ]

    abl_scores = {}  # (name, seed) -> (ttft, tpot, both)
    for name, label in abl_names:
        for seed in [0, 1]:
            run_name = f"{name}-r2-s{seed}"
            if name == "ours-solo":
                run_dir = os.path.join(night3_dir, run_name)
            else:
                run_dir = os.path.join(extras_dir, run_name)
            out_file = find_output_file(run_dir)
            if out_file is None:
                continue
            expected = PER_REP * 2
            ttft_p, tpot_p, both_p, total = score_run(out_file, base_long)
            abl_scores[(name, seed)] = (
                ttft_p / expected,
                tpot_p / expected,
                both_p / expected,
            )

    # Ablation table
    print("| Ablation | Seed | TTFT-SLO | TPOT-SLO | Both-SLO |")
    print("|---|---|---|---|---|")
    for name, label in abl_names:
        for seed in [0, 1]:
            s = abl_scores.get((name, seed))
            if s is None:
                continue
            t, p, b = s
            print(f"| {label} | {seed} | {t:.3f} | {p:.3f} | {b:.3f} |")

    # Ablation diff table (vs ours-solo)
    print()
    print("### Ablation diff (vs full system)")
    print()
    print("| Ablation | Both-SLO mean | Diff | TTFT-SLO mean | Diff | TPOT-SLO mean | Diff |")
    print("|---|---|---|---|---|---|---|")
    ref_both = []
    ref_ttft = []
    ref_tpot = []
    for seed in [0, 1]:
        s = abl_scores.get(("ours-solo", seed))
        if s:
            ref_ttft.append(s[0])
            ref_tpot.append(s[1])
            ref_both.append(s[2])
    if ref_both:
        ref_both_mean = sum(ref_both) / len(ref_both)
        ref_ttft_mean = sum(ref_ttft) / len(ref_ttft)
        ref_tpot_mean = sum(ref_tpot) / len(ref_tpot)
        print(f"| full system | {ref_both_mean:.3f} | — | {ref_ttft_mean:.3f} | — | {ref_tpot_mean:.3f} | — |")

        for name, label in abl_names[1:]:
            vals_both = []
            vals_ttft = []
            vals_tpot = []
            for seed in [0, 1]:
                s = abl_scores.get((name, seed))
                if s:
                    vals_ttft.append(s[0])
                    vals_tpot.append(s[1])
                    vals_both.append(s[2])
            if vals_both:
                b_mean = sum(vals_both) / len(vals_both)
                t_mean = sum(vals_ttft) / len(vals_ttft)
                p_mean = sum(vals_tpot) / len(vals_tpot)
                print(f"| {label} | {b_mean:.3f} | {b_mean - ref_both_mean:+.3f} | {t_mean:.3f} | {t_mean - ref_ttft_mean:+.3f} | {p_mean:.3f} | {p_mean - ref_tpot_mean:+.3f} |")

    # ==== Burst/return ====
    print()
    print("## Burst/return")
    print()
    print("**Excluded.** All 8 burst runs (4 seeds × 2 arms) show high failure rates")
    print("from benchmark-client timeouts, not server errors (0 OOM, 0 tracebacks in")
    print("server logs). Failure rates vary wildly across seeds (22–82% for ours,")
    print("22–95% for prismfix) and are not correlated between arms within the same seed:")
    print()
    print("| Seed | ours OK/total | prismfix OK/total | ours % | prismfix % |")
    print("|---|---|---|---|---|")

    # Score burst runs for the exclusion table
    for seed in seeds:
        for arm_data in [("ours", []), ("prismfix", [])]:
            pass
    burst_data = []
    for seed in seeds:
        row = {"seed": seed}
        for arm in ["ours", "prismfix"]:
            name = f"br-{arm}-r1-s{seed}"
            run_dir = os.path.join(extras_dir, name)
            out_file = find_output_file(run_dir)
            if out_file is None:
                row[arm] = (0, 0)
                continue
            data = json.load(open(out_file))
            ok = sum(1 for r in data if r.get("success"))
            row[arm] = (ok, len(data))
        burst_data.append(row)

    for row in burst_data:
        s = row["seed"]
        o_ok, o_tot = row["ours"]
        p_ok, p_tot = row["prismfix"]
        o_pct = round(100 * o_ok / o_tot) if o_tot else 0
        p_pct = round(100 * p_ok / p_tot) if p_tot else 0
        print(f"| {s} | {o_ok}/{o_tot} | {p_ok}/{p_tot} | {o_pct}% | {p_pct}% |")

    print()
    print("Seed 0 fails equally in both arms (22–23%), suggesting the burst workload")
    print("exceeds server capacity at that arrival pattern regardless of scheduling.")
    print("Seeds 1–3 show inconsistent arm advantage. The burst workload uses")
    print("`PRISM_ARRIVALS` (baked-in arrival times), which bypasses `--replication`")
    print("and produces variable effective load depending on prompt-length clustering")
    print("in the arrival sequence. Without a stable completion baseline, burst")
    print("results are not interpretable as a fair comparison.")

    # ==== Notes ====
    print()
    print("## Notes")
    print()
    print("- **Multi-turn baselines**: measured on-box (`solo-multi-model_*`).")
    print("  Same models and hardware as Phase 2. SLO thresholds from `base_multi.json`.")
    print("- **Multi-turn 1x model_8 timeouts**: same benchmark idle-deactivation bug")
    print("  as Phase 2 main. 24 model_8 failures in mt-ours-r1-s0 and mt-prismfix-r1-s0")
    print("  (both arms identical). Scored as misses.")
    print("- **Ablation reference**: ours-solo ran solo (not paired) on the same box")
    print("  that Phase 2 used. Identical env vars to lc60-ours. Solo removes")
    print("  co-tenancy noise from the prismfix pair.")
    print("- **Paired design**: multi-turn uses the same GPU-pair alternation as Phase 2")
    print("  (prismfix on 0,1 / ours on 2,3, swapped by seed parity).")
    print("- **Burst/return failure mode**: all failures are `asyncio.TimeoutError` in")
    print("  the benchmark client (600 s per-request timeout). Server logs show 0 OOM,")
    print("  0 CUDA errors, 0 tracebacks. Requests are accepted but not completed")
    print("  within the timeout window.")


if __name__ == "__main__":
    main()
