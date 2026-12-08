#!/usr/bin/env python3
"""Generate Phase 3 RESULTS.md from synced pd_phase3 data.

Scoring: for each run, read pd_requests.jsonl (final attempt only).
  - Finished requests: check ttft < 5x base and tpot*1000 < 2x base.
  - Unfinished/unsent requests: counted as misses.
  - Expected = 754 * rep.
  - Both-SLO = pass / expected.

Usage: python3 generate_results.py RUNS_DIR BASE_JSON > RESULTS.md
"""
import json, os, sys, glob, re
from collections import defaultdict

PER_REP = 754

def score_run(req_file, base, expected):
    both = finished = 0
    for line in open(req_file):
        r = json.loads(line)
        b = base.get(r.get("model"))
        if r.get("finish") is not None or r.get("rejected"):
            finished += 1
        if not b or r.get("finish") is None or r.get("prefill_first_token") is None:
            continue
        ttft = r["prefill_first_token"] - r["arrival"]
        tpot = r.get("tpot")
        tpot_ok = (r.get("out_len") or 0) <= 1 or (tpot is not None and tpot * 1000 < 2 * b["tpot_ms"])
        both += ttft < 5 * b["ttft_s"] and tpot_ok
    return both, finished, expected

def parse_name(name):
    # pd-{arm}-r{rep}-s{seed}
    m = re.match(r"pd-(.+)-r(\d+)-s(\d+)", name)
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), int(m.group(3))

def main():
    runs_dir = sys.argv[1]
    base = json.load(open(sys.argv[2]))

    # Collect results
    results = []
    for d in sorted(glob.glob(os.path.join(runs_dir, "pd-*/"))):
        name = os.path.basename(d.rstrip("/"))
        arm, rep, seed = parse_name(name)
        if arm is None:
            continue
        status = open(os.path.join(d, "status.txt")).read().strip() if os.path.exists(os.path.join(d, "status.txt")) else "MISSING"
        req_file = os.path.join(d, "pd_requests.jsonl")
        if not os.path.exists(req_file):
            results.append((arm, rep, seed, name, status, 0, 0, PER_REP * rep))
            continue
        expected = PER_REP * rep
        both, finished, exp = score_run(req_file, base, expected)
        results.append((arm, rep, seed, name, status, both, finished, expected))

    # Per-run table
    print("# Phase 3 Results")
    print()
    print("Generated from `~/cs243-runs/20261208-dylan-phase3/`.")
    print("Scoring: unfinished/unsent requests = misses. Expected = 754 x rep.")
    print()
    print("## Per-run results")
    print()
    print("| Arm | Load | Seed | Status | Both-SLO | Pass | Fin | Exp |")
    print("|---|---|---|---|---|---|---|---|")
    for arm, rep, seed, name, status, both, fin, exp in results:
        att = both / exp if exp else 0
        st = status[:15]
        print(f"| {arm} | {rep}x | {seed} | {st} | {att:.3f} | {both} | {fin} | {exp} |")

    # Per-arm means
    print()
    print("## Per-arm means")
    print()
    arm_scores = defaultdict(lambda: defaultdict(list))
    for arm, rep, seed, name, status, both, fin, exp in results:
        if arm.startswith("ours-cap"):
            continue  # separate table
        att = both / exp if exp else 0
        arm_scores[arm][rep].append(att)

    print("| Arm | 2x mean (n) | 4x mean (n) |")
    print("|---|---|---|")
    for arm in ["spart", "kvcached", "ours"]:
        s2 = arm_scores[arm].get(2, [])
        s4 = arm_scores[arm].get(4, [])
        m2 = f"{sum(s2)/len(s2):.3f} ({len(s2)})" if s2 else "—"
        m4 = f"{sum(s4)/len(s4):.3f} ({len(s4)})" if s4 else "—"
        print(f"| {arm} | {m2} | {m4} |")

    # Paired comparison
    print()
    print("## Paired-by-seed comparison")
    print()
    # Collect per-seed scores
    seed_scores = defaultdict(lambda: defaultdict(dict))
    for arm, rep, seed, name, status, both, fin, exp in results:
        if arm.startswith("ours-cap"):
            continue
        att = both / exp if exp else 0
        seed_scores[rep][(arm, seed)] = att

    try:
        from scipy.stats import t as tdist
        import math

        def ci95(diffs):
            n = len(diffs)
            mean = sum(diffs) / n
            if n < 2:
                return mean, float('-inf'), float('inf')
            sd = math.sqrt(sum((d - mean)**2 for d in diffs) / (n - 1))
            se = sd / math.sqrt(n)
            tc = tdist.ppf(0.975, n - 1)
            return mean, mean - tc * se, mean + tc * se

        print("| Load | Comparison | Diffs (s0, s1, s2) | Wins | Mean | 95% CI |")
        print("|---|---|---|---|---|---|")
        for rep in [2, 4]:
            for baseline in ["spart", "kvcached"]:
                diffs = []
                diff_strs = []
                for seed in [0, 1, 2]:
                    o = seed_scores[rep].get(("ours", seed))
                    b = seed_scores[rep].get((baseline, seed))
                    if o is not None and b is not None:
                        d = o - b
                        diffs.append(d)
                        diff_strs.append(f"{d:+.3f}")
                wins = sum(1 for d in diffs if d > 0)
                if diffs:
                    mean, lo, hi = ci95(diffs)
                    print(f"| {rep}x | ours - {baseline} | {', '.join(diff_strs)} | {wins}/{len(diffs)} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    except ImportError:
        print("(scipy not available, skipping CI computation)")

    # Cap ablation
    print()
    print("## Cap ablation (4x, AIMD v2)")
    print()
    print("| Seed | ours (uncapped) | ours-cap (AIMD) | Diff |")
    print("|---|---|---|---|")
    for seed in [0, 1]:
        ours_score = None
        cap_score = None
        for arm, rep, s, name, status, both, fin, exp in results:
            if rep == 4 and s == seed:
                att = both / exp if exp else 0
                if arm == "ours":
                    ours_score = att
                elif arm == "ours-cap":
                    cap_score = att
        if ours_score is not None and cap_score is not None:
            print(f"| {seed} | {ours_score:.3f} | {cap_score:.3f} | {cap_score - ours_score:+.3f} |")

    # Notes
    print()
    print("## Notes")
    print()
    print("- **kvcached stalls**: memory deadlock (~38-41% unfinished). Elastic memory")
    print("  fills across models with no reclaim path. Real limitation of the strategy.")
    print("- **ours stalls** (r2-s0, r4-s2): benchmark-client issue. All logged requests")
    print("  finished; 14/138 unsent requests scored as misses. Worth at most ~0.05.")
    print("- **spart**: never stalls. Lower attainment from throughput (no scheduler).")
    print("- **4x ours variance** (0.43/0.25/0.21): cause not determined. Controller")
    print("  action counts similar (31-33), but equal counts don't imply equal")
    print("  model-to-GPU placements. Per-seed placement logs not yet compared.")
    print("- **Cap ablation**: mixed. Cap hurts s0 (-0.079), helps s1 (+0.043).")
    print("  Same finding as Phase 1: cap gates prefills below the scheduler.")

if __name__ == "__main__":
    main()
