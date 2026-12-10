#!/usr/bin/env python3
"""Generate Phase 3 RESULTS.md from synced pd_phase3 and night3 data.

Scoring: for each run, read pd_requests.jsonl (final attempt only).
  - Finished requests: check ttft < 5x base and tpot*1000 < 2x base.
  - Unfinished/unsent requests: counted as misses.
  - Expected = 754 * rep.
  - Both-SLO = pass / expected.

Usage: python3 generate_results.py PHASE3_DIR NIGHT3_DIR KVCV_DIR BASE_JSON [EXTRA_DIR] > RESULTS.md
  PHASE3_DIR: ~/cs243-runs/20261208-dylan-phase3 (original runs, seeds 0-2)
  NIGHT3_DIR: ~/night3_results (ours-timeout re-runs, kvcached-rq, kvcv-hr)
  KVCV_DIR:   ~/pd_kvcv_eval (kvcv eval runs)
  BASE_JSON:  base_long.json
  EXTRA_DIR:  ~/pd_phase3_extra (seeds 3-5, optional)

Re-run rule: runs that hung under the old 6 h client timeout are replaced
by their re-run with the 600 s client, whatever the re-run scores.
"""
import json, os, sys, glob, re, math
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
    m = re.match(r"pd-(.+)-r(\d+)-s(\d+)", name)
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), int(m.group(3))

def ci95(diffs):
    n = len(diffs)
    mean = sum(diffs) / n
    if n < 2:
        return mean, float('-inf'), float('inf')
    sd = math.sqrt(sum((d - mean)**2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    try:
        from scipy.stats import t as tdist
        tc = tdist.ppf(0.975, n - 1)
    except ImportError:
        t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
        tc = t_table.get(n - 1, 2.0)
    return mean, mean - tc * se, mean + tc * se

def collect_runs(directory, base):
    """Collect scored runs from a directory."""
    results = {}
    for d in sorted(glob.glob(os.path.join(directory, "pd-*/"))):
        name = os.path.basename(d.rstrip("/"))
        arm, rep, seed = parse_name(name)
        if arm is None:
            continue
        st_path = os.path.join(d, "status.txt")
        status = open(st_path).read().strip() if os.path.exists(st_path) else "MISSING"
        req_file = os.path.join(d, "pd_requests.jsonl")
        if not os.path.exists(req_file):
            results[name] = (arm, rep, seed, name, status, 0, 0, PER_REP * rep)
            continue
        expected = PER_REP * rep
        both, fin, exp = score_run(req_file, base, expected)
        results[name] = (arm, rep, seed, name, status, both, fin, expected)
    return results

def main():
    phase3_dir = sys.argv[1]
    night3_dir = sys.argv[2]
    kvcv_dir = sys.argv[3]
    base = json.load(open(sys.argv[4]))
    extra_dir = sys.argv[5] if len(sys.argv) > 5 else None

    # Collect all runs
    phase3_runs = collect_runs(phase3_dir, base)
    night3_runs = collect_runs(night3_dir, base)
    kvcv_runs = collect_runs(kvcv_dir, base)
    extra_runs = collect_runs(extra_dir, base) if extra_dir else {}

    # Apply re-run rule: replace ours r2-s0 and r4-s2 with timeout re-runs
    core_results = dict(phase3_runs)
    # Merge extra seeds (3-5)
    core_results.update(extra_runs)
    # Map ours-timeout back to ours
    for name, data in night3_runs.items():
        arm = data[0]
        if arm == "ours-timeout":
            rep, seed = data[1], data[2]
            orig_name = f"pd-ours-r{rep}-s{seed}"
            new_status = data[4] + " (600s re-run)"
            core_results[orig_name] = ("ours", rep, seed, orig_name, new_status, data[5], data[6], data[7])

    # Build ordered results list for the core 3-arm table
    core_arms = ["kvcached", "ours-cap", "ours", "spart"]
    results = []
    for name in sorted(core_results):
        arm = core_results[name][0]
        if arm in core_arms:
            results.append(core_results[name])

    # Print
    print("# Phase 3 Results")
    print()
    sources = "`~/cs243-runs/20261208-dylan-phase3/`, `~/night3_results/`"
    if extra_dir:
        sources += ", `~/pd_phase3_extra/`"
    print(f"Generated from {sources}.")
    print("Scoring: unfinished/unsent requests = misses. Expected = 754 x rep.")
    print()

    # Per-run table
    print("## Per-run results")
    print()
    print("| Arm | Load | Seed | Status | Both-SLO | Pass | Fin | Exp |")
    print("|---|---|---|---|---|---|---|---|")
    for arm, rep, seed, name, status, both, fin, exp in results:
        att = both / exp if exp else 0
        st = status[:20]
        print(f"| {arm} | {rep}x | {seed} | {st} | {att:.3f} | {both} | {fin} | {exp} |")

    # Per-arm means
    print()
    print("## Per-arm means")
    print()
    arm_scores = defaultdict(lambda: defaultdict(list))
    for arm, rep, seed, name, status, both, fin, exp in results:
        if arm.startswith("ours-cap"):
            continue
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
    seed_scores = defaultdict(lambda: defaultdict(dict))
    for arm, rep, seed, name, status, both, fin, exp in results:
        if arm.startswith("ours-cap"):
            continue
        att = both / exp if exp else 0
        seed_scores[rep][(arm, seed)] = att

    # Find all seeds present for ours
    all_seeds = sorted(set(s for (a, s) in seed_scores[2] if a == "ours") |
                       set(s for (a, s) in seed_scores[4] if a == "ours"))
    seed_hdr = ", ".join(f"s{s}" for s in all_seeds)
    print(f"| Load | Comparison | Diffs ({seed_hdr}) | Wins | Mean | 95% CI |")
    print("|---|---|---|---|---|---|")
    for rep in [2, 4]:
        for baseline in ["spart", "kvcached"]:
            diffs = []
            diff_strs = []
            for seed in all_seeds:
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

    # kvcached + requeue
    print()
    print("## kvcached + requeue")
    print()
    print("Re-run of the kvcached arm with `PRISM_REQUEUE=1`: on worker-exit")
    print("(`exit(1)` from alloc failure), the request is re-queued instead of")
    print("lost. Tests whether the Phase 3 kvcached stall is caused by the")
    print("worker-crash bug.")
    print()
    print("| Load | Seed | Status | Both-SLO | Fin | Exp |")
    print("|---|---|---|---|---|---|")
    for name in sorted(night3_runs):
        arm = night3_runs[name][0]
        if arm != "kvcached-rq":
            continue
        _, rep, seed, _, status, both, fin, exp = night3_runs[name]
        att = both / exp if exp else 0
        st = status[:20]
        print(f"| {rep}x | {seed} | {st} | {att:.3f} | {fin} | {exp} |")

    print()
    print("**Result**: same stall. kvcached+requeue completes 936-940/1508 at 2x, nearly")
    print("identical to original kvcached (935-942/1508). Zero requeue events triggered -")
    print("the 20-retry loop succeeds before requeue fires. The stall is not the")
    print("worker-crash bug. It is admission starvation: the starved model's admission")
    print("check never passes because other models on its GPU hold the memory, much")
    print("of it as cached prefixes, and kvcached has no cross-model reclaim. Adding")
    print("reclaim (the kvcv arm) unblocks it.")

    # kvcv discussion
    print()
    print("## kvcached + cross-model reclaim (kvcv)")
    print()
    print("### Tuning")
    print()
    print("`PRISM_VALVE_ON_STARVE=1` detects admission starvation (model waiting with")
    print("memory at 100% from neighbors' running decodes) and fires valve Relief to")
    print("evict cached prefixes. Tuned on seed 3 at 2x half-scale.")
    print()
    print("| Variant | Comp/Total | model_4 | Starve | Relief | Config |")
    print("|---|---|---|---|---|---|")
    print("| Phase 3 kvcached (baseline) | 942/1508 | 0 | 0 | 0 | 14 GiB cap, no valve |")
    print("| starve-v1 (seed 0, TS=0.5) | 1195/1508 | 211 | 176 | 861 | 14 GiB, valve+starve, factor=2 |")
    print("| 10g+f4 (seed 3, TS=0.5) | 1508/1508 | 524 | 312 | 1121 | 10 GiB, valve+starve, factor=4 |")
    print("| 10g+f4 fullscale 2x (seed 3) | 1508/1508 | 524 | 981 | 1616 | same, TIME_SCALE=1.0 |")
    print("| 10g+f4 4x (seed 3, TS=0.5) | 921/3016 | 4 | 68 | 354 | same, 4x load |")
    print()
    print("Final config: 10 GiB decode cap, valve + starve detector, factor=4.")
    print()

    # kvcv eval
    print("### Evaluation (2x, seeds 0-2)")
    print()
    print("| Seed | Status | Both-SLO | Comp | CUDA OOM |")
    print("|---|---|---|---|---|")
    for seed in [0, 1, 2]:
        name = f"pd-kvcv-r2-s{seed}"
        if name in kvcv_runs:
            _, rep, s, _, status, both, fin, exp = kvcv_runs[name]
            att = both / exp if exp else 0
            # check OOM
            dec_log = os.path.join(kvcv_dir, name, "decode", "server_internal.log")
            oom = 0
            if os.path.exists(dec_log):
                oom = open(dec_log).read().count("OutOfMemoryError")
            print(f"| {seed} | {status[:20]} | {att:.3f} | {fin} | {oom} |")

    print()
    print("**Torch OOM on seeds 0 and 2.** Relief calls `torch.cuda.empty_cache()`,")
    print("releasing the process's activation cache. kvcached's preallocator maps the")
    print("freed pages for KV storage. On the next forward pass, torch has no")
    print("activation memory left (57 MiB free, ~150 MiB reserved-unallocated on a")
    print("22 GiB GPU). The improvement over kvcached-only is real (valve breaks")
    print("admission starvation), but 2/3 evaluation seeds crash.")

    # Headroom
    print()
    print("### Headroom guard (kvcv-hr)")
    print()
    print("| Seed | Load | Status | Both-SLO | Fin | Exp | OOM |")
    print("|---|---|---|---|---|---|---|")
    for name in sorted(night3_runs):
        arm = night3_runs[name][0]
        if arm != "kvcv-hr":
            continue
        _, rep, seed, _, status, both, fin, exp = night3_runs[name]
        att = both / exp if exp else 0
        dec_log = os.path.join(night3_dir, f"pd-{arm}-r{rep}-s{seed}", "decode", "server_internal.log")
        oom = 0
        if os.path.exists(dec_log):
            oom = open(dec_log).read().count("OutOfMemoryError")
        print(f"| {seed} | {rep}x | {status[:20]} | {att:.3f} | {fin} | {exp} | {oom} |")

    print()
    print("OOM prevented (0 torch OOM). But completion dropped to 51% at 2x (below 90%")
    print("bar). Headroom guard reserves too much memory from kvcached's token pool.")
    print("Skipped full evaluation.")

    # Notes
    print()
    print("## Notes")
    print()
    print("- **ours r2-s0 / r4-s2 re-runs**: original runs hung under the 6 h client")
    print("  timeout. Re-runs use 600 s per-request timeout; scores replace originals")
    print("  regardless of direction. r2-s0: 0.653 -> 0.605 (OK). r4-s2: 0.209 -> 0.362")
    print("  (DEGRADED, 214 unsent).")
    print("- **kvcached stalls**: admission starvation (~38-41% unfinished). Starved")
    print("  model's admission check fails because neighbors hold memory (much of it")
    print("  cached prefixes), and kvcached has no cross-model reclaim.")
    print("  kvcached+requeue confirms the stall is not the worker-crash bug.")
    print("- **spart**: never stalls. Lower attainment from throughput (no scheduler).")
    print("- **4x variance**: seeds 3-5 ran lower for all arms (spart, kvcached, ours).")
    print("  Same seed (r4-s2) scored 0.209 and 0.362 on two runs. Large run-to-run")
    print("  variance at 4x.")
    print("- **Cap ablation**: mixed. Cap hurts s0 (-0.080), helps s1 (+0.043).")
    print("  Same finding as Phase 1: cap gates prefills below the scheduler.")


if __name__ == "__main__":
    main()
