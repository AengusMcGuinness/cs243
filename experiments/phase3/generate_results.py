#!/usr/bin/env python3
"""Generate Phase 3 RESULTS.md from all pd_phase3 data directories.

Scoring: for each run, read pd_requests.jsonl (final attempt only).
  - Finished requests: check ttft < 5x base and tpot*1000 < 2x base.
  - Unfinished/unsent requests: counted as misses.
  - Expected = 754 * rep.
  - Both-SLO = pass / expected.

Usage: python3 generate_results.py > RESULTS.md

Directories are hardcoded (all under ~/cs243-runs/final/):
  pd_phase3/       — original seeds 0-2, 2x/4x (ours, spart, kvcached, ours-cap)
  pd_phase3_extra/ — seeds 3-5, 2x/4x (ours, spart, kvcached)
  night3_results/  — ours-timeout re-runs, kvcached-rq, kvcv-hr
  night4_results/  — 6x runs, seeds 6-7 at 4x, kvcv-hr05 smokes
  followon_results/ — kvcv-hr05 2x seeds 0-2
  pd_kvcv_eval/    — kvcv eval (no headroom)
  Base: pd_phase3/base_long.json

Re-run rule: pd-ours-r2-s0 and pd-ours-r4-s2 use ours-timeout from night3.
"""
import json, os, sys, glob, re, math
from collections import defaultdict

PER_REP = 754
BASE_DIR = os.path.expanduser("~/cs243-runs/final")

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
        t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                   6: 2.447, 7: 2.365}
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

def count_oom(directory, run_name):
    """Count torch OutOfMemoryError in decode/server_internal.log."""
    dec_log = os.path.join(directory, run_name, "decode", "server_internal.log")
    if os.path.exists(dec_log):
        return open(dec_log).read().count("OutOfMemoryError")
    return 0

def main():
    phase3_dir = os.path.join(BASE_DIR, "pd_phase3")
    extra_dir = os.path.join(BASE_DIR, "pd_phase3_extra")
    night3_dir = os.path.join(BASE_DIR, "night3_results")
    night4_dir = os.path.join(BASE_DIR, "night4_results")
    followon_dir = os.path.join(BASE_DIR, "followon_results")
    kvcv_dir = os.path.join(BASE_DIR, "pd_kvcv_eval")
    base_json = os.path.join(phase3_dir, "base_long.json")

    base = json.load(open(base_json))

    # Collect all runs
    phase3_runs = collect_runs(phase3_dir, base)
    extra_runs = collect_runs(extra_dir, base)
    night3_runs = collect_runs(night3_dir, base)
    night4_runs = collect_runs(night4_dir, base)
    followon_runs = collect_runs(followon_dir, base)
    kvcv_runs = collect_runs(kvcv_dir, base)

    # ---- Core 3-arm table (seeds 0-7, 2x/4x) ----
    core_results = dict(phase3_runs)
    core_results.update(extra_runs)

    # Merge seeds 6-7 at 4x from night4 (ours, spart only)
    for name, data in night4_runs.items():
        arm, rep, seed = data[0], data[1], data[2]
        if arm in ("ours", "spart") and rep == 4 and seed in (6, 7):
            core_results[name] = data

    # Apply re-run rule: replace ours r2-s0 and r4-s2 with timeout re-runs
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

    # ---- Print ----
    print("# Phase 3 Results")
    print()
    print("Generated from `~/cs243-runs/final/pd_phase3/`, `pd_phase3_extra/`,")
    print("`night3_results/`, `night4_results/`, `followon_results/`, `pd_kvcv_eval/`.")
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
        m2 = f"{sum(s2)/len(s2):.3f} ({len(s2)})" if s2 else "---"
        m4 = f"{sum(s4)/len(s4):.3f} ({len(s4)})" if s4 else "---"
        print(f"| {arm} | {m2} | {m4} |")

    # Paired comparison (use all seeds present for both ours and baseline)
    print()
    print("## Paired-by-seed comparison")
    print()
    seed_scores = defaultdict(lambda: defaultdict(dict))
    for arm, rep, seed, name, status, both, fin, exp in results:
        if arm.startswith("ours-cap"):
            continue
        att = both / exp if exp else 0
        seed_scores[rep][(arm, seed)] = att

    for rep in [2, 4]:
        # Find seeds present for ours at this rep
        ours_seeds = sorted(s for (a, s) in seed_scores[rep] if a == "ours")
        seed_hdr = ", ".join(f"s{s}" for s in ours_seeds)
        print(f"### {rep}x (seeds: {seed_hdr})")
        print()
        print(f"| Comparison | Diffs | Wins | Mean | 95% CI |")
        print("|---|---|---|---|---|")
        for baseline in ["spart", "kvcached"]:
            diffs = []
            diff_strs = []
            for seed in ours_seeds:
                o = seed_scores[rep].get(("ours", seed))
                b = seed_scores[rep].get((baseline, seed))
                if o is not None and b is not None:
                    d = o - b
                    diffs.append(d)
                    diff_strs.append(f"{d:+.3f}")
            wins = sum(1 for d in diffs if d > 0)
            if diffs:
                mean, lo, hi = ci95(diffs)
                print(f"| ours - {baseline} | {', '.join(diff_strs)} | {wins}/{len(diffs)} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        print()

    # ---- 6x section ----
    print("## 6x load (ours vs spart, seeds 0-2)")
    print()
    print("| Arm | Seed | Status | Both-SLO | Pass | Fin | Exp |")
    print("|---|---|---|---|---|---|---|")
    six_scores = defaultdict(dict)
    for name in sorted(night4_runs):
        arm, rep, seed = night4_runs[name][0], night4_runs[name][1], night4_runs[name][2]
        if rep != 6 or arm not in ("ours", "spart"):
            continue
        _, _, _, _, status, both, fin, exp = night4_runs[name]
        att = both / exp if exp else 0
        st = status[:20]
        six_scores[arm][seed] = att
        print(f"| {arm} | {seed} | {st} | {att:.3f} | {both} | {fin} | {exp} |")

    # 6x paired comparison
    print()
    diffs_6x = []
    for seed in sorted(set(six_scores["ours"]) & set(six_scores["spart"])):
        d = six_scores["ours"][seed] - six_scores["spart"][seed]
        diffs_6x.append((seed, d))
    if diffs_6x:
        diff_strs = [f"s{s}:{d:+.3f}" for s, d in diffs_6x]
        wins = sum(1 for _, d in diffs_6x if d > 0)
        mean, lo, hi = ci95([d for _, d in diffs_6x])
        print(f"Paired: {', '.join(diff_strs)}. Wins {wins}/{len(diffs_6x)}, mean {mean:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}].")
    print()
    print("Both arms overloaded at 6x. Ours completes more requests (~93% vs ~58%")
    print("finished) but has slightly lower Both-SLO (mean 0.100 vs 0.112, ours")
    print("loses 2/3 seeds). High load causes SLO violations to dominate completion.")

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
            oom = count_oom(kvcv_dir, name)
            print(f"| {seed} | {status[:20]} | {att:.3f} | {fin} | {oom} |")

    print()
    print("**Torch OOM on seeds 0 and 2.** Relief calls `torch.cuda.empty_cache()`,")
    print("releasing the process's activation cache. kvcached's preallocator maps the")
    print("freed pages for KV storage. On the next forward pass, torch has no")
    print("activation memory left (57 MiB free, ~150 MiB reserved-unallocated on a")
    print("22 GiB GPU). The improvement over kvcached-only is real (valve breaks")
    print("admission starvation), but 2/3 evaluation seeds crash.")

    # Headroom (kvcv-hr, 1 GiB)
    print()
    print("### Headroom guard (kvcv-hr, 1 GiB)")
    print()
    print("| Seed | Load | Status | Both-SLO | Fin | Exp | OOM |")
    print("|---|---|---|---|---|---|---|")
    for name in sorted(night3_runs):
        arm = night3_runs[name][0]
        if arm != "kvcv-hr":
            continue
        _, rep, seed, _, status, both, fin, exp = night3_runs[name]
        att = both / exp if exp else 0
        oom = count_oom(night3_dir, f"pd-{arm}-r{rep}-s{seed}")
        print(f"| {seed} | {rep}x | {status[:20]} | {att:.3f} | {fin} | {exp} | {oom} |")

    print()
    print("OOM prevented (0 torch OOM). But completion dropped to 51% at 2x (below 90%")
    print("bar). Headroom guard reserves too much memory from kvcached's token pool.")

    # Headroom 0.5 GiB (kvcv-hr05)
    print()
    print("### Headroom 0.5 GiB (kvcv-hr05, 2x, seeds 0-2)")
    print()
    print("Reduced headroom from 1 GiB to 0.5 GiB to give kvcached more token budget.")
    print()
    print("| Seed | Status | Both-SLO | Pass | Fin | Exp | OOM |")
    print("|---|---|---|---|---|---|---|")
    for seed in [0, 1, 2]:
        name = f"pd-kvcv-hr05-r2-s{seed}"
        if name in followon_runs:
            _, rep, s, _, status, both, fin, exp = followon_runs[name]
            att = both / exp if exp else 0
            oom = count_oom(followon_dir, name)
            print(f"| {seed} | {status[:20]} | {att:.3f} | {both} | {fin} | {exp} | {oom} |")

    # Also show night4 smokes for hr05
    print()
    print("Smoke runs (night4):")
    print()
    print("| Seed | Load | Status | Both-SLO | Fin | Exp | OOM |")
    print("|---|---|---|---|---|---|---|")
    for name in sorted(night4_runs):
        arm = night4_runs[name][0]
        if arm != "kvcv-hr05":
            continue
        _, rep, seed, _, status, both, fin, exp = night4_runs[name]
        att = both / exp if exp else 0
        oom = count_oom(night4_dir, name)
        print(f"| {seed} | {rep}x | {status[:20]} | {att:.3f} | {fin} | {exp} | {oom} |")

    print()
    print("**s0 failure**: DEGRADED 1153/1508. Torch CUDA OOM (1 event): tried to allocate")
    print("16 MiB with only 13 MiB free on a 22 GiB GPU. Same root cause as kvcv: relief")
    print("evicts cached prefixes, kvcached's preallocator claims the freed pages, leaving")
    print("torch without activation memory. 0.5 GiB headroom is not enough to prevent OOM")
    print("under all workload patterns. s1 and s2 completed OK with 0 OOM.")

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
    print("- **spart**: never stalls at 2x. Lower attainment from throughput (no scheduler).")
    print("- **4x variance**: large run-to-run variance. Same seed (r4-s2) scored")
    print("  0.209 (original) and 0.362 (re-run). Range across seeds 0-7: 0.158-0.429")
    print("  for ours (spart tight: 0.158-0.196). Caused by per-run server startup")
    print("  timing and request-ordering interactions, not placement differences.")
    print("  Seeds 6-7 added to widen 4x CI.")
    print("- **6x**: both arms overloaded. ours completes ~93%, spart ~58%, but ours")
    print("  has slightly lower Both-SLO (0.100 vs 0.112, loses 2/3 seeds).")
    print("- **Cap ablation**: mixed. Cap hurts s0 (-0.080), helps s1 (+0.043).")
    print("  Same finding as Phase 1: cap gates prefills below the scheduler.")
    print("- **kvcv-hr05 s0**: torch.OutOfMemoryError -- tried to allocate 16 MiB,")
    print("  13 MiB free. 0.5 GiB headroom insufficient under heavy valve activity.")


if __name__ == "__main__":
    main()
