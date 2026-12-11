# Experiment Summary

For teammates. Dec 11, 2026.

## Headline results

### Phase 2: prismfix vs ours (Prism + Mooncake store), paired on GPUs 0,1 / 2,3

**Short-answer (prefill-bound, 16-64 output tokens):**
Ours wins Both-SLO at 2x-4x (12/12 seed wins, mean advantage +0.15 to +0.21 pp).
Store's restored prefixes translate directly into higher throughput when decode
is cheap.

**Long-context (decode-bound, ~270 output tokens):**
Ours wins at 1x (+0.08, CI positive). Prismfix wins at 2x (-0.10, CI negative).
Wash at 3x-4x (CIs cross zero). Faster prefills overload decode at high load.

**Ablations (long-context, 2x, seeds 0-1):**
- store off (KVSTORE=none): tests store vs no store with valve still on
- sync save (PRISM_KV_ASYNC=0): tests async vs sync store writes
- prefetch off (PRISM_KV_PREFETCH=0): tests parallel restore prefetch

**Multi-turn (ShareGPT base, no document prefix):** 16 paired slots (1x-4x, seeds 0-3).

**Burst/return (alternating-burst):** 4 paired slots at 1x, seeds 0-3. Uses
PRISM_ARRIVALS (synthetic request list). SLO baselines from base_short.json.

### Phase 3: PD disaggregation, 3 core arms + discussion arms

**Core arms** (seeds 0-5 at 2x/4x, seeds 0-2 at 6x):
- **PD+ours (Prism):** full scheduler + valve + store. Best attainment.
- **PD+S-Partition:** fixed KV slices. Never stalls, lowest attainment.
- **PD+kvcached-only:** naive elastic. Stalls at ~62% (940/1508 at 2x).

Ours wins every seed-matched comparison (all seeds, both loads).

**Discussion arms:**
- **kvcached + PRISM_REQUEUE=1:** same stall (940/1508). Confirms stall is
  admission starvation, not worker crash.
- **kvcv (valve + starve detector):** breaks admission starvation (model_4:
  0 → 524). But torch OOM from GPU memory fragmentation makes results
  unreliable (2/3 eval seeds crash without headroom guard).
- **kvcv + headroom 0.5 GB:** prevents torch OOM on 2/3 seeds. s0 still
  DEGRADED (1153/1508). Proof-of-concept, not a production fix.

## Where to find results

| File | Contents |
|---|---|
| `experiments/phase2/RESULTS.md` | Phase 2 tables: both-SLO by workload/load, paired diffs, CIs |
| `experiments/phase3/RESULTS.md` | Phase 3 tables: core arms, cap ablation, kvcached-rq, kvcv, 6x |
| `experiments/REPORT_NOTES.md` | Structured claims with evidence grades for the final report |
| `experiments/HANDOFF.md` | Session-by-session log of everything done |
| `experiments/PLAN.md` | Original experiment plan |
| `experiments/CONTEXT.md` | Project constraints |

## What's final vs caveated

**Final:**
- Phase 2 long-context and short-answer (seeds 0-5 at 2x-3x, seeds 0-3 at 1x-4x)
- Phase 2 ablations (seeds 0-1 at 2x)
- Phase 3 core arms (seeds 0-5 at 2x/4x)
- Phase 3 6x (seeds 0-2, ours vs spart only)

**Caveated:**
- Phase 2 burst/return: 1x only (PRISM_ARRIVALS bypasses load scaling), 4 seeds
- Phase 3 kvcv: discussion only (torch OOM on 2/3 seeds without headroom,
  headroom helps but 1/3 seeds still DEGRADED). Not in core comparison.
- Phase 3 4x variance: wide for ours (0.19-0.43 across seeds 0-7), narrow for
  spart (0.16-0.20). Seed-dependent placement + request ordering, not a bug.
- Multi-turn: 1x s0 DEGRADED on both arms (model_8 tail hang, 600s timeout).

**Excluded:**
- Phase 3b (kvcached + restore retry): smokes failed, same stall.

## How to regenerate tables

```bash
# Phase 2
python3 experiments/phase2/generate_results.py \
  ~/cs243-runs/final/phase2_results \
  ~/cs243-runs/final/night4_results \
  ~/cs243-runs/final/followon_results \
  > experiments/phase2/RESULTS.md

# Phase 3
python3 experiments/phase3/generate_results.py \
  ~/cs243-runs/final/pd_phase3 \
  ~/cs243-runs/final/night3_results \
  ~/cs243-runs/final/pd_kvcv_eval \
  ~/cs243-runs/final/pd_phase3/base_long.json \
  ~/cs243-runs/final/pd_phase3_extra \
  ~/cs243-runs/final/night4_results \
  ~/cs243-runs/final/followon_results \
  > experiments/phase3/RESULTS.md
```

## Budget

Hardware: one g6.12xlarge (4x L4), us-east-1d. Ran continuously Dec 7-11.
Approximate cost: ~$460 On-Demand at $4.60/hr for ~100 hr.
