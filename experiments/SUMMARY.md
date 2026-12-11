# Experiment Summary

For teammates. Dec 11, 2026.

## Phase 2: prismfix vs ours, paired on GPUs 0,1 / 2,3

### Short-answer (prefill-bound, 16-64 output tokens)

Ours wins Both-SLO at every load above 1x:
- **2x**: +0.126 [+0.022, +0.229], 5/6 wins (n=6)
- **3x**: +0.160 [+0.065, +0.256], 6/6 wins (n=6)
- **4x**: +0.214 [+0.111, +0.317], 4/4 wins (n=4)
- **1x**: -0.025 [-0.094, +0.045], no difference (n=4)

### Long-context (decode-bound, ~270 output tokens)

- **1x**: +0.083 [+0.044, +0.119] (TPOT-SLO; Both-SLO +0.08), ours wins
- **2x**: -0.092 [-0.116, -0.068], 0/6 wins. Prismfix wins (ours overloads decode)
- **3x**: +0.014 [-0.110, +0.138], 3/6. No significant difference
- **4x**: -0.013 [-0.165, +0.140], 1/4. No significant difference

### Multi-turn (ShareGPT base conversations)

No significant difference at any load. The store restores almost nothing
on multi-turn prompts (0-1% cache hit rate vs 27-37% on long-context).

### Ablations (long-context, 2x, n=2, indicative)

Ablation removes one component from "ours" and measures Both-SLO drop:

| Component removed | Both-SLO mean | Drop from full |
|---|---|---|
| store off (KVSTORE=none) | 0.351 | -0.095 |
| async save (PRISM_KV_ASYNC=0) | 0.393 | -0.053 |
| prefetch off (PRISM_KV_PREFETCH=0) | 0.421 | -0.024 |
| full system (ours reference) | 0.446 | — |

n=2 (seeds 0-1 at 2x). Directional, not significant.

### Excluded

- **Burst/return**: 1x only (PRISM_ARRIVALS bypasses load scaling). 4 seeds,
  large variance. SLO baselines borrowed from short-answer. Not in report.

## Phase 3: PD disaggregation, memory-sharing comparison

### Core 3-arm comparison (seeds 0-5 at 2x/4x)

| Load | Comparison | Wins | Mean diff | 95% CI |
|---|---|---|---|---|
| 2x | ours - spart | 6/6 | +0.272 | [+0.225, +0.319] |
| 2x | ours - kvcached | 6/6 | +0.111 | [+0.004, +0.218] |
| 4x | ours - spart (8 seeds) | 7/8 | +0.106 | [+0.033, +0.180] |
| 4x | ours - kvcached | 5/6 | +0.107 | [+0.017, +0.197] |

23/26 wins at 2x/4x. All CIs exclude zero (2x vs kvcached barely: lower
bound +0.004).

### 6x load (ours vs spart, seeds 0-2)

Both arms overloaded. Ours completes more requests (~93% vs ~58% finished)
but has slightly lower Both-SLO (mean 0.100 vs 0.112, ours loses 2/3
seeds). High load causes SLO violations to dominate completion advantage.

### kvcached stall mechanism

kvcached-only stalls at ~940/1508 (2x). Root cause: admission starvation.
model_4 on decode GPU 0 starves because neighbors' running decodes fill
elastic cap. PrefillAdder rejects before any alloc attempt. No crash,
no retry, no valve fires — the scheduler simply never forms a prefill batch.

### kvcv (cross-model reclaim, discussion only)

Valve + starve detector breaks admission starvation (model_4: 0 to 524
completed at tuning). But Relief's `torch.cuda.empty_cache()` surrenders
activation memory to kvcached's page preallocator. Next forward pass OOMs.
Not GPU memory fragmentation — a specific mechanism: empty_cache frees
torch's activation blocks, kvcached's preallocator immediately maps them
as KV pages, leaving no room for the next decode step's activations.

Headroom guard (0.5 GiB): skips empty_cache when free memory exceeds
threshold. Completes 2/3 evaluation seeds (s1 OK, s2 OK, s0 still OOMs
with 1 torch OutOfMemoryError). Proof-of-concept, not production-ready.

### 4x run-to-run variance

Large for ours: same seed scored 0.209 (original) and 0.362 (re-run with
600s timeout) at 4x seed 2. Across seeds 0-7, range is 0.158-0.429.
Caused by per-run server startup timing and request-ordering interactions,
not by placement differences. spart is tight (0.158-0.196) because it has
no dynamic scheduling.

## Where to find results

| File | Contents |
|---|---|
| `experiments/phase2/RESULTS.md` | Phase 2: lc60+sa tables, paired diffs, CIs |
| `experiments/phase2/RESULTS_extras.md` | Multi-turn, ablations, burst |
| `experiments/phase3/RESULTS.md` | Phase 3: core arms, 6x, cap ablation, kvcv |
| `experiments/REPORT_NOTES.md` | Structured claims with evidence grades |
| `experiments/HANDOFF.md` | Session-by-session log |
| `experiments/PLAN.md` | Original experiment plan |

## What's final vs caveated

**Final:**
- Phase 2 long-context and short-answer (seeds 0-5 at 2x-3x, seeds 0-3 at 1x-4x)
- Phase 2 ablations (seeds 0-1 at 2x, indicative)
- Phase 3 core 3-arm comparison (seeds 0-5 at 2x/4x, seeds 0-7 at 4x for ours vs spart)
- Phase 3 6x (seeds 0-2, ours vs spart only)

**Caveated:**
- kvcv: discussion only (torch OOM from empty_cache mechanism). Headroom 0.5 completes 2/3 seeds.
- 4x ours variance: large run-to-run (0.16-0.43 across seeds 0-7).
- Multi-turn: no store benefit (0-1% hit rate). Expected — no document prefix overlap.
- 1x model_8 tail hang: 2 requests timeout in both arms (Prism scheduler bug). Scored as misses.

**Excluded:**
- Burst/return: 1x only, large variance, baselines borrowed. Not in report.
- Phase 3b (kvcached + restore retry): smokes failed, same stall.

## How to regenerate tables

```bash
# Phase 2
python3 experiments/phase2/generate_results.py \
  --primary ~/cs243-runs/final/phase2_results \
  --extra ~/cs243-runs/final/night4_results \
  --override ~/cs243-runs/final/followon_results \
  > experiments/phase2/RESULTS.md

# Phase 2 extras (multi-turn, ablations, burst)
python3 experiments/phase2/generate_results_extras.py \
  ~/cs243-runs/final/phase2_extras \
  > experiments/phase2/RESULTS_extras.md

# Phase 3
python3 experiments/phase3/generate_results.py \
  > experiments/phase3/RESULTS.md
```

## Budget

Hardware: one g6.12xlarge (4x L4), us-east-1d. Ran continuously Dec 7-11.
Approximate cost: ~$460-520 On-Demand at $4.60/hr for ~100-113 hr. Confirm
in AWS billing (Cost Explorer lags 24-48 hr).
