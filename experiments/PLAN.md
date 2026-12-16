# Experiment Plan — Dec 8–10

Hardware: one g6.12xlarge (4× L4), us-east-1, at most two stacks at once (see CONTEXT.md).
Pricing: On-Demand $4.60/hr (confirmed quota), Spot $0.91/hr (quota pending).
Budget cap: $800 total. Box runs continuously through Dec 11.

## 1. Systems

Defined once; every queue script sources these.

| Name | Description | Env vars |
|---|---|---|
| **prismfix** | Authors' Prism + our bug fixes, no store | `PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none` |
| **ours** | Fixes + valve + async Mooncake + parallel restores, conductor OFF | `PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4` |
| **ours+cap** | Same as ours + AIMD v2 cap (Phase 1: no cap beat uncapped ours on both-SLO; cap is an ablation) | Same as ours + `PRISM_TPOT_CAP=1 PRISM_CAP_V2=1 PRISM_CAP_TTFT_FRAC=0.5 PRISM_CAP_FLOOR_GUARD=1` |
| **PD+S-Partition** | Disaggregated (Mooncake handoff), fixed per-model KV slices | `PD_MODE=pd` + static server mode in each pool |
| **PD+kvcached-only** | Disaggregated, naive elastic: per-model caps, no cross-model reclaim. Stalls at ~940/1508 under prefix caching (memory overcommit). Results bounded or STALLED. | `PD_MODE=pd` + elastic server mode in each pool |
| **PD+kvcached+retry** | Disaggregated, naive elastic + restore retry: on restore_nomem, re-queue instead of pending forever. Fixes the kvcached PD stall. | `PD_MODE=pd` + elastic + `PRISM_RESTORE_RETRY=1` |
| **PD+kvcached+retry+valve** | Same + valve-on-restore: post valve request on restore_nomem so other models free cached prefixes. Tests whether cross-model eviction helps after the deadlock is broken by retry. | `PD_MODE=pd` + elastic + `PRISM_RESTORE_RETRY=1 PRISM_VALVE_ON_RESTORE=1` |
| **PD+ours** | Disaggregated, Prism + our store (uncapped) in each pool | `PD_MODE=pd` + ours settings in each pool |

All systems: `RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=1500`.

## 2. Phase 1 A/B — calibrate the cap

Goal: show ours+cap fixes the TPOT regression that ours has at 2×+ on long-context.

| System | Load | Seeds | Runs | When |
|---|---|---|---|---|
| prismfix | 2×, 3× | 0, 1 | 4 | Night 0 (Dec 6–7, unattended) |
| ours | 2×, 3× | 0, 1 | 4 | Night 0 |
| ours+cap | 2×, 3× | 0, 1 | 4 | Session 5 (Dec 7 evening, attended) |

Night 0: prismfix ∥ ours concurrently on GPU pairs 0,1 / 2,3 (alternating
pair assignment by seed for fairness). These runs need no cap.

Session 5: ours+cap ∥ prismfix and KV-token-cap variant ∥ prismfix as
concurrent pairs (same co-tenant conditions as Night 0), so every system
runs paired with prismfix under identical contention.

Baselines: reuse existing `base_long.json` or re-measure (~22 min).
Time: Night 0 ~1.5 hr (4 paired slots); Session 5 ~1.5 hr (4+ paired slots).

## 3. Phase 3 — professor's PD experiment (highest priority)

Three-arm comparison: memory sharing strategy inside disaggregated pools, all with
Mooncake KV handoff between prefill and decode.

Report framing: **Prism (full scheduler + valve + store) vs fixed slices vs naive
elastic.** kvcached+valve was dropped after diagnosis showed the stall is a
running-memory deadlock (not cached-prefix), so the valve cannot help.
See HANDOFF.md Session 9 for the full stall diagnosis.

| Arm | Load | Seeds | Runs |
|---|---|---|---|
| PD+S-Partition | 2×, 4× | 0, 1, 2 | 6 |
| PD+kvcached-only | 2×, 4× | 0, 1, 2 | 6 |
| PD+ours | 2×, 4× | 0, 1, 2 | 6 |
| *(optional)* all three | 6× | 0, 1, 2 | 9 |

**PD cap ablation** (after the 18 core runs): PD+ours with vs without AIMD v2
cap at 4×, seeds 0 and 1. 4 runs, ~2 hr. Tests whether the cap helps in the
disaggregated setting where decode pools have dedicated GPUs.

| Arm | Load | Seeds | Runs |
|---|---|---|---|
| PD+ours (uncapped) | 4× | 0, 1 | 2 |
| PD+ours+cap (AIMD v2) | 4× | 0, 1 | 2 |

**Phase 3b** (after Phase 2): kvcached with restore retry fix. The Phase 3
kvcached stall was caused by `_kv_tried` being set permanently on
`restore_nomem` — fixed by `PRISM_RESTORE_RETRY=1` (clear and re-queue).
`PRISM_VALVE_ON_RESTORE=1` adds cross-model eviction on restore failure.

| Arm | Load | Seeds | Runs |
|---|---|---|---|
| PD+kvcached+retry | 2×, 4× | 0, 1, 2 | 6 |
| PD+kvcached+retry+valve | 2×, 4× | 0, 1, 2 | 6 |

Script: `queue_dylan_phase3b.sh`. Smokes first (2× TIME_SCALE=0.5, pass ≥ 1100/1508).

Workload: long-context prompts. Sequential (PD uses all 4 GPUs).
Baselines: all five PD arms share the same SLO baselines (`base_long.json`).
The PD arms differ only in memory-sharing strategy; the model, workload, and
SLO targets are identical, so a single baseline keeps comparisons fair and
avoids per-arm baseline noise.
Time per run: ~13 min at 2×, ~33 min at 4× (25-min BENCH_TIMEOUT + startup), ~26 min at 6×.

Implementation: `run_pd.sh` with `PD_SHARING=spart|kvcached|prism` selects the
memory-sharing mode inside each pool. Mooncake store is on in every arm for
the prefill-to-decode handoff. `PD_CFG_DECODE` overrides the config for the
decode pool only (see per-role budgets below).

### Memory fit (8 models per 2-GPU pool on 22 GiB L4s)

Each pool mirrors the ref experiment's 2-GPU layout (4 models per GPU).
GPU 0 (heaviest): 2×1.5B + 2×0.5B weights ≈ 8 GiB + ~3 GiB per-worker overhead = ~11 GiB fixed.
GPU 1: 1×1.5B + 3×0.5B ≈ 6 GiB + ~1.5 GiB overhead = ~7.5 GiB fixed.
Remaining for KV cache + activations: ~11 / ~14.5 GiB.

CHUNKED_PREFILL=4096 bounds peak prefill activations to ~0.5–1 GiB. Mooncake
overhead is CPU-only (segments + pinned buffers).

### Per-role budgets (prefill pool vs decode pool)

The decode pool never runs long prefills (it receives pre-computed KV from the
store), so it needs far less activation headroom and can use larger KV budgets.
Giving the decode pool more KV memory is fair — it's the configuration an
operator would choose for each role.

| Arm | Prefill pool config | Decode pool config | Rationale |
|---|---|---|---|
| S-Partition | static.json (4/5 GiB) | static_decode.json (**8/9 GiB**) | Prefill needs activation headroom; ref OOMed at 8/9 GiB. Decode has no long prefills — 8/9 ran without OOM in smoke. |
| kvcached-only | elastic.json (10 GiB cap) | elastic_decode.json (**14 GiB** cap) | Same reasoning. 14 GiB cap ran without OOM in smoke. |
| Prism (ours) | prism.json (MAX_MEM=16) | prism.json (same) | Controller manages memory dynamically across both roles. |

**Confirmed in Session 6 smoke** (2026-12-07): 8/9 GiB decode static and 14 GiB
decode elastic both ran on 22 GiB L4s without OOM. GPU 2 (decode pool, heaviest)
peaked at 22.1 GiB used. No back-off needed.

| | Runs | Minutes |
|---|---|---|
| Core (2× + 4×) | 18 | 9×13 + 9×33 = **414 min (6.9 hr)** |
| Baselines | — | **~22 min** (shared `base_long.json`) |
| Cap ablation | 4 | 4×33 = **132 min (2.2 hr)** |
| Optional 6× | 9 | 9×26 = **234 min (3.9 hr)** |
| **Total** | **31** | **~13 hr** (9.1 hr without 6×) |

**Revised estimate (Session 6 smoke):** spart and kvcached arms lack Prism's
scheduler, so throughput is lower. At 2× with TIME_SCALE=0.5, spart completed
~750-1000 of 1508 requests before BENCH_TIMEOUT=900s. At full speed (TIME_SCALE=1),
4× runs will likely hit the 50-min watchdog. Each baseline run should be budgeted
at 50 min. Revised core grid: ours runs ~15 min each (6×15=90), baseline runs
~50 min each (12×50=600), cap ablation ~130 min. Total **~820 min (13.7 hr)**.

## 4. Phase 2 — comprehensive grid

prismfix vs ours+cap, paired by seed on GPU pairs 0,1 / 2,3.

SLO baseline files per workload:

| Workload | Baseline file |
|---|---|
| Long-context | `base_long.json` |
| Short-answer | `base_short.json` |
| Multi-turn | ref's `base.json` |
| Burst/return | **TBD** — no baseline exists yet; measure ~22 min before first burst/return run |

| Workload | Loads | Seeds | Paired slots | Est. min/slot | Minutes |
|---|---|---|---|---|---|
| Long-context | 1×, 2×, 3×, 4× | 0–3 | 16 | 14 | 224 |
| Short-answer | 1×, 2×, 3×, 4× | 0–3 | 16 | 14 | 224 |
| Multi-turn | 1×, 2×, 3×, 4× | 0–3 | 16 | 14 | 224 |
| Burst/return | 1×, 2×, 3×, 4× | 0–3 | 16 | 14 | 224 |
| **Grid subtotal** | | | **64** | | **896 min (14.9 hr)** |

Ablations (long-context, 2×, seeds 0–1, ours+cap base):

| Ablation | What it removes | Runs |
|---|---|---|
| store off | `KVSTORE=none`, valve still on | 2 |
| sync save | `PRISM_KV_ASYNC=0` | 2 |
| prefetch off | `PRISM_KV_PREFETCH=0` | 2 |
| cap off | Same as "ours" (no cap) | 2 |

Ablation time: 8 solo runs × 13 min = **104 min (1.7 hr)**.

Phase 2 total: **~16.6 hr**.

## 5. Budget

Measured from archives: Prism server startup ~4–8 min, 600 s trace, cleanup ~1 min. Average run wall-clock ~13 min (low load) to ~33 min (PD 4×, 25-min BENCH_TIMEOUT + startup). Solo baselines ~22 min per workload (8 models, parallel on 4 GPUs).

| Phase | Box-hours | On-Demand ($4.60/hr) | Spot ($0.91/hr) |
|---|---|---|---|
| Phase 1 (A/B) | 2.0 | $9 | $2 |
| Phase 3 (PD core) | 6.9 | $32 | $6 |
| Phase 3 (PD 6×) | 3.9 | $18 | $4 |
| Phase 2 (grid) | 14.9 | $69 | $14 |
| Phase 2 (ablations) | 1.7 | $8 | $2 |
| Overhead (warmup, checks) | 1.5 | $7 | $1 |
| **Total** | **30.9** | **$142** | **$28** |

Spot prices from `describe-spot-price-history` (us-east-1b $0.91/hr, 2026-12-06). On-Demand from AWS Pricing API ($4.6016/hr). Even all On-Demand is well within $400.

### Cut order (if time, money or quota runs short)

1. Burst/return workload (saves 4 hr)
2. Multi-turn workload (saves 4 hr)
3. 1× cells across all workloads (saves ~3 hr, near-ceiling results)
4. Optional PD 6× (saves 4 hr)
5. Phase 2 ablations (saves 1.7 hr)
6. Seeds beyond 3 in Phase 2 (saves ~3.5 hr)

## 6. Session-by-session schedule

### Session 5 — Dec 7 (Sun) evening, attended

| Block | What | Hours |
|---|---|---|
| 1 | Warm disk, kill stale processes | 0.3 |
| 2 | **Phase 1 A/B**: long-context baselines + 12 runs | 2.0 |
| 3 | Calibrate cap from Phase 1 results, sync, terminate | 0.3 |
| | **Total** | **~2.6 hr** |

Quota is approved. Cap is set before Night 1.

### Session 6 — Dec 7 (Sun) daytime

PD arm setup and smoke tests: verify S-Partition, kvcached-only, and
ours all start correctly in PD mode. No timed runs.

### Night 1 — Dec 7–8 (Sun night)

Phase 3 core only: 18 runs (spart/kvcached/ours × 2×/4× × 3 seeds)
+ 2 cap-ablation runs. No Phase 2.

### Dec 8 (Mon) daytime — Sessions 8-9

| Block | What | Hours |
|---|---|---|
| 1 | Phase 3 completion (OOM containment, supervisor) | — |
| 2 | kvcached+valve smoke: stall diagnosis | 1 |
| 3 | kvcached+valve DROPPED (running-memory deadlock, not cached-prefix) | — |
| 4 | **Phase 2 long-context** starts: paired slots | 3.7+ |

### Night 2 — Dec 8–9 (Mon night)

| Block | What | Hours |
|---|---|---|
| 1 | Phase 2 long-context continues (if not done) | — |
| 2 | **Phase 2 short-answer**: 16 paired slots | 3.7 |
| | **Total** | **~7 hr** |

### Dec 9 (Tue) daytime + Night 3

| Block | What | Hours |
|---|---|---|
| 1 | Phase 2 finishes (long-context, if still running) | — |
| 2 | **Phase 3b**: 2 smokes + 12 kvcached runs (retry / retry+valve) | 6.0 |
| 3 | **Phase 2 short-answer or multi-turn** (whichever didn't finish) | 3.7 |
| 4 | Sync Phase 2 results, generate tables | 0.5 |
| | **Total** | **~10 hr** |

**Night 3 slides**: Phase 3 PD comparison (3 arms from Phase 3 + 2 arms
from Phase 3b = 5 arms), Phase 2 long-context attainment curves, ablation
table draft. kvcached stall diagnosis narrative (before/after).

### Night of Dec 10 (Wed) — spare

| Block | What | Hours |
|---|---|---|
| 1 | Re-runs for failed/STALLED/hung cells | 2.0 |
| 2 | **Optional PD 6×**: 12 runs (4 arms) | 5.2 |
| 3 | Late-request ablation (if time) | 2.0 |

All results off the box by morning of Dec 11.

## 7. Report tables and figures

| Item | Source | Content |
|---|---|---|
| **Table 1** (main) | Phase 2 | prismfix vs ours+cap: TTFT, TPOT, both-SLO attainment by workload and load, with 95% CIs |
| **Figure 1** | Phase 2 | Attainment vs load curves (4 panels: one per workload), two lines each |
| **Table 2** | Phase 3 | Four PD arms: both-SLO attainment and median TPOT at 2× and 4× |
| **Figure 2** | Phase 3 | Grouped bars: 4 arms × 2 loads, with error bars over 3 seeds |
| **Table 3** | Phase 1 | prismfix vs ours vs cap variants (AIMD v1, static, AIMD v2) on long-context 2× and 3×: cap ablation |
| **Table 4** | Phase 2 ablations | Component contributions: store, async, prefetch, cap each removed |
| **Figure 3** | Phase 2 | Cache hit rate vs load by workload (shows store value scales with prefix reuse) |
