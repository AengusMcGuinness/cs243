# Experiment Plan — Dec 8–10

Hardware: one g6.12xlarge (4× L4), us-east-1, one server stack at a time.
Pricing: On-Demand $4.60/hr (confirmed quota), Spot $0.91/hr (quota pending).
Budget cap: $400 total, ~$1.32 spent so far.

## 1. Systems

Defined once; every queue script sources these.

| Name | Description | Env vars |
|---|---|---|
| **prismfix** | Authors' Prism + our bug fixes, no store | `PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none` |
| **ours** | Fixes + valve + async Mooncake + parallel restores, conductor OFF | `PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4` |
| **ours+cap** | Same as ours + TPOT-aware admission cap (Phase 1 deliverable) | Same as ours + `PRISM_ADMIT_CAP=1` (TBD: cap env vars set after Phase 1 calibration) |
| **PD+S-Partition** | Disaggregated (Mooncake handoff), static partitions in each pool | `PD_MODE=pd` + static server mode in each pool |
| **PD+kvcached-only** | Disaggregated, elastic (kvcached) memory in each pool | `PD_MODE=pd` + elastic server mode in each pool |
| **PD+ours+cap** | Disaggregated, Prism + our store + cap in each pool | `PD_MODE=pd` + ours+cap settings in each pool |

All systems: `RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=1500`.

## 2. Phase 1 A/B — calibrate the cap (Session 5, Dec 8 evening)

Goal: show ours+cap fixes the TPOT regression that ours has at 2×+ on long-context.

| System | Load | Seeds | Runs |
|---|---|---|---|
| prismfix | 2×, 3× | 0, 1 | 4 |
| ours | 2×, 3× | 0, 1 | 4 |
| ours+cap | 2×, 3× | 0, 1 | 4 |

Pairing: prismfix vs ours on GPU pairs 0,1 / 2,3 (4 paired slots). Then ours+cap solo (4 slots, Mooncake flock).
Baselines: reuse existing `base_long.json` or re-measure (~22 min).
Time: 4 pairs × 13 min + 4 solo × 13 min + 22 min baselines = **~2 hr**.

## 3. Phase 3 — professor's PD experiment (highest priority)

Three-arm comparison: memory sharing strategy inside disaggregated pools, all with Mooncake KV handoff between prefill and decode.

| Arm | Load | Seeds | Runs |
|---|---|---|---|
| PD+S-Partition | 2×, 4× | 0, 1, 2 | 6 |
| PD+kvcached-only | 2×, 4× | 0, 1, 2 | 6 |
| PD+ours+cap | 2×, 4× | 0, 1, 2 | 6 |
| *(optional)* all three | 6× | 0, 1, 2 | 9 |

Workload: long-context prompts. Sequential (PD uses all 4 GPUs).
Baselines: re-measure per-arm solo baselines on PD workload (~22 min × 3 = 66 min if each arm needs its own; likely shared).
Time per run: ~13 min at 2×, ~25 min at 4×, ~26 min at 6×.

| | Runs | Minutes |
|---|---|---|
| Core (2× + 4×) | 18 | 9×13 + 9×25 = **342 min (5.7 hr)** |
| Baselines | — | **~30 min** |
| Optional 6× | 9 | 9×26 = **234 min (3.9 hr)** |
| **Total** | **27** | **~10 hr** (6 hr without 6×) |

## 4. Phase 2 — comprehensive grid

prismfix vs ours+cap, paired by seed on GPU pairs 0,1 / 2,3.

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

Measured from archives: Prism server startup ~4–8 min, 600 s trace, cleanup ~1 min. Average run wall-clock ~13 min (low load) to ~25 min (PD 4×). Solo baselines ~22 min per workload (8 models, parallel on 4 GPUs).

| Phase | Box-hours | On-Demand ($4.60/hr) | Spot ($0.91/hr) |
|---|---|---|---|
| Phase 1 (A/B) | 2.0 | $9 | $2 |
| Phase 3 (PD core) | 6.2 | $29 | $6 |
| Phase 3 (PD 6×) | 3.9 | $18 | $4 |
| Phase 2 (grid) | 14.9 | $69 | $14 |
| Phase 2 (ablations) | 1.7 | $8 | $2 |
| Overhead (warmup, checks) | 1.5 | $7 | $1 |
| **Total** | **30.2** | **$139** | **$28** |

Spot prices from `describe-spot-price-history` (us-east-1b $0.91/hr, 2026-12-06). On-Demand from AWS Pricing API ($4.6016/hr). Even all On-Demand is well within $400.

### Cut order (if time, money or quota runs short)

1. Burst/return workload (saves 4 hr)
2. Multi-turn workload (saves 4 hr)
3. 1× cells across all workloads (saves ~3 hr, near-ceiling results)
4. 6× PD cells (saves 4 hr)
5. Seeds beyond 2 in Phase 2 (saves ~7 hr)
6. Phase 2 ablations (saves 1.7 hr)

## 6. Night-by-night schedule

Each night: launch box ~8 PM ET, queue runs, finish by ~8 AM ET (12 hr window).

### Night 1 — Dec 8 (Mon)

| Block | What | Hours |
|---|---|---|
| 1 | Warm disk, kill stale processes, generate burst workload | 0.3 |
| 2 | **Phase 1 A/B**: long-context baselines + 12 runs | 2.0 |
| 3 | Calibrate cap from Phase 1 results (manual or scripted) | 0.5 |
| 4 | **Phase 3 core**: PD baselines + 18 PD runs (2× and 4×) | 6.2 |
| 5 | Sync results, terminate | — |
| | **Total** | **~9 hr** |

If Phase 1 cap calibration stalls, run Phase 3 with the cap from prior analysis and re-tune on Night 2.

### Night 2 — Dec 9 (Tue)

| Block | What | Hours |
|---|---|---|
| 1 | Warm disk | 0.3 |
| 2 | **Phase 3 optional 6×**: 9 PD runs | 3.9 |
| 3 | **Phase 2 grid (1/2)**: long-context + short-answer, all loads, 4 seeds | 7.5 |
| 4 | Sync results, terminate | — |
| | **Total** | **~11.7 hr** |

### Night 3 — Dec 10 (Wed)

| Block | What | Hours |
|---|---|---|
| 1 | Warm disk | 0.3 |
| 2 | **Phase 2 grid (2/2)**: multi-turn + burst/return, all loads, 4 seeds | 7.5 |
| 3 | **Phase 2 ablations**: 8 runs | 1.7 |
| 4 | Any re-runs for failed/hung cells | 1.0 |
| 5 | Sync results, terminate | — |
| | **Total** | **~10.5 hr** |

All results off the box by morning of Dec 11.

## 7. Report tables and figures

| Item | Source | Content |
|---|---|---|
| **Table 1** (main) | Phase 2 | prismfix vs ours+cap: TTFT, TPOT, both-SLO attainment by workload and load, with 95% CIs |
| **Figure 1** | Phase 2 | Attainment vs load curves (4 panels: one per workload), two lines each |
| **Table 2** | Phase 3 | Three PD arms: both-SLO attainment and median TPOT at 2× and 4× |
| **Figure 2** | Phase 3 | Grouped bars: 3 arms × 2 loads, with error bars over 3 seeds |
| **Table 3** | Phase 1 | prismfix vs ours vs ours+cap on long-context 2× and 3×: shows cap fixes the TPOT regression |
| **Table 4** | Phase 2 ablations | Component contributions: store, async, prefetch, cap each removed |
| **Figure 3** | Phase 2 | Cache hit rate vs load by workload (shows store value scales with prefix reuse) |
