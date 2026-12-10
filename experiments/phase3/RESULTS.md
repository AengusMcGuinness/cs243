# Phase 3 Results

Generated from `~/cs243-runs/20261208-dylan-phase3/`, `~/night3_results/`, `~/pd_phase3_extra/`.
Scoring: unfinished/unsent requests = misses. Expected = 754 x rep.

## Per-run results

| Arm | Load | Seed | Status | Both-SLO | Pass | Fin | Exp |
|---|---|---|---|---|---|---|---|
| kvcached | 2x | 0 | STALLED at 942/754*2 | 0.528 | 796 | 942 | 1508 |
| kvcached | 2x | 1 | BENCH_FAILED rc=124 | 0.507 | 764 | 940 | 1508 |
| kvcached | 2x | 2 | STALLED at 935/1508  | 0.525 | 791 | 935 | 1508 |
| kvcached | 2x | 3 | DEGRADED 940/1508 su | 0.460 | 693 | 940 | 1508 |
| kvcached | 2x | 4 | DEGRADED 966/1508 su | 0.464 | 699 | 966 | 1508 |
| kvcached | 2x | 5 | DEGRADED 903/1508 su | 0.318 | 480 | 903 | 1508 |
| kvcached | 4x | 0 | STALLED at 1792/3016 | 0.223 | 674 | 1792 | 3016 |
| kvcached | 4x | 1 | STALLED at 1498/754* | 0.195 | 587 | 1498 | 3016 |
| kvcached | 4x | 2 | STALLED at 1785/754* | 0.178 | 537 | 1785 | 3016 |
| kvcached | 4x | 3 | DEGRADED 1797/3016 s | 0.143 | 432 | 1797 | 3016 |
| kvcached | 4x | 4 | DEGRADED 1828/3016 s | 0.215 | 649 | 1828 | 3016 |
| kvcached | 4x | 5 | DEGRADED 1786/3016 s | 0.155 | 468 | 1786 | 3016 |
| ours-cap | 4x | 0 | OK | 0.350 | 1055 | 3015 | 3016 |
| ours-cap | 4x | 1 | OK | 0.294 | 888 | 3016 | 3016 |
| ours | 2x | 0 | OK (600s re-run) | 0.605 | 912 | 1508 | 1508 |
| ours | 2x | 1 | OK | 0.564 | 850 | 1508 | 1508 |
| ours | 2x | 2 | OK | 0.564 | 851 | 1508 | 1508 |
| ours | 2x | 3 | DEGRADED 1396/1508 s | 0.525 | 792 | 1396 | 1508 |
| ours | 2x | 4 | OK | 0.580 | 874 | 1507 | 1508 |
| ours | 2x | 5 | OK | 0.631 | 952 | 1507 | 1508 |
| ours | 4x | 0 | OK | 0.429 | 1295 | 3016 | 3016 |
| ours | 4x | 1 | OK | 0.251 | 757 | 3016 | 3016 |
| ours | 4x | 2 | DEGRADED 2461/3016 s | 0.362 | 1093 | 2802 | 3016 |
| ours | 4x | 3 | DEGRADED 2919/3016 s | 0.246 | 742 | 2919 | 3016 |
| ours | 4x | 4 | DEGRADED 1872/3016 s | 0.187 | 564 | 1872 | 3016 |
| ours | 4x | 5 | OK | 0.274 | 826 | 3015 | 3016 |
| spart | 2x | 0 | OK | 0.326 | 492 | 1508 | 1508 |
| spart | 2x | 1 | OK | 0.306 | 462 | 1508 | 1508 |
| spart | 2x | 2 | OK | 0.293 | 442 | 1508 | 1508 |
| spart | 2x | 3 | OK | 0.318 | 480 | 1508 | 1508 |
| spart | 2x | 4 | OK | 0.309 | 466 | 1508 | 1508 |
| spart | 2x | 5 | OK | 0.284 | 428 | 1508 | 1508 |
| spart | 4x | 0 | OK | 0.189 | 571 | 3016 | 3016 |
| spart | 4x | 1 | OK | 0.184 | 555 | 3016 | 3016 |
| spart | 4x | 2 | OK | 0.196 | 591 | 3016 | 3016 |
| spart | 4x | 3 | DEGRADED 2336/3016 s | 0.177 | 535 | 2616 | 3016 |
| spart | 4x | 4 | DEGRADED 2244/3016 s | 0.170 | 512 | 2546 | 3016 |
| spart | 4x | 5 | DEGRADED 2229/3016 s | 0.158 | 476 | 2567 | 3016 |

## Per-arm means

| Arm | 2x mean (n) | 4x mean (n) |
|---|---|---|
| spart | 0.306 (6) | 0.179 (6) |
| kvcached | 0.467 (6) | 0.185 (6) |
| ours | 0.578 (6) | 0.292 (6) |

## Paired-by-seed comparison

| Load | Comparison | Diffs (s0, s1, s2, s3, s4, s5) | Wins | Mean | 95% CI |
|---|---|---|---|---|---|
| 2x | ours - spart | +0.279, +0.257, +0.271, +0.207, +0.271, +0.347 | 6/6 | +0.272 | [+0.225, +0.319] |
| 2x | ours - kvcached | +0.077, +0.057, +0.040, +0.066, +0.116, +0.313 | 6/6 | +0.111 | [+0.004, +0.218] |
| 4x | ours - spart | +0.240, +0.067, +0.166, +0.069, +0.017, +0.116 | 6/6 | +0.113 | [+0.028, +0.197] |
| 4x | ours - kvcached | +0.206, +0.056, +0.184, +0.103, -0.028, +0.119 | 5/6 | +0.107 | [+0.017, +0.197] |

## Cap ablation (4x, AIMD v2)

| Seed | ours (uncapped) | ours-cap (AIMD) | Diff |
|---|---|---|---|
| 0 | 0.429 | 0.350 | -0.080 |
| 1 | 0.251 | 0.294 | +0.043 |

## kvcached + requeue

Re-run of the kvcached arm with `PRISM_REQUEUE=1`: on worker-exit
(`exit(1)` from alloc failure), the request is re-queued instead of
lost. Tests whether the Phase 3 kvcached stall is caused by the
worker-crash bug.

| Load | Seed | Status | Both-SLO | Fin | Exp |
|---|---|---|---|---|---|
| 2x | 0 | DEGRADED 940/1508 su | 0.545 | 940 | 1508 |
| 2x | 1 | DEGRADED 940/1508 su | 0.534 | 940 | 1508 |
| 2x | 2 | DEGRADED 936/1508 su | 0.520 | 936 | 1508 |
| 4x | 0 | OOM at 1701/754*4 bo | 0.212 | 1701 | 3016 |
| 4x | 1 | OOM at 1740/754*4 bo | 0.180 | 1740 | 3016 |
| 4x | 2 | DEGRADED 1739/3016 s | 0.216 | 1739 | 3016 |

**Result**: same stall. kvcached+requeue completes 936-940/1508 at 2x, nearly
identical to original kvcached (935-942/1508). Zero requeue events triggered -
the 20-retry loop succeeds before requeue fires. The stall is not the
worker-crash bug. It is admission starvation: the starved model's admission
check never passes because other models on its GPU hold the memory, much
of it as cached prefixes, and kvcached has no cross-model reclaim. Adding
reclaim (the kvcv arm) unblocks it.

## kvcached + cross-model reclaim (kvcv)

### Tuning

`PRISM_VALVE_ON_STARVE=1` detects admission starvation (model waiting with
memory at 100% from neighbors' running decodes) and fires valve Relief to
evict cached prefixes. Tuned on seed 3 at 2x half-scale.

| Variant | Comp/Total | model_4 | Starve | Relief | Config |
|---|---|---|---|---|---|
| Phase 3 kvcached (baseline) | 942/1508 | 0 | 0 | 0 | 14 GiB cap, no valve |
| starve-v1 (seed 0, TS=0.5) | 1195/1508 | 211 | 176 | 861 | 14 GiB, valve+starve, factor=2 |
| 10g+f4 (seed 3, TS=0.5) | 1508/1508 | 524 | 312 | 1121 | 10 GiB, valve+starve, factor=4 |
| 10g+f4 fullscale 2x (seed 3) | 1508/1508 | 524 | 981 | 1616 | same, TIME_SCALE=1.0 |
| 10g+f4 4x (seed 3, TS=0.5) | 921/3016 | 4 | 68 | 354 | same, 4x load |

Final config: 10 GiB decode cap, valve + starve detector, factor=4.

### Evaluation (2x, seeds 0-2)

| Seed | Status | Both-SLO | Comp | CUDA OOM |
|---|---|---|---|---|
| 0 | DEGRADED 885/1508 su | 0.281 | 885 | 1 |
| 1 | OK | 0.292 | 1508 | 0 |
| 2 | DEGRADED 653/1508 su | 0.228 | 653 | 1 |

**Torch OOM on seeds 0 and 2.** Relief calls `torch.cuda.empty_cache()`,
releasing the process's activation cache. kvcached's preallocator maps the
freed pages for KV storage. On the next forward pass, torch has no
activation memory left (57 MiB free, ~150 MiB reserved-unallocated on a
22 GiB GPU). The improvement over kvcached-only is real (valve breaks
admission starvation), but 2/3 evaluation seeds crash.

### Headroom guard (kvcv-hr)

| Seed | Load | Status | Both-SLO | Fin | Exp | OOM |
|---|---|---|---|---|---|---|
| 3 | 2x | DEGRADED 771/1508 su | 0.217 | 894 | 1508 | 0 |
| 3 | 4x | DEGRADED 963/3016 su | 0.089 | 1051 | 3016 | 0 |

OOM prevented (0 torch OOM). But completion dropped to 51% at 2x (below 90%
bar). Headroom guard reserves too much memory from kvcached's token pool.
Skipped full evaluation.

## Notes

- **ours r2-s0 / r4-s2 re-runs**: original runs hung under the 6 h client
  timeout. Re-runs use 600 s per-request timeout; scores replace originals
  regardless of direction. r2-s0: 0.653 -> 0.605 (OK). r4-s2: 0.209 -> 0.362
  (DEGRADED, 214 unsent).
- **kvcached stalls**: admission starvation (~38-41% unfinished). Starved
  model's admission check fails because neighbors hold memory (much of it
  cached prefixes), and kvcached has no cross-model reclaim.
  kvcached+requeue confirms the stall is not the worker-crash bug.
- **spart**: never stalls. Lower attainment from throughput (no scheduler).
- **4x variance**: seeds 3-5 ran lower for all arms (spart, kvcached, ours).
  Same seed (r4-s2) scored 0.209 and 0.362 on two runs. Large run-to-run
  variance at 4x.
- **Cap ablation**: mixed. Cap hurts s0 (-0.080), helps s1 (+0.043).
  Same finding as Phase 1: cap gates prefills below the scheduler.
