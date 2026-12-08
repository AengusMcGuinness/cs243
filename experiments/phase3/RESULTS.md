# Phase 3 Results

Generated from `~/cs243-runs/20261208-dylan-phase3/`.
Scoring: unfinished/unsent requests = misses. Expected = 754 x rep.

## Per-run results

| Arm | Load | Seed | Status | Both-SLO | Pass | Fin | Exp |
|---|---|---|---|---|---|---|---|
| kvcached | 2x | 0 | STALLED at 942/ | 0.528 | 796 | 942 | 1508 |
| kvcached | 2x | 1 | BENCH_FAILED rc | 0.507 | 764 | 940 | 1508 |
| kvcached | 2x | 2 | STALLED at 935/ | 0.525 | 791 | 935 | 1508 |
| kvcached | 4x | 0 | STALLED at 1792 | 0.223 | 674 | 1792 | 3016 |
| kvcached | 4x | 1 | STALLED at 1498 | 0.195 | 587 | 1498 | 3016 |
| kvcached | 4x | 2 | STALLED at 1785 | 0.178 | 537 | 1785 | 3016 |
| ours-cap | 4x | 0 | OK | 0.350 | 1055 | 3015 | 3016 |
| ours-cap | 4x | 1 | OK | 0.294 | 888 | 3016 | 3016 |
| ours | 2x | 0 | STALLED at 1494 | 0.653 | 984 | 1494 | 1508 |
| ours | 2x | 1 | OK | 0.564 | 850 | 1508 | 1508 |
| ours | 2x | 2 | OK | 0.564 | 851 | 1508 | 1508 |
| ours | 4x | 0 | OK | 0.429 | 1295 | 3016 | 3016 |
| ours | 4x | 1 | OK | 0.251 | 757 | 3016 | 3016 |
| ours | 4x | 2 | STALLED at 2878 | 0.209 | 630 | 2878 | 3016 |
| spart | 2x | 0 | OK | 0.326 | 492 | 1508 | 1508 |
| spart | 2x | 1 | OK | 0.306 | 462 | 1508 | 1508 |
| spart | 2x | 2 | OK | 0.293 | 442 | 1508 | 1508 |
| spart | 4x | 0 | OK | 0.189 | 571 | 3016 | 3016 |
| spart | 4x | 1 | OK | 0.184 | 555 | 3016 | 3016 |
| spart | 4x | 2 | OK | 0.196 | 591 | 3016 | 3016 |

## Per-arm means

| Arm | 2x mean (n) | 4x mean (n) |
|---|---|---|
| spart | 0.309 (3) | 0.190 (3) |
| kvcached | 0.520 (3) | 0.199 (3) |
| ours | 0.594 (3) | 0.296 (3) |

## Paired-by-seed comparison

| Load | Comparison | Diffs (s0, s1, s2) | Wins | Mean | 95% CI |
|---|---|---|---|---|---|
| 2x | ours - spart | +0.326, +0.257, +0.271 | 3/3 | +0.285 | [+0.194, +0.376] |
| 2x | ours - kvcached | +0.125, +0.057, +0.040 | 3/3 | +0.074 | [-0.038, +0.185] |
| 4x | ours - spart | +0.240, +0.067, +0.013 | 3/3 | +0.107 | [-0.188, +0.401] |
| 4x | ours - kvcached | +0.206, +0.056, +0.031 | 3/3 | +0.098 | [-0.137, +0.333] |

## Cap ablation (4x, AIMD v2)

| Seed | ours (uncapped) | ours-cap (AIMD) | Diff |
|---|---|---|---|
| 0 | 0.429 | 0.350 | -0.080 |
| 1 | 0.251 | 0.294 | +0.043 |

## Notes

- **kvcached stalls**: memory deadlock (~38-41% unfinished). Elastic memory
  fills across models with no reclaim path. Real limitation of the strategy.
- **ours stalls** (r2-s0, r4-s2): benchmark-client issue. All logged requests
  finished; 14/138 unsent requests scored as misses. Worth at most ~0.05.
- **spart**: never stalls. Lower attainment from throughput (no scheduler).
- **4x ours variance** (0.43/0.25/0.21): cause not determined. Controller
  action counts are similar (31-33 per seed), but equal counts don't imply
  equal model-to-GPU placements — different placement sequences under
  different request orderings could explain the spread. Actual per-seed
  placement logs not yet compared.
- **Cap ablation**: mixed. Cap hurts s0 (-0.079), helps s1 (+0.043).
  Same finding as Phase 1: cap gates prefills below the scheduler.
