# Phase 2 Results

Generated from `~/cs243-runs/final/{phase2_results,night4_results,followon_results}`.

Scoring: TTFT < 5x solo baseline, TPOT < 2x solo baseline (or output_len <= 1).
Failed/timed-out requests = misses. Expected = 754 x load.

> **1x note:** all 1x runs include 2 timed-out model_8 requests (benchmark
> idle-deactivation bug), scored as misses in both arms. Seeds 0-1 were
> retried with the 600s per-request timeout; seeds 2-3 hit the original timeout.

## Seed availability

| Workload | Load | Seeds | n |
|---|---|---|---|
| Long-context | 1x | 0, 1, 2, 3 | 4 |
| Long-context | 2x | 0, 1, 2, 3, 4, 5 | 6 |
| Long-context | 3x | 0, 1, 2, 3, 4, 5 | 6 |
| Long-context | 4x | 0, 1, 2, 3 | 4 |
| Short-answer | 1x | 0, 1, 2, 3 | 4 |
| Short-answer | 2x | 0, 1, 2, 3, 4, 5 | 6 |
| Short-answer | 3x | 0, 1, 2, 3, 4, 5 | 6 |
| Short-answer | 4x | 0, 1, 2, 3 | 4 |

## Long-context

### Per-seed attainment

| Load | Seed | Arm | TTFT-SLO | TPOT-SLO | Both-SLO |
|---|---|---|---|---|---|
| 1x | 0 | prismfix | 0.991 | 0.867 | 0.859 |
| 1x | 0 | ours | 0.991 | 0.935 | 0.927 |
| 1x | 1 | prismfix | 0.989 | 0.836 | 0.829 |
| 1x | 1 | ours | 0.991 | 0.936 | 0.930 |
| 1x | 2 | prismfix | 0.987 | 0.895 | 0.887 |
| 1x | 2 | ours | 0.989 | 0.951 | 0.946 |
| 1x | 3 | prismfix | 0.987 | 0.849 | 0.841 |
| 1x | 3 | ours | 0.989 | 0.951 | 0.944 |
| 2x | 0 | prismfix | 0.746 | 0.684 | 0.621 |
| 2x | 0 | ours | 0.834 | 0.607 | 0.528 |
| 2x | 1 | prismfix | 0.559 | 0.594 | 0.428 |
| 2x | 1 | ours | 0.606 | 0.509 | 0.296 |
| 2x | 2 | prismfix | 0.727 | 0.633 | 0.558 |
| 2x | 2 | ours | 0.765 | 0.554 | 0.467 |
| 2x | 3 | prismfix | 0.743 | 0.623 | 0.538 |
| 2x | 3 | ours | 0.757 | 0.592 | 0.475 |
| 2x | 4 | prismfix | 0.753 | 0.692 | 0.635 |
| 2x | 4 | ours | 0.828 | 0.592 | 0.555 |
| 2x | 5 | prismfix | 0.778 | 0.713 | 0.658 |
| 2x | 5 | ours | 0.873 | 0.638 | 0.564 |
| 3x | 0 | prismfix | 0.546 | 0.648 | 0.348 |
| 3x | 0 | ours | 0.565 | 0.240 | 0.223 |
| 3x | 1 | prismfix | 0.420 | 0.493 | 0.288 |
| 3x | 1 | ours | 0.421 | 0.300 | 0.179 |
| 3x | 2 | prismfix | 0.413 | 0.447 | 0.232 |
| 3x | 2 | ours | 0.550 | 0.401 | 0.370 |
| 3x | 3 | prismfix | 0.554 | 0.647 | 0.355 |
| 3x | 3 | ours | 0.715 | 0.342 | 0.322 |
| 3x | 4 | prismfix | 0.420 | 0.506 | 0.286 |
| 3x | 4 | ours | 0.575 | 0.441 | 0.405 |
| 3x | 5 | prismfix | 0.529 | 0.611 | 0.288 |
| 3x | 5 | ours | 0.774 | 0.401 | 0.380 |
| 4x | 0 | prismfix | 0.405 | 0.414 | 0.212 |
| 4x | 0 | ours | 0.534 | 0.420 | 0.340 |
| 4x | 1 | prismfix | 0.394 | 0.380 | 0.206 |
| 4x | 1 | ours | 0.456 | 0.237 | 0.176 |
| 4x | 2 | prismfix | 0.373 | 0.312 | 0.187 |
| 4x | 2 | ours | 0.348 | 0.137 | 0.102 |
| 4x | 3 | prismfix | 0.390 | 0.410 | 0.190 |
| 4x | 3 | ours | 0.377 | 0.166 | 0.127 |

### Means and paired comparison (ours - prismfix)

#### Both-SLO

| Load | n | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|---|
| 1x | 4 | 0.854 | 0.937 | +0.083 | [+0.046, +0.119] | 4/4 |
| 2x | 6 | 0.573 | 0.481 | -0.092 | [-0.116, -0.068] | 0/6 |
| 3x | 6 | 0.299 | 0.313 | +0.014 | [-0.110, +0.138] | 3/6 |
| 4x | 4 | 0.199 | 0.186 | -0.013 | [-0.165, +0.140] | 1/4 |

#### TTFT-SLO

| Load | n | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|---|
| 1x | 4 | 0.988 | 0.990 | +0.002 | [-0.000, +0.004] | 3/4 |
| 2x | 6 | 0.718 | 0.777 | +0.060 | [+0.026, +0.093] | 6/6 |
| 3x | 6 | 0.480 | 0.600 | +0.120 | [+0.022, +0.217] | 6/6 |
| 4x | 4 | 0.391 | 0.429 | +0.038 | [-0.076, +0.152] | 2/4 |

#### TPOT-SLO

| Load | n | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|---|
| 1x | 4 | 0.862 | 0.943 | +0.082 | [+0.044, +0.119] | 4/4 |
| 2x | 6 | 0.656 | 0.582 | -0.074 | [-0.099, -0.050] | 0/6 |
| 3x | 6 | 0.559 | 0.354 | -0.205 | [-0.350, -0.059] | 0/6 |
| 4x | 4 | 0.379 | 0.240 | -0.139 | [-0.307, +0.029] | 1/4 |


## Short-answer

### Per-seed attainment

| Load | Seed | Arm | TTFT-SLO | TPOT-SLO | Both-SLO |
|---|---|---|---|---|---|
| 1x | 0 | prismfix | 0.989 | 0.972 | 0.963 |
| 1x | 0 | ours | 0.991 | 0.984 | 0.976 |
| 1x | 1 | prismfix | 0.988 | 0.984 | 0.973 |
| 1x | 1 | ours | 0.991 | 0.988 | 0.980 |
| 1x | 2 | prismfix | 0.988 | 0.971 | 0.966 |
| 1x | 2 | ours | 0.942 | 0.934 | 0.928 |
| 1x | 3 | prismfix | 0.988 | 0.958 | 0.950 |
| 1x | 3 | ours | 0.886 | 0.894 | 0.869 |
| 2x | 0 | prismfix | 0.883 | 0.795 | 0.771 |
| 2x | 0 | ours | 0.937 | 0.853 | 0.842 |
| 2x | 1 | prismfix | 0.647 | 0.594 | 0.588 |
| 2x | 1 | ours | 0.961 | 0.884 | 0.880 |
| 2x | 2 | prismfix | 0.875 | 0.776 | 0.737 |
| 2x | 2 | ours | 0.980 | 0.890 | 0.884 |
| 2x | 3 | prismfix | 0.886 | 0.792 | 0.778 |
| 2x | 3 | ours | 0.981 | 0.893 | 0.886 |
| 2x | 4 | prismfix | 0.874 | 0.795 | 0.770 |
| 2x | 4 | ours | 0.983 | 0.922 | 0.912 |
| 2x | 5 | prismfix | 0.884 | 0.806 | 0.797 |
| 2x | 5 | ours | 0.942 | 0.797 | 0.792 |
| 3x | 0 | prismfix | 0.691 | 0.505 | 0.493 |
| 3x | 0 | ours | 0.646 | 0.561 | 0.557 |
| 3x | 1 | prismfix | 0.643 | 0.513 | 0.504 |
| 3x | 1 | ours | 0.953 | 0.770 | 0.750 |
| 3x | 2 | prismfix | 0.645 | 0.496 | 0.492 |
| 3x | 2 | ours | 0.644 | 0.564 | 0.556 |
| 3x | 3 | prismfix | 0.748 | 0.567 | 0.555 |
| 3x | 3 | ours | 0.975 | 0.794 | 0.789 |
| 3x | 4 | prismfix | 0.646 | 0.524 | 0.519 |
| 3x | 4 | ours | 0.952 | 0.775 | 0.764 |
| 3x | 5 | prismfix | 0.626 | 0.465 | 0.445 |
| 3x | 5 | ours | 0.647 | 0.562 | 0.555 |
| 4x | 0 | prismfix | 0.631 | 0.429 | 0.421 |
| 4x | 0 | ours | 0.813 | 0.597 | 0.590 |
| 4x | 1 | prismfix | 0.546 | 0.356 | 0.346 |
| 4x | 1 | ours | 0.640 | 0.503 | 0.495 |
| 4x | 2 | prismfix | 0.547 | 0.343 | 0.332 |
| 4x | 2 | ours | 0.894 | 0.612 | 0.603 |
| 4x | 3 | prismfix | 0.541 | 0.368 | 0.358 |
| 4x | 3 | ours | 0.897 | 0.638 | 0.625 |

### Means and paired comparison (ours - prismfix)

#### Both-SLO

| Load | n | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|---|
| 1x | 4 | 0.963 | 0.938 | -0.025 | [-0.094, +0.045] | 2/4 |
| 2x | 6 | 0.740 | 0.866 | +0.126 | [+0.022, +0.229] | 5/6 |
| 3x | 6 | 0.501 | 0.662 | +0.160 | [+0.065, +0.256] | 6/6 |
| 4x | 4 | 0.364 | 0.578 | +0.214 | [+0.111, +0.317] | 4/4 |

#### TTFT-SLO

| Load | n | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|---|
| 1x | 4 | 0.988 | 0.952 | -0.036 | [-0.115, +0.043] | 2/4 |
| 2x | 6 | 0.842 | 0.964 | +0.123 | [+0.021, +0.224] | 6/6 |
| 3x | 6 | 0.666 | 0.803 | +0.136 | [-0.034, +0.307] | 4/6 |
| 4x | 4 | 0.566 | 0.811 | +0.245 | [+0.040, +0.449] | 4/4 |

#### TPOT-SLO

| Load | n | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|---|
| 1x | 4 | 0.971 | 0.950 | -0.021 | [-0.078, +0.035] | 2/4 |
| 2x | 6 | 0.760 | 0.873 | +0.114 | [+0.009, +0.218] | 5/6 |
| 3x | 6 | 0.512 | 0.671 | +0.159 | [+0.059, +0.260] | 6/6 |
| 4x | 4 | 0.374 | 0.588 | +0.213 | [+0.110, +0.317] | 4/4 |

## Notes

- **Seeds 0-3** at loads 1x-4x from `phase2_results/`; **seeds 4-5** at 2x-3x
  from `night4_results/`; **lc60 3x s5** re-run from `followon_results/`.
- **1x model_8 timeouts**: benchmark idle-deactivation bug causes 2 model_8
  requests to hang at 1x. Seeds 2-3 have 2 model_8 misses per arm (both
  arms identical). Seeds 0-1 retried with 600s timeout fix: 0 failures.
- **DEGRADED runs**: 4x long-context prismfix (all seeds), sa-ours-r1-s2
  (37 model_3 failures), sa-prismfix-r2-s3 (48 failures). Failed = misses.
- **Paired design**: prismfix and ours run concurrently on the same box
  (GPU pairs 0,1 / 2,3), alternating pair assignment by seed for fairness.
