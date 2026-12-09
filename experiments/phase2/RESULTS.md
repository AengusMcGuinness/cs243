# Phase 2 Results

Generated from `~/cs243-runs/20261209-dylan-phase2/`.

Scoring: TTFT < 5x solo baseline, TPOT < 2x solo baseline (or output_len <= 1).
Failed/timed-out requests = misses. Expected = 754 x load.

> **1x note:** all 1x runs include 2 timed-out model_8 requests (benchmark
> idle-deactivation bug), scored as misses in both arms. Seeds 0-1 were
> retried with the 600s per-request timeout; seeds 2-3 hit the original timeout.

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
| 3x | 0 | prismfix | 0.546 | 0.648 | 0.348 |
| 3x | 0 | ours | 0.565 | 0.240 | 0.223 |
| 3x | 1 | prismfix | 0.420 | 0.493 | 0.288 |
| 3x | 1 | ours | 0.421 | 0.300 | 0.179 |
| 3x | 2 | prismfix | 0.413 | 0.447 | 0.232 |
| 3x | 2 | ours | 0.550 | 0.401 | 0.370 |
| 3x | 3 | prismfix | 0.554 | 0.647 | 0.355 |
| 3x | 3 | ours | 0.715 | 0.342 | 0.322 |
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

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.854 | 0.937 | +0.083 | [+0.046, +0.119] | 4/4 |
| 2x | 0.536 | 0.441 | -0.095 | [-0.141, -0.049] | 0/4 |
| 3x | 0.306 | 0.274 | -0.032 | [-0.224, +0.160] | 1/4 |
| 4x | 0.199 | 0.186 | -0.013 | [-0.165, +0.140] | 1/4 |

#### TTFT-SLO

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.988 | 0.990 | +0.002 | [-0.000, +0.004] | 3/4 |
| 2x | 0.694 | 0.741 | +0.047 | [-0.002, +0.096] | 4/4 |
| 3x | 0.483 | 0.563 | +0.079 | [-0.049, +0.208] | 4/4 |
| 4x | 0.391 | 0.429 | +0.038 | [-0.076, +0.152] | 2/4 |

#### TPOT-SLO

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.862 | 0.943 | +0.082 | [+0.044, +0.119] | 4/4 |
| 2x | 0.633 | 0.566 | -0.068 | [-0.107, -0.028] | 0/4 |
| 3x | 0.559 | 0.321 | -0.238 | [-0.485, +0.008] | 0/4 |
| 4x | 0.379 | 0.240 | -0.139 | [-0.307, +0.029] | 1/4 |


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
| 3x | 0 | prismfix | 0.691 | 0.505 | 0.493 |
| 3x | 0 | ours | 0.646 | 0.561 | 0.557 |
| 3x | 1 | prismfix | 0.643 | 0.513 | 0.504 |
| 3x | 1 | ours | 0.953 | 0.770 | 0.750 |
| 3x | 2 | prismfix | 0.645 | 0.496 | 0.492 |
| 3x | 2 | ours | 0.644 | 0.564 | 0.556 |
| 3x | 3 | prismfix | 0.748 | 0.567 | 0.555 |
| 3x | 3 | ours | 0.975 | 0.794 | 0.789 |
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

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.963 | 0.938 | -0.025 | [-0.094, +0.045] | 2/4 |
| 2x | 0.719 | 0.873 | +0.154 | [+0.000, +0.308] | 4/4 |
| 3x | 0.511 | 0.663 | +0.152 | [-0.010, +0.314] | 4/4 |
| 4x | 0.364 | 0.578 | +0.214 | [+0.111, +0.317] | 4/4 |

#### TTFT-SLO

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.988 | 0.952 | -0.036 | [-0.115, +0.043] | 2/4 |
| 2x | 0.823 | 0.965 | +0.142 | [-0.043, +0.328] | 4/4 |
| 3x | 0.682 | 0.804 | +0.123 | [-0.152, +0.397] | 2/4 |
| 4x | 0.566 | 0.811 | +0.245 | [+0.040, +0.449] | 4/4 |

#### TPOT-SLO

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.971 | 0.950 | -0.021 | [-0.078, +0.035] | 2/4 |
| 2x | 0.739 | 0.880 | +0.141 | [-0.022, +0.304] | 4/4 |
| 3x | 0.520 | 0.672 | +0.152 | [-0.015, +0.319] | 4/4 |
| 4x | 0.374 | 0.588 | +0.213 | [+0.110, +0.317] | 4/4 |

## Notes

- **1x model_8 timeouts**: benchmark idle-deactivation bug causes 2 model_8
  requests to hang at 1x. Seeds 2-3 have 2 model_8 misses per arm (both
  arms identical). Seeds 0-1 retried with 600s timeout fix: 0 failures.
- **DEGRADED runs**: 4x long-context prismfix (all seeds), sa-ours-r1-s2
  (37 model_3 failures), sa-prismfix-r2-s3 (48 failures). Failed = misses.
- **Paired design**: prismfix and ours run concurrently on the same box
  (GPU pairs 0,1 / 2,3), alternating pair assignment by seed for fairness.
