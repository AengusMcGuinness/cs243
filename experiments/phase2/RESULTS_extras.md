# Phase 2 Extras Results

Generated from `~/phase2_extras/` and `~/night3_results/`.

Scoring: TTFT < 5x solo baseline, TPOT < 2x solo baseline (or output_len <= 1).
Failed/timed-out requests = misses. Expected = 754 x load.

## Multi-turn

### Per-seed attainment

| Load | Seed | Arm | TTFT-SLO | TPOT-SLO | Both-SLO |
|---|---|---|---|---|---|
| 1x | 0 | prismfix | 0.960 | 0.861 | 0.854 |
| 1x | 0 | ours | 0.960 | 0.855 | 0.849 |
| 1x | 1 | prismfix | 0.987 | 0.809 | 0.796 |
| 1x | 1 | ours | 0.987 | 0.806 | 0.793 |
| 1x | 2 | prismfix | 0.988 | 0.830 | 0.818 |
| 1x | 2 | ours | 0.989 | 0.818 | 0.808 |
| 1x | 3 | prismfix | 0.989 | 0.877 | 0.866 |
| 1x | 3 | ours | 0.989 | 0.887 | 0.878 |
| 2x | 0 | prismfix | 0.988 | 0.837 | 0.825 |
| 2x | 0 | ours | 0.986 | 0.839 | 0.827 |
| 2x | 1 | prismfix | 0.987 | 0.829 | 0.818 |
| 2x | 1 | ours | 0.983 | 0.772 | 0.757 |
| 2x | 2 | prismfix | 0.988 | 0.833 | 0.821 |
| 2x | 2 | ours | 0.988 | 0.824 | 0.813 |
| 2x | 3 | prismfix | 0.988 | 0.832 | 0.821 |
| 2x | 3 | ours | 0.988 | 0.836 | 0.826 |
| 3x | 0 | prismfix | 0.979 | 0.811 | 0.795 |
| 3x | 0 | ours | 0.978 | 0.800 | 0.785 |
| 3x | 1 | prismfix | 0.983 | 0.801 | 0.789 |
| 3x | 1 | ours | 0.983 | 0.795 | 0.785 |
| 3x | 2 | prismfix | 0.978 | 0.801 | 0.786 |
| 3x | 2 | ours | 0.980 | 0.796 | 0.782 |
| 3x | 3 | prismfix | 0.980 | 0.801 | 0.786 |
| 3x | 3 | ours | 0.981 | 0.800 | 0.788 |
| 4x | 0 | prismfix | 0.971 | 0.773 | 0.757 |
| 4x | 0 | ours | 0.970 | 0.767 | 0.749 |
| 4x | 1 | prismfix | 0.965 | 0.766 | 0.747 |
| 4x | 1 | ours | 0.969 | 0.764 | 0.746 |
| 4x | 2 | prismfix | 0.959 | 0.766 | 0.748 |
| 4x | 2 | ours | 0.955 | 0.760 | 0.737 |
| 4x | 3 | prismfix | 0.971 | 0.763 | 0.748 |
| 4x | 3 | ours | 0.971 | 0.756 | 0.740 |

### Means and paired comparison (ours - prismfix)

#### Both-SLO

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.834 | 0.832 | -0.002 | [-0.017, +0.014] | 1/4 |
| 2x | 0.821 | 0.806 | -0.016 | [-0.065, +0.033] | 2/4 |
| 3x | 0.789 | 0.785 | -0.004 | [-0.012, +0.004] | 1/4 |
| 4x | 0.750 | 0.743 | -0.007 | [-0.013, -0.000] | 0/4 |

#### TTFT-SLO

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.981 | 0.981 | +0.000 | [-0.001, +0.001] | 1/4 |
| 2x | 0.988 | 0.986 | -0.001 | [-0.005, +0.002] | 0/4 |
| 3x | 0.980 | 0.981 | +0.000 | [-0.002, +0.003] | 2/4 |
| 4x | 0.967 | 0.966 | -0.000 | [-0.006, +0.006] | 2/4 |

#### TPOT-SLO

| Load | prismfix | ours | Diff | 95% CI | Wins |
|---|---|---|---|---|---|
| 1x | 0.844 | 0.842 | -0.002 | [-0.017, +0.013] | 1/4 |
| 2x | 0.833 | 0.818 | -0.015 | [-0.061, +0.031] | 2/4 |
| 3x | 0.803 | 0.798 | -0.006 | [-0.012, +0.001] | 0/4 |
| 4x | 0.767 | 0.762 | -0.005 | [-0.008, -0.002] | 0/4 |

No significant difference; the store restores almost nothing on multi-turn
(0-1% hit rate vs 27-37% on long-context).

## Ablations

Long-context 2x, seeds 0-1 (n = 2, indicative). Each ablation removes
one component from ours. Reference: ours-solo (block a, night 3),
scored against `base_long.json`. Phase 2 lc60-ours-r2 ran paired with
prismfix (co-tenancy noise); ours-solo ran solo on the same box for a
cleaner ablation baseline.

| Ablation | Seed | TTFT-SLO | TPOT-SLO | Both-SLO |
|---|---|---|---|---|
| full system | 0 | 0.818 | 0.612 | 0.504 |
| full system | 1 | 0.699 | 0.580 | 0.387 |
| - store | 0 | 0.771 | 0.452 | 0.365 |
| - store | 1 | 0.696 | 0.499 | 0.342 |
| - async save | 0 | 0.806 | 0.592 | 0.490 |
| - async save | 1 | 0.612 | 0.497 | 0.296 |
| - prefetch | 0 | 0.834 | 0.621 | 0.534 |
| - prefetch | 1 | 0.628 | 0.526 | 0.308 |

### Ablation diff (vs full system)

| Ablation | Both-SLO mean | Diff | TTFT-SLO mean | Diff | TPOT-SLO mean | Diff |
|---|---|---|---|---|---|---|
| full system | 0.446 | — | 0.758 | — | 0.596 | — |
| - store | 0.354 | -0.092 | 0.733 | -0.025 | 0.475 | -0.120 |
| - async save | 0.393 | -0.053 | 0.709 | -0.049 | 0.544 | -0.051 |
| - prefetch | 0.421 | -0.024 | 0.731 | -0.027 | 0.573 | -0.023 |

## Burst/return

**Excluded.** All 8 burst runs (4 seeds × 2 arms) show high failure rates
from benchmark-client timeouts, not server errors (0 OOM, 0 tracebacks in
server logs). Failure rates vary wildly across seeds (22–82% for ours,
22–95% for prismfix) and are not correlated between arms within the same seed:

| Seed | ours OK/total | prismfix OK/total | ours % | prismfix % |
|---|---|---|---|---|
| 0 | 658/2830 | 623/2830 | 23% | 22% |
| 1 | 2255/2934 | 2552/2934 | 77% | 87% |
| 2 | 1230/2906 | 2759/2906 | 42% | 95% |
| 3 | 2456/3005 | 2175/3005 | 82% | 72% |

Seed 0 fails equally in both arms (22–23%), suggesting the burst workload
exceeds server capacity at that arrival pattern regardless of scheduling.
Seeds 1–3 show inconsistent arm advantage. The burst workload uses
`PRISM_ARRIVALS` (baked-in arrival times), which bypasses `--replication`
and produces variable effective load depending on prompt-length clustering
in the arrival sequence. Without a stable completion baseline, burst
results are not interpretable as a fair comparison.

## Notes

- **Multi-turn baselines**: measured on-box (`solo-multi-model_*`).
  Same models and hardware as Phase 2. SLO thresholds from `base_multi.json`.
- **Multi-turn 1x model_8 timeouts**: same benchmark idle-deactivation bug
  as Phase 2 main. 24 model_8 failures in mt-ours-r1-s0 and mt-prismfix-r1-s0
  (both arms identical). Scored as misses.
- **Ablation reference**: ours-solo ran solo (not paired) on the same box
  that Phase 2 used. Identical env vars to lc60-ours. Solo removes
  co-tenancy noise from the prismfix pair.
- **Paired design**: multi-turn uses the same GPU-pair alternation as Phase 2
  (prismfix on 0,1 / ours on 2,3, swapped by seed parity).
- **Burst/return failure mode**: all failures are `asyncio.TimeoutError` in
  the benchmark client (600 s per-request timeout). Server logs show 0 OOM,
  0 CUDA errors, 0 tracebacks. Requests are accepted but not completed
  within the timeout window.
