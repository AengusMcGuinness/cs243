## Attainment by system and load (mean +- 95% CI over seeds; n = seeds with output)

| load | system | n | TTFT attainment | TPOT attainment | runs not OK |
|---|---|---|---|---|---|
| 2x | Prism + our bug fixes (no store/valve/conductor) | 3 | 0.805 +- 0.340 | 0.730 +- 0.289 | s2:BENCH_FAILED |
| 2x | Prism + KV stack + conductor | 4 | 0.967 +- 0.044 | 0.895 +- 0.038 | - |
| 3x | Prism + our bug fixes (no store/valve/conductor) | 4 | 0.669 +- 0.079 | 0.516 +- 0.049 | - |
| 3x | Prism + KV stack + conductor | 4 | 0.886 +- 0.255 | 0.748 +- 0.184 | - |
| 4x | Prism + our bug fixes (no store/valve/conductor) | 4 | 0.584 +- 0.071 | 0.384 +- 0.081 | - |
| 4x | Prism + KV stack + conductor | 4 | 0.812 +- 0.088 | 0.606 +- 0.052 | - |

## Paired difference vs. Prism + our bug fixes (no store/valve/conductor), over seeds (same workload seed and load)

| system | load | metric | pairs | mean diff | 95% CI | paired t p | wins |
|---|---|---|---|---|---|---|---|
| ours | 2x | TTFT | 3 | +0.161 | [-0.096, +0.418] | 0.114 | 3/3 |
| ours | 2x | TPOT | 3 | +0.170 | [-0.053, +0.393] | 0.0816 | 3/3 |
| ours | 3x | TTFT | 4 | +0.217 | [-0.023, +0.456] | 0.0638 | 3/4 |
| ours | 3x | TPOT | 4 | +0.232 | [+0.052, +0.412] | 0.0263 | 4/4 |
| ours | 4x | TTFT | 4 | +0.228 | [+0.154, +0.303] | 0.0023 | 4/4 |
| ours | 4x | TPOT | 4 | +0.222 | [+0.183, +0.261] | 0.000367 | 4/4 |

## Per run (migrations Prism's controller made)

| run | TTFT | TPOT | migrated |
|---|---|---|---|
| lc-ours-r2-s0 | 0.987 | 0.914 | model_3,model_5 |
| lc-ours-r2-s1 | 0.928 | 0.869 | model_3,model_5 |
| lc-ours-r2-s2 | 0.969 | 0.879 | model_3,model_5 |
| lc-ours-r2-s3 | 0.985 | 0.916 | model_2,model_3,model_5 |
| lc-ours-r3-s0 | 0.645 | 0.575 | model_7 |
| lc-ours-r3-s1 | 0.968 | 0.801 | model_5 |
| lc-ours-r3-s2 | 0.956 | 0.800 | model_5 |
| lc-ours-r3-s3 | 0.974 | 0.815 | model_5 |
| lc-ours-r4-s0 | 0.800 | 0.611 | model_5 |
| lc-ours-r4-s1 | 0.753 | 0.588 | model_2,model_5 |
| lc-ours-r4-s2 | 0.809 | 0.575 | model_2,model_3,model_5 |
| lc-ours-r4-s3 | 0.886 | 0.649 | model_5 |
| lc-prismfix-r2-s0 | 0.884 | 0.796 | model_5 |
| lc-prismfix-r2-s1 | 0.647 | 0.595 | - |
| lc-prismfix-r2-s3 | 0.885 | 0.797 | model_5 |
| lc-prismfix-r3-s0 | 0.646 | 0.509 | model_7 |
| lc-prismfix-r3-s1 | 0.643 | 0.508 | - |
| lc-prismfix-r3-s2 | 0.644 | 0.487 | - |
| lc-prismfix-r3-s3 | 0.744 | 0.560 | model_5 |
| lc-prismfix-r4-s0 | 0.628 | 0.422 | - |
| lc-prismfix-r4-s1 | 0.546 | 0.352 | model_5 |
| lc-prismfix-r4-s2 | 0.544 | 0.330 | model_5 |
| lc-prismfix-r4-s3 | 0.617 | 0.432 | model_2 |

## Hung runs: attainment upper bound (completed / total requests)

| run | attainment <= |
|---|---|
| lc-prismfix-r2-s2 | 0.998 |

## Per system and load, counting hung runs at their upper bound (TTFT)

| load | system | runs (hung) | mean TTFT attainment, hung at bound |
|---|---|---|---|
| 2x | Prism + our bug fixes (no store/valve/conductor) | 4 (1) | <= 0.854 |
| 2x | Prism + KV stack + conductor | 4 (0) | <= 0.967 |
| 3x | Prism + our bug fixes (no store/valve/conductor) | 4 (0) | <= 0.669 |
| 3x | Prism + KV stack + conductor | 4 (0) | <= 0.886 |
| 4x | Prism + our bug fixes (no store/valve/conductor) | 4 (0) | <= 0.584 |
| 4x | Prism + KV stack + conductor | 4 (0) | <= 0.812 |

wrote ../results/shortans/fig_shortans.png
