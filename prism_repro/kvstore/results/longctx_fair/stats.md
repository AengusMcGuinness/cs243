## Attainment by system and load (mean +- 95% CI over seeds; n = seeds with output)

| load | system | n | TTFT attainment | TPOT attainment | runs not OK |
|---|---|---|---|---|---|
| 1x | Prism + our bug fixes (no store/valve/conductor) | 4 | 0.986 +- 0.003 | 0.856 +- 0.046 | - |
| 1x | Prism + KV stack + conductor | 4 | 0.990 +- 0.001 | 0.935 +- 0.013 | - |
| 2x | Prism + our bug fixes (no store/valve/conductor) | 4 | 0.729 +- 0.033 | 0.665 +- 0.042 | - |
| 2x | Prism + KV stack + conductor | 4 | 0.775 +- 0.095 | 0.580 +- 0.076 | - |
| 3x | Prism + our bug fixes (no store/valve/conductor) | 4 | 0.480 +- 0.122 | 0.550 +- 0.169 | - |
| 3x | Prism + KV stack + conductor | 4 | 0.573 +- 0.087 | 0.379 +- 0.143 | - |

## Paired difference vs. Prism + our bug fixes (no store/valve/conductor), over seeds (same workload seed and load)

| system | load | metric | pairs | mean diff | 95% CI | paired t p | wins |
|---|---|---|---|---|---|---|---|
| ours | 1x | TTFT | 4 | +0.004 | [+0.000, +0.008] | 0.0462 | 4/4 |
| ours | 1x | TPOT | 4 | +0.079 | [+0.045, +0.113] | 0.00508 | 4/4 |
| ours | 2x | TTFT | 4 | +0.045 | [-0.017, +0.107] | 0.105 | 3/4 |
| ours | 2x | TPOT | 4 | -0.084 | [-0.158, -0.010] | 0.0364 | 0/4 |
| ours | 3x | TTFT | 4 | +0.092 | [-0.041, +0.225] | 0.114 | 4/4 |
| ours | 3x | TPOT | 4 | -0.172 | [-0.393, +0.050] | 0.0906 | 0/4 |

## Per run (migrations Prism's controller made)

| run | TTFT | TPOT | migrated |
|---|---|---|---|
| lc-ours-r1-s0 | 0.989 | 0.935 | - |
| lc-ours-r1-s1 | 0.991 | 0.924 | - |
| lc-ours-r1-s2 | 0.991 | 0.944 | - |
| lc-ours-r1-s3 | 0.989 | 0.935 | - |
| lc-ours-r2-s0 | 0.832 | 0.640 | model_5 |
| lc-ours-r2-s1 | 0.692 | 0.525 | model_1,model_2,model_3,model_5 |
| lc-ours-r2-s2 | 0.798 | 0.569 | model_5 |
| lc-ours-r2-s3 | 0.776 | 0.588 | model_5 |
| lc-ours-r3-s0 | 0.562 | 0.286 | model_2,model_5 |
| lc-ours-r3-s1 | 0.500 | 0.317 | model_2,model_5,model_8 |
| lc-ours-r3-s2 | 0.622 | 0.458 | model_2,model_5 |
| lc-ours-r3-s3 | 0.606 | 0.454 | model_2,model_5 |
| lc-prismfix-r1-s0 | 0.987 | 0.850 | - |
| lc-prismfix-r1-s1 | 0.985 | 0.825 | - |
| lc-prismfix-r1-s2 | 0.984 | 0.895 | - |
| lc-prismfix-r1-s3 | 0.988 | 0.853 | - |
| lc-prismfix-r2-s0 | 0.751 | 0.694 | model_5 |
| lc-prismfix-r2-s1 | 0.703 | 0.671 | model_5 |
| lc-prismfix-r2-s2 | 0.740 | 0.663 | model_5 |
| lc-prismfix-r2-s3 | 0.724 | 0.631 | model_5 |
| lc-prismfix-r3-s0 | 0.543 | 0.632 | model_2,model_3,model_5,model_8 |
| lc-prismfix-r3-s1 | 0.417 | 0.450 | model_1,model_2 |
| lc-prismfix-r3-s2 | 0.411 | 0.469 | model_1,model_2,model_3 |
| lc-prismfix-r3-s3 | 0.550 | 0.651 | model_2,model_5,model_8 |

wrote results/longctx_fair/fig_fair.png
