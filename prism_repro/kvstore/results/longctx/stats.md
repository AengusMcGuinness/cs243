## Attainment by system and load (mean +- 95% CI over seeds; n = seeds with output)

| load | system | n | TTFT attainment | TPOT attainment | runs not OK |
|---|---|---|---|---|---|
| 1x | Prism (authors' code) | 4 | 0.989 +- 0.003 | 0.855 +- 0.041 | - |
| 1x | Prism + KV stack + conductor | 4 | 0.990 +- 0.001 | 0.940 +- 0.008 | - |
| 2x | Prism (authors' code) | 1 | 0.749 +- nan | 0.650 +- nan | s0:BENCH_FAILED s1:DEGRADED s2:BENCH_FAILED s3:BENCH_FAILED |
| 2x | Prism + KV stack + conductor | 3 | 0.794 +- 0.281 | 0.614 +- 0.048 | s3:BENCH_FAILED |
| 2x | ours + requeue on prefill OOM | 4 | 0.771 +- 0.097 | 0.612 +- 0.028 | - |
| 2x | ours without conductor | 3 | 0.852 +- 0.087 | 0.565 +- 0.157 | - |
| 2x | ours without store (fixes + valve) | 2 | 0.741 +- 0.379 | 0.489 +- 0.000 | s2:BENCH_FAILED |
| 3x | Prism (authors' code) | 1 | 0.266 +- nan | 0.137 +- nan | s0:DEGRADED s1:BENCH_FAILED s2:BENCH_FAILED s3:BENCH_FAILED |
| 3x | Prism + KV stack + conductor | 1 | 0.627 +- nan | 0.317 +- nan | s0:BENCH_FAILED s2:BENCH_FAILED s3:BENCH_FAILED |
| 3x | ours + requeue on prefill OOM | 4 | 0.652 +- 0.159 | 0.396 +- 0.096 | - |

## Paired difference vs. Prism, over seeds (same workload seed and load)

| system | load | metric | pairs | mean diff | 95% CI | paired t p | wins |
|---|---|---|---|---|---|---|---|
| ours | 1x | TTFT | 4 | +0.001 | [-0.002, +0.005] | 0.308 | 3/4 |
| ours | 1x | TPOT | 4 | +0.085 | [+0.043, +0.128] | 0.0077 | 4/4 |
| ours | 2x | TTFT | 1 | -0.084 | [+nan, +nan] | nan | 0/1 |
| ours | 2x | TPOT | 1 | -0.058 | [+nan, +nan] | nan | 0/1 |
| oursq | 2x | TTFT | 1 | -0.062 | [+nan, +nan] | nan | 0/1 |
| oursq | 2x | TPOT | 1 | -0.047 | [+nan, +nan] | nan | 0/1 |
| oursq | 3x | TTFT | 1 | +0.289 | [+nan, +nan] | nan | 1/1 |
| oursq | 3x | TPOT | 1 | +0.332 | [+nan, +nan] | nan | 1/1 |

## Per run (migrations Prism's controller made)

| run | TTFT | TPOT | migrated |
|---|---|---|---|
| lc-nocond-r2-s0 | 0.891 | 0.623 | model_5 |
| lc-nocond-r2-s1 | 0.842 | 0.498 | model_2,model_5 |
| lc-nocond-r2-s2 | 0.823 | 0.572 | model_5 |
| lc-nostore-r2-s0 | 0.771 | 0.489 | model_5 |
| lc-nostore-r2-s1 | 0.712 | 0.489 | model_5 |
| lc-ours-r1-s0 | 0.989 | 0.934 | - |
| lc-ours-r1-s1 | 0.991 | 0.940 | - |
| lc-ours-r1-s2 | 0.991 | 0.943 | - |
| lc-ours-r1-s3 | 0.989 | 0.944 | - |
| lc-ours-r2-s0 | 0.875 | 0.630 | model_5 |
| lc-ours-r2-s1 | 0.665 | 0.592 | model_5 |
| lc-ours-r2-s2 | 0.842 | 0.619 | model_5 |
| lc-ours-r3-s1 | 0.627 | 0.317 | model_2,model_5 |
| lc-oursq-r2-s0 | 0.822 | 0.637 | model_5 |
| lc-oursq-r2-s1 | 0.686 | 0.603 | model_5 |
| lc-oursq-r2-s2 | 0.808 | 0.597 | model_5 |
| lc-oursq-r2-s3 | 0.768 | 0.611 | model_5 |
| lc-oursq-r3-s0 | 0.555 | 0.469 | model_2,model_5 |
| lc-oursq-r3-s1 | 0.693 | 0.336 | model_2,model_5 |
| lc-oursq-r3-s2 | 0.586 | 0.420 | model_2,model_5 |
| lc-oursq-r3-s3 | 0.773 | 0.359 | model_2,model_5 |
| lc-prism-r1-s0 | 0.991 | 0.862 | - |
| lc-prism-r1-s1 | 0.987 | 0.833 | - |
| lc-prism-r1-s2 | 0.989 | 0.889 | - |
| lc-prism-r1-s3 | 0.988 | 0.837 | - |
| lc-prism-r2-s1 | 0.749 | 0.650 | model_3,model_5 |
| lc-prism-r3-s0 | 0.266 | 0.137 | model_2 |

## Hung runs: attainment upper bound (completed / total requests)

| run | attainment <= |
|---|---|
| lc-nostore-r2-s2 | 0.678 |
| lc-ours-r2-s3 | 0.710 |
| lc-ours-r3-s0 | 0.712 |
| lc-ours-r3-s2 | 0.840 |
| lc-ours-r3-s3 | 0.811 |
| lc-prism-r2-s0 | 0.590 |
| lc-prism-r2-s2 | 0.586 |
| lc-prism-r2-s3 | 0.637 |
| lc-prism-r3-s1 | 0.454 |
| lc-prism-r3-s2 | 0.453 |
| lc-prism-r3-s3 | 0.455 |

## Per system and load, counting hung runs at their upper bound (TTFT)

| load | system | runs (hung) | mean TTFT attainment, hung at bound |
|---|---|---|---|
| 1x | Prism (authors' code) | 4 (0) | <= 0.989 |
| 1x | Prism + KV stack + conductor | 4 (0) | <= 0.990 |
| 2x | Prism (authors' code) | 4 (3) | <= 0.640 |
| 2x | Prism + KV stack + conductor | 4 (1) | <= 0.773 |
| 2x | ours + requeue on prefill OOM | 4 (0) | <= 0.771 |
| 2x | ours without conductor | 3 (0) | <= 0.852 |
| 2x | ours without store (fixes + valve) | 3 (1) | <= 0.720 |
| 3x | Prism (authors' code) | 4 (3) | <= 0.407 |
| 3x | Prism + KV stack + conductor | 4 (3) | <= 0.748 |
| 3x | ours + requeue on prefill OOM | 4 (0) | <= 0.652 |

wrote results/longctx/fig_longctx.png
