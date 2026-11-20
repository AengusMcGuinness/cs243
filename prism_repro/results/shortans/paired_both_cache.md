| Load | Metric | prismfix | Ours | Ours − prismfix [95% CI] | p (paired t) | Ours better |
|---|---|---|---|---|---|---|
| 2× (3 seeds) | TTFT attainment | 0.805 | 0.967 | +0.161 [-0.096, +0.418] | 0.11 | 3/3 |
| 2× (3 seeds) | TPOT attainment | 0.730 | 0.900 | +0.170 [-0.053, +0.393] | 0.082 | 3/3 |
| 2× (3 seeds) | both SLOs met | 0.713 | 0.892 | +0.179 [-0.017, +0.375] | 0.059 | 3/3 |
| 2× (3 seeds) | cached | 74.8% | 85.8% | +0.110 [+0.079, +0.141] | 0.0042 | 3/3 |
| 3× (4 seeds) | TTFT attainment | 0.669 | 0.886 | +0.217 [-0.023, +0.456] | 0.064 | 3/4 |
| 3× (4 seeds) | TPOT attainment | 0.516 | 0.748 | +0.232 [+0.052, +0.412] | 0.026 | 4/4 |
| 3× (4 seeds) | both SLOs met | 0.509 | 0.739 | +0.230 [+0.051, +0.408] | 0.026 | 4/4 |
| 3× (4 seeds) | cached | 71.4% | 87.0% | +0.156 [+0.103, +0.208] | 0.0026 | 4/4 |
| 4× (4 seeds) | TTFT attainment | 0.584 | 0.812 | +0.228 [+0.154, +0.303] | 0.0023 | 4/4 |
| 4× (4 seeds) | TPOT attainment | 0.384 | 0.606 | +0.222 [+0.183, +0.261] | 0.00037 | 4/4 |
| 4× (4 seeds) | both SLOs met | 0.371 | 0.590 | +0.219 [+0.183, +0.255] | 0.00031 | 4/4 |
| 4× (4 seeds) | cached | 69.4% | 87.3% | +0.179 [+0.159, +0.199] | 0.0001 | 4/4 |

ours r2-s2 (unpaired; prismfix hung, bound 0.998): {'TTFT attainment': 0.969, 'TPOT attainment': 0.879, 'both SLOs met': 0.867, 'cached': 0.858}
