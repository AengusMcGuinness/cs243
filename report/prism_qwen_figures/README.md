# Fresh Qwen PRISM measurements

This fresh Qwen/SmolLM campaign has 5/5 original-SLO comparisons and 99/102 declared inference trials. Earlier Llama measurements are not included. Observed pressure equivalence to the H100 experiment remains unverified.

Execution status: 102/102 trials attempted; 99 valid, 3 invalid, 0 not yet attempted. Invalid conditions remain gaps and do not count as PRISM wins. Finishing this sweep does not establish a full paper reproduction.

[All 15 paper figures and explicit gaps](index.html) · [Completion and latency table](l4-completion-summary.csv)

Models: 3× Qwen2.5-1.5B, 1× Qwen2.5-0.5B, 4× SmolLM2-135M, all BF16. The common logical budget is 16 GiB per GPU, including real weight ballast. Per-slot arrival scaling targets a conditional analytic KVPR identity; it does not prove matching observed KVPR, concurrency, or compute/memory bottlenecks. Two-model mechanism probes use Qwen0.5B.

Original absolute SLOs are from the pinned public artifact. The paper-v3 per-model table is unavailable. No L4 calibration is used. Later sweep factors are predeclared; all methods receive the same workload and resource limits within each matched comparison.

The current attempt uses runtime memory fraction 0.86 for every method (2.128 GiB reserved at the explicit 19 GiB native setting). The logical weights-plus-KV budget remains 16 GiB. The initial 0.85 attempt stalled during static initialization and is preserved separately; its QLM measurement is not mixed into these comparisons.

## Original SLOs

| Method | Completed / offered | TTFT attainment | TPOT attainment | Mean TTFT | Mean TPOT |
|---|---:|---:|---:|---:|---:|
| S-Partition adaptation | 678/678 | 59.59% | 0.00% | 43.86 ms | 22.29 ms |
| Prism policy adaptation | 678/678 | 26.99% | 0.00% | 137.56 ms | 24.71 ms |
| MuxServe port | 678/678 | 19.76% | 0.00% | 60.80 ms | 25.10 ms |
| QLM port | 678/678 | 0.00% | 0.00% | 8477.70 ms | 27.33 ms |
| ServerlessLLM port | 678/678 | 0.00% | 0.00% | 4296.82 ms | 18.65 ms |

Failures remain in attainment denominators; latency means include successful requests only.

## Figure 5 matched comparisons

Counts include every measured condition and retain losses. Identical settings reused across panels count once. These are descriptive single-run results, not statistical significance or exact-output claims.

| Baseline | Conditions | PRISM TTFT higher / equal / lower | PRISM TPOT higher / equal / lower | Exact-output, complete pairs |
|---|---:|---:|---:|---:|
| MuxServe port | 9 | 0 / 0 / 9 | 1 / 6 / 2 | 0 |
| QLM port | 11 | 11 / 0 / 0 | 8 / 2 / 1 | 0 |
| ServerlessLLM port | 10 | 10 / 0 / 0 | 0 / 7 / 3 | 0 |
| S-Partition adaptation | 9 | 1 / 0 / 8 | 1 / 6 / 2 | 0 |

## Figure coverage

| Figure | Evidence status |
|---|---|
| 1 | bundled trace diagnostic only |
| 2 | measured L4 diagnostic not full reproduction |
| 3 | redrawn schematic |
| 4 | redrawn schematic |
| 5 | measured L4 diagnostic not full reproduction |
| 6 | measured L4 diagnostic not full reproduction |
| 7 | measured L4 diagnostic not full reproduction |
| 8 | measured L4 diagnostic not full reproduction |
| 9 | blocked missing measurements |
| 10 | measured activation adaptation partial |
| 11 | blocked missing measurements |
| 12 | blocked missing measurements |
| 13 | bundled trace diagnostic only |
| 14 | measured L4 diagnostic not full reproduction |
| 15 | measured L4 diagnostic not full reproduction |

Raw requests, token clocks, memory samples and policy events are retained in verified S3 checkpoints. The repository stores the protocol, checkpoint manifest, derived metrics and figures. Private production traces, production revenue, and multi-node H100 scaling remain unavailable.
