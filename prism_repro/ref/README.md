# Prism reproduction with the authors' code, on 2× L4

This reproduces Prism Fig. 5 (arXiv 2505.04021, §7.2) with the authors' public code. The setup is 8 models on 2 GPUs serving the Arena-derived trace (`real_trace.pkl`), comparing S-Partition, kvcached-only (MuxServe++) and Prism. The runs were on a g6.12xlarge (4× L4) on 2026-11-15, with two experiment tracks running in parallel on GPUs 0–1 and 2–3.

## Result

![](results/fig5_l4.png)

TTFT attainment at SLO = 5× solo P95 (`results/attainment.txt`):

| load (replication) | 1 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| S-Partition | 1.00 | 0.94 | 0.26 | 0.22 | 0.19 |
| kvcached only | 1.00 | 0.95 | 0.56 | 0.35 | 0.28 |
| **Prism** | 0.98 | 0.95 | **0.88** | **0.79** | **0.71** |

- **Ordering:** the paper's qualitative result holds. At 8× load Prism reaches 3.4× the attainment of S-Partition and 1.6× that of kvcached-only.
- **Repeatability (8× load, three runs each, `results/repeat_r8.txt`):**
  - Prism 0.874–0.879, kvcached-only 0.469–0.563, S-Partition 0.254–0.258.
  - The ranges don't overlap, and Prism stays at least 1.6× above kvcached-only.
  - The seed does not change the requests on this benchmark path, so the repeats measure run-to-run noise on one workload. kvcached-only is the noisiest.
- **SLO-scale sweep (8× load):** Prism leads at every scale from 1 to 10.
- **TPOT:** Prism also has the best TPOT attainment, because it activates models on demand, so fewer models decode concurrently on each GPU.
- **Controller actions:** each Prism run logs 9–11 controller actions (idle evictions, on-demand activations, cross-GPU migrations); see `results/actions-*.txt`.

## Deviations from the paper

- **Models:** the mix is scaled by share of GPU memory.
  - The paper runs 3×Llama-3.1-8B, 1×3B and 4×1B on H100s.
  - We run Qwen2.5-1.5B-Instruct in place of each 8B, and Qwen2.5-0.5B-Instruct in place of the 3B and the 1Bs.
  - Weights take about 37% / 22% of each L4, against the paper's 51% / 29%.
- **SLO baselines:** re-measured on L4 from solo runs of each model (`results/base.json`), since the authors hardcode their H100 numbers. Prism's scheduler orders requests by these deadlines.
- **TPOT bug:** `benchmark.py` compares TPOT in seconds against an SLO in ms, so its reported TPOT attainment is always about 1. `attain.py` recomputes attainment from the per-request records and counts failed requests as misses.
- **Public code vs. the paper:** the public code is simpler than the paper describes, and we left it as is.
  - Placement uses smoothed request counts, not KVPR.
  - Scheduling is EDF with no drop step.
  - Admission control is disabled.
- **Patches** (`patch_prism.py`, none of which change policy):
  - The per-worker virtual reservation is configurable (`PRISM_VMEM_GB=8`; the authors hardcode 25 GB for 80 GB GPUs).
  - kvcached shared-memory names take a per-server suffix, so two servers can share a box.
  - SLO baselines are read from `PRISM_SLO_BASE`.
- **Static budgets:** S-Partition gets 8 / 9 GiB of KV cache per GPU, split by each model's trace token rate (App. A.3).
- **Not used:** MPS.

## Running it

```
bash setup_box.sh .     # on the GPU box: authors' SGLang fork + kvcached, patches, configs, weights
bash queue_ref.sh .     # all 29 runs, about 3 h on 4× L4; results in ~/ref_results
bash queue_repeat.sh . ~/ref_results/base.json   # 8x-load repeats, about 40 min
python3 attain.py table --base ~/ref_results/base.json ~/ref_results/prism-r8
python3 plot_fig5.py ~/ref_results fig5.png
```
