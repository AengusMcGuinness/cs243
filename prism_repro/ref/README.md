# Prism reproduction with the authors' code, on 2× L4

This reproduces Prism Fig. 5 (arXiv 2505.04021, §7.2) with the authors' public code. The setup is 8 models on 2 GPUs serving the Arena-derived trace (`real_trace.pkl`), comparing S-Partition, kvcached-only (MuxServe++) and Prism. The runs were on a g6.12xlarge (4× L4), 2026-11-15/16.

A second experiment repeats the comparison on a multi-turn workload with prefix caching on (see [Multi-turn workload](#multi-turn-workload-prefix-caching-on)). That's the setting a KV-cache store such as Mooncake would target.

> **Correction (2026-11-16).** The first version of this README reported S-Partition at 0.26 / 0.22 / 0.19 for 8× / 12× / 16× load, and said Prism beat it by 3.4× at 8×. Those numbers were wrong.
>
> - **What happened:** the S-Partition server had crashed mid-run with a CUDA out-of-memory error. Our static KV budget (8 / 9 GiB per GPU) left too little room for prefill activations on a 22 GB L4.
> - **Why it went unnoticed:** `benchmark.py` exits 0 even when the server dies, and we only checked the exit code.
> - **Fix:** S-Partition now gets 4 / 5 GiB. Its pools were only 5–10% full, so the smaller budget frees memory it wasn't using. The whole static sweep was re-run.
> - **Guard:** `run_ref.sh` now marks a run `DEGRADED` unless at least 99% of its requests succeed.
>
> Every result below served all of its requests.

## Result

![](results/fig5_l4.png)

TTFT attainment at SLO = 5× solo P95 (`results/attainment.txt`):

| load (replication) | 1 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| S-Partition | 1.00 | 0.95 | 0.67 | 0.39 | 0.26 |
| kvcached only | 1.00 | 0.95 | 0.56 | 0.35 | 0.28 |
| **Prism** | 0.98 | 0.95 | **0.88** | **0.79** | **0.71** |

- **Ordering:** Prism leads once load is high enough to matter. Its advantage over S-Partition grows with load: 1.3× at 8×, 2.0× at 12× and 2.7× at 16×.
- **The two baselines:** they are close to each other. S-Partition is slightly ahead at 8× and 12×, and kvcached-only is slightly ahead at 16×. The paper ranks MuxServe++ above S-Partition; we don't see that on L4.
- **Repeatability (8× load, three runs each, `results/repeat_r8.txt`):**

  | System | Range over 3 runs |
  |---|---|
  | Prism | 0.874–0.879 |
  | S-Partition | 0.666–0.675 |
  | kvcached-only | 0.469–0.563 |

  - The seed doesn't change the requests on this benchmark path, so the repeats measure run-to-run noise on one workload.
  - kvcached-only is the noisiest of the three.
- **SLO-scale sweep (8× load):** Prism leads at every scale from 1 to 10.
- **TPOT:** Prism also has the best TPOT attainment. It activates models on demand, so fewer models decode at once on each GPU.
- **Controller actions:** each Prism run logs 9–11 controller actions (idle evictions, on-demand activations, cross-GPU migrations). See `results/actions-*.txt`.

## Multi-turn workload (prefix caching on)

The authors' trace keeps real arrival times, model assignments and lengths, but every prompt is `"Hello "` repeated, and their runs disable prefix caching. `make_workload.py` keeps the trace's arrivals, models and output lengths, but replaces each prompt with a turn of a real ShareGPT conversation in Qwen's chat template.

- **Conversations:** each request continues an open conversation of its model half the time, provided that conversation's last turn was at least 5 s earlier. Otherwise it starts a new one.
- **Limits:** history is capped at 2,048 tokens, and each trace replica gets its own conversations.
- **Shape:** 12,064 prompts from 6,252 conversations. Prompt length is a median of 240 tokens and a mean of 439, against 52 and 146 in the trace.
- **Settings:** all systems run with `RADIX=1` (prefix caching). Prism runs with `MAX_MEM=16`. The baselines are re-measured solo P95s on this workload (`results/multiturn/base.json`).

TTFT attainment at 5× solo P95, and the share of prompt tokens served from the prefix cache (`results/multiturn/attainment.txt`):

| load | 1 | 4 | 8 | cache hits at 8× |
|---|---|---|---|---|
| S-Partition | 1.00 | 0.90 | 0.34 | 20% |
| kvcached only | 1.00 | 0.63 | 0.42 | 23% |
| **Prism** | 0.99 | **0.96** | **0.66** | **33%** |
| Prism, prefix caching off | – | 0.86 | 0.42 | 0% |

- **Prism still leads,** and keeps more of its cache: 33% of prompt tokens hit at 8×, against 20–23% for the baselines.
- **Prefix caching is worth a lot to Prism.** Turning it off drops 8× attainment from 0.66 to 0.42.
- **Run caveat:** S-Partition at 1× and 4× ran with the old 8 / 9 GiB static budget. They didn't crash, but the larger pools may have kept a little more cache than 4 / 5 GiB would.
- **12× and 16× load: no attainment numbers.**
  - kvcached-only and Prism run the L4s out of GPU memory there, and the server crashes or a model activation hangs.
  - The cause is unbounded per-process prefill memory, which neither Prism's memory budget nor kvcached's caps account for.
  - S-Partition at 4 / 5 GiB survives (0.19 / 0.09), but it has nothing to compare against at those loads.
  - Bounding prefill (`--max-prefill-tokens`, `--chunked-prefill-size`) for all three systems would make these points measurable. That needs a full re-run of this experiment.
- **Prism at 18.5 GiB:** the first Prism runs used the 18.5 GiB budget. At 12× a cross-GPU migration failed to allocate KV memory (`cuMemCreate ... out of memory`), and the migrated model's requests then waited forever. Prism has no recovery for a failed activation. Those runs are kept as `*.failed.*` in the raw results.

## Deviations from the paper

- **Models:** the mix is scaled by share of GPU memory.
  - The paper runs 3×Llama-3.1-8B, 1×3B and 4×1B on H100s.
  - We run Qwen2.5-1.5B-Instruct in place of each 8B, and Qwen2.5-0.5B-Instruct in place of the 3B and the 1Bs.
  - Weights take about 37% / 22% of each L4, against the paper's 51% / 29%.
- **SLO baselines:** re-measured on L4 from solo runs of each model (`results/base.json`). The authors hardcode their H100 numbers, and Prism's scheduler orders requests by these deadlines.
- **TPOT bug:** `benchmark.py` compares TPOT in seconds against an SLO in ms, so its reported TPOT attainment is always about 1. `attain.py` recomputes attainment from the per-request records and counts failed requests as misses.
- **Public code vs. the paper:** the public code is simpler than the paper describes, and we left it as is.
  - Placement uses smoothed request counts, not KVPR.
  - Scheduling is EDF with no drop step.
  - Admission control is disabled.
- **Patches** (`patch_prism.py`; none of them change policy):
  - The per-worker virtual reservation is configurable (`PRISM_VMEM_GB=8`). The authors hardcode 25 GB, sized for 80 GB GPUs.
  - kvcached shared-memory names take a per-server suffix, so two servers can share a box.
  - SLO baselines are read from `PRISM_SLO_BASE`.
  - Prompts can be replaced from `PRISM_PROMPTS` (multi-turn workload only).
  - The per-request output also records the request id, prompt tokens and cached tokens.
- **Memory budgets:**
  - **S-Partition:** 4 / 5 GiB of KV cache per GPU, split by each model's trace token rate (App. A.3).
  - **Prism:** 18.5 GiB per GPU on the original trace, and 16 GiB on the multi-turn workload.
  - **kvcached-only:** caps each model at 10 GiB.
- **Not used:** MPS.

## Running it

```
bash setup_box.sh .     # on the GPU box: authors' SGLang fork + kvcached, patches, configs, weights
bash queue_ref.sh .     # original trace: 29 runs, about 3 h on 4× L4; results in ~/ref_results
bash queue_repeat.sh . ~/ref_results/base.json   # 8x-load repeats, about 40 min
bash workload_box.sh .  # multi-turn prompts -> prompts.json (downloads ShareGPT)
bash queue_mt.sh .      # multi-turn workload; results in ~/mt_results
python3 attain.py table --base ~/ref_results/base.json ~/ref_results/prism-r8
python3 attain.py cache ~/mt_results/prism-r8
python3 plot_fig5.py ~/ref_results fig5.png
```

`queue_mt_rest.sh`, `queue_mt_prism16.sh`, `queue_mt_elastic_rerun.sh`, `queue_static_fix*.sh` and `smoke_mt.sh` are the one-off scripts we used to finish the runs after a Spot reclaim and the fixes above. They're kept as a record.
