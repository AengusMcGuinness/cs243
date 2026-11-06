# Why the hybrid cache loses to static allocation

Branch: `hybrid-diagnosis`, forked from `hybrid-kv-cache` at `8520ecd`.

## The result being explained

In the midterm figure (`report/midterm_report.tex`, 18 L4 cases), static allocation
returns Qwen's prompts with a p95 time to first token of 91 ms. Both hybrid policies
take about 3 s:

| Policy | Llama burst (s) | Qwen return p95 TTFT (ms) | Return prefill recomputed |
| --- | ---: | ---: | ---: |
| Static | 22.4 | 91 | 0.2% |
| Independent | 42.8 | 3,266 | 95.2% |
| Joint | 21.6 | 2,978 | 84.4% |

The point of the hybrid system is to keep Qwen's prefixes in the Mooncake Store
while Llama borrows Qwen's GPU memory, so Qwen's returning prompts load instead of
recomputing. In these runs that almost never happened: 84–95% of the returning
prompt tokens were recomputed.

The workload: Qwen warms 6 prompts of 8,192 tokens. Llama then bursts with 16 new
8,192-token prompts. The same 6 Qwen prompts then return. Both models share a 4 GiB
GPU KV budget and a 6 GiB Store.

## Where Qwen's blocks went

The catalog keeps counters for each model. Trial 1 of the legacy cohort
(`benchmarks/results/retention_20261105/l4/raw/results/retention-l4/legacy/r1/targeted/*/burst/multi/*/hybrid_metrics_*.json`):

| Qwen, during Llama's burst | Independent | Joint |
| --- | ---: | ---: |
| GPU pages taken from Qwen | 23 | 24 |
| Pages saved to the Store | 10 | 0 |
| Pages dropped | 13 | 24 |
| Blocks evicted / blocks saved | 3,010 / 1,347 | 3,138 / 0 |

| During the return phase | Independent | Joint |
| --- | ---: | ---: |
| More Qwen blocks evicted | 2,785 | 2,657 |
| Qwen blocks restored | 390 | 446 |

Llama, during its own burst in independent mode: 6,685 blocks (12.3 GB) saved to the
Store, and 342 rejected because the Store was full.

## Findings

### D1. Joint's rule drops every page taken from Qwen

`hybrid_cache/core.py`, `choose()`, saves a page only if

    p × (prefill_ms − restore_ms) > demote_ms,   p = exp(−age / 60 s)

The L4 calibration (`benchmarks/calibration/l4-3b-8k.json`) gives, per page:

| Model | prefill − restore | demote | Saved when |
| --- | ---: | ---: | --- |
| Llama 3B | 68.9 − 37.2 = 31.7 ms | 127.0 ms | never, even at p = 1 |
| Qwen 3B | 258.6 − 51.4 = 207.2 ms | 178.0 ms | p > 0.86, i.e. the page is under 9 s old |

Qwen's warm pages are older than 9 s when Llama's burst forces the reclaim, so joint
drops all of them. This is the rule working as written, not a coding error. Two
things about it are questionable:

- `p = exp(−age/60)` predicts that an idle model's prefixes are unlikely to be
  reused. In this trace every one of them returns. The 600 s horizon variant
  already tested a longer horizon. It cut repeated prefill to 28.4%, but the p95
  stayed at about 2.87 s, so D1 is not the only problem.
- `demote_ms` is a stall paid by the model that needs the memory, at reclaim time.
  The benefit is paid back later, to a different model. Comparing them one-for-one
  is a policy choice that should be stated, not a neutral cost.

### D2. The busy model saves its own evictions and fills the Store

`hybrid_cache/connector.py`, `evict()`, runs for every eviction, not only for
cross-model reclaim commands. When Llama evicts its own blocks under its own load,
independent mode saves them too. Those blocks belong to unique burst prompts that
never come back.

Effects in independent mode:

- 12.3 GB of Llama blocks were written into a 6 GiB Store during the burst.
- The planner then had no Store space for Qwen: 13 of Qwen's 23 reclaimed pages
  were dropped.
- The synchronous snapshots slowed Llama's burst from about 22 s to 42.8 s.

Joint mode avoids this only by accident: its rule never saves Llama pages (D1).

This is the most damaging problem. It accounts for independent mode's slow burst and
for most of its missing Qwen blocks.

**Fix:** save only on cross-model reclaim. Implemented on this branch as the
option `retain_own_evictions` (env `BENCH_RETAIN_OWN_EVICTIONS=0`). The default is
`1`, which keeps the original behavior.

### D3. Qwen returns into too little GPU memory and evicts its own blocks

After the burst, Qwen has about 450 MB of GPU KV mapped. Two concurrent
8,192-token Qwen prompts need about 576 MiB (16,384 tokens × 36 KiB). The returning
prompts must reclaim memory back from Llama while restoring, and they evict each
other's blocks: about 2,700 more Qwen evictions during the return, in both modes. In
joint mode, the 446 restored blocks come from this churn, not from blocks kept across
the burst.

**Not yet verified:** how much of the return latency is waiting for memory to come back
from Llama, and how much is restore time.

**Fix to test:** the GPU floor that already exists (`BENCH_MODEL_FLOOR_BYTES`, `0` in
the original runs). With a 4 GiB budget, Llama's burst needs about 3.5 GiB, so the
floor can only be about 512 MiB per model. The budget is tight for this trace, which
is itself worth reporting.

### D4. The Mooncake transfer path is slow and fails at its default limits

Measured separately on this host. This was a stock vLLM `MooncakeStoreConnector`, not
the hybrid connector: Qwen2.5-3B, 32 prompts of 3,000 tokens, Mooncake 0.3.13.post1
over local TCP.

| Condition | Warm TTFT p50 | Return TTFT p50 |
| --- | ---: | ---: |
| No Mooncake (recompute) | 870 ms | 872 ms |
| Mooncake, return loaded from the Store (99.7% of tokens) | 3,437 ms | 1,764 ms |

- With Mooncake's default limits, every returning request failed. The TCP lane queue
  filled ("queue-full rejection", 1,024 transfers per peer by default), and leases
  expired before reads finished (10 s default). Raising
  `MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER` and `MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER`
  to 65535, `MC_TCP_ADMISSION_TIMEOUT_MS` to 30000, and the master's
  `--default_kv_lease_ttl` to 60000 removed the failures.
- Even then, a Store hit was about 2× slower than recomputing at 3,000 tokens, and
  saving made the first pass about 4× slower.
- The hybrid connector uses its own packed restore path, so these numbers are not
  its numbers. They do bound what Mooncake over local TCP gives. The hybrid report's
  own isolated test shows a Store win only at about 32K tokens (1.43 s restore vs
  6.62 s recompute).

### Not a cause: the "0 contiguous blocks" audit

The prefix audit reports 0 Store blocks contiguous from block 0 for every prompt.
This does not by itself mean the start of each prefix was lost. About 5 blocks per
prompt stayed on the GPU (512 GPU-hit tokens across 6 prompts in every policy), and
those blocks are not in the Store, so a Store-only count from block 0 is always 0.
The per-block maps below check this directly.

## Cross-reference with `dylan-is-cool` (`report/analysis_issues.md`)

| Dylan's issue | Here | Agreement |
| --- | --- | --- |
| 1. Synchronous demotion on the engine thread | D1, D2 | **Agree.** The snapshot stalls the reclaim. It hurts most because of D2: Llama snapshots 12.3 GB of its own blocks during its burst. Write-through demotion is a good larger fix. Saving only on cross-model reclaim (D2) is a one-line first step that removes most of those snapshots. |
| 2. No GPU floor | D3 | **Agree on the setting, not on the sizing.** The burst runs at concurrency **4**, not 16 (`skewed-llama.json`: 16 requests, `concurrency: 4`). Llama's active KV is therefore about 3.5 GiB (4 × 8,192 × 112 KiB), not 14.68 GiB, so a floor does apply to this workload. The floor applies to every model, so 1 GiB each would leave Llama 3 GiB, less than its burst needs. About 512 MiB is the most that fits. |
| 3. Prefix-unaware victim selection | D2, audit note | **Partly.** It explains holes in independent mode's prefixes. It does not explain joint's 84.4%: joint saved **no** Qwen pages during the burst (24 of 24 dropped), so there were no saved blocks to fragment. The audit's "0 contiguous blocks from block 0" is not evidence by itself, because blocks still on the GPU are not counted. |
| 4. Restore path slow and serialized | D4 | **Agree that it is slow,** with two corrections. The `_reads >= 2` cap is real (`core.py:368`), but it is in `Tier.get()`. Check whether the packed restore path uses it before changing it. Mooncake 0.3.13 has no same-host shared-memory transport for host DRAM. The transports are tcp, rdma, nvlink, cxl and some vendor-specific ones (`multi_transport.cpp`), so "switch to shared memory" is not a config change on this hardware. |
| 5. Calibrated costs may not be used | D1 | **Not the case.** The published runs have `costs_are_calibrated: true` and per-model `model_costs` in `hybrid-config.json`, and the connector merges them per model at startup (`connector.py:102`). Joint dropping all 24 Qwen pages matches the calibrated numbers, not the 10/2/1 defaults. With the defaults, it would have saved pages up to 125 s old. |
| 6. Workload asymmetry | — | **Agree.** Qwen's warm set fits its static 2 GiB share, so static never pays a restore, and 16-token outputs give lending little to gain. A fair comparison needs a trace where static also runs out of memory. |

## Cross-reference with `failures` (`FAILURE.md`, Aengus's review of `cb747d9`)

| `FAILURE.md` | Here | Agreement |
| --- | --- | --- |
| §5.2 The recency rule passes the Qwen threshold only for pages under 9.12 s old, so joint discards what the trace later requests | D1 | **Same finding, same numbers.** Both note that the 600 s horizon cut repeated prefill to 28.4% but left p95 near 2.87 s, so D1 is not the whole explanation. |
| §5.3 Local evictions bypass the global plan and use a one-use cost comparison. "Their causal contribution … has not been established." | D2 | **Same code path.** The catalog counters give strong evidence of its effect in independent mode: 12.3 GB of Llama's own blocks saved, 342 Llama Store rejections, 13 of Qwen's 23 reclaimed pages dropped, and the burst 42.8 s instead of about 22 s. That 13 pages were dropped *for lack of Store space* is still an inference, and E1 tests it directly. |
| §5.4 Restore and demotion are expensive in software (read/validation, pinned assembly, D2H snapshot), not at the hardware limit. Do not blame raw TCP from bytes ÷ time. | D4 | **Agree.** D4's Mooncake numbers come from the **stock** vLLM `MooncakeStoreConnector`, not the hybrid connector. They describe Mooncake over local TCP in general, not the hybrid path's own costs. The default-limit failures (queue-full, expired leases) are a separate, concrete problem with that path. |
| §3 The workload makes lending optional and cache loss obvious; keep it as a regret test | — | **Agree,** as does Dylan's issue 6. |
| §5.1 The controller never asks whether lending is worth doing. It always reclaims and never queues the recipient instead. | — | **Not covered here, and important.** Even with D1–D3 fixed, the best achievable result on this trace may be not lending. A "queue instead of reclaim" option is needed before the policy can win. |
| §4 Return p95 comes from six requests per trial | — | **Agree.** Report every request and the trial range, not only p95. |
| §10 P0: record GPU and Store block identities together | audit note | `diagnose_prefixes.py` covers the Store side only. A GPU-side block map is still needed to say exactly where each returning prompt's prefix breaks. |

**In `FAILURE.md` but not here:** the controller doesn't model the recipient's benefit
(§5.1), the open-loop vs closed-loop client issue (§4), host changes between cohorts
(§8), and the trace-replay caveats (§9).

**Here but not in `FAILURE.md`:** the return-phase churn (D3: about 2,700 more Qwen
evictions while its prompts return), and the Mooncake default-limit failures (D4).

`FAILURE.md` also mentions an unmerged `optimize-representative-workloads` branch
(reusable slabs, batched metadata, faster assembly). It is not reviewed here.

**Not in Dylan's list:** D2, Llama saving its own evictions. It accounts for 12.3 GB of
Store writes, 13 of Qwen's 23 dropped pages, and the burst slowing from about 22 s to
42.8 s.

## Experiments

Each run is one targeted burst case with the campaign's settings, launched with
`benchmarks/diagnose_case.sh MODE NAME [VAR=VALUE ...]`. It saves catalog snapshots
(`catalog_<phase>.sqlite`) for `benchmarks/diagnose_prefixes.py`, which prints which
blocks of each warm prompt are in the Store just before the return.

| Run | Settings | Question |
| --- | --- | --- |
| E0 | independent, joint (original settings) | Does this host reproduce the published numbers? Where are the holes in each prompt? |
| E1 | independent, `BENCH_RETAIN_OWN_EVICTIONS=0` | Does fixing D2 restore Llama's burst time and keep Qwen's pages? |
| E2 | joint, `BENCH_RETAIN_OWN_EVICTIONS=0`, `BENCH_RETURN_HORIZON_S=600` | D1 + D2 together |
| E3 | E2 + `BENCH_MODEL_FLOOR_BYTES=536870912` | Does a GPU floor for the returning model remove the return-phase churn (D3)? |
| E4 | the best variant + static baseline, 3 trials | Midterm figure |

For each run, report Qwen return TTFT (p50, p95), the fraction of return tokens
recomputed, Llama's burst time, the counters above, and the prefix map.

## Status

- E0 is running on the L4 (`g6.2xlarge`, us-east-1b).
- The D2 option is implemented but untested.
- The D3 floor is an existing setting, not yet tried with this trace.
- The D1 and D3 explanations come from the published counters and the code, not
  from new measurements.
