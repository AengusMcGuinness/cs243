# Why the hybrid cache loses to static allocation

Branch: `hybrid-diagnosis`, forked from `hybrid-kv-cache` at `8520ecd`.

This combines three analyses of the same system and checks them against each other,
the code, and the raw run data:

- **[H]** this document (`hybrid-diagnosis`)
- **[D]** Dylan, `report/analysis_issues.md` on `dylan-is-cool`
- **[F]** Aengus, `FAILURE.md` on `failures`

None of the three is taken as ground truth, including [H]. Each claim below is graded:

- **Verified:** read directly from the code or the published run data.
- **Supported:** consistent with the data, but resting on an inference that has not
  been tested.
- **Hypothesis:** plausible, with no direct evidence yet.
- **Contradicted:** the code or data says otherwise.

The goal is to find the issues worth fixing and the experiment that tests each fix.

## The result being explained

The midterm figure (`report/midterm_report.tex`) uses 18 L4 cases, Llama 3B and Qwen 3B,
a 4 GiB shared GPU KV budget, and a 6 GiB Store. Qwen warms 6 prompts of 8,192 tokens.
Llama then bursts with 16 new 8,192-token prompts at concurrency 4. The same 6 Qwen
prompts then return at concurrency 2. All requests generate 16 tokens.

| Policy | Llama burst (s) | Qwen return p95 TTFT (ms) | Return prefill recomputed |
| --- | ---: | ---: | ---: |
| Static | 22.4 | 91 | 0.2% |
| Independent | 42.8 | 3,266 | 95.2% |
| Joint | 21.6 | 2,978 | 84.4% |

Medians of three trials (`benchmarks/results/retention_20261105/l4-resume/RETENTION_SUMMARY.json`).
Each p95 comes from only six return requests per trial [F §4].

## Where Qwen's blocks went (published data, trial 1)

Catalog counters from `.../l4/raw/results/retention-l4/legacy/r1/targeted/*/burst/multi/*/hybrid_metrics_*.json`.
**Verified.**

| Qwen, during Llama's burst | Independent | Joint |
| --- | ---: | ---: |
| GPU pages taken from Qwen | 23 | 24 |
| Pages saved / partly saved / dropped | 10 / 0 / 13 | 0 / 0 / 24 |
| Blocks evicted / blocks saved | 3,010 / 1,347 | 3,138 / 0 |

| During the return phase | Independent | Joint |
| --- | ---: | ---: |
| More Qwen blocks evicted | 2,785 | 2,657 |
| More Qwen blocks saved | 2,227 | 2,592 |
| Qwen blocks restored | 390 | 446 |

In independent mode, Llama saved 6,685 of its own blocks (12.3 GB) during its burst,
and 342 more were rejected because the Store was full. At the end of the burst, the
Store held 4.37 GB of Llama and 0.79 GB of Qwen. That is 5.15 GB, its whole admission
budget (6 GiB × 4/5).

## Issue register

Ordered by how much each issue plausibly contributes to the gap and how cheap it is
to test.

| # | Issue | [H] | [D] | [F] | Evidence | Test |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | The busy model saves its own evictions | D2 | – | §5.3 (code path only) | Supported | E1 |
| 2 | Joint's recency rule drops every reclaimed Qwen page | D1 | #1 (in part) | §5.2 | Verified | E2 |
| 3 | Lending is never weighed against queueing the recipient | – | #6 (in part) | §5.1 | Verified (code) | E5 |
| 4 | The returning model has too little GPU memory and churns | D3 | #2 | – | Supported | E3 |
| 5 | Demotion is synchronous and blocks the eviction | D1, D2 | #1 | §5.4 | Verified (code) | E1, profile |
| 6 | The restore path is software-bound and serialized | D4 | #4 | §5.4 | Partly verified | profile |
| 7 | Eviction and selection ignore prefix order | audit note | #3 | §10 P0 | Hypothesis | E0 map |
| 8 | The workload gives lending little to gain | – | #6 | §3 | Verified | E6 |
| 9 | The measurement is too small, and the client is closed-loop | – | – | §4 | Verified | E4 |

### 1. The busy model saves its own evictions

**Mechanism (verified, `hybrid_cache/connector.py`, `evict()`).** Every eviction runs
through the save-or-drop path, not only cross-model reclaim commands. Without a
command, independent mode always saves. Joint mode applies the one-use rule at p = 1,
so Qwen pages are saved and Llama pages are dropped. [F §5.3] describes the same path:
"after ordinary growth is denied, local cached slots are counted before global planning".
So Llama's burst first evicts and saves its *own* cached blocks.

**Effect (supported).** In independent mode, Llama saved 12.3 GB of its own burst
blocks. Those burst prompts never return. The Store then reached its admission
budget, and 13 of Qwen's 23 reclaimed pages were dropped.
- That those 13 pages were dropped *for lack of Store space* is an inference. The
  planner drops when `store_bytes > space`, and the Store was full, but no log ties
  each drop to that branch.
- That the snapshots alone stretched the burst from about 22 s to 42.8 s is also an
  inference. Joint mode, which saves no Llama pages, takes 21.6 s, but the two modes
  differ in other ways too.

[F] says this path's "causal contribution … has not been established". That is fair:
the counters strongly suggest it, but no ablation has been run. [D] does not mention it.

**Fix.** Save only on cross-model reclaim: `retain_own_evictions`, env
`BENCH_RETAIN_OWN_EVICTIONS=0`, on this branch. The default keeps the original
behavior.

### 2. Joint's recency rule drops every reclaimed Qwen page

**Verified.** `choose()` in `core.py` saves a page only if
`p × (prefill − restore) > demote`, with `p = exp(−age/60 s)`. The published runs used
the calibrated per-model costs: `costs_are_calibrated: true` in `hybrid-config.json`,
merged per model at `connector.py:102`.

| Model | prefill − restore per page | demote per page | Saved when |
| --- | ---: | ---: | --- |
| Llama 3B | 31.7 ms | 127.0 ms | never |
| Qwen 3B | 207.2 ms | 178.0 ms | p > 0.859, i.e. age < 9.12 s |

Joint dropped all 24 reclaimed Qwen pages. [F §5.2] reaches the same 9.12 s.

[D #5] suggests the calibrated costs might not have been used. **Contradicted:** with
the 10/2/1 defaults, joint would have saved pages up to about 125 s old.

A longer horizon alone is not enough. With H = 600 s, repeated prefill fell to 28.4%,
but p95 stayed at about 2.87 s [F §5.2]. Those runs were on a different host [F §8].

One more point about the rule. `demote_ms` is a stall paid by the model that needs
the memory, at reclaim time. The saving goes to the other model, later. Comparing
them one-for-one is a policy choice and should be stated as one.

### 3. Lending is never weighed against queueing the recipient

**Verified (code), [F §5.1].** When the recipient needs memory, the controller always
reclaims from a donor. It never considers holding the recipient's requests instead.
On this trace, lending saves Llama 0.7 s (3%) and costs Qwen roughly 2.9 s of p95
[F §2], so declining to lend is probably the best decision. Without that option, no
retention tuning can beat static here. [H] missed this. [D #6] reaches part of it
through the workload argument.

### 4. The returning model has too little GPU memory and churns

**Supported.** After the burst, Qwen has about 453 MB of KV mapped
(`qwen_mapped_bytes_after_gap`). Two concurrent 8,192-token Qwen prompts need about
576 MiB (2 × 8,192 × 36 KiB). During the return, about 2,700 more Qwen blocks were
evicted in both modes. In joint mode, the 446 restored blocks come from this churn,
not from blocks kept across the burst. How much of the return latency is waiting for
memory to come back, and how much is restoring, has **not** been measured.

**Fix: the GPU floor setting** (`BENCH_MODEL_FLOOR_BYTES`, `0` in the published runs).
[D #2] proposes the same fix, with two corrections:
- **Contradicted:** [D] says the burst needs 14.68 GiB at 16-way concurrency. The burst
  is 16 requests at concurrency **4** (`skewed-llama.json`), so Llama's active KV is
  about 3.5 GiB.
- **Overstated:** [D] says a 1 GiB floor lets Qwen avoid "1.43 s restore cost". The
  1.43 s figure is the isolated 32K restore, not 8K. And the floor applies to both
  models, so 1 GiB each leaves Llama 3 GiB, below its burst. About 512 MiB is the most
  that fits.

### 5. Demotion is synchronous and blocks the eviction

**Verified (code), [D #1], [F §5.4].** `evict()` calls `collective_rpc(worker_snapshot)`,
and GPU blocks are freed only after it returns. The calibrated cost is 127–178 ms per
page. Most of that cost in independent mode comes from issue 1. Fixing issue 1 first
shows how much remains.
- [D]'s fix, write-through demotion on a separate CUDA stream, is a reasonable larger
  change. Its size (~180 lines) is unverified.
- [F §5.4] notes that most of the cost is software (packing, ownership) rather than
  copy bandwidth.

### 6. The restore path is software-bound and serialized

- **Verified (code), [D #4]:** `Tier.get()` and `Tier.get_many()` both return `None`
  when two reads are already active (`core.py`). The connector treats `None` as a
  miss, so the request recomputes. Packed restore uses `get_many`.
  - Whether the cap actually bound in the runs is **unknown**. The return runs at
    concurrency 2.
  - `None` is indistinguishable from a real miss in the counters. That is a
    measurement gap in itself.
- **Verified (code), [F §6]:** `wait_for_layer_load`, `save_kv_layer` and `wait_for_save`
  are empty. The whole restore completes before the forward pass, with no layer-wise
  overlap.
- **Contradicted:** [D #4] adds "1.50 s read/validation + 1.42 s CPU assembly + 0.14 s
  H2D = ~3 s p95". [F §5.4] notes these profile spans are inclusive and overlap, so they
  must not be added.
- **Contradicted:** [D #4] says Mooncake can switch from TCP to shared memory "with a
  config change only". Mooncake 0.3.13's transports are tcp, rdma, nvlink, cxl and
  several vendor-specific ones (`mooncake-transfer-engine/src/multi_transport.cpp`).
  None is a same-host host-DRAM shared-memory transport on this hardware.
- **[H] D4, with its scope stated:** on this host, the **stock** vLLM
  `MooncakeStoreConnector` used Qwen2.5-3B and 32 prompts of 3,000 tokens:

  | Condition | Warm TTFT p50 | Return TTFT p50 |
  | --- | ---: | ---: |
  | No Mooncake | 870 ms | 872 ms |
  | Mooncake, return loaded from the Store | 3,437 ms | 1,764 ms |

  With default limits, every return failed: TCP lane queue full at 1,024 queued
  transfers per peer, and leases expiring at 10 s. Raising
  `MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER`, `MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER`,
  `MC_TCP_ADMISSION_TIMEOUT_MS` and `--default_kv_lease_ttl` fixed the failures.
  - The hybrid connector has its own path, so these numbers are **not** its numbers.
  - Flaw in this run: the no-Mooncake condition also ran the busy-model burst.
  - [F §5.4] warns against reading TCP throughput from bytes ÷ time. This run does
    not do that; it compares end-to-end TTFT.

### 7. Eviction and selection ignore prefix order

**Hypothesis, [D #3], [F §10 P0].** Neither the page selector nor the Store replacement
(`deletion_candidate`, ordered by `touched`) knows block positions within a prefix.
A prefix hit stops at the first missing block (`connector.py`, the `break` in
`get_num_new_matched_tokens`). So a hole early in a prompt strands every later saved
block.
- **Contradicted as the explanation for joint's 84.4%** [D #3]: joint saved no Qwen
  pages during the burst, so there was nothing to fragment.
- **Plausible for independent mode,** which saved 10 of 23 pages.
- **Store replacement probably did not evict Qwen blocks** in these runs. Qwen's Store
  usage (0.79 GB) was below its 2.4 GiB floor, and `deletion_candidate` does not take
  objects from a model under its floor.

The published prefix audit ("0 contiguous Store blocks from block 0") does not show
lost prompt heads by itself. vLLM's GPU prefix hits are contiguous from block 0, and
about 5 blocks per prompt stayed on the GPU (512 GPU-hit tokens across 6 prompts in
every policy). The Store-side audit never counts those, so it is always 0.
`diagnose_prefixes.py` maps the Store side per block. A GPU-side map is still needed
[F §10].

### 8. The workload gives lending little to gain

**Verified, [D #6], [F §3].** Qwen's warm set (about 1.7 GiB) fits its static 2 GiB
share, so static never restores. 16-token outputs give the recipient little use for
extra KV. [F] argues for keeping this trace as a *regret test*, where a good controller
should decline to lend, and adding a trace where static is genuinely constrained. That
is the right framing: it ties directly to issue 3.

### 9. The measurement is too small, and the client is closed-loop

**Verified, [F §4].** Six return requests per trial make p95 essentially a maximum.
`serve_compare.py` uses a fixed thread pool and starts each request's timer inside its
worker, so queueing in the client is not counted. Fine for showing multi-second losses
against 91 ms hits. Not fine for tail-latency claims.

## Experiments

Each run is one targeted case with the campaign's settings:
`benchmarks/diagnose_case.sh MODE NAME [VAR=VALUE ...]`. Catalog snapshots
(`catalog_<phase>.sqlite`) feed `benchmarks/diagnose_prefixes.py`.

| Run | Change | Tests | Pass condition |
| --- | --- | --- | --- |
| E0 | none: independent, joint | Does this host reproduce the published counters? Where are the holes in each prompt? | Counters within the trial range; prefix map recorded |
| E1 | independent, `BENCH_RETAIN_OWN_EVICTIONS=0` | Issues 1 and 5 | Llama burst near 22 s; Qwen pages saved instead of dropped |
| E2 | joint, E1 + `BENCH_RETURN_HORIZON_S=600` | Issues 1 and 2 together | Qwen pages saved; recomputed fraction well below 28% |
| E3 | E2 + `BENCH_MODEL_FLOOR_BYTES=536870912` | Issue 4 | Return-phase Qwen evictions near 0 |
| E4 | best of E1–E3 + static, 3 trials, all requests reported | Size of the remaining gap | – |
| E5 | queue-instead-of-lend option (to build) | Issue 3 | Matches static on this trace |
| E6 | E4 with 512-token outputs, or a Qwen set larger than its static share | Issue 8 | Lending helps the recipient |

Instrumentation still needed:
- the reason for each drop (no Store space, policy rule, staging full);
- read-cap rejections in `Tier.get_many`, counted separately from real misses;
- a GPU-side block map at the start of the return.

## Results (L4 `g6.2xlarge`, one trial each)

Each Qwen return row is six requests, so p95 is close to the maximum.

| Run | Changes | Llama burst (s) | Qwen return p50 / p95 (ms) | Recomputed | Qwen pages taken / saved / dropped | Llama own blocks saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| static | – | 22.3 | 73 / 93 | 0.2% | 0 / 0 / 0 | 0 |
| E0 independent | – | 43.9 | 1,796 / 3,148 | 97.6% | 24 / 10 / 14 | 12.3 GB |
| E0 joint | – | 21.7 | 1,818 / 2,973 | 84.4% | 24 / 0 / 24 | 0 |
| E1 independent | own evictions not saved | 22.7 | 1,467 / 1,795 | 83.4% | 18 / 18 / 0 | 0 |
| E2 joint | own evictions not saved, H = 600 s | 22.8 | 1,452 / 1,996 | 94.9% | 18 / 18 / 0 | 0 |
| E5 joint | lend bound (g = 1) | 23.0 | 99 / 143 | 0.2% | 0 / 0 / 0 | 0 |
| E5 joint | lend bound, own evictions not saved | 22.9 | 91 / 116 | 0.2% | 0 / 0 / 0 | 0 |
| E5 joint | lend bound, own evictions not saved, H = 600 s | 22.9 | 94 / 118 | 0.2% | 0 / 0 / 0 | 0 |

**E0 reproduces the published runs.** Burst 43.9 vs 42.8 s and 21.7 vs 21.6 s; p95
3,148 vs 3,266 ms and 2,973 vs 2,978 ms; recomputed 97.6% vs 95.2% and 84.4% vs 84.4%.
The Qwen page counters match as well.

**Issue 3 (lend or queue).** With the bound, the controller declined 77 of Llama's
requests for Qwen's pages. Llama waited for its own memory, and Qwen kept its cache.
- Return p95 fell from 2,973 ms to 116–143 ms, against static's 93 ms.
- Llama's burst took 22.9–23.0 s, against static's 22.3 s and joint's 21.7 s.

On this trace, the bound reproduces static allocation, which [F §3] argues is the
right answer here. It does **not** yet show that the bound lends when lending is
profitable. That needs a trace where the donor's pages are cold, or where the
recipient needs the memory (issue 8).

**Issue 1 (own evictions).** Confirmed by ablation. With own evictions not saved,
Llama's independent-mode burst fell from 43.9 s to 22.7 s. All 18 Qwen pages taken
were saved, against 10 of 24 before. So the earlier drops were from lack of Store
space.

**Retention still fails after issues 1 and 2 are fixed** (E1, E2): 83–95% of the
return is still recomputed. The per-block map (`diagnose_prefixes.py`, catalog at the
end of the burst) shows why:

| Warm prompt | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blocks stored, of 511 (E1) | 478 | 479 | 447 | 256 | 0 | 0 |
| First stored block | 32 | 32 | 32 | 254 | – | – |

### 10. New: the first 32 blocks of every warm prompt never reach the Store

**Verified (E0 and E1 catalogs).** Every warm prompt is missing blocks 0–31, its first
512 tokens, in the Store, at the end of both the warm phase and the burst. Since a
prefix hit must start at block 0, every later stored block is stranded. This, not
the tail of the prompt, is why retention fails once issues 1 and 2 are fixed.

**Cause of the shared heads (verified).** `serve_compare.py` builds every "unique"
prompt as `"Unique benchmark request {i:05d}. " * 8 + corpus`. The moderate phase sends
32 such prompts of 512 tokens just before the warm phase. Warm prompts i = 0–5 therefore
begin with exactly the 31 full blocks of moderate prompts 0–5. Those head blocks are
computed in the moderate phase, and the warm phase hits them in the GPU cache.

**Not yet known:** why those head blocks are neither saved nor kept on the GPU. Only
512 return tokens are GPU hits, about one prompt's head.

**Next:** trace those head blocks through reclaim (which page held them, and whether
that page was taken, saved, dropped or kept). Then check whether the workload's
shared heads are intended. Either way, the system should keep a prefix's head when it
keeps its tail.

## Status

- All runs above completed on the L4 (`g6.2xlarge`, us-east-1b).
- Issue 1 option: implemented and tested (E1).
- Issue 3 option: implemented, unit-tested, and benchmarked (E5).
- Issue 4 floor: not yet tried.
- Issue 10: under investigation.

## Overnight results: whole-workload wait (3 runs per configuration)

The earlier tables used Llama's burst time and Qwen's return p95. Burst time hides
how long Llama's users wait. The time to first token of each request does not. Below
are medians of three runs: the mean time to first token per model, and the mean over
all 22 requests (16 Llama burst, 6 Qwen return). Workloads are ordered by burst
intensity: W1 is 4 concurrent / 16 output tokens, W2 is 6 / 128 (run names `w3-*`),
and W3 is 8 / 256 (run names `w2-*`).

| Workload | Configuration | Llama mean (s) | Qwen mean (s) | Qwen ≤ 1 s | All requests (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| W1 | fixed split | 3.90 | 0.08 | 6/6 | 2.85 |
| W1 | lend, drop cache | 2.65 | 2.00 | 0/6 | 2.47 |
| W1 | lend, save cache (g = 4) | 4.11 | 0.98 | 4/6 | 3.22 |
| W1 | decline (g = 1) | 4.11 | 0.09 | 6/6 | 3.01 |
| W2 | fixed split | 12.59 | 0.08 | 6/6 | 9.18 |
| W2 | lend, drop cache | 6.67 | 2.03 | 0/6 | 5.37 |
| W2 | lend, save cache (g = 4) | 8.27 | 0.93 | 4/6 | 6.28 |
| W3 | fixed split | 27.02 | 0.08 | 6/6 | 19.67 |
| W3 | lend, drop cache | 15.45 | 2.00 | 0/6 | 11.78 |
| W3 | lend, save cache (g = 4) | 17.71 | 0.95 | 4/6 | 13.14 |
| W3 | decline (g = 1) | 31.89 | 0.09 | 6/6 | 23.22 |

"Lend, drop cache" is the same system with saving disabled (`BENCH_RETURN_HORIZON_S=1`).

- **Lending beats the fixed split on every workload** by the all-request mean: 13%,
  42% and 40% with the cache dropped. This includes W1, where burst time had suggested
  lending gives Llama nothing: Llama's median time to first token falls from 4.1 s to
  1.9 s.
- **Saving the cache halves Qwen's wait** (2.0 s to about 0.95 s), and 4 of 6 returns
  meet 1 s instead of 0. It adds 1.5–2.3 s to Llama's mean, because the copy to CPU
  completes before Llama gets the memory. Net, the all-request mean rises 11–30%. It
  breaks even only if a second of Qwen's wait is weighted 3.8–5.7× a second of Llama's.
- **Declining (g = 1) costs Llama more than the fixed split does.** Nothing guarantees
  Llama a share of its own, so declining is worse on average than both the fixed split
  and lending.
- **No single g is right for every workload,** and by the all-request mean, lending was
  the better choice on all three.

Next steps in priority order: save asynchronously, or before the memory is needed;
guarantee a minimum share; base the gain estimate on the borrower's actual queueing;
make reloads faster.

## Fair baselines: fixed-split sweep and a larger Qwen cache

Llama needs 112 KiB of KV per token and Qwen 36 KiB. An even 2/2 GiB split gives Llama
18,720 tokens, room for two of its 8K requests, while Qwen's six warm prompts (49,152
tokens) fit in its 58,240. The even split is therefore an arbitrary baseline. We swept
Llama's share (2, 2.25, 2.5, 3 GiB of 4). A 1 GiB Llama share cannot start: one
maximum-length request needs about 1.75 GiB. We also added a workload where Qwen caches
12 prompts (3.4 GiB), more than any split gives it (`big-*` runs, medium burst).

Mean time to first token over all requests (s). Elastic rows are medians of three runs.

| Configuration | Light | Medium | Heavy | Big Qwen cache |
| --- | ---: | ---: | ---: | ---: |
| Fixed 2/2 GiB | 2.85 | 9.18 | 19.67 | 7.80 |
| Fixed 2.25/1.75 GiB | 2.8 | 9.2 | 19.9 | – |
| Fixed 2.5/1.5 GiB | 3.1 | 9.5 | 20.2 | – |
| **Fixed 3/1 GiB (best)** | **2.47** | **6.66** | **14.12** | **5.55** |
| Lend, drop cache | 2.47 | 5.37 | 11.78 | 4.8 |
| Lend, save cache (g = 4) | 3.22 | 6.28 | 13.14 | 5.7 |
| Decline (g = 1) | 3.01 | – | 23.22 | did not finish |

- **Elastic memory beats the best fixed split** by 19%, 17% and 14% on the medium, heavy
  and big-cache workloads, and ties on the light burst. Most of the gain over 2/2 comes
  from choosing a better split.
- **Saving the cache helps Qwen's users most when its cache is larger than any split.**
  In the big-cache workload, Qwen's mean wait is 0.64 s with 10 of 12 requests within
  1 s. The best split gives 1.29 s with 0 of 12, and lend-and-drop about 2.0 s with 0 of
  12. Saving still costs Llama about 2.5 s of mean wait, so the all-request mean
  (5.7 s) is close to the best split (5.55 s).
- **Declining can starve the borrower.** In `big-decline-t1`, Qwen held about 3.4 GiB
  and Llama could not fit one request, so the burst did not finish (the runner
  reported `BENCHMARK_FAILED` after about 540 s). A guaranteed minimum share is needed
  before declining is safe.

## Alternating bursts (2026-11-07)

Workload (`BENCH_WORKLOAD=alternating`, `benchmarks/queue_alternating.sh`): two cycles of
(a) Llama burst of 16 x 8K-token prompts, 6 at a time, 128 output tokens, while Qwen
serves a light stream (1 at a time, 1K-token prompts, 32 output tokens, 0.5 s gap), then
(b) Qwen burst of 16 x 16K-token prompts while Llama serves the light stream. Every
phase uses its own prompt tag, so nothing repeats; the light stream runs exactly as
long as the burst (`serve_compare.py --stop-file`). Each burst alone wants more than
half of the 4 GiB pool (Llama ~5 GiB, Qwen ~3.4 GiB). Elastic runs use lend-and-drop
(`joint`, `retain_own_evictions=0`, `global_first`, horizon 1 s).

| Config | Llama burst TTFT | Qwen burst TTFT | Burst avg | All-request avg | Llama / Qwen burst time | Light TTFT (Llama / Qwen) |
|---|---|---|---|---|---|---|
| Llama 3 / Qwen 1 GiB | 14.90 s | 49.56 s | 32.23 s | 7.88 s | 176 / 366 s | 0.28 / 0.26 s |
| Llama 2.5 / Qwen 1.5 GiB | 21.98 s | 31.07 s | 26.52 s | 7.24 s | 202 / 264 s | 0.28 / 0.26 s |
| 50/50 (best fixed) | 21.70 s | 23.17 s | 22.43 s | 6.44 s | 200 / 240 s | 0.28 / 0.25 s |
| Elastic lending (median of 3) | 11.42 s | 10.78 s | 11.09 s | 3.79 s | 160 / 218 s | 0.42 / 0.29 s |

Llama 1.5 / Qwen 2.5 GiB failed to start: one full-length (16,416-token) Llama request
needs 1.75 GiB. Lending halves burst waits against the best fixed split; the cost is a
slightly slower light stream (memory has to be handed back first).

Note: the server for this run had no Hugging Face login, so Llama weights came from the
ungated mirror `unsloth/Llama-3.2-3B-Instruct`. Its config files differ, so its
fingerprint differs; `benchmarks/calibration/l4-3b-8k.json` has an alias entry that
copies the measured Llama costs (marked `alias_of`). Raw runs:
`~/cs243-runs/2026-11-07-alternating/` (not in git); summary:
`benchmarks/results/diagnosis_l4/alternating.json`.
