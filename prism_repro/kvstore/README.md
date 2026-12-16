# Mooncake-backed KV retention in Prism

This adds our CPU offloading of KV cache to the authors' Prism code, with Mooncake Store as the CPU tier. It's evaluated on the multi-turn workload from `../ref` (8 models, 2× L4, prefix caching on).

Runs were on a g6.12xlarge (4× L4), 2026-11-18. Raw results are in `~/cs243-runs/2026-11-18-prism-kvstore`. The tables are in `results/`.

## What it does

Prism discards a model's radix-cached prefixes in two places:

- **On deactivation.** Idle eviction and migration release the model's whole KV pool.
- **On radix eviction.** When an allocation fails, the model's least-recently-used cached leaves are freed.

`kv_store.py` saves those prefixes to a CPU store at that moment. It restores them when a later request misses on the GPU, just before the scheduler matches prefixes. The restored blocks become ordinary radix-cache entries.

| Piece | Where |
|---|---|
| Unit of storage | 64-token chunks at absolute positions. A chunk's key hashes the run, the model and every token up to the chunk's end, so a chunk can only match the exact prefix it was computed for. The value is the chunk's K and V for every layer. |
| Save on eviction | `RadixCache.evict` is wrapped. Evicted leaves' full chunks are copied out before their slots are freed. |
| Save on deactivation | `Scheduler.handle_deactivate_request`, before the KV pool is released. The whole tree is saved, most recently used first, within a 5 s budget. |
| Restore | `Scheduler.get_new_batch_prefill`, before `calc_priority`. A waiting request's longest run of stored chunks beyond its GPU match is allocated, copied in and inserted into the tree. |
| Stores | `mooncake`: Mooncake Store over TCP. Every worker process is a client of one `mooncake_master` and contributes 4 GiB of CPU memory to a pool shared by all workers on all GPUs. `local`: an LRU dict inside the worker process, as in our earlier CPU-offloading prototype. |
| Async save (`PRISM_KV_ASYNC=1`) | The scheduler thread only copies GPU to pinned CPU memory. A background thread checks which chunks the store already has and puts the rest. |

`patch_kvstore.py` installs this into the Prism fork (SGLang 0.3.4.post2). It adds three hooks to `scheduler.py` and an optional idle-threshold knob (`PRISM_IDLE_S`).

Mooncake's own SGLang integration only exists in newer SGLang versions (v0.4.5+), so this calls Mooncake's Python API directly.

## Correctness

- **Unit test** (`test_kv_store.py`). It runs against the fork's real `RadixCache`, with both stores and both save modes. Every restored token's K and V equals what was computed for that prefix (0 mismatches), and nothing matches across models.
- **End-to-end smoke test** (`smoke_kv.sh`, `results/smoke_*.txt`). Three prompts are served, then the model is deactivated through Prism and reactivated.
  - Prism brought the model back in a different worker process (worker 0, then worker 2).
  - With Mooncake, the repeated prompts hit 384, 1,344 and 3,072 cached tokens. Greedy output was identical.
  - With the local store, they hit 0, because the new process's store is empty. Without a store they also hit 0.

## Results

### Restore vs. recompute

Prism's activate and deactivate path, Qwen2.5-1.5B, one L4. Each prompt is deactivated, reactivated in another worker and then repeated (`results/restore_sweep.txt`, 3 repeats each):

| Prompt tokens | Recompute | GPU hit | Restore from Mooncake | Restore speed-up |
|---|---|---|---|---|
| 607 | 67 ms | 31 ms | 37 ms | 1.8× |
| 1,219 | 81 ms | 29 ms | 38 ms | 2.2× |
| 2,448 | 165 ms | 32 ms | 51 ms | 3.2× |
| 4,892 | 343 ms | 33 ms | 87 ms | 4.0× |
| 9,784 | 743 ms | 42 ms | 146 ms | 5.1× |
| 19,560 | 1,777 ms | 66 ms | 555 ms | 3.2× (16,384 restored, capped per step) |

When the whole prompt is restored (up to about 10,000 tokens), latency is about 30 ms plus 0.012 ms per token. In the longest case, the time also includes prefilling the 3,000 unrestored tokens. Restoring beats recomputing at every length we measured, even across processes over loopback TCP.

### End-to-end (multi-turn trace, 10 min)

TTFT attainment is at 5× solo P95; mean (range) over valid runs (`results/aggregate.txt`):

| Load | Variant | Valid runs | TTFT attainment | P95 TTFT | Prompt tokens cached |
|---|---|---|---|---|---|
| 4× | no store | 2 | 0.963 (0.957–0.969) | 0.23 s | 43% |
| 4× | Mooncake, async save | 2 | 0.971 (0.969–0.973) | 0.22 s | 45% |
| 4× | Mooncake, sync save | 1 | 0.965 | 0.24 s | 45% |
| 4× | local store | 1 | 0.941 | 0.32 s | 42% |
| 8× | no store | 3 | 0.684 (0.658–0.725) | 3.09 s | 34% |
| 8× | Mooncake, async save | 2 | 0.703 (0.691–0.714) | 1.44 s | 46% |
| 8× | Mooncake, sync save | 2 | 0.650 (0.631–0.669) | 2.03 s | 46% |
| 8× | Mooncake, save on deactivation only | 2 | 0.664 (0.653–0.675) | 2.38 s | 33% |
| 8× | local store | 1 | 0.691 | 1.37 s | 43% |

**What the results show:**

- **The cache gain is large and consistent.** At 8×, Mooncake raises the share of prompt tokens served from cache from 34% to 46%. That's about 355,000 restored tokens per run, almost all for the two busy 1.5B models (`model_1`, `model_4`).
- **SLO attainment barely moves.** Async Mooncake is about 0.02 ahead of no store at 8× and 0.01 ahead at 4×, but no-store runs alone spread by 0.07. It does cut tail latency at 8×: P95 TTFT is 1.4 s against 3.1 s.
- **A synchronous save costs more than it gains.** Each eviction blocked the busy model's scheduler thread for about 11 ms while chunks went to Mooncake, about 20 s per busy model per run. That put 8× attainment below no store. Moving the put to a background thread cut scheduler-thread save time from 43 s to 14 s per run, and turned the loss into a small gain.
- **All of the gain comes from evictions, none from deactivations, on this trace.** With saving restricted to deactivations, nothing was ever restored, and caching stayed at no store's 33%. The trace gives deactivation retention nothing to do:
  - Models that Prism deactivates early have been idle since the start, so there's nothing to save.
  - Models deactivated later (after 50 s idle) don't come back within the 10-minute trace.

  The mechanism works (see the smoke test). It needs a workload where evicted models return.
- **A process-local store mostly misses.** Prism reactivates a model on whichever worker is free, usually another process. It still helps a busy model's own evictions while that model stays in one worker, and caching rose to 43%. A shared store is what makes deactivation retention possible at all.

### Invalid runs

9 of 25 runs are excluded. All of them failed in Prism's activation path, with no store code in the traceback:

- Either the activating worker waits indefinitely for GPU memory (1.12 GB free against a 1.54 GB reserve),
- or kvcached's page allocation (`cuMemCreate`) or the weight load runs out of GPU memory.

Either way, the model's queued requests never finish. The runs end either `DEGRADED` (under 99% of requests succeeded) or hung, and the hung ones were stopped as `BENCH_FAILED`.

| Variant | Failed runs |
|---|---|
| no store | 1 of 6 |
| Mooncake, async save | 1 of 5 |
| local store | 3 of 5 |
| Mooncake, sync save | 0 of 3 |
| deactivation only | 0 of 2 |
| idle threshold 20 s (any store) | 4 of 4 |

With the idle threshold at 20 s, Prism activates models two to three times as often (26–31 controller actions per run instead of 9–16). On L4s that broke every run, so we have no results at that setting.

This is the memory-accounting gap documented in `../ref/README.md`: Prism's budget doesn't include per-process prefill activations. Many more requests also stall behind such an activation without failing. `stalled` in `results/runs.tsv` counts requests with TTFT > 20 s; it ranges from 0 to 232 per run, and stalls appear with every variant.

## Round 2: making room for activations, and parallel restores

The runs above lost requests in two ways: Prism activations that crashed or stalled for lack of GPU memory, and restores sitting on the scheduler thread. Round 2 addresses both, following the Mooncake paper's idea of using the KV store to free GPU memory and moving reads off the critical path. All changes are opt-in. They were evaluated on 2026-11-18, in 21 more runs on a second g6.12xlarge (rounds 4–7 in `results/queue_round2.log`).

### What changed

Four of the changes are fixes to the authors' memory handling; the last two are new.

| Change | Problem it fixes | Setting |
|---|---|---|
| Count the weights in the activation check | In worker-pool mode Prism leaves `model_gpu_mem_usage` at 0, so an activation waits only for the 1.54 GB reserve and then loads 1–3 GB of weights into unchecked memory. | `PRISM_ACT_MEM_FIX=1` |
| Load weights directly | Prism stages each weight slice on another "broker" GPU, a design meant for NVLink. L4s have no NVLink, and the staging ran GPU 1 out of memory while a model was loading onto GPU 0. Direct copies take the same time: 0.13 s for 0.5B, 0.30–0.40 s for 1.5B. | `PRISM_DIRECT_LOAD=1` |
| Per-GPU activation lock | Three activations passed the memory check in the same second, then together ran the GPU out of memory. The requirement now also counts the pages kvcached maps right after an activation. | part of `PRISM_ACT_MEM_FIX=1` |
| Retry instead of exiting on KV allocation failure | When a batch can't get KV slots, SGLang retries for about 0.2 s and then `exit(1)`s the worker. Prism never restarts it, so its queued requests wait forever. | part of `PRISM_VALVE=1` |
| Memory valve | A waiting activation or allocation posts its shortfall in `/dev/shm`. The other models on that GPU evict cached prefixes (saved to Mooncake first when the store is on), unmap free kvcached pages and empty torch's cache. | `PRISM_VALVE=1` (`mem_valve.py`) |
| Parallel restores | A waiting request's chunks are read from Mooncake by background threads. Before admitting it, the scheduler waits for the reads of every waiting request. | `PRISM_KV_PREFETCH=1` |

Prefetching gets no head start: requests reach the engine immediately before they're scheduled, because they queue in Prism's GPU scheduler. Only 1 of about 4,200 reads finished early. What helps is reading many requests' chunks at once instead of one after another, which cut restore time from 12.5 s to 10 s per run.

An earlier version waited only for the first 4 requests' reads. Requests scheduled before their read finished lost their restore: 1,384 of 4,136 reads were discarded.

### Results

With every change on, none of the 10 runs failed, including 6 of 6 at a 20 s idle threshold. With the authors' code, 9 of 25 runs failed, and 4 of 4 at 20 s. The final runs had no CUDA out-of-memory errors. The retry rescued one run (`drop-idle20-r8-V2`). The lock made 6–8 activations wait per run, and the valve fired up to 35 times per run.

The intermediate rounds show what each fix was for:

- **Round 4** (weight fix and valve, broker loading): the drop run at 8× failed on the broker GPU.
- **Round 5** (+ direct load): the drop run at 20 s failed when three activations passed the check together.
- **Round 6** (+ lock): the drop run at 20 s failed with "Prefill out of memory". The offload runs at 20 s survived every round from round 5 on.

TTFT attainment at 8×, mean (range) over valid runs (`results/aggregate_all.txt`):

| Variant | Valid runs | TTFT attainment | P95 TTFT | Cached |
|---|---|---|---|---|
| Authors' Prism, no store | 3 | 0.684 (0.658–0.725) | 3.09 s | 34% |
| Fixes + valve, no store (valve drops prefixes; rounds 5 and 7) | 3 | 0.651 (0.646–0.659) | 3.6 s | 33% |
| Fixes + valve + Mooncake async (rounds 5 and 7) | 3 | 0.695 (0.690–0.698) | 2.5–5.7 s | 46% |
| **Fixes + valve + Mooncake async + parallel restores (rounds 5 and 7)** | 4 | **0.728 (0.700–0.754)** | **0.65–1.23 s** | 46% |

**What these numbers show:**

- **The full stack is the best configuration measured.** With Mooncake and parallel restores on top of the fixes, every run scored at least 0.700 and the mean was 0.728. That's 0.044 above the authors' code, and P95 TTFT drops from 3.1 s to under 1.3 s. The ranges still overlap (the authors' best run was 0.725), so this is suggestive, not conclusive.
- **The fixes alone don't raise attainment.** Without a store, they score slightly lower than the authors' code. Activations now wait for real room instead of loading early, and the valve throws cached prefixes away. Their value is that runs no longer fail. The SLO gain comes from keeping the prefixes in Mooncake and restoring them in parallel.
- **At a 20 s idle threshold all variants score about the same:** 0.64 (no store), 0.64 (Mooncake) and 0.64 (parallel restores). Mooncake still raises caching from 31% to 43%. But hundreds of requests per run wait behind activations (P95 TTFT 50–70 s), and that swamps everything else.
- **At 4×, every variant scores between 0.94 and 0.97.**

The per-run tables are `results/runs.tsv` (round 1) and `results/runs_round2.tsv` (rounds 4–7).

### Still open

- **Every no-store run has the same 16 stalled requests.** They're `model_8`'s last two trace requests, each replicated 8 times. They reach the controller about 50 s after the benchmark sends them, then are served within 2 s of activation. The delay is upstream of Prism's scheduling, between the HTTP client and the request handler, and it costs every variant the same 0.3% of requests. It isn't traced yet.
- **The valve can't free memory held by running requests.** It also can't free per-process prefill activations, which Prism's budget doesn't count. At a 20 s idle threshold, activations still wait seconds for room.

## Why SLO attainment moved so little

This analyzes the multi-turn runs at 8× load, with request records matched by request id across runs.

1. **The store changes about 10% of requests, and helps those clearly.**
   - Against a no-store run on the same trace, about 610–630 of 6,032 requests get more cached tokens with Mooncake: a median of 424 extra tokens each. The GPU radix cache already serves 33% of prompt tokens, and Mooncake adds about 12 points.
   - For those requests, median TTFT falls from 0.35 s to 0.21 s (0.36 to 0.26 s in a second pair of runs). Miss→hit flips outnumber hit→miss: 275 to 42, and 133 to 21. That's a net +2 to +4 attainment points.
2. **Run-to-run churn outweighs the store's effect.** Among requests whose cache is identical in both runs, 777 flipped miss→hit and 488 flipped hit→miss (447 and 232 in the second pair).
3. **The churn is a single placement decision, made inconsistently.**
   - At the start, Prism unloads `model_4` as idle, then reactivates it on GPU 1, next to `model_5`. They're the two busiest 1.5B models.
   - Prism's controller migrates a model when two GPUs' free memory per smoothed request count differs by more than 15×. That measure counts requests, not tokens or compute.
   - In only 4 of 24 runs at 8× did it move `model_5` to GPU 0. Otherwise `model_4` misses 50–96% of its requests through most of the run, and in some runs a similar share of `model_1`'s.

   | Placement | Store | Runs | TTFT attainment |
   |---|---|---|---|
   | `model_5` migrated | no store | 1 | 0.725 |
   | `model_5` migrated | Mooncake or local | 3 | 0.690–0.754 (mean 0.730) |
   | not migrated | no store | 8 | 0.646–0.675 (mean 0.657) |
   | not migrated | Mooncake or local | 12 | 0.631–0.714 (mean 0.692) |

   Within one placement, the store's effect is consistent. Without the migration, the async Mooncake runs (0.691–0.714) don't overlap the no-store runs (0.646–0.675). Only the synchronous-save runs fall in the no-store range.
4. **Most misses are near misses on tight absolute SLOs.**
   - 60–88% of missed requests finish within 2× their SLO.
   - The SLOs are 5× solo P95: 0.13–0.31 s per model. On an overloaded GPU, a few hundred milliseconds of queueing decides most requests.
   - The 0.35M uncached prompt tokens the store saves cost about 26 s of prefill per run, on 2 GPUs over 600 s. That's about 2% of GPU time.

These results point to two things that would move SLOs more than a faster restore:

- **A workload where restores save seconds, not milliseconds.** That's the long-context experiment.
- **Placement that accounts for load.** Prism's paper places models by KV pressure ratio (token rate × token size over free KV memory, Algorithm 1). The public code uses smoothed request counts instead.

`stats_longctx.py` reports each run's migrations so that results can be compared within the same placement.

## Short-answer workload: ours vs. Prism with the same bug fixes

The fair long-context comparison below found that the store helps at 1× but trades TPOT for TTFT at 2× and above. Cheap prefills let the busy models admit more ~7k-token decodes, and each decode step slows. That diagnosis predicts the store should win clearly where prefill, not decode, dominates GPU time. Retrieval QA, classification and tool-call routing over long documents are like that: long shared context, short answers.

**Workload.** The same long-document prompts, the same seeds and the same arrival trace as the fair comparison, but each output length is drawn uniformly from 16–64 tokens (`make_longctx_workload.py --out-min 16 --out-max 64`). The solo SLO baselines were re-measured on this workload, since output length changes TPOT. Loads are 2×, 3× and 4×, with 4 seeds each. The systems, settings and paired concurrent design are the same as in the fair comparison: prismfix vs. ours, the latter with the full stack including the conductor (`queue_shortans.sh`). The runs were 2026-11-20 on one g6.12xlarge. Results are in `results/shortans/` (`stats.md`, `paired_both_cache.md`, `fig_shortans.png`), and the raw runs are in `~/cs243-runs/2026-11-20-shortans`.

23 of 24 runs completed. One prismfix run (2×, seed 2) hung inside Prism's GPU scheduler with 1505 of 1508 requests done. Three model_3 requests sat in scheduler 0's queue for over 10 minutes while model_3 was loaded and idle, and the 25-minute timeout ended the run. Its upper bound is 0.998, which is no use for pairing, so 2× is paired over 3 seeds. Ours on that seed scored 0.969 TTFT, 0.879 TPOT and 0.867 both-SLO.

| Load | Metric | prismfix | Ours | Ours − prismfix [95% CI] | p (paired t) | Ours better |
|---|---|---|---|---|---|---|
| 2× | TTFT attainment | 0.805 | 0.967 | +0.161 [−0.096, +0.418] | 0.11 | 3/3 |
| 2× | TPOT attainment | 0.730 | 0.900 | +0.170 [−0.053, +0.393] | 0.082 | 3/3 |
| 2× | both SLOs met | 0.713 | 0.892 | +0.179 [−0.017, +0.375] | 0.059 | 3/3 |
| 3× | TTFT attainment | 0.669 | 0.886 | +0.217 [−0.023, +0.456] | 0.064 | 3/4 |
| 3× | TPOT attainment | 0.516 | 0.748 | **+0.232** [+0.052, +0.412] | 0.026 | 4/4 |
| 3× | both SLOs met | 0.509 | 0.739 | **+0.230** [+0.051, +0.408] | 0.026 | 4/4 |
| 4× | TTFT attainment | 0.584 | 0.812 | **+0.228** [+0.154, +0.303] | 0.002 | 4/4 |
| 4× | TPOT attainment | 0.384 | 0.606 | **+0.222** [+0.183, +0.261] | 0.0004 | 4/4 |
| 4× | both SLOs met | 0.371 | 0.590 | **+0.219** [+0.183, +0.255] | 0.0003 | 4/4 |

Share of prompt tokens served from cache (all differences p ≤ 0.004, every pair):

| Load | prismfix | Ours |
|---|---|---|
| 2× | 74.8% | 85.8% |
| 3× | 71.4% | 87.0% |
| 4× | 69.4% | 87.3% |

What it means:

- **On this workload, ours beats fixed Prism on all three Prism-paper metrics at every load.** It wins 32 of 33 seed-metric pairs. The gain is about +0.22 attainment at 3× and 4×, and it is significant at 4× on every metric and at 3× on TPOT and both-SLO. At 2× all 3 pairs improve by +0.16 to +0.18, but with 3 pairs the CIs cross zero.
- **The one non-win is 3×, seed 0.** Both systems scored about 0.645 TTFT, and in both runs Prism's controller migrated model_7. The migration, not the store, decides that run. This is the run-to-run controller effect noted in "Why SLO attainment moved so little".
- **The cause is the one the long-context diagnosis predicted.** As prismfix's cache hit rate falls with load (75% → 69%), ours holds it at about 87% by restoring evicted prefixes from Mooncake. With short outputs, the prefill time saved isn't spent on longer decode batches. So TPOT rises along with TTFT instead of falling.
- **The TPOT gains most likely come from less prefill interference.** Every uncached prefill chunk stalls the decodes batched with it, and ours runs far fewer of them. These runs didn't measure that directly.
- **Scope.** Together with the fair comparison, this places the store's benefit: it helps when long shared prefixes meet prefill-dominated work (short answers, or low load). With long outputs at high load it needs TPOT-aware admission control to avoid over-admitting decodes.

## Fair long-context comparison: ours vs. Prism with the same bug fixes

The section after this one compares ours with the released Prism code. That code hung or lost requests in every run at 2× and 3×, from two bugs in the authors' code:

- **Worker exits on a near-miss allocation.** SGLang exits a worker whose prefill falls a few KV slots short (in one run, 4,076 slots free against 4,096 needed), and Prism never restarts it.
- **Weights load into unchecked memory.** In worker-pool mode Prism counts a model's weights as 0 GB when checking for room, so a load can start without enough memory.

So that comparison mixes our bug fixes with our offloading. This one doesn't. "prismfix" is Prism with the same fixes we use: the activation memory check and lock, direct load, and requeue instead of exit (`PRISM_REQUEUE=1`). It keeps Prism's own cache eviction, with no valve, store or conductor.

The setup is otherwise identical to the next section's: the same 60-document workload regenerated from the same seeds, the same solo SLO baselines, and the paired, concurrent design. All 24 runs completed (`results/longctx_fair/`). Means are over 4 seeds, and every difference is paired by seed:

| Load | Metric | prismfix | Ours | Ours − prismfix [95% CI] | p (paired t) | Ours better |
|---|---|---|---|---|---|---|
| 1× | TTFT attainment | 0.986 | 0.990 | +0.004 [+0.000, +0.008] | 0.046 | 4/4 |
| 1× | TPOT attainment | 0.856 | 0.935 | **+0.079** [+0.045, +0.113] | 0.005 | 4/4 |
| 1× | both SLOs met | 0.845 | 0.928 | **+0.083** [+0.051, +0.115] | 0.004 | 4/4 |
| 2× | TTFT attainment | 0.729 | 0.775 | +0.045 [−0.017, +0.107] | 0.11 | 3/4 |
| 2× | TPOT attainment | 0.665 | 0.580 | **−0.084** [−0.158, −0.010] | 0.036 | 0/4 |
| 2× | both SLOs met | 0.580 | 0.503 | **−0.077** [−0.105, −0.049] | 0.003 | 0/4 |
| 3× | TTFT attainment | 0.480 | 0.573 | +0.092 [−0.041, +0.225] | 0.11 | 4/4 |
| 3× | TPOT attainment | 0.550 | 0.379 | −0.172 [−0.393, +0.050] | 0.09 | 0/4 |
| 3× | both SLOs met | 0.301 | 0.339 | +0.039 [−0.148, +0.225] | 0.56 | 3/4 |

The share of prompt tokens served from cache rises at every load:

| Load | prismfix | Ours |
|---|---|---|
| 1× | 72.8% | 81.6% |
| 2× | 71.9% | 82.2% |
| 3× | 66.6% | 83.7% |

All three differences are significant (p ≤ 0.004, 4/4 pairs).

What it means:

- **At 1×, the offloading stack is a clear, significant improvement on the Prism paper's metrics.** TPOT attainment and the share of requests meeting both SLOs each rise by about 0.08 in every pair. TTFT is at its ceiling.
- **At 2× and 3×, the store trades TPOT for TTFT.** TTFT rises in 7 of 8 pairs, but neither load's gain is significant. TPOT falls in every pair, and at 2× the share meeting both SLOs falls significantly.
- **The cause is decoding, not store overhead.** Saving and restoring took about 4% of the busy models' scheduler time. But with prefixes restored, prefills are cheap, so the busy models admit more requests into decoding. At 3×, seed 0, `model_4` averaged 37 concurrent decodes against 19, each over about 7k tokens of context. Per-request TPOT rose from about 45 ms to about 75 ms, past the 50–54 ms SLO.
- **Prism's paper has admission control for exactly this case, and the public code doesn't.** The paper admits "a proper number of requests to each engine and preempt[s] long decoding requests". The public code has admission control disabled (`../ref/README.md`). In prismfix, slower prefills throttle admissions as a side effect.
- **A TPOT-aware admission cap is the next step.** A per-model cap from a linear fit of decode time against batch tokens can't be calibrated from these logs (R² ≈ 0). The logged throughput is averaged over intervals, and models sharing a GPU dominate each other's step time. The cap needs coordination per GPU.

## Long-context comparison with the Prism paper's metrics

> Superseded for comparison purposes by the section above. The released Prism code fails at 2× and 3× from bugs that ours fixes, so this section measures our fixes and our offloading together. Its reliability result stands.

This experiment compares the authors' Prism with our stack on a workload where prefix reuse matters. The metrics are the Prism paper's: TTFT and TPOT SLO attainment, with the SLO at 5× / 2× each model's solo P95 on the same workload, and failed requests counted as misses. The runs were 2026-11-19 on one g6.12xlarge. Results are in `results/longctx/` (`stats.md`, `fig_longctx.png`), and the raw runs are in `~/cs243-runs/2026-11-19-longctx*`.

**Workload** (`make_longctx_workload.py`):

- It keeps the Prism trace's arrival times, model assignments and output lengths, with the same 8 models on 2 L4s.
- Each request becomes a turn in a session about a long document. Each model has a pool of 60 documents of 3k–10k tokens, picked by Zipf(0.6) popularity, and 60% of requests continue an open session. Prompts have a median of about 7k tokens.
- There are four workload seeds. Each is an independent assignment of prompts to the same arrivals.

**Systems compared:**

| Name | What it is |
|---|---|
| Prism | The authors' code, with prefix caching on. |
| Ours | Activation fix, direct weight load, activation lock, valve, async Mooncake with write-through and parallel restores, and the cache-aware conductor (`kv_conductor.py`). |
| Ours + requeue | Ours, plus: a prefill batch that can't get KV slots is put back in the queue instead of exiting the worker. |

Every run uses the same settings: prefix caching on, `MAX_MEM=16`, a 4,096-token prefill-chunk cap, and a 25-minute benchmark timeout. The two systems in each (seed, load) cell ran at the same time on the two GPU pairs, alternating which pair each system got.

**Results.** The table compares ours with Prism over 4 paired seeds. When a Prism run hung, it gets its upper bound (completed ÷ total requests), which is conservative for us.

| Load | Metric | Prism | Ours | Ours − Prism (95% CI) | p (paired t, one-sided) | Ours wins |
|---|---|---|---|---|---|---|
| 1× | TTFT | 0.989 | 0.990 | +0.001 [−0.002, +0.005] | — | 3/4 |
| 1× | **TPOT** | 0.855 | **0.940** | **+0.085 [+0.043, +0.128]** | **0.008** | **4/4** |
| 2× | TTFT | ≤ 0.640 | 0.771 (+ requeue) | ≥ +0.131 [−0.087, +0.348] | 0.076 | 3/4 |
| 2× | TPOT | ≤ 0.61 | 0.612 | ≥ −0.004 | 0.56 | 2/4 |
| 3× | **TTFT** | ≤ 0.407 | **0.652** (+ requeue) | **≥ +0.245 [+0.116, +0.374]** | **0.005** | **4/4** |
| 3× | TPOT | ≤ 0.38 | 0.396 | ≥ +0.021 | 0.43 | 1/4 |

**Reliability at 2× and 3×.** All 8 of the authors' Prism runs at these loads failed: 6 hung after activation out-of-memory errors, and 2 lost requests. All 8 runs of ours + requeue completed. Before the requeue fix, ours hung in 4 of 8 runs at these loads. In those runs a prefill could not get KV slots after the valve's 30 s wait, and the worker exited.

What this shows:

- **At 1× the improvement is significant, and it shows in TPOT, not TTFT.** Both systems meet about 99% of TTFT SLOs. The store keeps 8 more points of prompt tokens cached (81% vs 73%), so fewer and shorter prefills compete with decodes. TPOT attainment rises in every pair.
- **At 3× ours roughly halves TTFT misses.** Mean TTFT attainment is 0.65 against Prism's 0.41, which is itself an upper bound. Ours wins all 4 pairs.
- **At 2× the gain is large but not significant.** On the three seeds where Prism hung, ours led by 0.13–0.23. On the one seed where Prism completed, Prism led by 0.06.
- **The conductor does not help, and probably hurts TTFT.** Without it, TTFT attainment at 2× was 0.852 (3 runs), against 0.771 with it. TPOT was lower without it, 0.565 against 0.612. The likely cause is that it orders by a latest-start time that pushes requests with cache hits later in the queue. Every request then waits behind the others, and the TTFT SLO is a fixed multiple of solo P95. What the ablations do support is the store: without it, TPOT at 2× drops to 0.489.
- **When the working set fits in GPU memory, the systems tie.** The first long-context workload had 12 documents per model with Zipf 1.0 (`~/cs243-runs/2026-11-19-longctx`). Prism's own radix cache served 92–95% of prompt tokens there, the store restored under 1%, and the paired differences were within ±0.015.

**Caveats:**

- Each cell has only four seeds.
- A hung Prism run counts at its upper bound. That understates our advantage, and the bound is especially loose for TPOT.
- The solo baselines on this workload are 0.59–0.64 s P95 TTFT for the 1.5B models, so the TTFT SLOs are about 3 s.
- The requeue variant ran after the main grid, one run at a time, without a concurrent Prism run. Two "ours" servers at once exhausted the box's 181 GB of RAM.

## Mooncake's structure in Prism: disaggregation and early rejection

These runs test Mooncake's two mechanisms for decode pressure on all four L4s, one run at a time (`run_pd.sh`, 2026-11-27/28). Raw runs are in `../runs/2026-11-27-pdcond.tar.gz`. The table is `results/pd/stats_table.md`, made with `pd_stats.py RUNS_DIR base_long.json`.

**Setup.**

- **Colocated** (`PD_MODE=colo`): one Prism on GPUs 0–3, two models per GPU (`../ref/configs/prism4.json`), no KV store.
- **Disaggregated** (`PD_MODE=pd`): a prefill Prism on GPUs 0–1 and a decode Prism on GPUs 2–3, each running all 8 models (`prism.json`). `pd_proxy.py` sends each request to prefill for one token, then to decode with the prompt plus that token. Decode reads the prompt's KV from Mooncake Store.
- **Conductor** (`CONDUCTOR=1`): the proxy rejects a request when its model's oldest waiting prefill is past the TTFT SLO, or when the admitted tokens in flight exceed an adaptive cap. The cap starts unlimited and shrinks by 10% on TPOT misses. v1 shrinks on any miss, v2 (`--cap-window 20`) on a windowed miss rate, and v3 (`--cap-signal decode`) on decode step time.
- **Workload:** the long-context prompts with the trace's output lengths, and the same SLO baselines as the fair comparison (`base_long.json`). A rejected request counts as a miss.

**Disaggregation vs colocated** (both-SLO attainment; median TPOT of successful requests):

| Load | Colocated | Disaggregated | Median TPOT, colocated | Median TPOT, disaggregated |
|---|---|---|---|---|
| 2× | 0.929 | 0.651 | 27 ms | 39 ms |
| 4×, seed 0 / 1 | 0.353 / 0.337 | 0.441 / 0.381 | 62 / 64 ms | 45 / 53 ms |
| 6× | 0.209 | 0.076–0.203 (did not finish) | 79 ms | — |

- **Disaggregation trades capacity for isolation.** On a colocated GPU, decode steps share the GPU with ~7k-token prefills, and median TPOT more than doubles from 2× to 4×. Disaggregated decode GPUs never prefill, so median TPOT stays at 39–53 ms.
- **It wins only at 4×.** At 2×, two decode GPUs for all 8 models make each token slower than four GPUs do. At 4×, the slowest 10% of disaggregated requests wait minutes for the decode pool (P90 TPOT 0.6–1.7 s).
- **The 6× disaggregated run hung** in Prism's scheduler. Its bounds come from the proxy log: unfinished requests counted as misses, or as if all had met their SLOs.

**The conductor at 4×** (both-SLO attainment; rejected share):

| | No conductor | With conductor | Rejected |
|---|---|---|---|
| Colocated | 0.353 / 0.337 | 0.417 / 0.385 (v1), 0.388 (v2) | 53–57% |
| Disaggregated | 0.441 / 0.381 | 0.242 / 0.236 (v1), 0.249 (v2), 0.274 (v3) | 64–73% |

- **The same policy helps colocated and hurts disaggregated.** Colocated gains about 0.05 in both seeds. Disaggregated loses 0.14–0.20.
- **Almost every rejection comes from the load cap** (`results/pd/conductor_stats.txt`). In disaggregated mode the cap ended at its floor in 2 of 4 runs, and 86% of admitted requests met both SLOs (v2). It admitted too few requests, and a rejection counts as a miss.
- **pd-r4-s0** lost 40 requests to a proxy bug when the decode leg returned a single token (fixed in `42805ee`). They count as misses. **pdcond3** stalled at 3,010 of 3,016 requests; its bounds come from the proxy log.

**Caveats.** Each point has one or two seeds. The colocated runs had no KV store, while disaggregation needs it for the handoff.

## Deviations and caveats

- **TCP transport.** Mooncake uses the non-CUDA wheel (`mooncake-transfer-engine-non-cuda` 0.3.14), so transfers go over loopback TCP, not RDMA.
- **No reclaim on worker death.** Each worker's share of the Mooncake pool lives in that worker's process. If a worker crashes, its chunks are lost and reads of them fail. A failed read means the prefix is recomputed.
- **Saves are not prioritized.** Every evicted chunk is saved. There's no decision about which chunks are worth keeping, and no cost model for restore vs. recompute. The sweep above supplies the measurements such a cost model would need.
- **Restores are synchronous by default.** They run on the scheduler thread: 12.6 s per run at 8×, spread over about 700 restores. `PRISM_KV_PREFETCH=1` reads them in parallel (round 2).
- **Same scripts change, two fixes.** `../ref/run_ref.sh` now starts each server in its own run directory. Prism's ZMQ IPC socket names are relative paths named by logical GPU id (e.g. `gpu_scheduler_0_to_worker_0`), so two servers started from one directory take over each other's sockets. The reproduction's paired runs got through because they started 90 s apart; the smoke test's servers, 20 s apart, did not.

## Running it

```
bash ../ref/setup_box.sh ../ref && bash ../ref/workload_box.sh ../ref
bash setup_kvstore.sh .          # Mooncake wheel + patch_kvstore.py
PRISM_KV_STORE=local python test_kv_store.py
bash smoke_kv.sh mooncake 0
bash queue_kv.sh . ; bash queue_kv2.sh . ; bash queue_kv3.sh .   # round 1; results in ~/kv_results
bash queue_kv7.sh .              # round 2, all changes on (queue_kv4-6 are the intermediate rounds)
python3 aggregate_kv.py ~/kv_results --base ../ref/results/multiturn/base.json
```

`run_ref.sh` takes `KVSTORE=none|local|mooncake` and passes `PRISM_KV_*` settings through. The settings are listed at the top of `kv_store.py`.
