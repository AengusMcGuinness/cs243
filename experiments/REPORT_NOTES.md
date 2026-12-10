# Report Notes for Session 8

Structured claims for the final report, graded by evidence strength.
Every claim cites a file:line, result path, or TODO for pending data.

---

## 1. Why the store's faster prefill hurts TPOT at 2x+ with long outputs

### Data

**Night 0 lc60 2x seed 0 (g6.12xlarge, 4× L4, 60-doc Zipf 0.6):**

| System | TTFT att | TPOT att | Both att | Cache% |
|---|---|---|---|---|
| prismfix | 0.675 | 0.660 | 0.569 | 71.2% |
| ours | 0.725 | 0.548 | 0.450 | 81.8% |

Source: `~/cs243-runs/20261207-dylan-night0/lc60-{prismfix,ours}-r2-s0/`

**Partners' fair comparison (12-doc, 4 seeds):**

| Load | System | TTFT att | TPOT att |
|---|---|---|---|
| 1x | prismfix | 0.986 ± 0.003 | 0.856 ± 0.046 |
| 1x | ours | 0.990 ± 0.001 | 0.935 ± 0.013 |
| 2x | prismfix | 0.729 ± 0.033 | 0.665 ± 0.042 |
| 2x | ours | 0.775 ± 0.095 | 0.580 ± 0.076 |
| 3x | prismfix | 0.480 ± 0.122 | 0.550 ± 0.169 |
| 3x | ours | 0.573 ± 0.087 | 0.379 ± 0.143 |

Source: `prism_repro/kvstore/results/longctx_fair/stats.md`

**Partners' 3x s0 model_4:** averaged 37 concurrent decodes (ours) vs 19 (prismfix),
each over ~7k tokens of context; per-request TPOT rose ~45 ms → ~75 ms vs a 50–54 ms
SLO. **[Verified]** — `prism_repro/kvstore/README.md:264`

### Mechanism (causal chain)

**(a) Long-context decode is memory-bandwidth-bound.** [Supported]
Step time grows with total KV tokens in the batch. L4 has 300 GB/s bandwidth
(vs A100's 2 TB/s), making decode the GPU bottleneck with long contexts.
Evidence: model_4's TPOT doubled when concurrent decodes doubled
(`README.md:264`).

**(b) Restored prefixes make prefills cheap.** [Verified]
Cache hit rate: ours 81.8% vs prismfix 71.2% at 2x (Night 0 lc60 results).
Restored prefills skip the prompt-token computation, so requests reach
decode faster.

**(c) The authors' GPU scheduler has no TPOT awareness.** [Verified]

- Priority = `arrival_time + slo - profiled_prefill_time` (TTFT only).
  `~/prism-exp/prism-research/python/sglang/multi_model/scheduling/gpu/request_queue.py:26-33`

- Memory-based admission disabled: `net_available = float("inf")`.
  `~/prism-exp/prism-research/python/sglang/multi_model/scheduling/gpu/request_queue.py:131`

- Only backpressure: skip a model with >10 requests in its backend queue.
  `~/prism-exp/prism-research/python/sglang/multi_model/scheduling/gpu/request_queue.py:50`
  The count is **waiting-to-prefill** requests in the Redis backend queue
  (between the GPU scheduler and the engine), not running decodes.
  `~/prism-exp/prism-research/python/sglang/multi_model/scheduling/gpu/gpu_scheduler.py:147-151`

**(d) In prismfix, slow prefills keep the backend queue full (>10), throttling
dispatch as a side effect.** [Supported]
In ours, restored prefills drain the queue faster, so the threshold is
rarely hit and decode concurrency grows unchecked.
Evidence: "In prismfix, slower prefills throttle admissions as a side
effect" (`README.md:265`).

**(e) Co-located models time-share the GPU.** [Verified]
A small model's inter-token time includes its neighbors' decode steps.
On L4 with 4 models per GPU, each model runs every ~4th step.
Evidence: model_2 TPOT p90 = 21.5 ms in AIMD run (Phase 1 step logs)
vs solo baseline 10.2 ms — roughly 2× from time-sharing with 3 neighbors.

### Capacity argument

[Supported — single seed, consistent with partners' 4-seed data]

The store saves ~11 percentage points of cache hits (81.8% vs 71.2%),
eliminating ~11% of prompt-token prefill work. But at 2x, decode dominates
GPU time (600-second traces with ~270 output tokens/request mean ~400k
decode steps). The GPU cannot meet both SLOs for all requests. Without
admission control, ours spreads TPOT misses across many requests (682
misses, 254 from model_1 alone), while prismfix's accidental throttle
concentrates them into fewer requests (512 misses), scoring better on
both-SLO (0.569 vs 0.450).

### Where the store wins

[Verified — partners' data with 4 seeds and CIs]

- **1x long-context**: ours +0.079 TPOT attainment (p=0.005), because
  fewer cache misses mean fewer prefill-decode interference stalls.
  `prism_repro/kvstore/results/longctx_fair/stats.md:5-6`

- **Short-answer workload**: ours wins TTFT and TPOT at all loads because
  short outputs (< 50 tokens) mean decode never dominates GPU time.
  `prism_repro/kvstore/README.md:191-225`

---

## 2. The admission caps and why they didn't pay off

### Results table (all 2x seed 0, long-context 60-doc)

| System | TTFT att | TPOT att | Both att | Source |
|---|---|---|---|---|
| prismfix (Night 0) | 0.675 | 0.660 | 0.569 | Night 0 lc60 |
| ours (Night 0) | 0.725 | 0.548 | 0.450 | Night 0 lc60 |
| ours+AIMD v1 | 0.385 | 0.804 | 0.317 | Phase 1 B pair 1 |
| ours+static 4307 | 0.247 | 0.764 | 0.169 | Phase 1 C pair 1 |
| ours+AIMD v2 | TODO | TODO | TODO | Phase 1 E pair 1 |

3x results: TODO (complete when all blocks finish).

Source: `~/cs243-runs/phase1/lc60-{aimd,static,prismfix-aimd,prismfix-static}-r2-s0/`

### Why the caps hurt TTFT more than they help TPOT

[Verified — Phase 1 step logs and SLO analysis]

The caps gate inside SGLang's engine (`get_new_batch_prefill` in
`scheduler.py`), which is **below** the deadline-ordered GPU-scheduler
queue. When the cap blocks a prefill, the request waits in SGLang's
internal FIFO order, not by TTFT deadline. The GPU scheduler already
admitted it (counted against the >10 threshold), so it can't be reordered
or given to another model.

- **AIMD v1 oscillation**: model_1's KV limit swung 1,000–38,344 tokens
  (Phase 1 step log). Each multiplicative decrease (MD=0.8) dropped the
  limit sharply, blocking prefills for 1+ seconds. TTFT collapsed
  0.973 → 0.280 for model_1.
  Source: `~/cs243-runs/phase1/lc60-aimd-r2-s0/*steplog*`

- **Static cap at 3x p50 (4307)**: blocks whenever decode KV > 4307,
  which is ~50% of the time at 2x load. TTFT collapsed to 0.247.
  Source: `~/cs243-runs/phase1/lc60-static-r2-s0/*output_requests*`

- **Floor-pinned models**: model_2 (11.2% at floor), model_5 (5.9% at
  floor) still exceeded their TPOT targets because co-located models'
  decode steps dominated their inter-token time. Throttling these models
  can't help; the slowness comes from their GPU neighbors.

### Methodology notes

- Static cap value (4307) calibrated from 3x ours step logs only
  (block A1). One static value used at all loads.
- **Scheduler re-patch record**: runs using old scheduler (no
  `oldest_wait_s`): all A1, all B (AIMD v1), C pairs 1-2 (static
  2x/3x s0). Runs using new scheduler: C pairs 3-4 (seed 1), A2, D,
  E (AIMD v2). Static cap runs unaffected (PRISM_TPOT_CAP off, so the
  `oldest_wait_s` code path is never reached).

---

## 3. Overload behavior of the deadline scheduler

[Verified — code read]

The authors' GPU scheduler uses pure EDF (earliest-deadline-first) with
no special handling for requests past their TTFT deadline. Late requests
keep the highest priority (lowest `arrival + slo - prefill_time` score),
so they are served next. No skipping, no deprioritization, no deferral.

This causes the classic EDF overload cascade: once the system falls behind,
it spends time on requests that have already missed their SLO, displacing
requests that could still meet theirs. This affects both prismfix and ours
equally, but ours reaches the overload point sooner because faster prefills
admit more decodes.

Source: `~/prism-exp/prism-research/python/sglang/multi_model/scheduling/gpu/request_queue.py:26-33` (priority),
`request_queue.py:82-90` (pick logic — no late-request branch).

Note: our `prism_repro/prism_router.py` implements Moore-Hodgson with
late-request deferral, but it is **not used in these runs**. The runs
use the authors' fork's `gpu_scheduler.py` via
`sglang.launch_multi_model_server --enable-gpu-scheduler`.

---

## 4. Future work

### Decode-aware backpressure in the GPU scheduler

[Hypothesis — not implemented or tested]

Extend the >10-queue skip rule to also count running decode KV tokens per
model (or per GPU). When decode pressure is high, hold new requests in the
GPU scheduler's deadline-ordered priority queue rather than dispatching
them to the engine's FIFO. This keeps the TTFT-optimal ordering while
bounding decode batch size.

### SLO-aware triage

[Hypothesis — not implemented or tested]

Deprioritize or reject requests that can no longer meet their TTFT SLO,
with:
- **Aging**: bounded extra wait (e.g. 2× TTFT SLO) before serving, so
  late requests don't block on-time ones but aren't dropped.
- **Early rejection**: as Mooncake does, reject requests whose estimated
  wait exceeds the SLO, returning an error immediately so the client can
  retry or fall back.

### Metric caveat

[Methodology note]

SLO attainment rewards sacrificing hopeless requests (a system that rejects
half its requests and meets SLO on the rest scores 0.5, same as one that
serves all but misses half). Any triage policy must also report:
- Late requests' tail latency (p99 completion time)
- Rejection rate
- Total requests served

---

## 5. Methodology notes for the report

- **Long-context workload**: must use `--docs 60 --zipf 0.6`. The 12-doc
  default (`--docs 12 --zipf 1.0`) fits in GPU radix cache (92–95% hit
  rate), making the systems tie at ~0.989 TTFT. This was the Night 0
  workload bug. `experiments/HANDOFF.md:151-158`

- **SLO baselines**: all systems (prismfix, ours, ours+cap, PD arms)
  share `base_long.json` measured on the same hardware (g6.12xlarge, 4× L4).
  SLO scale: TTFT × 5, TPOT × 2 (run_ref.sh defaults).

- **PD arm baselines**: all three PD arms share `base_long.json`.
  Decode-pool memory budgets per role: TODO (final values from Phase 3
  smoke test in Session 6).

- **Watchdog**: hung runs (status.txt starts with HUNG) are counted as
  misses or bounded by the number of completed requests at watchdog time,
  never dropped from the analysis. `prism_repro/common/guard.sh`

- **prism_repro/prism_router.py**: the team's earlier vLLM-era
  reimplementation with Moore-Hodgson ordering. NOT the scheduler used in
  any experimental run. The runs use the authors' Prism fork's
  `gpu_scheduler.py` + `request_queue.py`.

- **Single- or two-seed cells**: Night 0 2x (1 seed), Night 0 3x (prismfix
  only, 1 seed). Phase 1 cap comparisons at 2x/3x (seeds 0 and 1 for
  AIMD v1 and static; seed 0 only for AIMD v2). Label all single-seed
  cells in report tables.

- **Co-tenancy**: all paired runs share the box (prismfix on GPUs 0,1;
  ours on GPUs 2,3, alternating by seed for fairness). Co-tenancy adds
  CPU and memory-bus contention; solo runs would likely score higher for
  both systems. The comparison is fair because both systems see the same
  contention.

- **Phase 3 report framing**: four arms — Prism (ours), S-Partition, naive
  elastic (kvcached-only), and kvcached + cross-model reclaim (kvcv). Core
  three arms run on 6 seeds (0-5) at 2× and 4×. Ours wins all 24 paired
  comparisons at 2× (6/6 vs spart, 6/6 vs kvcached); 4× vs kvcached 5/6.
  All four CIs exclude zero. The kvcv arm uses `PRISM_VALVE=1
  PRISM_VALVE_ON_STARVE=1 PRISM_VALVE_FACTOR=4` with a 10 GiB decode elastic
  cap. Config tuned on seed 3 (see variant table in HANDOFF.md), evaluated
  on seeds 0-2. Seeds 3-5 ran lower for all arms at 4×.

- **kvcv arm limitations**: 2x evaluation: seed 1 OK (1508/1508), seeds 0
  and 2 DEGRADED (885/1508, 653/1508) due to torch CUDA OOM on decode GPU 0.
  Relief's `empty_cache()` releases activation cache; kvcached's preallocator
  maps the freed pages for KV storage; next forward pass has no activation
  memory (57 MiB free, ~150 MiB reserved-unallocated on 22 GiB GPU). 4x:
  956/3016 (31.7%), below 90% threshold, not evaluated. model_4's completed
  requests all miss SLO at 2x (late due to initial starvation delay).

- **kvcv arm value**: valve breaks admission starvation (model_4: 0 → 524
  completed at tuning). But torch OOM makes results unreliable across seeds.
  Report kvcv as a proof-of-concept: cross-model reclaim via cached-prefix
  eviction helps, but needs a mechanism to prevent Relief's `empty_cache()`
  from surrendering activation memory to kvcached's preallocator.

- **kvcached stall diagnosis (Session 9)**: admission starvation. Elastic
  per-model caps sum past GPU memory (4 models × 14 GiB = 56 GiB cap vs
  ~15 GiB free per GPU). At ~940/1508 requests (2×), the starved model's
  (model_4) admission check never passes because other models on its GPU
  hold the memory, much of it as cached prefixes. kvcached has no cross-
  model reclaim — each model can only self-evict its own cached prefixes,
  not its neighbors'. The 20-retry loop in `alloc_token_slots` self-evicts
  and succeeds for the allocating model, but other models' cached prefixes
  remain. Adding cross-model reclaim (the kvcv arm with
  PRISM_VALVE_ON_STARVE) unblocks model_4 (0 → 524 completions).

- **Cap-dependence check**: not tested on plain kvcached. In the kvcv
  tuning (with reclaim on), lowering the decode cap from 14 to 10 GiB
  raised completion from 1292/1508 to 1508/1508 (seed 3).

- **1x tail hang (Phase 2)**: at 1x load, the last 2 model_8 requests
  (req_736, req_744) hang after all other requests complete. The
  benchmark's idle-model deactivation fires, all models deactivate, and
  model_8's reactivation for the final 2 requests never completes
  (Prism scheduler bug: single-model reactivation after all others
  deactivated). Seen on seeds 2 and 3 at the original run; the seeds 0
  and 1 retries (with 600s per-request timeout) had none. Identical
  within each pair (prismfix and ours hit the same 2 requests). At 2x+, overlapping
  requests keep model_8 active, so the hang doesn't trigger. Same root
  cause as Phase 3 ours tail stalls (pd-ours-r2-s0 at 1494/1508,
  pd-ours-r4-s2 at 2878/3016). Fixed by reducing per-request HTTP
  timeout from 6 hours to 600 s. Timed-out requests count as SLO misses.

- **Phase 2 timeout policy**: all Phase 2 results use a 600 s per-request
  client timeout (`BENCH_REQ_TIMEOUT=600`). Requests that exceed 600 s
  are recorded as `success=False` (SLO miss). Phase 3b uses the same
  timeout. Phase 3 results (before this fix) used BENCH_TIMEOUT to kill
  the entire benchmark, losing `output_requests.json`. Those runs scored
  conservatively (unfinished = miss), which is equivalent.

- **Burst/return workload**: uses `PRISM_ARRIVALS` (make_burst_workload.py
  output is a JSON list, not the trace-keyed dict). Bypasses `--replication`
  and `--time-scale` in benchmark.py's trace.py. Run at 1× only (default
  rate ~4.7 req/s over 600s). SLO baselines reuse `base_short.json` —
  same long-doc prompts with short outputs (16-64 tokens), same models,
  same hardware. No separate solo baselines needed.

- **kvcached + PRISM_REQUEUE=1 (Phase 3 comparison)**: stalled at 940/1508
  on seeds 0 and 1 at 2×. Same stall point as kvcached without requeue.
  PRISM_REQUEUE=1 tests the worker-exit (`exit(1)`) crash bug, not
  `_kv_tried`. The stall persists identically, confirming it is admission
  starvation: the starved model's admission check never passes because
  other models on its GPU hold the memory (much of it cached prefixes),
  and kvcached has no cross-model reclaim. Adding reclaim (kvcv arm)
  unblocks it. Not the crash. Zero requeue events triggered — the 20-retry loop always
  succeeds before requeue fires.

- **PD store-attach bug (Session 6)**: the original kv_store patch only
  initialized the Mooncake store in `update_memory_pool` (Prism's model
  activation path). Static and elastic modes load models in `__init__`
  and skip that path, so the store was never attached. First smoke showed
  spart/kvcached at 58-60% handoff vs ours at 93-94%. Fix: second attach
  in `__init__`, gated on `self._activated` (no double-attach in Prism
  mode). After fix: spart ~80-88%, kvcached 92.7%, ours 94.7%. The
  remaining gap (~80% vs ~95% for spart) is real: small static pools
  can't hold as many KV chunks for write-through. All Phase 3 runs use
  the fixed patch.

---

## 6. Phase 2 workload split: prefill-bound vs decode-bound

### Summary

The store's value depends on whether the workload is prefill-bound or
decode-bound:

**Short-answer (prefill-bound):** outputs are 16-64 tokens, so decode
never dominates GPU time. The store's restored prefixes translate directly
into higher throughput and better SLO attainment. Ours wins Both-SLO at
every load from 2x-4x (12/12 seed wins, mean +0.154 to +0.214 pp). TTFT
and TPOT both improve because faster prefills don't create enough decode
pressure to matter.

**Long-context (decode-bound):** outputs average ~270 tokens, making
decode the GPU bottleneck at 2x+. The store improves TTFT (ours wins
TTFT-SLO at 2x-3x, all seeds) but worsens TPOT: faster prefills admit
more concurrent decodes, saturating GPU memory bandwidth. Net effect on
Both-SLO: ours wins at 1x (+0.083, CI entirely positive), prismfix wins
at 2x (-0.095, CI entirely negative), wash at 3x-4x (CIs cross zero).

### Implication

The store is unambiguously beneficial for prefill-dominated workloads.
For decode-heavy workloads, the store needs decode-aware admission control
to convert its TTFT gains into end-to-end wins. The caps tested in Phase 1
(AIMD, static KV limit) gate below the GPU scheduler and destroy TTFT
ordering — a scheduler-level backpressure mechanism is needed (§4).
