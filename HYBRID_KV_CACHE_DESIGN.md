# Cross-model KV cache reclaim with retained prefixes

Status (2026-11-04): the single-host DRAM adapter now runs on an AWS NVIDIA L4.
Llama and Qwen pressure probes restored native Mooncake objects and matched
baseline output hashes for every request in both passes. Real CUDA tests also
check multi-group copy isolation and missing/corrupt/null-group fallback. The
current adapter is substantially slower than baseline on these small-model
probes; these results establish correctness, not a performance benefit.
Latest evidence is in
[`benchmarks/results/hybrid_l4_adapter/`](benchmarks/results/hybrid_l4_adapter/).
The older measurements below describe the earlier systems and flag composition.
Benchmark evidence is in
[`benchmarks/results/`](benchmarks/results/) and the reproducible client and launch
scripts are in [`benchmarks/`](benchmarks/).

## Research question and contribution boundary

When model B needs GPU memory, which of model A's completed prefix blocks should
stay on the GPU, move to a lower tier, or be discarded? The proposed controller
chooses **the model to shrink and the fate of its reusable blocks together**.
It estimates each model's return probability, prefix reuse value, transfer
time, recomputation cost, and latency budget. A model whose demand returns may
have its saved blocks promoted before its next burst. This is a testable policy
for **multi-model, bursty traffic**, not a claim that tiered caching or GPU
ballooning is new.

The literature materially narrows the claim:

| Prior system | What it already establishes | Boundary relevant here |
| --- | --- | --- |
| [Prism / kvcached](papers/prism.pdf) | Elastic GPU memory and demand-aware multi-model placement | The paper describes releasing a deactivated model's physical memory; it does not present retention of its *completed reusable prefixes* in a lower tier during ballooning. |
| [Aegaeon](https://ennanzhai.github.io/pub/sosp25-aegaeon.pdf) | Unified GPU/CPU KV pools, swapping state of preempted requests, model prefetch, token-level multi-model scheduling | Its CPU KV path is for in-flight decoding state; the paper does not evaluate a policy for preserving completed prefix caches across a different model's burst. This is a reading of its described workload, not proof the implementation cannot do it. |
| [MuxServe](https://openreview.net/pdf?id=R0SoZvqXyQ) | Unified GPU KV space across models and dynamic compute sharing | The paper releases KV when requests finish; it does not describe a persistent lower-tier prefix cache. |
| [SGLang HiCache with Mooncake](https://kvcache-ai.github.io/Mooncake/design/hicache-design.html) | GPU → host → shared Store prefix retention and prefetch | Tiering and prefetch are existing mechanisms; the proposed question is whether their admission policy should react to *another model's* elastic GPU claim. |
| [LMCache](https://arxiv.org/abs/2510.09665) | Modular KV movement and control across GPU, CPU, storage, and network | A lower-tier prefix cache and data movement API are established building blocks. |
| [NVIDIA Dynamo native offloading](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/backends/v-llm/native-kv-offloading) | Host-tier prefix offload and a router that credits CPU cache overlap | Cache-aware routing across tiers alone is already deployed functionality. |
| [MSched](https://arxiv.org/abs/2512.24637) | Proactive GPU/CPU working-set migration during task switches | Predictive cross-task page migration itself is prior art; it operates below model-specific completed-prefix semantics. |
| [Predictive Multi-Tier Memory Management](https://arxiv.org/abs/2604.26968) | Predictive promotion/demotion across memory tiers, with trace replay and projected system gains | Prediction and tiering alone are not a novelty claim. The reported system also addresses heterogeneous model architectures; a direct comparison is needed before claiming a distinct policy. |
| [PEEK](https://arxiv.org/abs/2607.02525) | Queue-informed prefix admission with scheduling and eviction decisions coupled | Queue prediction and joint scheduling/eviction are prior art; the proposed scope is forced GPU reclaim *between models* with a tier decision for completed prefixes. |

**Hypothesis.** On alternating bursts from co-located models, a joint
reclaim-and-retention policy can reduce p95 time to first token and SLO misses
per dollar compared with (1) elastic GPU sharing that drops cold prefixes and
(2) tiered prefix caching with static per-engine GPU budgets. A stronger
baseline is a straightforward kvcached + Mooncake/HiCache combination; beating
only the separate systems would show integration value, not a new scheduling
algorithm. The measurements below do not establish either hypothesis. The
default two-model benchmark did not force physical GPU pressure; a targeted
lower-budget probe did show that a Llama burst removed Qwen's reusable
prefixes. A decisive experiment must implement and verify page demotion, then
measure restoration on return against the existing mechanisms.

## Answer to the multi-model question

Mooncake **can participate in serving multiple models**. Separate vLLM instances
for different models can use the same Mooncake Master and Store pool. The vLLM
connector includes model identity in Store keys, and Mooncake Conductor scopes
its prefix index by tenant, model, LoRA, and block size. This does **not** mean
that KV from one model can be reused by another: attention KV is specific to
the weights, tokenizer, and cache layout. [vLLM's Mooncake Store guide](https://docs.vllm.ai/en/latest/features/mooncake_store_connector_usage/)
explicitly allows multiple instances to share a Master; [Conductor's data model](https://kvcache-ai.github.io/Mooncake/design/conductor/conductor-architecture-design.html)
is model scoped.

The distinction is **where resources are pooled**. In the vLLM configuration
tested here, Mooncake shares completed KV blocks through a DRAM Store (and can
extend to SSD or remote hosts), while each serving process still reserves its
own GPU KV capacity. kvcached makes the GPU KV allocation elastic across
co-located processes, including processes serving different models. It does
not provide a distributed DRAM/SSD Store. See [kvcached's two-model example](kvcache/examples/01_simple_two_models/README.md),
[kvcached prefix-cache bounds](kvcache/examples/09_prefix_caching/README.md),
and [Mooncake's architecture](mooncake/docs/source/design/architecture.md).

## Comparison

| Capability | kvcached in this checkout | Mooncake with vLLM Store connector |
| --- | --- | --- |
| GPU KV memory | CUDA virtual-address reservation; physical pages mapped on demand and reclaimed | vLLM still sizes/reserves its local GPU KV cache at engine startup |
| Multiple models on one GPU | Separate engines share an elastic GPU KV budget; weights remain resident per engine | Separate engines are possible, but their GPU KV budgets are static in the tested configuration |
| Prefix reuse | vLLM APC and SGLang RadixCache within an engine, with a configurable retained-prefix bound | Content-addressed KV blocks shared by compatible instances through the Store |
| Larger tiers | No built-in DRAM/SSD KV tier in the tested vLLM path | Distributed DRAM and optional SSD/other backing tiers |
| Data movement | Maps/unmaps GPU pages locally; NIXL disaggregation has a smoke-test path | Transfer Engine supports local/TCP and high-speed network transports; Store moves blocks between clients and tiers |
| Routing/control | Per-model controller, limits, sleep/wake, and GPU memory telemetry | Master placement and leases; Conductor provides global cache locality for routing |
| Hybrid attention | Supports Qwen3.5 with a non-contiguous layout in this checkout | vLLM Store connector advertises hybrid-memory-attention support, subject to cache-group restrictions; verify with this exact Qwen snapshot |
| Failure surface | GPU page allocation, mapping, and engine integration | Master/client availability, transfer timeout, tier capacity, and consistency of block identity |

These are **different optimizations**. A single model with ample GPU memory may
get little benefit from Mooncake's offload path and may pay for Store lookups and
PUTs. A multi-model GPU with bursty traffic may benefit strongly from kvcached
even if no block ever leaves the GPU. Long shared prefixes across instances or
GPU eviction pressure favor Mooncake. Neither system should be called the
universal throughput winner from one workload.

## Measured results on the L4 Spot host

These are single-run, same-host measurements, not confidence intervals. The
baseline is unmodified vLLM with the same model and workload. Output throughput
is completed tokens divided by wall time; lower TTFT is better. Full p50/p95
tables, startup times, failures, and raw request records are in
[`benchmarks/results/l4/SUMMARY.md`](benchmarks/results/l4/SUMMARY.md).

| Model and workload | Baseline | kvcached | Mooncake |
| --- | ---: | ---: | ---: |
| Llama unique, output tokens/s | 577.7 | 577.5 | 508.5 |
| Llama unique, TTFT p50 ms | 146.7 | 136.5 | 210.4 |
| Llama idle GPU MiB | 18,880 | **3,798** | 18,880 |
| Qwen unique, output tokens/s | 723.5 | 687.4 | 723.0 |
| Qwen unique, TTFT p50 ms | 128.6 | 147.3 | 125.5 |
| Qwen idle GPU MiB | 18,122 | **2,832** | 18,122 |

For Llama under a **1 GiB GPU KV limit**, the second pass over 64 long prompts
reached 143.6 output tokens/s for baseline, 142.5 for kvcached, and **200.8**
for Mooncake. Mooncake's first pass was slower (102.4 versus about 143 for both
others). Its vLLM log reported 50% external prefix-cache hits on the second
pass. All 64 output hashes matched across modes and both passes.

Qwen3.5 under the same 1 GiB limit (with `--max-num-seqs 64` in every mode)
shows the same pattern. Second-pass throughput was 191.7 output tokens/s for
baseline, 180.2 for kvcached, and **226.9** for Mooncake. Second-pass TTFT p50
was 163.2, 175.2, and **157.8** ms. Mooncake's first pass was again the slowest:
155.0 tokens/s, against 191.4 for baseline and 179.9 for kvcached. All output
hashes matched baseline in both passes. The saved vLLM log does not show a
non-zero external hit rate for this run, so the Store-hit attribution for Qwen
was initially inferred from the round-2 gain. A follow-up run on a second L4
host confirms it: vLLM counted 69,632 external prefix-hit tokens, and the
Mooncake Master counted 320 DRAM hits across 64 batch GET requests. Its first
and second passes reached 155.8 and 253.5 output tokens/s, respectively, with
identical output hashes. These are a separate host's measurements and should
not be pooled numerically with the first host's timings.

This is the clearest measured benefit for a DRAM tier, while the default workload shows
its overhead when offload does not help. The measured kvcached benefit is a
large reduction in idle GPU allocation at roughly comparable single-model
throughput. Neither result measures a full multi-model production workload.

### Follow-up on one co-located L4 host

The second L4 host used the same pinned software and snapshots. Full raw data,
Prometheus snapshots, logs, and phase summaries are in
[benchmarks/results/l4_followup/](benchmarks/results/l4_followup/). The first
two-model trial served Llama and Qwen in separate vLLM processes on one GPU.
Baseline and Mooncake each reserved 0.42 of GPU memory per engine; kvcached
and the experimental composition used one nominal 0.85 elastic budget. The
table below is the first trial; [balanced repeat results](benchmarks/results/l4_followup/REPEATS.md)
summarize three trials per main mode.

| Two-model mode | Idle GPU MiB | Concurrent Llama output tok/s | Concurrent Qwen output tok/s | Llama burst output tok/s | Qwen return TTFT p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 17,514 | 328.0 | 381.8 | 276.7 | 91.2 |
| kvcached | **6,190** | 324.0 | 365.1 | 270.2 | 182.8 |
| Mooncake | 17,512 | 300.0 | 551.5 | 148.5 | 114.4 |
| Both connectors | **5,706** | 278.0 | 539.7 | 81.7 | 264.8 |

Across the three balanced trials, median joint output throughput during the
concurrent phase was 648.4 tokens/s for baseline, 646.6 for kvcached, and
599.9 for Mooncake. Median Llama-burst throughput was 276.7, 270.2, and 148.5
tokens/s. Each mode's range was narrow across the three runs. kvcached's
median idle GPU use was 5,706 MiB versus 17,902 MiB for both baseline and
Mooncake. These are workload-specific comparisons, not a universal ranking.

All requests in these phases succeeded. Qwen warm and return outputs matched
within every mode, and all two-model output hashes matched across the three
main modes. The 192-request Llama burst had 3,500 input and 64 output tokens
per request at client concurrency 96. Its median TTFT was 13.7 s for baseline,
14.2 s for kvcached, and 24.4 s for Mooncake. The Store added overhead on
this mostly unique burst. The concurrent per-model throughput figures are
measured over each client's own wall time; they do not sum to a joint rate.

The default warm-Qwen, skewed-Llama, return-Qwen sequence does **not test the
proposed demotion policy**. kvcached peaked at 11,836 MiB on the 23,034 MiB
L4, below physical pressure. Its Qwen return showed no speedup over warm (183
versus 181 ms median TTFT), explained by its documented default retained-prefix
cap of 16,000 tokens per model versus 98,304 warm prompt tokens. Baseline and
Mooncake returned faster; Mooncake made no Store GETs in this sequence, so its
Qwen prefixes were served locally.

A [targeted probe](benchmarks/results/l4_followup/TARGETED.md) raised the
kvcached cap to 200,000 tokens. At GPU utilization 0.85, Qwen return TTFT fell
to 99.5 ms, but GPU peak rose to 19,150 MiB. At a tighter 0.65 budget, a
44-second Llama burst reduced Qwen's return local prefix hits from 65,536 to
7,168 tokens and raised TTFT from 98.0 to 151.4 ms. A control with the same
44-second idle gap retained all 65,536 hits and returned at 98.0 ms. Thus the
Llama burst caused loss of reusable Qwen prefixes under the configured budget.
This establishes the performance motivation for cross-model retention, but the
current telemetry does not show exactly which physical pages were unmapped.
No GPU-to-DRAM demotion or restoration policy was implemented or measured.

For Qwen's 1,024-token shared-prefix phase on this host, baseline, kvcached,
and Mooncake reached 728.6, 797.0, and 724.9 output tokens/s. kvcached
changed Qwen's hybrid attention block size from 544 to 1,024 tokens to align
with its page, yielding 98,304 local prefix-hit tokens versus 52,224 for
baseline and Mooncake. The phase therefore compares complete configurations,
not equal cache granularity. Mooncake made zero Store GETs in this
ample-memory phase. Some Qwen shared-phase output hashes differed across
configurations even at temperature zero; the raw per-request hashes are
retained rather than claiming exact parity for those phases.

### Simple connector composition is not the proposed hybrid

The scripts also enabled kvcached and MooncakeStoreConnector together. Both
models started and returned correct outputs in the single-model 1 GiB pressure
runs. Qwen recorded 65,536 external prefix-hit tokens and 256 Master DRAM
hits, but its second-pass throughput was 216.5 output tokens/s, below Mooncake
alone on the same host (253.5). Llama recorded zero external hits, 12 failed
Store allocation items, and 68.7 output tokens/s on its second pass. In the
two-model combined run, the **6 GiB aggregate Store** (two 3 GiB engine
contributions) had 3,663 failed PUT items and no
GETs; the Llama burst fell to 81.7 output tokens/s. The unmodified composition
can start, but Store capacity and block-layout costs make it a poor
implementation of the proposed design. The adapter below must account for
actual occupied KV bytes per block, capacity, and transfer backpressure before
an offloaded block is treated as retained.

Source review explains a concrete write-amplification mechanism. The Llama
pressure log reports `pools=16 page_bytes=32768`; dense KV data per logical
block is therefore 524,288 bytes. The pinned vLLM 0.30.0
[`RankLocalStoreLayout.register_kv_caches`](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/data.py)
fallback uses each layer view's block stride as its transfer length. That
stride spans the interleaved layers, producing 8,388,608 transferred bytes
per key, or 16 times the dense payload. A CPU layout reproduction supports
this explanation; it does **not** show that a corrected live run recovers GET
hits or improves latency. Raw historical results remain unchanged.

### Experimental implementation checkpoint

`hybrid_cache/` provides checksummed dense multi-group bundles, acknowledged
Store publication, shared admission accounting, bounded asynchronous PUTs,
timed-out read pins, and whole-page independent/joint plans. The scheduler
uses a worker handshake for storage identity: vLLM collapses worker-side
uniform spec wrappers when constructing its scheduler config, so hashing each
side's spec representation independently would produce different Store keys.
Snapshots use an ordered worker RPC and owned CPU buffers before GPU blocks
are freed. The prototype requires a single local worker, synchronous
scheduling, the EngineCoreProc input loop, and equal prefix-cacheable group
block sizes. It rejects null restore destinations rather than writing into
the shared null block. Qwen's sparse recurrent-state boundaries remain a
live integration question, not a validated feature.

Controller telemetry now includes native pool and operation snapshots. Its
resident-byte total includes mapped reserved pages. Logical evictions,
manager page releases, and physical unmaps are distinct: the pinned native
operation API does not expose cumulative physical map/unmap counters, and
the saved samples explicitly mark that limitation. Outstanding plans count
toward the current shortage; stale commands may retry the same page version.
These plans are not physical allocation leases.

Forty-three CPU tests pass, including real CPU tensor restore/corruption tests
with stubbed vLLM interfaces. The native vLLM hash index is used for eviction
snapshots; the pinned native mixin leaves its legacy dictionary empty. CUDA
snapshots and restores batch copies across blocks. Demand reads have a separate
executor; catalog pins protect native lifetime while invalidation immediately
hides failed objects. A persistent WAL connection avoids checkpointing every
small catalog transaction. Donor commands trim the native mapped reserve before
acknowledgment, and reserve reuse does not count as projected GPU growth.

On a fresh `g6.2xlarge` L4, Llama restored 5,040 logical blocks and Qwen restored
64 complete multi-group bundles under 1 GiB KV pressure. Each completed 128
requests, with exact full-set hash parity against same-host baselines. Neither
latest run recorded transfer failures or recomputations. Llama's return p95 TTFT
was 2,301 ms versus baseline's 149 ms; Qwen's was 1,044 versus 199 ms. Dense
owned-buffer transfers are working but expensive at these model sizes. The
10/2/1 ms policy costs remain uncalibrated placeholders; no joint-policy
performance benefit is established. Both pinned model snapshots are present
and fingerprinted. See the [runtime guide](hybrid_cache/README.md).

A first two-model adapter probe exposed a second lifecycle problem: global
Store LRU let Llama's unique-prefix burst replace all saved Qwen objects, even
though GPU demotion and physical reclaim worked. The adapter now gives each
model a protected DRAM retention floor, applies it equally to independent and
joint modes, and lends only space above a donor's floor. Pending deletions no
longer count as retained data when another deletion claims that floor.

With a 2 GiB aggregate controller KV target and 6 GiB Store, the corrected joint
probe retained all 64 Qwen bundles across a 96.38-second Llama burst. Qwen's mapped
KV fell from 2,000,683,008 to 12,582,912 bytes, with 158 confirmed native page-bundle
unmaps. The return restored 64 bundles without recomputation, and all 64 output
hashes matched the warm pass. Return p95 TTFT was 791.1 ms; preserving prefixes
does not establish a latency gain on this small model. This is a mechanism
validation probe with a simple retention safeguard, not evidence of a new
scheduling algorithm or a repeated policy advantage.

### Current integration boundary

kvcached's [connector support matrix](kvcache/docs/PD_DISAGGREGATION.md) lists
`MooncakeConnector` and `MooncakeStoreConnector` as **not covered**. It also
rejects vLLM's `OffloadingConnector` in its own integration. The proposed
combination below therefore needs an explicit adapter and correctness tests.
Merely setting both environment variables starts in the configurations above,
but it is not a supported, efficient implementation.

## Proposed system

```mermaid
flowchart LR
    R[Request router] --> A[Model A engine]
    R --> B[Model B engine]
    C[Conductor prefix index] --> R
    J[Joint reclaim controller] --> R
    J --> G
    J --> X
    A --> G[Elastic GPU KV pool: kvcached pages]
    B --> G
    G <--> X[Eviction and prefetch adapter]
    X <--> T[Mooncake Transfer Engine]
    T <--> S[Mooncake Store: DRAM then SSD]
    S --> C
```

Each model still has its own weights, execution engine, and logical KV block
table. kvcached provides a shared *physical* GPU budget. Mooncake Store keeps
completed, reusable prefix blocks beyond GPU capacity. The adapter binds the
two lifecycles and keeps vLLM's scheduler aware of when a block is resident,
loading, or unavailable. Mooncake Conductor helps the router choose a replica
that already has the longest prefix, while also considering that replica's
current GPU headroom and queue.

### Data path

1. **Lookup.** The router computes a model-scoped prefix fingerprint and asks
   Conductor which engine or Store tier has the longest compatible prefix. It
   selects the engine with the lowest *estimated completion time*, including
   queue, local GPU hit, Store transfer, and recomputation cost.
2. **GPU hit.** The engine pins mapped GPU pages for the active request and
   serves the block without transfer.
3. **Store hit.** The adapter reserves VMM-backed GPU pages, issues an
   asynchronous Mooncake GET into registered buffers, and publishes the blocks
   to the scheduler only after transfer and cache-format validation complete.
   It overlaps transfer with work on other requests.
4. **Miss.** The engine prefills normally. Once a prefix block is complete and
   immutable, the adapter can PUT it to Store asynchronously. In-flight decode
   blocks are not exposed as reusable prefixes.
5. **Cross-model pressure.** When B needs GPU pages, the controller chooses
   donor models and actions for their unpinned prefix blocks together. It may
   keep a high-value A block on GPU, demote it to Store before unmapping, or
   discard it. It never waits so long for a PUT that B misses a hard admission
   deadline; a failed or late PUT falls back to dropping the block. Active
   blocks remain pinned and cannot be reclaimed for another model.

### Placement policy

For each GPU, reserve space for weights, activation peaks, CUDA graphs, and a
safety margin before assigning a KV budget. Give each active model a minimum
needed for its in-flight requests. At each decision interval, choose per-model
GPU quotas and each reclaimable block's action (`GPU`, `DRAM`, `drop`) to
minimize predicted SLO misses and transfer/storage cost under GPU and DRAM
budgets. Estimate value from queued prefix matches, recent return intervals,
prefill cost, transfer latency, and the model's current TTFT slack. Use
hysteresis and minimum residence times to avoid oscillating quotas.

A simple prototype can score each candidate block as
`P(reuse before expiry) × (prefill_time − restore_time) − demotion_cost`.
When B asks for `N` pages, rank all unpinned blocks across donor models by the
loss from removing them, then demote the affordable positive-value blocks and
drop the rest until `N` pages are available. This makes model selection and
cache fate one optimization, rather than shrinking a model first and treating
its evictions as an unrelated side effect. A predictive promotion is worthwhile
only when its expected latency saving exceeds its bandwidth cost and the risk
of displacing another model's currently useful blocks.

For a block of size `B`, estimate:

`restore_time = lookup + B / effective_transfer_bandwidth + map + validation`

and compare it with measured `prefill_time_for_that_prefix`. Retain a lower-tier
copy only when expected saved prefill exceeds PUT and retention cost. Start
with observable queue/recency signals; fit more elaborate return predictors
only after trace replay beats that simple baseline. This is necessary because
predictive tiering and queue-aware eviction are already published.

### Correctness and isolation

Never share KV solely on a human-readable model name. The Store key must include
a namespace and a fingerprint of weight revision, tokenizer and chat-template
revision, attention implementation, KV dtype/layout, block size, RoPE settings,
parallel sharding, and cache-group geometry. Prefix hashes must include token
IDs and positions. Qwen3.5 has both full-attention and linear-attention state;
its cache groups must be saved and restored atomically at valid block
boundaries. Partial or mismatched groups fall back to prefill.

Each page follows `free → mapped → active → cached → offloading → unmapped` or
`loading → mapped`. A generation counter prevents an asynchronous GET or PUT
from acting on a remapped page. Eviction waits for GPU readers and DMA fences;
the Store lease is released only after the local index no longer points to the
object. A lost Master or timeout causes local recomputation, not a returned
partial cache block. Tenant namespaces and quotas apply in both GPU and Store
tiers.

### Implementation stages

1. **Prove connector compatibility.** On one GPU, test `MooncakeStoreConnector`
   with kvcached enabled for each pinned model. Check token parity against
   baseline for cold and restored prefixes. Inspect VMM mapping, memory
   registration, and shutdown behavior.
2. **Add an explicit page lifecycle adapter.** Expose stable block IDs and
   map/unmap callbacks from kvcached, and hook completed prefix blocks into
   Mooncake's asynchronous batch PUT/GET. Pin pages across transfers and add
   counters for hit tier, bytes, wait time, and recomputation.
3. **Add the joint policy.** Expose model quota, queue slack, and prefix reuse
   counters to one controller. Compare a deterministic reclaim/demote score
   against independent kvcached and Mooncake policies, then add prediction only
   if it improves held-out alternating-burst traces.
4. **Add model-aware routing and admission.** Feed Conductor's per-model prefix
   locality and kvcached GPU headroom into a cost-based router. Start with
   single-host DRAM and TCP; then measure RDMA/EFA and SSD deployments.
5. **Validate under contention.** Use alternating bursts between the two pinned
   models, long unique prompts that exceed GPU KV capacity, repeated prompts
   after eviction, and injected Master/transfer failures. Require exact greedy
   token parity where the same engine/kernel configuration allows it.

The rollout gate is p95 TTFT and completed requests per dollar under a stated
SLO, with no correctness failures. The hybrid should also stay within a small
throughput margin of kvcached on all-GPU-hit traffic; otherwise bypass Store
lookups or PUTs on that path. Report memory footprints and failed requests
alongside throughput. Measure at least three repetitions with randomized run
order before making a performance claim.

### Experiment that distinguishes policy from integration

Use the same two pinned models and an alternating sequence: warm Qwen with
reusable long prefixes; give Llama a burst large enough to reclaim Qwen's GPU
pages; then issue the identical Qwen prompts. Vary burst duration, return gap,
reuse probability, GPU budget, and Store capacity. Record the bytes demoted,
dropped, and restored, plus the tier actually hit for each returned prefix.
The revised [`run_multi_remote.sh`](benchmarks/run_multi_remote.sh) generated
the first AWS probe. A lower-budget targeted run then showed burst-associated
loss of Qwen prefix hits, with a matched idle-gap control. The decisive policy
experiment still needs live page-reclaim telemetry and GPU validation of the
experimental demotion and restoration adapter.

Compare five configurations under the same model weights and traffic:

1. Static per-model vLLM GPU slices.
2. kvcached elastic GPU pages with local prefix eviction.
3. Mooncake tiering with static vLLM GPU slices.
4. An independent composition of elastic pages and tiering, if connector
   compatibility can be established; otherwise build the smallest adapter
   needed to make this a valid baseline.
5. The same adapter with the joint donor-model and block-fate policy enabled.

The difference between 4 and 5 is the policy contribution. Report per-model
p50/p95 TTFT, SLO misses, completed requests per dollar, GPU/DRAM peak and
residency, transfer bytes, prefill avoided, and hash parity. Include an
all-GPU-hit case to expose policy overhead and traces with weak model-return
predictability to show when demotion is wasted. If 5 cannot beat 4 under
held-out traces, present the result as an integration study rather than a new
cache scheduler.

## What the current benchmarks do and do not establish

The scripts use the two pinned local snapshots, vLLM 0.30.0, bfloat16,
4,096-token maximum context, and streaming completions. `unique` has distinct
prompts, `shared` repeats a prefix, and `reuse` sends long distinct prompts
twice under a 1 GiB GPU KV limit. Every request and the host logs are saved.
The shared-prefix phase can be served by vLLM's *local* prefix cache; by itself
it does not prove a Mooncake GET. Check Master GET metrics and the reuse phase
before attributing a latency gain to the Store.

The initial L4 measurements and the combined-connector follow-up are single
runs on Spot hosts; the main two-model modes have three balanced-order trials.
They identify major effects and setup failures but do not establish a
production-wide ranking. The checked-out Mooncake source is newer
than the available CUDA 13 wheel used on the host; pin the wheel and retest
after a matching build becomes available.

