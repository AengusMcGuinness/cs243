# Cross-model KV cache reclaim with retained prefixes

Status: design proposal, not an implemented system. Benchmark evidence is in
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
algorithm. The current measurements below establish neither hypothesis: they
are single-model runs. The two-model benchmark must warm A's prefixes, burst B
until A loses GPU pages, and then return to A; `both` and one-way `skewed`
traffic alone cannot test restoration.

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
is inferred from the round-2 gain and still needs confirming with Master GET
counters.

This is the clearest measured benefit for a DRAM tier, while the default workload shows
its overhead when offload does not help. The measured kvcached benefit is a
large reduction in idle GPU allocation at roughly comparable single-model
throughput. Neither result measures a full multi-model production workload.

### Current integration boundary

kvcached's [connector support matrix](kvcache/docs/PD_DISAGGREGATION.md) lists
`MooncakeConnector` and `MooncakeStoreConnector` as **not covered**. It also
rejects vLLM's `OffloadingConnector` in its own integration. The proposed
combination below therefore needs an explicit adapter and correctness tests.
Merely setting both environment variables is an experiment, not a supported
implementation.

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
The revised [`run_multi_remote.sh`](benchmarks/run_multi_remote.sh) generates a
first probe of this sequence, but it has **not run** on an AWS host.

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

The existing L4 measurements are single runs on a Spot host. They are useful
for identifying major effects and setup failures, but do not establish a
statistically significant ranking. The checked-out Mooncake source is newer
than the available CUDA 13 wheel used on the host; pin the wheel and retest
after a matching build becomes available.

