# Architecture fidelity and scope audit

Audit date: November 6, 2026 UTC. Branch: `optimize-representative-workloads`.
This is a code, recorded-runtime, and primary-source audit. It does not claim
that the new optimization campaign has completed or that a proposed change
improves serving performance.

**The prototype combines two useful mechanisms, but it is not a reproduction of
the complete Mooncake or Prism system. Engine-level chunked prefill is already
enabled. A full distributed router is not the most urgent missing component on
one L4; coordinating admission across the two engines may still matter.**

## What is faithful, and what is missing?

The relevant paper versions are [Mooncake v5](https://arxiv.org/html/2407.00079v5)
and [Prism v3](https://arxiv.org/html/2505.04021v3). The papers describe larger
systems than the particular libraries integrated here. Importing Mooncake's
Store or Prism's balloon driver does not import their complete control planes.

| Paper component | This project | Consequence for claims |
| --- | --- | --- |
| Mooncake: hash-addressed KV reuse outside GPU memory | Implemented with the native Mooncake Store, model-scoped keys, catalog ownership, checksums, and read pins | A real host-memory KV retention path is present. |
| Mooncake: distributed CPU/DRAM/SSD pool | A same-host DRAM Store is exercised; configuration uses loopback Master addressing and TCP | No measured remote-memory, RDMA, SSD, or distributed-placement result. |
| Mooncake: cache-aware Conductor selecting prefill/decode workers | Not used by the runners; clients choose a fixed endpoint for each model | No cache-aware replica routing or global queue-time/transfer-time choice is evaluated. |
| Mooncake: separate prefill and decode instances | Not implemented; each model engine performs both stages | No prefill/decode-disaggregation claim. |
| Mooncake: chunked pipeline parallelism across prefill nodes | Not implemented | A chunked vLLM request is not a multi-node prefill pipeline. |
| Mooncake: per-layer asynchronous KV load/store overlapping computation | Not implemented by the hybrid connector | Restore and eviction costs do not benefit from that pipeline. |
| Prism: demand-driven virtual-to-physical GPU memory mapping | Implemented using the actual kvcached native allocator and physical caps | This is genuine physical KV elasticity, not just a command-line budget. |
| Prism: lending capacity across different model layouts | Implemented for audited layouts through model-specific page bundles | Capacity changes owner; one model never consumes another model's KV values. |
| Prism: weights and KV both participate in residency changes | The experiment controller manages KV; both models' weights remain resident | The prototype cannot claim the paper's full time/space-sharing behavior. |
| Prism: reusable engine pools and fast weight reactivation | Not exercised | Model activation costs and benefits are outside the current result. |
| Prism: demand-aware model placement across GPUs | Not implemented; placement is fixed | There is no cluster placement result. |
| Prism: shared per-GPU request queue and slack-aware arbitration | Not implemented; separate vLLM schedulers admit their own requests | Memory reclaim is coordinated, but request admission and compute scheduling are not jointly optimized. |

The implementation evidence is direct:

- [Connector initialization](../hybrid_cache/connector.py) pins vLLM 0.30.0 and
  kvcached 0.1.6, requires one local worker per engine and synchronous scheduling,
  and creates the shared catalog/controller.
- Its `snapshot` owns and fences CPU bytes before native reclaim. Its
  `start_load_kv` validates a requested prefix before a packed copy/scatter and
  completion fence. `wait_for_layer_load`, `save_kv_layer`, and `wait_for_save`
  are empty hooks. Thus asynchronous Store PUT publication is present, but
  layer-wise computation/transfer overlap is absent.
- [Control](../hybrid_cache/control.py) exchanges page candidates, commands,
  growth leases, and allocation telemetry. It has no request queue, request
  deadlines, execution-time admission model, or model-placement algorithm.
- [Runner configuration](../benchmarks/run_config.sh) uses the custom
  `HybridConnector` for `independent`/`joint`. The upstream
  `MooncakeStoreConnector` is a separate mode. Neither mode implies that
  `MooncakeConnector` prefill/decode transfer or Conductor routing is running.
- [The two-model runner](../benchmarks/run_multi_remote.sh) launches two fixed
  endpoints, ports 8000 and 8001. Its two engines each perform full inference.

## Chunked prefill: supported and already enabled

Chunked prefill is a scheduling feature: an engine divides prompt computation
across token-budgeted steps and can interleave it with decoding. It is not a
special kind of model weight. The [vLLM 0.30.0 optimization guide](https://docs.vllm.ai/en/v0.30.0/configuration/optimization/#chunked-prefill)
documents the feature and the `max_num_batched_tokens` tuning knob.

The answer for the exact tested models is stronger than assuming a default.
Saved initialization logs explicitly record `enable_chunked_prefill=True`:

| Model | Hardware/cohort checked | Recorded modes |
| --- | --- | --- |
| Llama-3.2-3B-Instruct | L4, legacy retention, trial 1 burst | baseline, independent, joint: enabled |
| Qwen2.5-3B-Instruct | L4, legacy retention, trial 1 burst | baseline, independent, joint: enabled |
| Llama-3.1-8B-Instruct | L40S, legacy retention, trial 1 burst | baseline, independent, joint: enabled |
| Qwen2.5-7B-Instruct | L40S, legacy retention, trial 1 burst | baseline, independent, joint: enabled |

Representative adapter logs are the
[L4 Llama](../benchmarks/results/retention_20261105/l4/raw/results/retention-l4/legacy/r1/targeted/joint/burst/multi/joint/server-llama.log),
[L4 Qwen](../benchmarks/results/retention_20261105/l4/raw/results/retention-l4/legacy/r1/targeted/joint/burst/multi/joint/server-qwen.log),
[L40S Llama](../benchmarks/results/retention_20261105/l40s/attempt03/raw/results/retention-l40s/legacy/r1/targeted/joint/burst/multi/joint/server-llama.log),
and [L40S Qwen](../benchmarks/results/retention_20261105/l40s/attempt03/raw/results/retention-l40s/legacy/r1/targeted/joint/burst/multi/joint/server-qwen.log).
All four have this setting on the initialization line, line 40 in these
adapter logs. The corresponding baseline logs have it on line 11.

This proves the configuration is enabled and the audited runs use supported
model/engine combinations. It does not establish that every prompt was split,
how many chunks it used, or that the chosen chunk size is optimal. The runner
does not explicitly set `max_num_batched_tokens`, and CUDA compilation ranges
are not evidence of the resolved scheduler token budget. Record that resolved
budget and actual scheduled-token counts before attributing performance to
chunk size. `--no-async-scheduling` does not disable chunked prefill; the
recorded configurations demonstrate both can coexist.

Mooncake's paper-level pipeline is different: it streams layer KV between
separate stages and overlaps transfers with computation. The hybrid connector
instead restores a complete validated requested prefix before proceeding.
Also, [vLLM's separate disaggregated-prefill documentation](https://docs.vllm.ai/en/v0.30.0/features/disagg_prefill/)
distinguishes prefill/decode separation from chunk-size tuning. Replacing the
current connector with a distributed pipeline would be a new system change,
not a missing toggle.

## Is a router important on one or two L4s?

There are three different jobs often called “routing”:

1. **Model dispatch:** send a request to the engine for its requested model.
   The current client already does this. With one replica per model there is
   only one correct destination, so another HTTP proxy does not create a
   cache-locality decision or speed up a slow restore. The pinned kvcached
   checkout already contains a [basic model router](../kvcache/controller/router.py)
   and [frontend](../kvcache/controller/frontend.py), if one API endpoint is
   useful for a demonstration. Their sleep behavior needs compatibility checks;
   it is not automatically part of the measured hybrid path.
2. **Per-GPU admission/arbitration:** decide which model's requests should enter
   execution, and when. This can matter on one GPU because the engines compete
   for the same memory and compute. A reclaim controller cannot substitute for
   this decision. Prism includes a shared GPU-level queue; the project does
   not. A small admission experiment could compare FIFO/fair dispatch or
   bounded active requests, while measuring delay from the original arrival.
   Such an experiment is a recommendation, not an implemented or proven win.
3. **Cache-aware replica or prefill/decode placement:** choose among compatible
   destinations using locality, queueing, and transfer costs. This becomes a
   meaningful experiment when a model has multiple eligible replicas/stages.
   It is central to a full Mooncake-style deployment, but outside the current
   one-replica-per-model question.

**Recommendation for the noon deadline:** keep direct model dispatch and
prioritize transfer cost, useful retained prefixes, physical caps, and an honest
trace-backed comparison. If the trace reveals long cross-model queueing or
memory starvation after those changes, add a narrowly scoped admission
baseline. Do not implement a separate distributed router merely to resemble a
paper diagram. A full Conductor, replica placement, or prefill/decode split
would require a separate validation campaign.

Two GPUs do not automatically create a useful routing choice. One model per
GPU gives a valuable isolation/control configuration, but removes the
single-GPU cross-model contention being studied and spends twice the GPUs.
Replicating the same model creates a routing problem but changes the memory
and weight budget. Any comparison must charge the additional resource and
state the changed question.

## What the 16-vCPU limit changes

[AWS's G6 specifications](https://aws.amazon.com/ec2/instance-types/g6/) list
one 24-GB L4 with 8 vCPUs/32 GiB RAM in `g6.2xlarge`, and one L4 with
16 vCPUs/64 GiB RAM in `g6.4xlarge`. Thus the quota can support either one
larger CPU host or two smaller hosts, subject to Spot capacity; it does not
require the project to become a distributed system.

The [versioned vLLM CPU guidance](https://docs.vllm.ai/en/v0.30.0/configuration/optimization/#cpu-resources-for-gpu-deployments)
recommends physical cores for its API server, engine core, and GPU workers.
Two independent one-worker engines nominally have six such processes before
adding the Store and transfer workers. Eight hyperthreaded vCPUs correspond to
four physical cores on the measured host, so CPU contention is a plausible
limitation. This is an inference from process topology and the guidance,
not evidence that CPU starvation caused the measured slowdown.

Keep all policies on the same CPU/RAM host for the main comparison. Record
actual CPU affinity, thread settings, CPU utilization, scheduler latency, and
resolved chunk budget. If stock permits, one 16-vCPU L4 host is a useful
CPU-headroom diagnostic before adding a second GPU. Do not combine its results
with the 8-vCPU cohort and label the difference a cache-policy improvement.
Prism's published evaluation uses substantially larger CPU/memory resources
and H100/NVLink nodes, so its system-level speedups cannot be extrapolated to
this host.

## A defensible problem statement and contribution

**Problem:** fixed GPU KV partitions can strand capacity at an idle model,
while elastic lending can destroy that model's reusable context. A returning
conversation or agent then pays prefill again. Saving the context to host RAM
also costs time, buffers, and CPU work. The decision is which completed pages
to keep, demote, or discard while serving the busy model under a fixed total
memory budget.

**Why it matters:** a deployment with more than one model must choose between
reserved headroom, queueing, transfer work, and future recomputation. Repeated
long contexts make those costs large enough to measure; short output bursts
can also make lending provide little benefit. The target is useful requests
meeting latency goals per GPU/cost, not maximum Store occupancy or isolated GET
bandwidth.

**Honest research question:** under which measured combinations of cross-model
demand, prefix reuse, and transfer cost does joint donor/retention control
improve workload-level SLO attainment over fixed allocation and independent
elastic offload? The new part to demonstrate is the interaction between
cross-model reclaim and completed-prefix retention. GPU ballooning, host KV
caching, routing, and queue-aware scheduling are already prior work. The
current recency/cost heuristic is not a reproduction of either paper's full
scheduler, and this audit does not establish a novel scheduling algorithm.

The old warm/burst/return traces are useful mechanism tests, but they do not
establish production representativeness. The new
[sealed Mooncake plans](../benchmarks/optimization_20261106/plans/mooncake/README.md)
preserve published prefix-block relationships and trace timing after explicit
transformations. They sample about 1% of requests, compose two streams onto
proxy models, compress time, cap lengths, and reconstruct token contents.
Describe their results as a sampled trace-backed composition. The two source
streams do not establish real cross-model demand correlation, and three windows
are workload samples rather than repeated measurements of an identical trace.

## Priorities before the report is finalized

1. Keep the first question explicit: does the recipient's benefit exceed the
   donor's demotion/restore/recompute loss? Measure both sides and all failures.
2. Verify all compared modes have the same resolved chunk settings, physical
   KV budget, model/tokenizer identity, context/output limits, and CPU resources.
3. Separate fresh and reused staging costs, charge prewarm to startup/full-run
   cost, and preserve correctness fences. Report any new end-to-end speedup
   independently from CPU microbenchmark speedups.
4. Distinguish a retained byte from a useful contiguous prefix. Count ordinary
   prefill, GPU hits, and external tokens; inspect GPU/Store identity unions when
   diagnosing holes. A successful GET is not enough.
5. Use bounded admission as a separate ablation if arrival-to-first-token delay
   is dominated by cross-model contention. A basic router is not that ablation.
6. Keep at least static allocation and independent elastic offload as controls.
   Add established tiered-cache baselines only with verified matching budgets
   and semantics. A positive comparison against this prototype alone does not
   establish superiority to complete Mooncake, Prism, LMCache, or HiCache.

No infrastructure was launched or changed for this audit. Only this document
was created.
