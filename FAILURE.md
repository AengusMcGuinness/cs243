# FAILURE: the current project proves safe integration, not a useful hybrid

Review date: November 6, 2026. Reviewed committed implementation and reports:
[`cb747d9`](https://github.com/AengusMcGuinness/cs243/tree/cb747d9645bba8c5a1190797394c3eb0323454f4).
This is an intentionally critical independent review. It distinguishes measured
failures, code-level defects, plausible explanations, and hypotheses that still
need experiments. It does not assume that a hybrid must have good properties
waiting to be demonstrated.

**Verdict:** The committed prototype has substantial correctness evidence, but
its end-to-end performance hypothesis is unproven and its principal controlled
workloads favor static allocation. The headline benchmark is poorly matched to
the claimed benefit of lending GPU memory. That is a coverage failure, not a
reason to dismiss the measured regressions: the controller also makes genuinely
bad decisions in the tested regime. More correctness runs, bigger models, or a
faster isolated copy do not repair that research argument.

## 1. The project has not answered its most important question

The problem should be stated as follows:

> When one model is busy and another is idle, can we lend GPU KV capacity
> without making the idle model's returning requests so expensive that the
> complete workload loses?

The important outcome is useful work within latency limits per GPU, under
matched total memory budgets. The construction goal, “combine kvcached and
Mooncake,” is not itself a problem statement. GPU elasticity, host-memory KV
caching, prefix hashing, and scheduling already have substantial prior art.
The question is whether their particular interaction produces a measurable
advantage over simpler combinations.

The [midterm](report/midterm_report.tex) does now state a narrower question and
acknowledges the negative result. However, the experimental story still spends
much more effort showing that pages move safely than establishing when moving
those pages is useful. The [engineering report](report/hybrid_report.tex)
documents many completed cases; that count should not be mistaken for broad
performance coverage. Many cases repeat essentially the same short-output,
warm/burst/return shape.

An important motivation would be long-lived conversational or agent contexts
that occupy memory during pauses, while another model needs sustained active
KV capacity. The report needs evidence that this tension actually occurs in
the evaluated workload. It currently demonstrates the donor's loss much more
clearly than the recipient's need.

## 2. What the reported numbers actually say

These are separate, internally controlled cohorts; they must not be pooled into
one hardware/model comparison.

| Cohort | Recipient burst window, static → joint | Donor return p95, static → joint | Workload SLO-good requests/$, static → joint |
| --- | ---: | ---: | ---: |
| L4, BF16 3B pair, original 8K settings | 22.36 → 21.65 s | 91.4 → 2,978.4 ms (**32.6× slower**) | 5,384 → 4,070 (**24.4% lower**) |
| L40S, BF16 8B/7B pair, 8K | 13.45 → 13.23 s | 79.2 → 1,312.9 ms (**16.6× slower**) | 3,258 → 2,820 |
| L40S, BF16 8B/7B pair, 32K | 35.24 → 36.97 s | 116.5 → 5,008.7 ms (**43.0× slower**) | 1,708 → 1,378 |

Sources: [L4 validated summary](benchmarks/results/retention_20261105/l4-resume/RETENTION_SUMMARY.json),
[L40S 8K table](report/figures/hybrid_l40s_8k_retention_table.tex), and
[L40S 32K table](report/figures/hybrid_l40s_32k_retention_table.tex).
The dollar metrics use recorded workload-window cost estimates, not invoices.

The L4 recipient saves about 0.71 seconds, or **3.2%**, on a 22-second burst.
The returning donor is approximately 33 times slower. The precise multiplier
is not literally 100 in this cohort, but the user's order-of-magnitude concern
is justified. This is a performance failure for this workload.

Do not subtract the burst-window saving from the return-p95 penalty and call
the result a total workload cost: a phase duration and a per-request percentile
are different aggregates. The independently computed workload SLO-good/$ metric
already shows that the trade is unfavorable.

The independent composition is even worse: its L4 burst takes 42.76 seconds
and return p95 is 3,266 ms. Joint control removes much of its wasteful demotion
work. Beating this weak implementation does not establish a useful hybrid when
static allocation still wins. It may demonstrate that one bad integration can
be made less bad.

## 3. The main benchmark makes lending optional but makes cache loss obvious

**Measured:** The Qwen warm/return set fits its static 2-GiB share, and the idle
controls return through GPU hits. Six 8K prompts at roughly 36 KiB of KV per
token require about 1.69 GiB before layout/headroom details; the actual fitting
and geometry checks are more important than that back-of-the-envelope figure.

**Measured:** The recipient's 16-request burst produces only 16 output tokens
per request. In the result, elastic lending barely shortens its burst.
See the [workload definition](benchmarks/run_multi_remote.sh) and
[comparison setup](report/midterm_report.tex).

This is not quite “there is no memory pressure.” The adapters demonstrably
unmap donor pages. Four concurrent 8K Llama contexts can also exceed Llama's
static share. The precise failure is that the experiment does not show that
this pressure is an important throughput or latency bottleneck for the static
baseline. Short decoding gives extra active KV capacity little opportunity to
repay the damage to the donor.

The benchmark therefore asks: *what is the cost of reclaim when the donor's
returning set would otherwise remain on the GPU?* It answers that question
well enough to reveal a large regression. It does not establish the motivating
claim that static partitioning strands valuable capacity and limits service.

This result should remain as a **no-benefit/regret test**. A sensible controller
should recognize such a regime and avoid harmful lending. Replacing it with a
handpicked synthetic winner would hide a real weakness. A performance argument
needs both a beneficial pressure regime and this unfavorable regime, with the
boundary between them explained.

## 4. The benchmark is too small and too closed-loop for a production-tail claim

Return p95 is calculated from **six return requests in each trial**, then
summarized over three trials. That is essentially a near-maximum of a tiny
phase, not a stable characterization of a production tail. Three repetitions
do not turn six observations per return phase into a large latency population.
The larger 32K comparison has only two returning prompts per case.

The size is sufficient to expose multi-second losses against roughly
90-millisecond hits. It is insufficient to support claims about precise p95,
equivalence, generalization, or rare stalls. Report every request and the trial
range, and describe the scope plainly.

The [old client](benchmarks/serve_compare.py) also submits work through a fixed
thread pool. Request timing starts inside each worker, after any wait in that
client's executor queue. It does not preserve an independent production
arrival process or include that initial queue delay. Under saturation, such
closed-loop traffic can conceal the backlog and deadline failures that a
memory-sharing system is meant to prevent. A finite batch duration remains a
valid measurement; calling its latencies representative of an offered-load
service is the mistake.

All policies need the same offered arrivals, end-to-end timing from intended
arrival, deadline handling, and failure accounting. Completed-request p95 alone
can look better if a system fails or rejects its hardest requests.

## 5. There are real implementation and policy weaknesses

### 5.1 The controller does not decide whether lending is worth doing

The [selector](hybrid_cache/core.py) minimizes expected donor loss per released
GPU byte once memory is requested. The [controller](hybrid_cache/control.py)
queues reclaim to cover that shortage. It does not estimate the recipient's
queueing benefit, compare that benefit with donor loss, or choose to keep the
donor cache and queue the recipient instead.

That missing decision matters directly in the headline workload: lending gains
little, yet the donor is still sacrificed. Optimizing which donor loses is not
the same as optimizing whole-workload SLO attainment.

### 5.2 The “probability” is an unvalidated recency rule

The return estimate is `exp(-age / H)`. It is not trained, calibrated against
observed return frequencies, or validated on held-out traces. In the original
L4 setting, the [Qwen costs](benchmarks/calibration/l4-3b-8k.json) require a
return probability above approximately 0.859 for demotion to be worthwhile.
With `H=60 s`, the rule crosses that threshold after **9.12 seconds**.

The workload deliberately brings Qwen back after a much longer Llama burst.
The policy thus discards data the experiment subsequently requests. The
original joint run repeats **84.4%** of return prefill; that is not merely a
slow restore of otherwise perfectly retained contexts.

The longer horizon reduces repeated L4 prefill to 28.4%, but return p95 remains
about 2.87 seconds. Therefore “fix the probability” is not an adequate complete
explanation or a demonstrated remedy.

For the larger models, the calibrated one-future-use demotion cost exceeds
prefill-minus-restore savings even when return probability is one. Under those
coefficients, no probability tuning makes demotion profitable. Possible
explanations include an expensive implementation, an inappropriate marginal
cost estimate, or too little reuse to amortize the copy. They require separate
measurements; simply increasing `H` cannot solve the inequality.

### 5.3 “Joint” does not govern every important eviction choice

In the reviewed [allocator path](hybrid_cache/connector.py), after ordinary
growth is denied, local cached slots are counted before global planning.
An allocation that can reuse local slots may then request zero additional
bytes, bypassing useful cross-model donor selection. The local eviction path
also uses a one-use cost comparison when no forced global action exists,
rather than the global age-weighted choice.

These behaviors are visible in code. **Their causal contribution to the
measured p95 loss has not been established.** They should be instrumented and
ablated, not promoted from plausible explanations into proven causes. A new
“global-first” path also needs pending-command tests: otherwise it can request
a remote eviction, fall back to local eviction, and pay for both.

### 5.4 The transfer implementation is expensive where latency matters

The initial profile spent 7.10 seconds in thousands of catalog pin/unpin pairs,
versus 0.882 seconds in native GET and 0.264 seconds in GPU upload. Those
per-block catalog operations were an implementation bottleneck and were
improved. The [later first-use profile](report/hybrid_report.tex) still includes
large read/validation and owned CPU allocation/assembly spans: Llama's
instrumented 32K restore records 2.84 seconds in each of those categories,
versus 0.40 seconds in H2D. These inclusive spans overlap and must not be added.

The committed packed path allocates a pinned slab per restore and performs
many CPU assembly operations. Eviction still waits for the owned D2H snapshot
and packing boundary. Correct ownership is necessary, but the chosen safe
implementation is not close enough to a hardware-bandwidth argument to excuse
its overhead as unavoidable DRAM latency.

Do not blame raw TCP based on “bytes divided by extra return time.” The report
correctly retracts that interpretation. The native-read microbenchmark also
uses a local memcpy path, so it does not establish multi-host TCP throughput.

## 6. Integrating two libraries is not reproducing the two paper architectures

[Mooncake](https://arxiv.org/html/2407.00079v5) combines KV storage with a
Conductor, separate prefill/decode resources, and transfer/computation overlap.
This prototype exercises a same-host Store and a custom synchronous connector.
Its `wait_for_layer_load`, `save_kv_layer`, and `wait_for_save` hooks are empty.
It does not obtain the paper's streamed per-layer data path or disaggregated
scheduling simply by importing Mooncake.

[Prism](https://arxiv.org/html/2505.04021v3) combines ballooning with model
residency/placement and shared request arbitration. The prototype keeps both
models' weights resident and runs independent engine schedulers. Importing
kvcached supplies a real memory mechanism, not that complete policy system.

These omissions do not make a one-GPU class project invalid. They make broad
“Mooncake + Prism” performance claims invalid. The honest scope is a local
completed-prefix retention policy integrated with physical KV elasticity.
That narrower question still needs evidence beyond a weak independent baseline.
[LMCache](https://arxiv.org/abs/2510.09665v2) already supplies external KV reuse,
optimized movement, and orchestration interfaces; novelty cannot rest on
offloading or a control API alone.

**Missing engine chunked prefill is not an explanation.** Locally archived
startup logs for all four tested models and baseline/independent/joint modes
record `enable_chunked_prefill=True`. Those full logs are private/local
artifacts rather than tracked files in this review branch. Engine compute
chunking is distinct from the layer-wise transfer overlap omitted above; see
the [versioned vLLM guide](https://docs.vllm.ai/en/v0.30.0/configuration/optimization/#chunked-prefill).
The actual chunk token budget and execution behavior should still be recorded.

A separate network router is low priority with one replica per model: dispatch
is already determined by model identity. Local cross-model admission and
queueing decisions can matter even on one GPU. Building a router before showing
a useful memory trade would risk adding infrastructure around an unproven policy.

## 7. The positive-looking microbenchmarks have narrower meanings

The isolated Qwen 3B 32K result—1.43-second restore versus 6.62-second cold
prefill—shows that **a ready DRAM prefix can beat recomputation**. The
[sweep method](benchmarks/restore_sweep.py) resets GPU state and drains writes
outside the timed return. It does not establish that paying the original
demotion plus restoration is profitable over the full workload, and it does
not beat an already GPU-resident hit.

Likewise, the diagnostic progression from 167 to 661 MB/s spans revisions that
restore different payload totals (2.03 versus 1.48 GB). It is useful profiling
evidence, not a clean matched-byte fourfold causal serving speedup.

The new optimization work under `optimize-representative-workloads` was not
committed in the reviewed main snapshot. Reusable slabs, batched metadata,
faster donor selection, and CPU assembly improvements are plausible repairs.
CPU benchmark gains do not prove CUDA or service-level gains; PyTorch's pinned
allocator behavior, first-use costs, complete validation, and resulting cache
decisions still have to be measured on the actual GPU. This review credits no
pending optimization as an established end-to-end win.

## 8. Hardware and accounting choices limit attribution

- Later L4 horizon variants run on a different host with 64 rather than 32 GiB
  RAM. Static controls drift by less than 1%, but that does not eliminate an
  offload-specific host effect. Those variants cannot provide a clean causal
  horizon comparison.
- Moving from 3B/L4 to 8B+7B/L40S changes models, GPU compute speed, KV geometry,
  CPU resources, and host RAM. It tests another feasible configuration; it
  cannot isolate “a larger model fixes DRAM” or “a faster GPU fixes restore.”
- The larger 32K comparison reports at most 27.2 GiB sampled process-tree PSS on
  a 128-GiB host. Those runs do not establish host-RAM exhaustion.
- The fixed KV caps are useful controls, but the report does not establish a
  deployment's maximum feasible capacity or an optimal static partition. Show
  results against a reasonable static split and record weights, runtime memory,
  temporary slabs, and active KV separately.
- One-second GPU samples can miss short transfer-allocation peaks. A shared
  mapped-KV cap is not a whole-device memory bound.
- Workload-window SLO-good/$ omits startup and other setup costs. Keep it, but
  report full-run accounting too. A fast return obtained by prewarming at
  startup must charge that prewarm somewhere.

These limitations are mostly disclosed in the engineering report. Disclosing
them is good scientific practice; it does not turn the resulting comparisons
into stronger evidence than they are.

## 9. The new production-derived replay is better, but still not decisive

I inspected the in-progress fixed Mooncake plans outside this branch at review
time. Their hashes are:

- `d93efdfc2f58aa5f9dda0805b8cbb982c181417ea03ea57ba339cbd9cdd25653`
- `8780c3686f419cb22b9899b1deda8e9efe9725a2e0dc9fcee59e56e8beb020e8`
- `a95b270eb23c13c9987689e4781d73fe7a67df79c86e63f2549670e08ea03d1f`

They retain 75/82/106 requests from three 900-source-second windows. They
preserve selected published 512-token prefix equalities and use open-loop
arrivals. Average requested outputs are about 349/381/357 tokens, addressing
the old 16-output-token limitation. This is a substantial methodological
improvement.

But only 0.887–1.102% of source requests are retained. Group-based sampling can
preserve selected returns while removing competing contexts; that changes the
working set and pressure, not just experiment duration. Inputs are clipped in
18.9–34.7% of retained requests, removing approximately 25–32% of their original
input tokens per window. The lost long tails are precisely where memory
capacity can matter most.

The two source streams have no published model identities; assigning them to
the proxy Llama/Qwen models and superimposing them invents a cross-model demand
composition. Token contents are reconstructed, time is compressed, and each
window starts cold. The result is a **sampled, transformed, trace-backed
composition**, not a faithful replay of an observed multi-model deployment.

The plans' 32–38% repeated-block fractions are potential reuse, not measured
GPU/Store hits. Three different windows provide workload coverage, not three
repetitions of a single workload. A single offered load also does not establish
a capacity frontier. This replay can support scoped results only if the actual
pressure, reuse, queueing, and failures are measured after all transformations.

## 10. Minimum experiments and fixes, in priority order

| Priority | Required evidence | Pass/fail decision |
| --- | --- | --- |
| **P0: prove a relevant bottleneck** | On one matched host, sweep at least a few prespecified arrival rates or active-KV demands. Record static queueing/preemption/admission failures, active KV, mapped pages, completed tokens, and decode latency. | If static is not meaningfully constrained, the experiment cannot demonstrate lending value. Keep it as a regret control. |
| **P0: separate elasticity from retention** | Compare static/no offload, audited elastic/drop-only, and audited elastic/retention. Add static/offload and a strong established tier baseline when feasible. | The hybrid must improve over the relevant simpler mechanism, not just its own slow independent implementation. Bare `kvcached` flags are not a verified shared hard-cap baseline. |
| **P0: measure complete workload outcomes** | Identical open-loop offered arrivals; per-model and aggregate TTFT/E2E, decode latency, all-request SLO attainment, failures, throughput, and full-run cost. | A gain cannot rely on omitting queued time, rejected requests, donor regressions, or startup work. Define the target before seeing results. |
| **P0: audit useful data** | Record GPU and Store block identities together at workload boundaries, contiguous reusable prefixes, actual token sources, local reuse, queued/executed reclaim, and failure reasons. | Retained bytes, GET counts, and zero fallback errors alone do not prove useful cache retention. |
| **P1: establish the physical cost floor** | Matched-byte cold/warm D2H, packing, catalog, GET/validation, pinned assembly, H2D/scatter, and fences, including full save→return cycles and repeated reuse. | If complete transfer cost exceeds avoided computation and no recipient benefit compensates, do not demote. Faster isolated GET is insufficient. |
| **P1: test a memory-demanding mechanism case** | Keep the original trace as a negative control; add a prespecified long-output/concurrent burst and repeated returning prefixes. For example, vary 16 versus 512 outputs with all budgets fixed. | Show that lending changes a measured memory bottleneck and that its gain repays donor loss. A synthetic win alone remains a mechanism result. |
| **P1: add limited repetition and sensitivity** | Repeat one fixed trace window under each policy; vary offered load and document unmodified versus transformed trace statistics. | Report uncertainty and negative regions; do not label three distinct windows independent repeated trials. |

Fix the expensive implementation paths and instrument allocator decisions before
retuning an unvalidated reuse heuristic again. Compare lending with queueing;
otherwise the policy lacks the option that the current results favor. Preserve
checksums, owned snapshots, pins, and completion fences while optimizing their
placement and amortization.

## 11. What the final report may honestly conclude

The existing evidence supports: **safe physical KV sharing and external prefix
restoration work for the audited configurations; isolated ready-prefix restores
can beat recomputation; the tested joint policy improves over a costly
independent composition but loses to static allocation on the reported
co-location workloads.**

It does not support a demonstrated production p95 improvement, a cost-efficient
hybrid serving system, reproduction of the complete Mooncake/Prism architecture,
or a validated new scheduling algorithm.

There are two acceptable outcomes after the decisive experiments:

1. A repeatable benefit in prespecified pressure/reuse regimes, together with
   an explanation of why the present failure regime remains unfavorable.
2. A negative result: on this hardware and implementation, the integration
   costs or weak control policy prevent a useful gain. Then narrow the claim
   and report that boundary instead of claiming the benchmark merely failed
   to showcase an inherently good hybrid.

**The current project has earned a correctness claim. It has not yet earned a
performance-success claim.**

## 12. Comparison with `dylan-is-cool:report/analysis_issues.md`

This comparison pins Dylan's analysis to
[`6afa66598b2e70b5108ecadf9cc15e6dff126f9a`](https://github.com/AengusMcGuinness/cs243/blob/6afa66598b2e70b5108ecadf9cc15e6dff126f9a/report/analysis_issues.md).
That commit adds the analysis document directly above the same `cb747d9`
implementation reviewed here. The disagreements below therefore concern the
interpretation of the same evidence, not different implementation versions.

### Where the reviews agree

Both identify the central experimental imbalance: static preserves Qwen's
returning context on the GPU, and the recipient's short-output burst does not
show a sufficient benefit from borrowing memory. Both identify synchronous
demotion, fresh staging allocations, and a lack of explicit prefix-chain value
in victim selection as useful places to investigate. Both correctly reject the
idea that faster restoration automatically matches a GPU-resident hit.

Those agreements are substantial. Dylan's document is a useful engineering
hypothesis list. However, several of its strongest “root cause,” priority, and
forecast statements go beyond the evidence or conflict with the recorded run.

### Claims that need correction or qualification

| Dylan's claim | Assessment against the reviewed evidence |
| --- | --- |
| Joint loses because it must restore from DRAM while static needs no restore. | **Incomplete diagnosis.** Static does get GPU hits, but joint repeats **84.4% of return prefill**. Much of the useful context was discarded, not successfully preserved and merely restored slowly. Normal cache-miss prefill must be separated from transfer latency and load-failure fallback. |
| The current burst has 16 concurrent Llama requests and therefore needs about 14.68 GiB. | **Incorrect concurrency.** The [sealed manifest](benchmarks/results/retention_20261105/l4/raw/results/retention-l4/legacy/r1/targeted/joint/burst/manifest.json) sets 16 requests at **concurrency 4**. Four 8K contexts at 112 KiB/token represent about **3.5 GiB** of prompt KV, before growth/headroom. The argument that the measured burst inherently requires 16 simultaneous contexts does not apply. |
| Calibrated costs may not have been wired in and fabricated defaults may explain most of the regression. | **Resolved for the cited campaign: calibration is wired in.** The [sealed config](benchmarks/results/retention_20261105/l4/raw/results/retention-l4/legacy/r1/targeted/joint/burst/multi/joint/hybrid-config.json) contains `costs_are_calibrated: true` and the measured per-model entries. Connector initialization applies `c.update(c.get("model_costs", {}).get(self.model, {}))`. Top-level fallback values coexist with those overrides; finding defaults in source is not evidence that a measured run used them. Cost *quality and marginality* remain legitimate concerns. |
| A zero GPU floor means Qwen gives everything and its whole GPU allocation is evicted. | **Permission is not the observed outcome.** Zero permits full reclaim, but all three original joint burst runs still report **432 MiB mapped to Qwen after the gap**. Those bytes do not prove useful warm prefixes survive, but they refute the stronger claim that every byte of its GPU allocation disappeared. |
| A 1-GiB floor will preserve roughly 1 GiB of hot context and make returns GPU hits. | **Unverified proposal.** The floor protects an allocation amount, not particular complete hot prefix chains. One GiB is also smaller than the warm set. A floor can reduce lending and approach static behavior; its benefit, chosen value, and donor/recipient trade must be measured. It does not guarantee the claimed hit pattern or latency. |
| Prefix fragmentation explains the measured 84.4% repeated prefill, and the longer horizon confirms this. | **Causality is unproven.** Prefix-unaware selection and stopping at a Store gap are code facts. The audit excludes GPU blocks, however, and the recency/cost rule already drops valuable Qwen data after about 9.1 seconds. Matching can also start after an existing local prefix, not necessarily position zero. Changing the horizon changes retention without adding prefix awareness, and its later host/RAM change is a confound. A joint GPU/Store identity audit and an isolated victim-selection ablation are needed. |
| The two-restore cap causes queueing under ordinary concurrent requests. | **Wrong description of the code path.** The reviewed gate returns `None`; that is a failed load/recompute path, not an explicit queue. It also bounds native reads left running after timeouts. Worker loads are processed serially in `start_load_kv`. Crucially, the original joint return runs report **zero load-failure recomputations**. The gate is a diagnostic target, but it is not an established explanation of their 84.4% ordinary prefill. |
| A 1.50 s read/validation + 1.42 s assembly + 0.14 s H2D breakdown explains roughly 3 s p95. | **Mixed experiment and invalid aggregation.** These figures are from a separate, instrumented **Qwen 7B/L40S 32K** diagnostic, not the L4 3B/8K return comparison. The report explicitly says spans overlap and must not be summed. An instrumented request's path time is also not the six-request cohort's p95. |
| The isolated 1.43 s Qwen restore shows the L4 8K return path is about 15 times slower than its 91 ms GPU hit. | **Mismatched lengths.** The 1.43 s figure is a roughly **32K** isolated request; the 91 ms result is the **8K** co-location return. The qualitative point that a ready GPU hit is cheaper is sound; the ratio is not a matched-path comparison. |
| `protocol="tcp"` means all same-host payloads traverse loopback, and switching to shared memory is a configuration-only fix. | **Not established.** A TCP configuration does not identify the native path of every local read. The reported native microbenchmark enables local memcpy, while that benchmark does not establish all cross-client behavior either. Verify the actual transfer path and the exact pinned Mooncake build's shared-memory allocation/registration requirements before calling this a drop-in fix. |
| Raising the read cap, pooling, and transport changes should reduce latency by 35–45%; combining fixes should reach roughly 300–500 ms. | **Unmeasured forecasts.** No matched GPU/request experiment in that document supports those numbers. Raising concurrency can increase CPU contention and outstanding read memory. A large fraction of the workload recomputes instead of loading, so a transfer-only percentage cannot be applied directly to return p95. |

The [retry readout](benchmarks/results/retention_20261105/l4-resume/LOAD_RETRY_READOUT.json)
is particularly important when evaluating the concurrency/TCP explanation:
seven generic batch-miss/timeout events affect two independent-policy requests
across the full L4 matrix, and native GET-failure/Store-miss counter deltas are
zero in those windows. It does not identify a transport timeout and does not
explain the joint policy's principal ordinary cache misses.

### Useful proposals, with their costs restored

**Pre-copy/write-through:** Moving ownership acquisition before urgent reclaim
is a reasonable idea, not an established 180-line optimization. A dedicated
stream still needs producer ordering, a stable block generation, reserved host
capacity, completion tracking before GPU unmap, and safe failure handling.
Proactive copying can also write many prefixes never reused, consume bandwidth
during useful computation, and increase Store churn. Measure the complete work
and wasted-copy fraction. The cheap-unmap claim applies only when the required
safe copy is already complete.

**Prefix-aware retention:** Preserving useful contiguous prefixes is relevant,
but “keep heads, evict tails” needs a well-defined objective under whole native
pages and shared prefix trees. A physical page may contain several prefixes;
retaining heads can strand bytes or give one model disproportionate protection.
The existing fragmentation hypothesis merits an identity audit before a large
new policy implementation is treated as the cure.

**More demanding workloads:** Longer outputs and a larger reusable working set
are sensible tests. Requiring static to restore as well is not a fairness rule:
the original case remains a legitimate test of whether lending was worthwhile.
Include both regimes. The proposed new trace replay already has much longer
outputs; its transformed working set and actual pressure still need inspection.

### What each review covers that the other largely misses

Dylan prioritizes a compact list of possible engineering changes and their
rough implementation effort. This review puts more weight on:

- The missing decision to **queue rather than lend**, including the recipient's
  benefit in the objective.
- The distinction between an unvalidated recency estimate, calibrated marginal
  cost, and a useful complete prefix.
- The local-allocation path that bypasses global victim ranking.
- Six-request p95, closed-loop hidden queue delay, and failure denominators.
- Missing matched elastic/drop-only and static/tiered baselines.
- Architecture omissions, prior-art boundaries, and why a standalone router or
  enabling already-enabled compute chunking is not an immediate remedy.
- Confounded hardware/RAM cohorts, isolated timing boundaries, and the limits
  of the new heavily sampled production-derived composition.

**Recommended synthesis:** retain Dylan's synchronous-copy, staging-pool, GPU
floor, and prefix-awareness ideas as testable candidates; remove unsupported
latency forecasts and the contradicted calibration/concurrency explanations.
First demonstrate the static bottleneck and audit useful prefixes, then run
matched ablations with complete workload metrics. Treat the current negative
result as a real failure to avoid, not an obstacle to making the system look
successful.
