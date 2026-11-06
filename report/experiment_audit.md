# Experiment and report audit

Audit date: November 5, 2026. This is a review of the committed evaluations
and the fixed, as-yet-unmeasured trace protocol on
`optimize-representative-workloads`. It changes no implementation or AWS
resources. Architectural scope is covered separately in
[architecture_fidelity_audit.md](architecture_fidelity_audit.md).

## What the existing results actually establish

The end-to-end performance experiment fails for its tested workload. Correct
outputs and enforced GPU budgets make that result credible; they do not make
it a performance success. Joint control improves substantially over composing
the two mechanisms independently, but does not improve over the static
allocation that a user could deploy instead.

The principal same-host L4 cohort in the
[retention summary](../benchmarks/results/retention_20261105/l4-resume/RETENTION_SUMMARY.json)
contains three repetitions per mode and paired burst/idle conditions. These
are the `legacy` rows, rather than the separate earlier campaign:

| Median across three repetitions | Static | Independent | Joint |
| --- | ---: | ---: | ---: |
| Llama burst duration | 22.36 s | 42.76 s | 21.65 s |
| Returning Qwen p95 TTFT | 91.4 ms | 3,266 ms | 2,978 ms |
| Return tokens requiring prefill | 0.2% | 95.2% | 84.4% |
| Workload-window SLO-good requests/common-rate dollar | 5,384 | 2,899 | 4,070 |

Joint saves approximately 0.71 seconds, or 3.2%, on the burst relative to
static, while returning-request p95 becomes 32.6 times larger. It also
delivers fewer requests meeting the 1-second TTFT limit per common-rate dollar.
The main L4 result is therefore a large regression, although “100 times” is
not the ratio in this cohort. The 8K and 32K larger-model joint/static return
ratios are approximately 16.6 and 43.0, respectively; those results also fail
to demonstrate an end-to-end win.

The experiment has useful controls. Models and runtime versions are pinned;
the static shares sum to the same 4-GiB physical KV limit available to the
elastic modes; native mappings, donor activity, output parity, and idle
behavior are checked. Mode order is randomized within each repetition.
All 1,512 requests in the legacy comparison complete with matching outputs.
Safe fallback/retry costs remain in the measured independent-mode runs.
These support a narrow causal conclusion about this implementation and this
trace, rather than a general claim about all elastic KV systems.

Two features make this a particularly unfavorable test of lending. The six
8,192-token Qwen prefixes fit within Qwen's static 2-GiB share: idle controls
recover all 49,056 expected cached tokens. The competing Llama burst produces
only 16 output tokens per request. Static therefore preserves cheap GPU hits,
while lending pays donor eviction, possible save, and later restore or
recompute costs for little measured recipient benefit. This exposes a real
bad policy decision. It does not test the full capacity or load range in
which static partitioning might strand necessary memory.

P95 need not improve for every returning request: a system could deliberately
trade a donor's latency for enough additional useful work elsewhere. But the
trade must be explicit and measured across **all offered requests**, with
per-model fairness. Here neither the combined SLO metric nor return latency
justifies the trade. A faster GPU hit is an appropriate baseline, not an
unfair comparator to DRAM.

## What the other measurements can and cannot show

**Small tails.** A return phase has only six requests, run three times. Its
interpolated p95 is dominated by the slowest one or two observations. The
joint trial range of approximately 2.935–3.005 seconds, versus static's
91.1–92.8 milliseconds, makes the large regression clear. It does not
estimate a production p95 or support precise tail confidence intervals.
Report the six samples, trial ranges, and medians; do not pool requests into
an apparent large independent tail sample.

**Restore opportunity is conditional.** The isolated sweeps show that an
already-saved prefix can beat cold recomputation. For example, Qwen3B at
about 32K has median restore TTFT 1.434 seconds versus 6.620 seconds cold.
The corresponding experiments reset GPU cache state and exclude prior
demotion/write draining from return TTFT. That answers “can reading this
stored prefix help this return?” It does not establish that lending memory
and creating the saved copy pays for itself. For one future use, saving is
worthwhile only if its cost is less than recompute cost minus restore cost;
reuse frequency and the recipient's capacity benefit then determine the
complete decision. Count saves, restores, recomputation, wasted saves, and
prefix returns separately.

**Transfer profiles are diagnostic.** Reported effective restore rates
increase from about 167 to 661 MB/s across successive implementations, but
asynchronous publication also changes restored bytes from about 2.03 to
1.48 GB. These are not a clean matched-byte speedup experiment. Inclusive
worker spans overlap and cannot be summed as elapsed time. The native GET
microbenchmark uses local memory copies, so its GB/s rate is not a measured
same-host TCP rate. Pooling/direct-buffer improvements need matched payload,
cache state, first-use versus reused-buffer, and CUDA-completion evidence.

**Retention tuning helps without reversing the verdict.** Extending the
recency horizon reduces joint repeated prefill from 84.4% to 28.4%, but
return p95 remains around 2.875 seconds and common-rate goodput remains below
static. Some later horizon cases run on a replacement host with 64 rather
than 32 GiB of RAM. CPU options expose eight vCPUs in both, but physical host,
RAM, and actual instance price change. Fresh static controls differ by less
than 1%; they do not remove an offload-specific RAM/CPU confound. Preserve
the chronology and separate host groups rather than attributing the complete
cross-host difference to the horizon.

**Cost needs its time boundary.** Workload-window good requests per dollar
is useful for a continuously running service, but excludes initialization,
cleanup, archival, and idle instance time. Keep it distinct from full-run
goodput and from the AWS bill. For example, legacy full-run medians are about
2,384/static and 1,968/joint, below their workload-window values. Common-rate
normalization is a hardware-controlled comparison; replacement-host actual
pricing is a different calculation. Neither should silently replace the
other. Charge explicit prewarming to startup and report its amortization.

The [midterm](midterm_report.tex) and
[engineering report](hybrid_report.tex) already acknowledge the negative
result. Their next revision should lead with this finding and the precise
memory-lending hypothesis, rather than making correctness/test counts the
answer to a performance question. Keep the earlier campaign's similarly
named numbers distinct from the later retention cohort.

## Assessment of the new twelve-case primary evaluation

The [fixed protocol](../benchmarks/optimization_20261106/README.md) is a
substantial improvement: three prespecified plans, each run with static,
independent, joint-fresh, and joint-pooled, use production-derived arrivals,
request lengths, and published prefix identities. The
[trace provenance](../benchmarks/optimization_20261106/plans/mooncake/README.md)
is explicit. Average output lengths are approximately 349, 381, and 357
tokens, addressing the old 16-token limitation. The comparison can answer
whether the complete optimized candidate improves this fixed trace
composition at this GPU cap and offered load. It must report failure if it
does not.

The protocol's important limits are:

- The 75/82/106 requests are three different workload windows, not three
  repetitions of the same experiment. A common directional improvement is
  useful evidence, but does not establish a confidence interval or a
  capacity/load frontier.
- Published Mooncake data supplies no original prompt text or model IDs.
  Mapping conversation to Llama3B and tool-agent traffic to Qwen3B, then
  superimposing them, is experimental. It does not establish the correlation
  of two models' demand in a production deployment.
- Deterministic token reconstruction preserves the published 512-token
  prefix equality. It does not preserve semantics or identify sharing below
  that resolution. Group sampling retains about 1% of source requests;
  time compression, cold starts, and input clipping of 18.9–34.7% of requests
  materially change memory demand and reuse.
- The stated 32.3–38.1% repeated-block fractions measure potential reuse
  within the sampled history. They are not actual GPU/Store hit rates or
  proof that a donor's retained prefix is requested after lending.
- Joint-fresh versus joint-pooled changes both transfer assembly and reclaim
  ordering. It tests a combined candidate, not the independent contribution
  of pooling. Common catalog improvements also mean joint-fresh is not a
  byte-for-byte replay of the old runtime.

[Replay](../benchmarks/trace_replay.py) correctly retains intended arrivals,
counts queue time in TTFT, forces and verifies output lengths, and records
overload/deadline failures. Its main metric requires TTFT at most five seconds
and average decode time at most 100 ms/token across all offered requests;
the one-second TTFT sensitivity is helpful. This makes it possible to reject
a “faster” system that simply drops more work.

All reported latency percentiles are explicitly **successful-only**. Publish
completion/failure counts and all-offered SLO attainment immediately beside
them; lower successful-only p95 under overload can be a censoring artifact.
TPOT is an average across each response through stream completion, not a
tail inter-token-latency measurement. Output parity is checked only on shared
successful requests, with coverage; it cannot validate a request for which
the comparator failed. Keep client and server queuing distinct where server
telemetry permits.

The twelve cases are a defensible primary result by the deadline. They do
not, alone, establish that memory lending caused an improvement. To make
that explanation credible, align request timestamps with physical GPU bytes,
growth denials, donor actions, Store bytes actually ready, later prefix
returns, cached tokens, and recomputed tokens. Report whether static reaches
its local cap while aggregate free capacity exists. Otherwise a null result
could mean either that lending is expensive or that this load never needed
it; a positive result could instead come from unrelated runtime overhead.

## Priorities before noon, and the remaining decisive experiments

First finish the fixed twelve cases, including failed cases, before choosing
another workload. Preserve the sealed plans and run order; archive outputs
and host/configuration evidence per case. Report per-model and aggregate
SLO attainment, successful-only TTFT/TPOT with failure counts, and complete
startup/workload/drain costs. Verify actual caps and temporary staging bounds
alongside throughput. An optimized implementation that remains slower is a
valid result and must stay visible.

**One additional cheap sensitivity, declared before inspecting primary GPU
outcomes:** replay the already-fixed middle window at twice its primary
arrival rate, once each for static and joint-pooled, with all other settings
unchanged. Its 300-second arrival span becomes 150 seconds; include the full
drain. Label this a load sensitivity rather than an additional production
trace or replication. Do not search several factors and publish only a win.
This pair tests whether the fixed trace moves toward queue/capacity pressure
and whether the candidate delays or hastens SLO collapse. One extra point
does not establish the entire saturation curve. If time is exhausted, the
complete primary matrix has priority over this pair.

The minimum convincing follow-up study, beyond the deadline-sized result,
needs a small prespecified sweep of GPU KV cap, offered load, and concurrency,
with short and long outputs. Sweep one variable at a time around the current
configuration, keep prompt/return identities fixed, and repeat paired cases.
Show both an underloaded condition and the point at which static queues or
cannot admit work. A mechanism test may deliberately exercise a long-lived
decode or returning prefix, but should be labeled synthetic and kept beside
the production-derived results, not substituted for them.

Separate three mechanisms: (1) capacity lending with evicted prefixes dropped,
(2) the same lending with saves/restores, and (3) static allocation. A matched
elastic-drop control must retain the hybrid controller's aggregate physical
growth leases; the runner's bare `kvcached` mode does not by itself establish
the same shared cap across engines. Record recipient queueing saved against
donor save/return penalties, including wasted saves and unused donated memory.
Repeat matched-byte transfer measurements with fresh and reused buffers,
keeping all synchronization and copy costs inside the relevant boundary.

The honest final question is: **Under which memory pressure and prefix-return
conditions does lending GPU KV capacity with host-RAM preservation increase
requests meeting latency limits, after charging the donor's costs?** The
existing measurements answer “not in these tested short-output traces.” The
new fixed composition can broaden that answer; it cannot support a general
architecture win or general architecture failure from a single load point.
