# Optimization and trace-backed evaluation

Work is on `optimize-representative-workloads`, starting at main `cb747d9`.
The requested deadline was November 6, 2026, noon US Eastern (17:00 UTC).
The primary campaign finished at 04:35 UTC. Expired local AWS authentication
delayed final retrieval and reporting until the afternoon; the instance's role
preserved all results independently. See the [final readout](../../report/trace_campaign_results.md).

## Problem being tested

An idle model may hold expensive reusable prompt context while another model
needs GPU memory. Static partitions can strand capacity; lending that capacity
can destroy the donor's useful cache. The proposed system tries to lend memory
while preserving context in host RAM when the complete save/restore cost is
worth paying. Agent tool calls and conversational pauses motivate this tension.
The target is more useful work within latency limits per GPU at fixed memory
budgets, including the cost imposed on returning requests.

The old warm/burst/six-return experiments are synthetic mechanism tests. They
do not demonstrate representative production performance. The new evaluation
uses published Mooncake production timing, length, and prefix-block identities.
It composes two sampled streams on smaller proxy models, reconstructs tokens,
compresses time, and caps long requests. These limits are documented in the
[fixed plans and source provenance](plans/mooncake/README.md); this is not an
unmodified production deployment. No GPU outcome was used to choose the plans.

## Implemented candidates

- Bounded reusable CPU slabs with leases that survive until CUDA completion.
- Direct buffer assembly in place of per-block NumPy wrappers.
- Optional explicit startup prewarm, accounted separately from request time.
- Batched catalog operations and read-only WAL snapshots.
- Heap-based donor planning checked against the previous greedy decisions.
- Exact read-failure reason counters, including ownership after partial native
  read submission failures and deadline expiry.
- Optional global planning before local cached-slot reuse. A requester waits
  for outstanding donor work rather than also evicting local cache for the
  same shortage. Native byte leases and mapping caps remain authoritative.
- Intended-arrival trace replay with arrival-relative queue/TTFT/decoding timing,
  bounded overload, explicit failures, actual token counts, and output hashes.

The local integration suite passes 117 CPU tests. Actual L4 mapping, copy,
corruption, model-isolation, and neighboring-block checks pass. The paired
CUDA staging diagnostic improves warm median assembly/copy times by about
4--18%, depending on model geometry and payload size; it excludes Store GET,
validation, and serving. CPU microbenchmarks and GPU diagnostics are in
`benchmarks/results/optimization_20261106/`. All twelve primary runs completed,
but exact output parity failed in 116/518 common-success comparisons. Native
checks pass; performance observations remain provisional. Static met the SLO
for 43/263 requests, versus 26/263 for joint-pooled. Diagnostic speedups did
not establish a service improvement.

## Fixed primary comparison

Use the same three plans (75/82/106 requests) in each configuration:

| Label | GPU allocation | Policy and transfer settings |
| --- | --- | --- |
| `static` | 2 GiB/model | vLLM prefix caching |
| `independent` | 4 GiB aggregate | independent reclaim, fresh/NumPy |
| `joint-fresh` | 4 GiB aggregate | joint, fresh/NumPy, local-first |
| `joint-pooled` | 4 GiB aggregate | joint, pooled/buffer, global-first |

All adapter comparisons use the same calibrated costs, 600-second recency
horizon, reclaimable Store admission, 6-GiB Store, and two-GiB staging limit.
Explicit prewarm is a separate diagnostic; its cost must not disappear from
the complete run. Run order is randomized before any primary results.
The previous-policy configuration uses the improved common catalog code, so
this ablation isolates transfer/allocation settings rather than reproducing
every byte of the old runtime.

Primary latency limits are TTFT 5 s and average decode time 100 ms/token;
1-s TTFT attainment is also recorded. Failures remain in the offered-request
denominator. Per-window output parity covers only common successful requests
and reports its coverage. Native geometry, budget, and fallback checks are
separate from the client-comparison gate. The three source windows are workload
samples, not repeated independent trials of an identical trace.

## Completed compute and preservation

The primary campaign used one L4 on `g6.4xlarge` (16 vCPUs, 64 GiB RAM),
instance `i-0e432f2c694e7ca2f` in `us-east-1f`, launched at 02:45 UTC November 6.
Root volume: `vol-0d5f5c24612aac834`; terminate-on-shutdown and
delete-on-termination are enabled. The independent archive/expiry deadline is
06:36 UTC, with a four-hour boot shutdown and ten-minute idle guard.
All twelve primary cases used this physical host. The campaign ran from
02:56 to 04:35 UTC and archived every case before proceeding. At 19:52 UTC,
EC2 confirmed that the instance and root volume were absent; the terminated
instance record had aged out, so the exact shutdown time was not recovered.
The unrelated `cs263` instance was untouched. No follow-up GPU is allocated.

An earlier `g6.2xlarge`, `i-0d7707e443451a3ae`, was stopped by an idle guard
that failed to recognize the diagnostic process. Its partial evidence was
recovered from `runs/final-checkpoint-20261106T023505Z.tar.gz`; instance
termination and deletion of `vol-0ee62cf4e42431b8e` were verified. That
diagnostic is labeled `gpu_checks_attempt01` and is not pooled with the
complete primary-host diagnostic. The guard's process matching was corrected
before the replacement launch.

Baseline bootstrap completed at 02:25 UTC. Updated source checkpoint 01 is in
the private project bucket at
`artifacts/optimization-20261106/source-checkpoint01.tar.gz`, SHA-256
`6add084b992ea4a55291bd6d7e8c5c56fb7be52ce730fc8de20c465f8c623fa9`.
The complete primary-host GPU checks finished at 02:53 UTC. Source checkpoint
02 adds only campaign orchestration to the tested runtime:
`artifacts/optimization-20261106/source-checkpoint02.tar.gz`, SHA-256
`2b13355ba9c404173e6fc19c5a78ff82f515db0b58b6392c1d202aa1e021a88a`.
The campaign freezes source/configuration hashes and randomizes all case order
before outcomes. `report/validate_trace_system.py` independently checks actual
native budgets, geometry, scheduler, CPU visibility, and source provenance.

The first case uploaded successfully but could not verify its S3 object:
the instance role allowed PUT of results and GET of source artifacts, without
GET of results (required for HeadObject). A temporary inline policy granted
GET only on this attempt's result prefix. The original archive is verified
against its downloaded SHA-256 without changing the case's original timing;
the upload-verification failure remains recorded. The additional inline policy
was removed at 19:52 UTC after resource cleanup. See `attempt02/INSTANCE.json` in the
results directory for exact resource and permission provenance.

The final 62,131,122-byte archive and all per-case checkpoints are preserved
in the private project bucket. All twelve cases' compact request/results and
provenance files are published under `benchmarks/results/optimization_20261106/attempt02/`.
Full logs, catalogs, and frozen runtime remain in private S3. The campaign
wrapper exit code is 1 because of the earlier checkpoint-verification error;
all twelve runner exits are 0. This operational error is separate from the
strict client parity failure. The prepared half-rate supplement remains unrun
pending a separate output-discrepancy diagnostic.
