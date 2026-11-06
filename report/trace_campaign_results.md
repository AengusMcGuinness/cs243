# November 6: final primary results and optimization outcome

**The twelve-run primary campaign is complete; it does not establish a serving
improvement.** Native system checks pass, but exact output parity fails in
116 of 518 common-success comparisons. The performance numbers below are
provisional observations, not a correctness-qualified policy ranking.

The [four-page midterm PDF](midterm_report.pdf) is the central project report.
This readout supplies the complete current counts and reproduction pointers.
The [longer engineering report](hybrid_report.pdf) also preserves the earlier
validated negative results. Those earlier studies and CUDA diagnostics remain
separate from this newly discovered trace-level validation failure.

## What finished

All four configurations ran on each of three source windows, in a fixed
randomized order, using one L4 `g6.4xlarge` with 16 visible vCPUs and 64 GiB RAM.
The run finished **2026-11-06 04:35 UTC**. Local AWS authentication had expired;
the host's own role archived the results independently, and authentication was
restored for retrieval later that day. No results were lost.

Each policy was offered the same **263 requests**: 75, 82 and 106 in the three
windows. The SLO requires arrival-relative TTFT ≤5 seconds and average decode
time ≤100 ms/token. Every offered request counts, including deadlines.

| Configuration | Completed | Deadline failures | Met SLO | SLO attainment |
|---|---:|---:|---:|---:|
| Static | 188 | 75 | 43 | 16.35% |
| Independent | 168 | 95 | 25 | 9.51% |
| Joint, fresh staging | 185 | 78 | 25 | 9.51% |
| Joint, optimized | 186 | 77 | 26 | 9.89% |

Optimized hybrid has 17 fewer observed SLO-good responses than static (39.5%
fewer), and just one more than joint/fresh. These are descriptive totals over
different windows, without repeated-trial uncertainty estimates. The parity
failure prevents claiming equivalent output work or a validated performance win.

### All windows, without hiding failed requests

Each cell shows **completed / SLO-good; successful-only p95 TTFT**.

| Configuration | W1: 75 offered | W2: 82 offered | W3: 106 offered |
|---|---:|---:|---:|
| Static | 56 / 23; 105.83 s | 68 / 12; 85.77 s | 64 / 8; 104.11 s |
| Independent | 54 / 9; 100.26 s | 60 / 8; 73.21 s | 54 / 8; 98.58 s |
| Joint, fresh | 58 / 11; 106.36 s | 68 / 8; 88.41 s | 59 / 6; 94.19 s |
| Joint, optimized | 59 / 7; 104.74 s | 66 / 12; 83.58 s | 61 / 7; 98.22 s |

These p95 values **exclude failed requests** and may cover different request
populations. A lower successful-only p95 is not evidence of a better tail for
all offered work. In total, 325/1,052 offered requests hit their deadlines.
The client retains no partial TTFT for deadline failures, so these records do
not support reconstructing the full all-offered TTFT distribution.

## How the optimizations went

The completed optimizations help components, but their serving benefit is
unproven. The [CUDA readout](transfer_optimization_results.md) contains the
paired payloads, repeated measurements and limitations:

- Warm assembly/copy/scatter latency fell **4.0–18.4%** across six Llama/Qwen
  geometry and payload cases, with nine trials per case. All 216 diagnostic
  calls passed destination-byte and neighboring-block checks.
- CPU donor planning at 1,024 candidates fell **144.64 → 1.01 ms**; property
  checks compared decisions with the original greedy implementation. This is
  a CPU result, not a serving speedup.
- A 4,096-key CPU catalog diagnostic fell **57.14 → 50.53 ms** (1.13×).
- Prewarming moved allocation work into startup; startup plus first-call time
  became worse in every measured case. It was disabled in the primary trace.

The trace's optimized configuration changes staging reuse, buffer assembly,
and global-first reclaim together. It cannot isolate the effect of each.
The common catalog improvements are also present in the older-policy adapter
configurations; they are not byte-for-byte reproductions of the old runtime.

The [mechanism audit](trace_mechanism_audit.md) explains the measured counters.
For example, optimized joint had 276 model preemptions versus static's 5;
joint/fresh had 172. Lower DRAM write traffic did not mean less native page
churn. These counters include work on requests that the client later cancelled.
They describe what happened, but do not establish a single cause of poor latency.

## What passed, and what did not

The independent [system validation](../benchmarks/results/optimization_20261106/attempt02/SYSTEM_VALIDATION.json)
passes source/configuration, model geometry, native allocation caps, scheduler,
CPU visibility and required telemetry checks for all twelve cases. These
checks do **not** establish output equivalence.

The independent [client comparison](../benchmarks/results/optimization_20261106/attempt02/CLIENT_COMPARISON.json)
fails exact output-text SHA-256 parity in all nine adapter cases:

| Policy versus static | Common successful request pairs | Mismatched outputs |
|---|---:|---:|
| Independent | 164 | 37 |
| Joint, fresh | 177 | 40 |
| Joint, optimized | 177 | 39 |
| Total | 518 | 116 |

There are 55 distinct affected `(window, request)` identities; the 116 total
counts a request again when multiple policies differ from static. Llama
accounts for 62/158 mismatching comparisons, Qwen for 54/360. Input plans,
prompt hashes, token counts and client settings match. No identical successful
baseline prompt/output-length pair was repeated, so baseline repeatability
cannot be estimated from this campaign. Only output hashes were saved, not
raw generated tokens or log probabilities. The cause is unresolved: neither
harmless batching variation nor cache corruption has been demonstrated.
See the [output-parity audit](trace_output_parity_audit.md).

All twelve runner processes exited 0. The campaign wrapper retained exit 1
because the first archive's initial HEAD verification lacked permission. The
PUT succeeded; it was verified after a narrowly scoped IAM repair, with original
case timing preserved. This operational warning is distinct from the client
parity failure. All twelve per-case checkpoints and the final archive were saved.

## What this benchmark answers

It tests the implemented allocator, DRAM Store and controller under overlapping
requests whose timing, lengths and prefix identities derive from published
Mooncake traces. It exposes severe deadline pressure and allocation/preemption
costs that the earlier short-output synthetic test did not exercise.

It is still a transformed workload: roughly 1% sampling of separate conversation
and tool-agent streams, composition onto 3B proxy models, synthesized token IDs,
900-second windows compressed to 300 seconds, and input/output caps. Input
clipping affects 18.9–34.7% of requests. At most 16 HTTP workers issue requests;
under load, intended arrivals wait in the client, so this is bounded arrival
demand replay rather than a faithful open-loop on-wire process. Arrival-relative
timing includes that wait. Each distinct window ran once per policy.

The old test primarily established the cost of evicting a warm donor whose
working set fit its static partition. This new overloaded test also does not
demonstrate a useful operating region for memory lending. Both negative
observations matter; neither justifies claiming that every hybrid design fails.

## Next work

1. Capture raw output text and token/logprob data in a separate diagnostic.
   The [protocol and capture harness](TRACE_PARITY_PROTOCOL.md) are prepared,
   with eight passing CPU tests; GPU execution remains unrun.
   Repeat static alone, vary batching with identical inputs, and compare cache
   paths under controlled schedules. Check first divergence and actual Store
   restores; a baseline variation alone would not exonerate the hybrid path.
2. Resolve the discrepancy before interpreting another serving comparison.
   If numerical variation is established, define a justified validation
   protocol explicitly; do not silently relax the existing parity gate.
3. Then run the already prepared [six-case half-rate comparison](SUPPLEMENTAL_TRACE_PROTOCOL.md).
   It is **unrun**, adaptive, and a separate physical cohort. Slower arrivals
   also change prefix-return ages relative to the fixed retention horizon.
4. Make admission compare recipient queueing benefit against complete donor
   save/restore cost, including the option to wait. Evaluate a fixed load/capacity
   sweep where static actually suffers from stranded memory. Measure all-offered
   SLO attainment, preemptions, bytes moved, and resource cost together.

A larger model or more GPUs is not the immediate next requirement. The existing
16-vCPU quota and one L4 suffice for the output diagnostic. No new GPU is running.

## Evidence, reproduction and cleanup

The [published evidence directory](../benchmarks/results/optimization_20261106/attempt02/)
contains all twelve cases' compact raw records, fixed configuration/order,
separate validation gates, summary, and a SHA-256 manifest. Generated result
files are collapsed by GitHub. Full logs/catalogs and frozen source remain in:

```text
s3://cs243-hybrid-060795944533-us-east-1/runs/optimization-20261106/attempt02/final.tar.gz
62,131,122 bytes
SHA256 fb6d9196c44f55bc9cdea0ff48907dd25ee825dbfcaee31374abf9b1ecc2adaa
```

After extracting that archive to `$TRACE_ARCHIVE`, re-evaluate the gates with:

```sh
python3 report/analyze_trace_campaign.py \
  benchmarks/results/optimization_20261106/attempt02 \
  --runtime-source "$TRACE_ARCHIVE/runtime-source" \
  --host-record benchmarks/results/optimization_20261106/attempt02/INSTANCE.json \
  --output-directory /tmp/cs243-trace-reanalysis
```

**Expected exit status: 1**, because output parity fails. The analyzer writes
the observations and both gates before exiting. The validated-only plot helper
also deliberately refuses this dataset. Do not replace the sealed runtime
with the current checkout, whose report/protocol files have since changed.

At 19:52 UTC, EC2 returned no record for the benchmark instance or root volume;
the terminated-instance record had aged out. Exact shutdown time was not
recovered. The only active instance in `us-east-1` was unrelated `cs263`, left
untouched. The temporary result-read IAM policy was removed while preserving
the original artifact policy. See [RESOURCE_CLEANUP.json](../benchmarks/results/optimization_20261106/attempt02/RESOURCE_CLEANUP.json).
