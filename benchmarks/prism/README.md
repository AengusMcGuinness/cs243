# PRISM on four L4 GPUs

The fresh run on branch **`prism-qwen-benchmarks`** uses the smaller Qwen/SmolLM
mapping, original absolute SLOs first, and consistent backend limits across all
five methods. See the [predeclared Qwen protocol](QWEN_RERUN.md). Fresh results
are stored separately in `results/qwen-rerun-20261114`; the measurements below
describe the earlier campaign.

The [fresh report](../../report/prism_qwen_figures/README.md) and
[figure gallery](../../report/prism_qwen_figures/index.html) update as trials
are checkpointed. [Operating state](results/qwen-rerun-20261114/operations.json)
records the existing host, service names, evidence location and fixed deadline.

The parent branch, `prism-benchmarks`, runs the pinned PRISM research runtime on one
AWS `g6.12xlarge` with four L4 GPUs. It is a budget-limited, explicitly scaled
reimplementation. The results currently do **not** establish the paper's
performance advantage or equivalent observed KV pressure. The GPU campaign
ended at the fixed nightly cutoff: **86/97 unique primary trials** completed.
The [unfinished grid](results/budget-unfinished-grid.json) records the remaining
11 trials. All completed measurements and the final checkpoint are preserved.

## Resuming acquisition after the budget stop

The old acquisition state records a completed allocation, so restarting its
original service configuration exits without finding another host. The optional
`benchmarks.prism.resume` driver instead retries `StartInstances` for a specified
retained host. It never calls `RunInstances`, supplies user data, or starts a
benchmark. The existing one-minute shell loop can select it using
`PRISM_LAUNCHER_MODULE=benchmarks.prism.resume` and a separate
`PRISM_LAUNCHER_CONFIG`.

This driver requires a newly authorized budget window and an enabled AWS
Scheduler stop action matching the exact instance, role and UTC deadline before
starting. Capacity refusals retry without email; an ambiguous start response is
reconciled before any retry. A running instance triggers the success email, then
the driver exits. A subsequent user stop is not undone. EC2 `running` does not
by itself establish operating-system or GPU readiness. The stop schedule limits
the intended compute runtime, not the entire AWS bill.

The [November 14 billing readback](results/aws-spend-20261114.json) separates
posted gross charges, credits and a conservative estimate of unposted overnight
compute. The user authorized a fresh $60 acquisition window on November 14. The
[verified stop schedule](results/resume-budget-20261114.json) ends that window
at **2026-11-15 01:53:51 UTC** (November 14, 8:53:51 p.m. Eastern), allowing at
most $50.6176 of scheduled compute and leaving $9.3824 for other charges and
timing margin. Polling was enabled at 14:55 UTC. Its first start attempt received
`InsufficientInstanceCapacity`; the existing host remains the only target.
The deadline is fixed even if capacity takes time to become available.
The retained host resumed at 17:08:03 UTC and the success email was accepted at
17:09:02 UTC. [Post-resume verification](results/resumed-host-verified-20261114.json)
confirmed all EC2 health checks, four idle L4 GPUs, retained model directories,
and stopped benchmark containers. The poller exited and was disabled. The old
checkpoint timer was disabled, and the host stop timer was re-armed for the same
01:53:51 UTC deadline as the independent AWS schedule. No benchmark was started.

## Measured results

Both original-absolute-SLO campaigns have completed. Every offered request
finished with the requested input/output token counts. These are single runs;
concurrent BF16 output sequences differ across methods, so the strict
output-parity-gated exporter remains separate from the raw diagnostic plots.

| Model profile | Method | Successful requests | TTFT attainment | TPOT attainment |
|---|---|---:|---:|---:|
| Requested: 2×3B + 6×1B | Static partition | 753/753 | 20.5% | 0% |
| Requested | Elastic, fixed placement | 753/753 | 21.0% | 0% |
| Requested | Native local scheduler | 753/753 | 12.0% | 0% |
| Requested | Native PRISM controller | 753/753 | 12.2% | 0% |
| Controlled smaller-model profile | Static partition | 678/678 | 58.3% | 0% |
| Controlled | Elastic, fixed placement | 678/678 | 31.7% | 0% |
| Controlled | Paper-v3 local policy adapter | 678/678 | 20.2% | 0% |
| Controlled | Paper-v3 global/local adapters, τ=0 | 678/678 | 29.9% | 0% |

See the [original-profile diagnostic](../../report/prism_figures/l4-original-slo-diagnostic.png),
[controlled-profile diagnostic](../../report/prism_figures/l4-controlled-slo-diagnostic.png),
[controlled audit](results/controlled-validation.json), and
[all-figure gallery](../../report/prism_figures/index.html). The portable
[measurement atlas](../../report/prism_l4_atlas.pdf) includes every paper figure
number, measured adaptations where available, and explicit coverage gaps.
Rebuild it after updating the gallery with `python3 -m benchmarks.prism.atlas`.
To rebuild completed GPU plots from the committed raw archives without AWS or
GPUs, run `python3 -m benchmarks.prism.rebuild_measurements --out /tmp/prism-rebuilt`
with an empty destination. The [offline rebuild check](results/offline-report-rebuild.json)
compares all metric rows and PNG bytes against the checkpoint-generated reports.

Three named-baseline ports also completed 52/52-request smoke runs. Those initial
smokes used serial hardware profiles and drain-only QLM. They are preserved in
[baseline-smoke-results.json](results/baseline-smoke-results.json), not substituted
for the main comparisons. Batched hardware profiling and the first full baseline
runs are complete. MuxServe with MPS completed 678/678 requests; the time-sharing
runs used an inherited five-second controller interval. Separate one-second
ServerlessLLM and QLM runs execute before Figure 5 to correct that driver
limitation. The corrected ServerlessLLM run completed 677/678 requests with one
timeout; both scale-1 attainments remained zero. QLM completed 676/678, with two rejected records exposing missing native finish clocks
after penultimate-token eviction. Those attempts are preserved in
[the pre-repair record](results/full-baseline-before-final-token-repair.json);
a later attempt exposed a fatal eviction error and was invalidated. The repaired
full replay completed **678/678**, passed all native token-timing audits, and
exercised an actual resumed final-token completion. It retained zero TTFT and
TPOT attainment at the original scale-1 targets. The [repair result](results/full-qlm-eviction-repaired.json)
records 166 CPU-KV offload/restore pairs and the measured latency.
The [five-second diagnostics](results/full-baseline-five-second-diagnostics.json)
retain the earlier results and cancellation audit. The [implementation audit](BASELINES.md) identifies
which published mechanisms each port implements and which remain different.

The forced CPU-KV preemption test **passed**: a request was evicted after four
generated tokens, its 131-token KV state was copied to host memory and restored,
and its complete 1,024-token output matched the uninterrupted reference. All
1,023 decode timestamps and the original first-token time were retained.
[Validation evidence](results/qlm-cpu-kv-validation.json) includes the actual
KV bytes and timings. This validates that tested path, not every concurrent case.

A native allocator comparison at **8 requests/s** completed 480/480 requests
for each mode with **exact output-token parity**. Elastic allocation used a
sampled peak of 17.98 GiB versus 20.16 GiB for static partitioning during offered
traffic. Mean TTFT was 122.81 versus 120.10 ms (+2.26%); mean TPOT was 108.92
versus 107.28 ms (+1.53%). This supports modest observed overhead at that load,
not a general scheduler advantage. It is one trial per mode; higher-rate points
have queueing and client-limit failures.
[Paired audit](results/native-allocator-rate8-comparison.json) retains the exact
plans, parity result and latency differences.
The complete [eight-rate audit](results/native-allocator-all-rates-comparison.json)
also retains the less favorable results. At 4 requests/s, both modes pass exact
parity; elastic peak memory is 15.69 versus 19.62 GiB, with TTFT +2.41% and TPOT
−0.17%. From 12 requests/s onward, substantial queueing makes the differences
unsuitable as isolated allocator-overhead estimates.

The Figure 6 synthetic phase-shift pair also passed exact output parity for all
120 requests. Elastic sharing achieved **385.9 versus 364.9 output tokens/s**
including drain (+5.7%), under the same 18 GiB weights-plus-KV budget. Mean TTFT
was 36.71 versus 38.08 s, but mean TPOT was worse: 79.45 versus 72.49 ms.
This single-run component benefit does not establish an overall SLO advantage.
[Paired evidence](results/memory-sharing-comparison.json) retains both directions
of the result. The [raw case archives](results/evidence/README.md) include full
outputs and clocks for independently rebuilding the measured diagnostics.

The higher-load Figure 7 pair used identical initial residency, requests,
thresholds and shared runtime code. Enabling global placement completed
3,131/3,498 requests versus 2,778/3,498, with TPOT attainment 56.89% versus
39.94% and TTFT attainment 10.66% versus 9.95%. These are single-run observations;
exact concurrent output parity failed. The [matched audit](../../report/prism_figures/l4-global-ablation.json)
retains that limitation and the reconstructed memory-per-request samples.
At the lower rate, both modes completed 882/882: global placement improved TPOT
attainment from 94.33% to 96.03%, but reduced TTFT attainment from 83.45% to 80.73%.
Both rates are retained; the observed advantage is not uniform across metrics.

The primary engine batch limit of 128 and client limit of 512 are additional
scaling constraints, not verified paper settings. The [concurrency audit](results/concurrency-limit-audit.json)
found busy engines reaching the batch limit. A separately labelled follow-up
uses the pinned backend's capacity-derived default and a client limit above
the entire offered trace, with original SLOs first. It preserves the primary
results; this does not establish matched H100 concurrency or KVPR.
The matched native-limit pair completed 2,068/2,068 requests per method.
PRISM attained 52.95% TTFT and 69.63% TPOT, versus static's 50.82% and 67.26%.
Largest sampled per-model batches were 290 and 338 respectively, confirming
that the old 128 cap was exceeded. Exact outputs differed for 1,116 requests.
PRISM's mean TTFT was lower (0.385 versus 2.896 s), while mean TPOT was worse
(50.16 versus 47.15 ms); throughput was similar (4,151 versus 4,157 tokens/s).
These single runs show a modest observed SLO benefit with material validation
limits and latency tradeoffs, not the paper's general advantage.

Equivalent conditions already repeated across the figure panels are summarized
in the [repeat audit](../../report/prism_figures/l4-repeat-audit.json). The first
matched 45-second idle/60-second history pair completed 3,121 and 3,127 of 3,498
requests, with mean successful-request TTFT 9.12 and 8.83 seconds. These ranges
describe observed variability, not confidence intervals or statistical significance.

## Paper, code and model pins

The paper was reread, including the appendix, before resuming this campaign:
[local PDF](../../papers/prism.pdf), [arXiv v3](https://arxiv.org/abs/2505.04021v3),
SHA-256 `c49dbf2101f5f6bef7e0cc0d98e02cd1ef508f009d9593881c7befea5c281fca`.

| Component | Pin |
|---|---|
| [PRISM research runtime](https://github.com/Multi-LLM/prism-research) | `595ec1f170e75a43897a7a2ad58ac5a9820aa2e8` |
| [Legacy kvcached, prism/shm](https://github.com/ovg-project/kvcached/tree/prism/shm) | `d78649d0c2b7d2ff32eb48a423df7bf60054f4c9` |
| SGLang container | `lmsysorg/sglang@sha256:703a5b23080fd92454dc2cc938005f3f52d08aea808715568769b90143602c21` |
| Bundled trace | SHA-256 `e36022a9eb4bb40f5acb2bcf2c5db00213e42275523dc1440c0c9f49de93f2c8` |
| Llama 1B snapshot | `9213176726f574b556790deb65791e0c5aa438b6` |
| Llama 3B snapshot | `0cb88a4f764b7a12671c53f0838cd831a0843b95` |

[artifacts.json](artifacts.json) and [model-candidates.json](configs/model-candidates.json)
record immutable model revisions and shard hashes. Runtime preparation checks
weights and KV geometry. All models use real BF16 weights. Each logical alias
has its own GPU-resident weights, even when CPU checkpoint storage is shared.
[Hardware readback](results/hardware-readback.json) records 48 vCPUs on an AMD
EPYC 7R13 and four 23,034 MiB L4 devices. `nvidia-smi topo -m` reports NODE/PCIe
host-bridge links between every GPU pair, rather than the paper's H100 NVLink
fabric. Package versions and raw topology are retained.

Patches apply to the deployment checkout; the pinned source submodules remain
at their recorded commits. New cases record hashes of all harness modules.

## Scaling and fixed SLOs

The requested **two 3B and six 1B instances** were chosen using estimated
weight, runtime and cache footprints. That mapping is provisional: parameter
count alone does not preserve weight-to-KV ratio, concurrency, or compute versus
memory bottlenecks. The [KVPR audit](results/kvpr-audit.json) establishes that
its KV bytes per token do not scale proportionally across the eight slots.

The separate controlled profile implements this conditional memory/rate design:

| Original artifact slots | Smaller BF16 model | Count | Charged weights each | Offered-rate factor |
|---|---|---:|---:|---:|
| Llama 8B | Qwen2.5-1.5B | 3 | 3.016 GiB | 0.914286 |
| Llama 3B | Qwen2.5-0.5B | 1 | 1.200 GiB | 1.866667 |
| Llama 1B | SmolLM2-135M | 4 | 0.456 GiB | 0.284444 |

Actual weights total 10.549 GiB. Real GPU ballast adds 1.523 GiB across the eight
resident instances, making weight charges equal to 20% of the historical
reference weights. A cross-process ledger caps weights plus mapped KV pages at
16 GiB per GPU. Runtime overhead is outside that logical budget. Static pools
and elastic allocations use the same budget. SmolLM's KV geometry requires
three native 2 MiB pages per logical slab.

The paper defines KVPR as `sum(token_rate × KV_bytes_per_token / TPOT_SLO) /
shared_KV_capacity`. If corresponding resident capacities and weights scale by
α=0.2, and **observed** token rates scale by the factors above, KVPR is
algebraically preserved. We only resample offered arrivals, preserving request
lengths and timestamps. Queueing changes observed rates and residency. The
80 GiB reference capacity is illustrative, not measured usable H100 capacity.
Consequently, the [conditional proposal](results/scaling-proposal.json) and
[observed L4 KVPR](results/controlled-prism-kvpr-first.json) do not establish an
empirical match to the paper. Tail slots have too few requests for robust tails.

SLOs come directly from the pinned authors' eight-slot table. Original scale-1
results ran first and remain intact. The full per-model v3 table is not printed
in the paper, so numerical identity to that complete table is **not verified**.
The mismatch is visible even in the published ranges: v3 reports 40–130 ms
TTFT, whereas this public eight-slot table ranges from 21.9 to 48.6 ms. We use
the pinned code values as an auditable reference, not as verified v3 thresholds.
No L4 calibration has been substituted. Later sweeps explicitly vary reference
factors as the paper does; unreported fixed factors use the artifact default 5.
Figure 5 varies TTFT and TPOT independently. Figure 8 fixes Model 1 TTFT at
factor 8 while varying Model 2 from 1 to 5.

Shrinking weights does not proportionally shrink fixed runtime overhead, KV
geometry, arithmetic work, bandwidth demand or activation costs. Measurements,
not parameter counts, determine whether the unchanged SLOs can be met. The
[dedicated batch-10 comparison](results/dedicated-profile-vs-original-targets.json)
measured 11.2–15.5 ms mean backend TPOT against original slot targets of
5.5–11.5 ms. These observations include the serving runtime and instrumentation;
they are not a pure GPU bandwidth/compute limit or a replacement SLO table.

## Figure campaign and fidelity

[figure_campaign.py](figure_campaign.py) defines 107 cases, totaling 3.26 hours
of offered workload plus startup/drain. It uses a recorded seed and retains
failures. Full original-SLO comparisons use all 600 seconds of the bundled
trace; the figure sweeps use explicitly shortened windows to fit the budget.
No private trace is synthesized and labelled as production data.
All 42 cases for Figures 6, 7, 8, 14 and 15 are complete. Figure 5 completed
44/55 unique trials, supporting 54/65 plotted settings; ten exactly identical
panel settings share a measurement. Its TTFT/TPOT-factor sweeps and two/four-GPU
groups are complete. Some rate settings and every one-GPU point remain unmeasured.
Initial attempts remain archived. A historical idle
256 MiB CUDA context was removed before the first repaired Figure 5 request;
the earlier mechanism/full-baseline trials retained it. See the
[cleanup record](results/orphan-context-cleanup.json). No idle eviction
occurred in the primary Figure 15 idle sweep, so its descriptive points do not
establish the paper's idle-threshold tradeoff. A separate constrained correctness
probe passed before the repaired Figure 5 retry: two requests completed, with
one actual eviction and source release before destination activation. It does
not replace the primary sweep or establish its latency tradeoff.
Before those phases ran, input-only inspection selected source seconds 150–270
for Figure 5 and 120–300 for Figures 7/15 to span the main demand shift. At rate
1 these windows have four and five traffic-bearing slots, respectively, despite
eight configured instances. All eight receive traffic in the full 600-second
comparisons. Arrival gaps and token lengths are preserved within each window.
The main eight-model rate/SLO comparisons use two GPUs because paper section
7.2 explicitly uses eight models on two shared GPUs. The four-GPU host also
supports the separate GPU-supply sweep; using all four devices for every case
would change that main comparison's model-to-GPU ratio. This preserves the GPU
count relationship, not the H100/L4 hardware behavior or the paper's 18-model
GPU-supply workload.

| Figures | Available adaptation / limitation |
|---|---|
| 1 | Bundled-trace activity diagnostic; original Novita trace unavailable |
| 2 | Full controlled static/QLM timelines; repaired one-second QLM completed 678/678 with complete native token clocks; rejected attempts retained separately |
| 3–4 | Editable architecture and memory-ballooning redraws |
| 5 | Five methods, independent SLO/rate/GPU sweeps; one bundled trace and eight models, not both private traces or the 18-model supply experiment |
| 6 | Two 3B models, synthetic phase shift, common KV/throughput normalization |
| 7 | Global policy on/off with identical initial residency and worker pools |
| 8 | Two-model synthetic arbitration workload, fixed Model 1 TTFT factor |
| 9 | Exact 58-model targets/catalog and 16–32 H100 topology unavailable; no invented capacity curve |
| 10 | Measured: 30 timings, five repeats per size/method; fresh startup and reusable-engine activations are shown on separate axes because their scopes differ |
| 11 | Private production throughput/revenue data unavailable |
| 12–13 | Bundled diagnostics plus a separately labelled public Arena **vote-time proxy**, not request arrivals or a PRISM trace |
| 14 | Native allocator, two 3B models, 4–32 requests/s; L4 replaces A100 and 128/128 lengths are a declared choice |
| 15 | Idle/window sensitivity plus separate migration-threshold diagnostic |

The adapters implement paper-v3 Algorithms 1 and 2, with explicit feasibility
checks and a late-work fallback that prevents starvation when all deadlines have
already expired. The initial controlled Prism run used migration threshold 0;
it caused many transitions. The subsequent declared default is 0.01, with a
0/0.01/0.05/0.1 sensitivity sweep. The paper does not publish its numeric threshold.

The local adapter runs on the public runtime's 10 ms dispatch loop, waits for an
empty backend queue, and sends at most one request per model per tick. Its prefill
estimate includes measured HTTP/framework overhead. This differs from an ideal
per-inference-step implementation. Decode retraction remains the pinned backend's
memory-pressure policy; no new cross-model decode-preemption policy is claimed.
Migration confirms destination readiness before draining the source. These
details matter when interpreting the local/global ablations.

The controlled allocator disables speculative preallocation and serializes
budget accounting. These costs are experimental adaptations, not claims about
native Prism overhead. Figure 14 uses the native allocator without that adapter.
Figure 14's native static configuration reserves 0.6 GiB of working headroom
per engine, while native elastic allocation follows physical free memory. At
saturation, queueing, capacity differences, and client-limit rejections can
dominate its latency curves. These are not isolated allocator-overhead estimates;
the companion completion/throughput plot must be read with the latency plot.
CUDA graphs remain disabled consistently with the public artifact scripts.
[FIGURE_PROTOCOL.md](FIGURE_PROTOCOL.md) records the detailed choices and changes.

## Observed mechanism results

The [Figure 6 audit](results/memory-sharing-comparison.json) found 5.75% higher
wall-time output throughput with elastic memory sharing (120/120 requests per
method, exact output parity). Mean TPOT increased 9.61%, so this is a throughput
benefit with a latency cost, not an overall SLO win.

At the higher Figure 7 load, global placement completed 3,131/3,498 requests
versus 2,778/3,498 with placement disabled. TPOT attainment rose from 39.94% to
56.89%; TTFT attainment rose from 9.95% to 10.66%. At the lower load, TTFT
attainment instead fell by 2.72 percentage points. Concurrent outputs differ,
and these are single-run observations. The [matched ablation audit](../../report/prism_figures/l4-global-ablation.json)
retains all conditions and parity results. The main Figure 8 arbitration sweep
did not reproduce the paper's local-scheduler improvement.

## Validation and provenance

The latest local suite has **87 passed, zero skipped**; two aiohttp deprecation
warnings remain. It includes exhaustive small-instance scheduling checks,
atomic budget contention, request conservation, native patch compilation and
idempotency, streamed token accounting, and failure-inclusive report checks.
[JUnit evidence](results/baseline-integration-tests.xml) is committed.

TTFT starts at intended arrival, including client delay. TPOT uses the native
first-token and finish times divided by output tokens minus one; eviction stalls
remain included. Every offered request stays in the denominator, including
failures and overload. Each intended arrival has a 120-second client timeout and the replay allows up to
512 in-flight requests. Timeouts and client-overload rejections stay in the
attainment denominator; aborted work can change subsequent queue pressure. This
bounded replay policy is an explicit difference from an unbounded drain.
The report independently checks numerical SLOs against the pinned public table
and each declared sweep factor, in addition to checking provenance metadata.
Token IDs, lengths, per-token times, materialized plans,
commands, memory samples, queue events and source hashes are retained. Dedicated
serial correctness tests passed; concurrent BF16 parity remains unestablished.
The raw diagnostic report never overrides the strict parity-gated exporter.

The completed default Figure 5 two-GPU comparison has 133 requests per method,
eight configured models and four traffic-bearing models in source seconds
[150,270), at the declared TTFT/TPOT factor 5. All methods completed every request:

| Method | TTFT attainment | TPOT attainment |
|---|---:|---:|
| Static partition | 100% | 100% |
| MuxServe port | 100% | 100% |
| PRISM adaptation | 96.99% | 100% |
| QLM port | 6.02% | 96.99% |
| ServerlessLLM port | 5.26% | 100% |

This low-load point favors the resident baselines over PRISM. PRISM improves on
the time-sharing ports here, but concurrent output parity failed against all
four baselines, and there is only one repetition. The [matched evidence](results/figure5-default-two-gpu.json)
records request hashes, common runtime checks, and every outcome. Higher-load
points remain separate; no favorable subset replaces the full sweep.

An exploratory follow-up dispatches the full accepted set returned by Algorithm
2, instead of limiting each model to one dispatch per tick. Its original-SLO
check completed 133/133 requests with 25.56% TTFT and 0% TPOT attainment. On the
matched 8× workload, TTFT attainment rose from 55.88% to 78.42%, and TPOT from
84.87% to 93.06%, with 1,038/1,038 completed in both runs. The variant still
trailed static partitioning and MuxServe. The [separate comparison](../../report/prism_figures/l4-accepted-set-followup.png)
and its audit retain all baselines, source changes and output-parity limits.
This improves dispatch fidelity without replacing the predeclared primary
curves or establishing the paper's overall advantage.

Historical failures, interruptions, and superseded trials are separately preserved
in [historical-attempts/index.json](results/historical-attempts/index.json). Their
archives are not counted as final sweep coverage. Each file and archive has a
verified checksum; the replacement reason is included when available.

The all-case CSV also reports mean/P95 end-to-end latency, P95 TTFT, P95/P99
TPOT, and both wall-time and active-time throughput. The latter uses the union
of successful HTTP service intervals, including queue time: it is an observable
proxy for excluding idle time, not an exact measurement of GPU execution time.
It does not reproduce the paper's original-vs-modified MuxServe Table 2 experiment.
Resource audits separate the offered window from its drain, include dispatched
failures in HTTP concurrency, and report physical memory, sampled GPU activity,
per-engine queues/live KV, and measured-period residency changes. Utilization
alone does not identify a compute-versus-memory bottleneck.

[downloaded-checkpoints.json](results/downloaded-checkpoints.json) identifies raw
archives and their hashes. Large downloaded snapshots are ignored by Git;
compact audits, plots and reproducible source are committed frequently.

```bash
git submodule update --init prism prism-kvcached
python3 -m pytest -q tests/test_prism_baselines.py tests/test_prism_controlled.py \
  tests/test_prism_benchmarks.py tests/test_prism_paper_figures.py tests/test_prism_cancellation.py
python3 -m benchmarks.prism.figure_campaign matrix --out /tmp/l4-figure-matrix.json
python3 -m benchmarks.prism.figures build --out report/prism_figures
```

GPU execution was serialized on the existing host by
`/run/prism-manual-experiment.lock`. The last unit,
`prism-verified-grid-v12.service`, completed the native concurrency-limit follow-up
after the primary TTFT/TPOT-factor sweeps, then completed one more rate point.
It is inactive. The Figure 5 grid ran in
matched five-method sets. The declared two- and four-GPU settings run first;
other settings use a seeded order, with one-GPU capacity stress last. This
ordering uses settings rather than observed performance. The four-GPU
ServerlessLLM retry and forced idle-eviction probe passed. Both Figure 6 modes
share an 18 GiB logical budget; the first
19 GiB static attempt could not satisfy the native initialization reserve and
served no benchmark requests. Invalid/interrupted attempts are retained.
The final primary rate-16 PRISM point used the configuration interface added for
the native-limit follow-up, with its original default limits. Its shared source
hash differs from older MuxServe/ServerlessLLM points. Those two comparisons
retain descriptive values but are excluded from matched-result counts. The
native-limit pair has identical source versions. The [comparison audit](../../report/prism_figures/l4-matched-comparisons.json)
records this distinction.

The `runtime` context owns and cleans up its serving process group. Historical
acquisition/bootstrap files are retained as provenance, not the current run path.

## Spending and teardown

Only existing host `i-02f10a79e2c03b002` in `us-west-2` is authorized; no further
machines may be launched. It costs $4.6016/hour. A host timer and independent AWS
schedule requested its stop at **2026-11-14 12:20:13 UTC**, 11 hours after allocation:
$50.6176 compute, leaving $9.3824 of tonight's $60 budget for other charges and
delivery/stop delay. This is a conservative compute cutoff, not an account-wide
hard billing cap. [Budget readback](results/nightly-budget.json) records both guards.

The deadline arrived before completion. The final checkpoint finished at
12:19:22 UTC and was downloaded before final reporting. The host was confirmed **stopped** at 12:29:28 UTC, after a force-stop request
finished the prolonged stopping transition. See the [final readback](results/budget-stop-readback.json).
EBS is retained because the reproduction is unfinished. The 200 GiB standard
gp3 disk continues to cost approximately $16/month (about $0.53/day), plus retained
checkpoint storage; the [price readback](results/budget-cost-recheck.json) records
the inputs. Standard EC2 stopping/stopped instances do not accrue compute usage
charges ([AWS billing-by-state documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html)).
Do not restart GPU work without a new budget authorization.
The acquisition program has exited, and its user service is now disabled so it
cannot automatically restart after a reboot. The [readback](results/acquisition-disabled-readback.json)
records this state. No replacement may be launched.
