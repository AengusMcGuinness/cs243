# Prism figures with fixed reference SLOs

This protocol implements the instruction to keep the same SLOs while trying
each figure. It replaces L4 recalibration as the primary comparison.
The checked paper is `papers/prism.pdf`, arXiv v3, SHA-256
`c49dbf2101f5f6bef7e0cc0d98e02cd1ef508f009d9593881c7befea5c281fca`.
Figure/page/axis details were read from this PDF, including the appendix.

## Fixed targets

`slos.py` parses the pinned authors' `trace.py` with Python's AST; it does not
import or execute the CUDA runtime to obtain reference numbers. Snapshots are
in [reference-slos-8.json](configs/reference-slos-8.json) and
[reference-slos-18.json](configs/reference-slos-18.json). TTFT source values
are seconds; TPOT source values are milliseconds and are converted once.

For example, slot 1's unscaled reference thresholds are TTFT 42.86971092 ms
and TPOT 11.46289839 ms. Slot 2's are 40.77239752 ms and 9.607242716 ms.
These logical-slot targets stay fixed when the physical model is smaller.
Slow L4 observations must fail the target; the target is not relaxed after
seeing performance. All offered requests remain in attainment denominators.

TTFT and TPOT scales are independent. Figure 8 fixes slot 1's TTFT scale at 8
and sweeps slot 2 from 1 through 5. Its TPOT target does not move with that
sweep. Each case stores actual seconds, all per-model scales, source method,
line, commit and hash in `effective-slos.json`.

The complete numerical v3 table is not printed in the paper. These are the
exact historical public-artifact values, **not a verified full v3 table**.
The 18-slot source explicitly comments that its values use P99 even though
the variable names and paper say P95. The discrepancy is retained in metadata.
No 58-slot SLO table is present; Figure 9's reference targets are therefore
unavailable. Unreported fixed scales in the other panels use the artifact
CLI's default 5 as an explicit fallback, not as an asserted paper setting.

The first eight-model run is `--profile original-slo`: two 3B and six 1B BF16
instances and all four serving modes at unchanged absolute targets. The manual
entry point explicitly selects only the four `-s1` cases. The profile also
defines artifact-default factor-5 diagnostics, but those are not automatically
run or substituted for the original-target results. It rejects calibrated
targets. The mapping is based on estimated footprints; matching weight-to-KV
ratios, concurrency, and compute/memory bottlenecks remains unverified.

The 60-second two-model smoke checks use the historical factor-5 setting only
as a runtime diagnostic, not as the primary SLO comparison. November 13 GPU
validation found two output-sequence differences among 26 concurrent requests.
The unchanged static baseline repeated with differences on those same requests
at the same token positions. Serial static/elastic checks of the affected
prompts passed on both 1B and 3B. Retain these diagnostics: batching-related
BF16 variability is observed, and exact loaded-output parity is not established.

Do not recalibrate before observing the original-target results. Low attainment
is a valid outcome. Only consider the optional `calibrate` command if correct
runs have uniformly near-zero attainment across methods and declared settings,
after ruling out runtime/correctness/budget problems and measuring low-load
latency against the fixed targets. Keep original results and record the reason
for any separate L4-relative experiment. Reusing calibrated values requires
`--slo-source diagnostic-l4`; primary figure export rejects them.

## Figure-by-figure attempts

| Figure | Implementation / attempted output | Remaining input or limitation |
| --- | --- | --- |
| 1 | Three-panel activity/rate/detail analysis; bundled diagnostic rendered | Actual Novita window, model identities, and original exposure duration |
| 2 | 3×2 renderer for time/space sharing, throughput, memory and violations; repaired one-second QLM run complete | Exact private trace unavailable; common-backend port |
| 3 | Editable SVG/PDF/PNG architecture redraw | Conceptual illustration, not an executed topology |
| 4 | Editable SVG/PDF/PNG memory-ballooning redraw | Conceptual illustration, not allocator telemetry |
| 5 | 3×4 renderer and separate rate/SLO/GPU grids; fixed authors' thresholds | Original traces, full modified baselines; GPU axis scaled to 1–4 L4s |
| 6 | Both 60s memory-sharing cases completed; 20s marker and common 18 GiB weights-plus-KV budget | Synthetic phase shift replaces the unavailable exact trace |
| 7 | Same worker pools and all-resident placements; controller on/off; paper-v3 KVPR adapter | 180s public-trace window replaces the exact private 1200s trace |
| 8 | Model 1 scale 8, Model 2 scales 1–5; Algorithm 2 adapter and per-model queues | Synthetic lengths/rates replace the unavailable exact priority trace |
| 9 | Attainment/cost layouts and missing-vs-censored GPU-count logic | 58-model targets/catalog absent; 16–32 H100 axis cannot be measured with four L4s |
| 10 | Thirty measured 1B/3B startups and activation RPCs, five repeats per method/size | Larger sizes unmeasured; fresh startup and RPC scopes differ |
| 11 | Measured-data renderer for paired production throughput/revenue | Private shadow replay records, GPU counts and actual model prices |
| 12 | Atomic active-set transitions with 120s window; full-hour switch counts and full-day correlations | Four production traces; bundled ten minutes cannot yield full-day correlations |
| 13 | Internal idle gaps >10s/hour and per-minute CV including zero bins; diagnostic rendered | Full original four-trace comparison |
| 14 | 3B/3B constant-rate GPU sweeps at 4,8,…,32 req/s; TTFT/TPOT and completion | A100 replaced by L4; 128/128 token lengths are an explicit diagnostic choice |
| 15 | Idle/window sweeps with paper-v3 KVPR adapter and mean TTFT plots | Public-trace window and smaller models replace original traces/catalog |

The [gallery](../../report/prism_figures/index.html) and
[coverage JSON](../../report/prism_figures/coverage.json) identify measured,
diagnostic, redrawn, and missing artifacts separately. No missing measurement
is filled with an expected paper gain, synthetic revenue, or a digitized curve.

## Commands

These commands run locally without allocating AWS resources:

```bash
python3 -m benchmarks.prism.slos --models 8 --out /tmp/prism-slos8.json
python3 -m benchmarks.prism.campaign matrix --profile figures \
  --out /tmp/prism-figure-matrix.json
python3 -m benchmarks.prism.campaign audit --profile figures \
  --out /tmp/prism-figure-audit.json
python3 -m benchmarks.prism.figures build --out report/prism_figures
```

The original-trace planning matrix has 180 cases and at least 30.79 host-hours per repeat,
before startup/drain, and excludes unavailable large-scale/production baselines.
It is a schedule of attempts, not an estimate that all figures are reproducible.
Use selected `--case` names in bounded GPU allocations. A primary smoke run
no longer needs a calibration file:

```bash
python3 -m benchmarks.prism.campaign prepare --out results/preflight
python3 -m benchmarks.prism.campaign run --profile smoke \
  --duration 60 --out results/smoke-reference
```

For a specific paper figure's GPU cases, original trace plans go under
`--trace-dir` as `figureNN-TRACE-SLOTS.jsonl` (for example,
`figure08-arena-chat-2.jsonl`). Rows need unique `id`, logical `model`,
`offset_s`, `prompt`, `input_tokens`, and `output_tokens`. The matching
`.meta.json` must identify `identity`, `slot_count`, `duration_s`, and
`original_production: true`. That declaration must describe the actual data;
it is not a way to relabel the bundled trace. Exposure cannot be extended by
looping the trace. Primary runs preserve request lengths. Requests exceeding
the configured context fail preflight explicitly. The earlier 512-token
output cap changed 137 of the 753 bundled selected requests; it was removed.
The low-level workload helper can record explicitly requested diagnostic
caps alongside original lengths, but primary campaigns do not request caps.

Raw trace-analysis files for Figures 1/12/13 instead need `model` and
`timestamp_s` rows, with `identity`, `duration_s`, `start_epoch_s`, and
`original_production` in the sidecar. UTC epoch alignment determines complete
days. Use repeated `figures build --trace PATH` arguments for multiple datasets.

After valid measurements exist:

```bash
python3 -m benchmarks.prism.activation --out results/activation --repeats 5
python3 -m benchmarks.prism.figures build --out report/prism_figures \
  --results results/figure-campaign \
  --measurements results/activation/measurements.jsonl
```

Explicit measured records have `figure`, `panel`, `series`, numeric `x`/`y`,
`origin: measured`, and a real `source_file`. Layout/panel names are in
`figure_plots.py`. Export recomputes SLO attainment from raw request records
and fixed thresholds. Missing panels are labeled as unmeasured.

Figure 6 additionally needs `results/figure-campaign/normalization.json`
with positive `kv_budget_bytes`, `token_tput_reference_per_s`, and a written
`measurement_basis`, common to both methods. Each curve cannot use its own
maximum. Incomplete native token timestamps or invalid live-token accounting
withhold that curve. Figure 8's queue slice uses Model 2 scale 1 as a declared
choice because the paper does not identify which sweep run supplied panel b.

Figure 7's memory panel reconstructs `(logical capacity - resident weight
charges) / outstanding GPU-assigned requests` at each recorded GPU arrival,
then computes arrival-weighted means in five-second bins. This follows the
weights-subtracted-capacity/request-count definition in the pinned controller's
`_print_stats_loop`, rather than plotting raw free memory. Successful requests
retire at native finish; failed requests retire at the client timeout/end.
Requests still waiting at the global router are not assigned to a GPU and are
excluded. Zero bins mean no included arrivals, not zero physical capacity. The
two enabled/disabled panels share the same y-axis limits. The full samples,
counts, configuration-equality checks and output-parity results are retained in
`l4-global-ablation.json`; the raw headroom events remain in each case archive.

The completed primary Figure 15 idle-threshold cases observed **zero idle
evictions**. Their means are descriptive run outcomes, not evidence of the
paper's eviction-threshold tradeoff; the plot shows unconnected points with an
explicit annotation. A separate correctness probe passed: two Qwen1.5B
instances share one L4 under an enforced 5 GiB logical
cap, so only one charged weight set fits at once. A second model request forces
the 20-second idle-eviction path. Both requests completed, and the first model's
weights were released before the second became resident. Poll-based last-active
accounting yielded a measured 16.812-second gap after the last native finish;
the probe records that five-second polling resolution. This constrained synthetic probe
does not replace the trace sweep or establish its missing convex tradeoff.

Native controller-off telemetry guards, allocation counters, queue samples,
and idle/history parameters are applied only to the disposable research
runtime checkout, with before/after hashes. Their completed live cases are audited separately; the idle-eviction path has not yet been exercised by the primary sweep.

## Current execution evidence

The replacement Oregon On-Demand host `i-02f10a79e2c03b002` has four L4s.
All four primary cases completed on two active GPUs, with 753/753 successful
requests per case and the unchanged public-artifact absolute SLO table.
Native PRISM/static/elastic/local TTFT attainment was 12.2/20.5/21.0/12.0%;
TPOT attainment was zero in each case. This model mapping has not reproduced
the paper's performance advantage. The [raw diagnostic](../../report/prism_figures/l4-original-slo-diagnostic.png)
retains the single-trial and output-parity limitations; it is separate from
validated paper-figure export. The strict report gate withheld those figures.

The CPU suite passes 87 tests, including controlled admission, process-group cleanup, controller-cadence checks, preservation of the full grid when grouping matched conditions, and resource-bounded accepted-set dispatch. Serial static/elastic probes passed for both
Llama architectures; concurrent outputs vary even between two static runs.
The separate controlled-pressure profile completed all four scale-1 comparisons; its raw accounting and parity audit are in `results/controlled-validation.json`.
The latest instruction sets a $60 nightly budget. The existing host stops at
2026-11-14 12:20:13 UTC if work remains; no further instances may be launched.
Completed results must be preserved and pushed before requested final teardown.

## Predeclared L4 campaign (2026-11-14)

`figure_campaign.py` and `results/l4-figure-matrix.json` specify 107 planned
measured adaptations, totalling 3.26 hours of offered traffic before startup/drain.
Axis and source-window revisions were recorded before their affected cases ran,
as described below. All cases use real BF16 weights; the primary
2×3B + 6×1B original-SLO results remain separate.

- Figure 5: the controlled eight-slot model mix, five methods, rate factors
  4/8/16/32, SLO factors 1/5/10, and 1/2/4 L4 GPUs. Each case uses source
  seconds [150,270) of the bundled trace. The factor-5 fixed target is the historical
  artifact default, not a new L4 calibration. This is one trace, not fabricated
  Hyperbolic and Arena-Chat panels. The GPU sweep uses eight rather than 18 models.
- Figure 6: two 3B models, a declared 60-second synthetic phase shift at 20 s,
  2 aggregate requests/s, 1024 input and 512 output tokens. These lengths fit
  the original trace's context range. They intentionally create KV demand near
  the two-model fixed-cache capacity; this is a mechanism probe, not the private
  Arena-Chat segment. One common normalization denominator applies to both modes.
- Figure 7: two GPUs, identical initial residency and five worker slots per GPU
  in both arms, global placement on/off, rate factors 4/16, source seconds [120,300). The extra
  worker permits destination-first migration of four resident models per GPU.
- Figure 8: two 3B models, 32-second synthetic mixed-length traffic, 16 requests/s,
  1024/128 input tokens for Model1/Model2 and 128 output tokens. Model1 TTFT factor
  stays 8; Model2 varies 1–5; TPOT stays at factor 5. Dedicated measured prefill
  speeds are required before Algorithm 2 runs.
- Figure 10: actual acknowledged activation RPCs for 1B and 3B, five repeats,
  with/without the public parallel loading service. No H100/NVLink claim.
- Figure 14: two 3B models, the native allocator, 4–32 aggregate requests/s,
  60-second constant arrivals, 128/128 tokens. The controlled budget adapter is
  disabled here so its serialized accounting is not counted as native overhead.
- Figure 15: 20/45/90-second idle thresholds and 20/60/120-second rate windows,
  source seconds [120,300) of the bundled trace at rate factor 16. Additional migration
  threshold trials at 0/.01/.05/.1 are an explicitly separate sensitivity test.

These are reduced experimental grids, not exact replicas of unpublished points.
Figures 9 and 11 still lack the paper's scale and private production evidence;
Figure 12's consecutive-day correlation cannot be measured from ten minutes.
Do not duplicate the bundled trace into two named production datasets, extrapolate
32-GPU results from four GPUs, or infer production revenue from token throughput.
All failures, output-parity deviations, client lag, startup/drain time, and source
revisions remain in the evidence. A win is not a condition for retaining a run.

Before executing the 92-case figure matrix, the default migration threshold
was changed from 0 to 0.01. The zero-threshold original-SLO run remains intact:
it completed 678 requests but caused 68 residency activations and 60 releases.
The paper explicitly suppresses marginal migrations with a positive threshold,
without publishing its value. 0.01 is a declared adaptation, not a recovered
paper parameter or an optimum selected from a sweep. The separate 0/0.01/0.05/0.1
sensitivity retains all four settings. Future runs also implement the paper's
idle eviction under resident KV pressure, as well as blocked model activation;
the earlier controlled run only checked blocked activation. Each new case records
SHA-256 hashes of all harness modules so this distinction remains auditable.

A second pre-execution correction separates Figure 5's TTFT and TPOT SLO sweeps:
each varies factors 1/5/10 while the other metric stays at factor 5. The matrix
therefore contains 107 cases (3.26 hours of offered load, plus startup/drain),
replacing the joint-threshold draft. The actual base thresholds remain unchanged.
Repeated factor-5 cases are retained as separate scheduled observations rather
than selecting whichever is better. No figure-sweep observations informed this
correction; it follows the paper's axis definitions.

Figure 10 additionally measures five fresh server/engine startups per available
model size. That series includes readiness and inference warmup, while the
reused-engine series measures acknowledged activation RPCs; the broader scope is
visible in the series label and every measurement record. Checkpoints may be in
the OS page cache. These timings must not be described as identical load-only
measurements or as evidence about cold remote storage.

The active on-host campaign is `prism-final-grid-v6.service`, serialized
by `/run/prism-manual-experiment.lock`; its committed entry point is
`run_final_grid.sh`. The previous v5 campaign completed all mechanism and
sensitivity cases. The v6 campaign repeats QLM after the final-token timing
repair, then runs Figure 5 under a consistent runtime.
It neither allocates nor terminates an EC2 instance. The independent budget
guards remain unchanged. Raw result checkpointing continues on its existing timer.
`results/remaining-campaign-v5.json` records the deployed bundle and readback.

## Additional public timestamp proxy

The public [Arena human-preference 140k dataset](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k),
revision `6322995ab34d7c2693e3f47dd13fa5caa0789a74`, supplies 135,634 vote records
and 53 model names over 97 complete days. Only `model_a`, `model_b`, and `timestamp`
columns were downloaded; the 2 MB compressed metadata and its provenance are
stored under `results/public-arena-votes*`. The dataset is CC-BY-4.0.

`public_votes.py` generates additional Figure 12/13 layout diagnostics. They are
**vote-time proxies**, not request-arrival traces: filtering and vote delays can
change activity distributions, and gaps do not prove a serving model was idle.
Both model names contribute a presence event at each vote. Repeated votes are
retained. The source has timezone-naive timestamps; UTC is an explicit alignment
assumption. No claim is made that these records reproduce PRISM's Arena-Battle
sample or its four-trace comparison. The public LMSYS-Chat-1M schema was also
checked and does not expose a timestamp column.

To reproduce the metadata-only download and proxy plots:

```bash
python3 -m benchmarks.prism.download_vote_metadata --out /tmp/arena-metadata
python3 -m benchmarks.prism.public_votes /tmp/arena-metadata/votes.jsonl.gz --out report/prism_figures
```

The downloader used PyArrow 22.0.0, aiohttp 3.13.2 and fsspec's HTTP range reader.
It reads only the requested Parquet columns, not conversation text.

## Replay bounds and lifecycle validation

All main comparisons use a 120-second timeout measured from intended arrival and
a maximum of 512 concurrent client requests. Every timeout or client-overload
rejection remains an SLO miss. These bounds limit drain time and can change later
queue pressure; they are not asserted to be the paper's unreported client policy.
The forced cancellation probe uses a deliberately shorter 10-second timeout,
then verifies new admission and an empty final controller queue. It is a
correctness test, not an SLO comparison. Native first/last-token clocks, every
decode timestamp, and intended-arrival TTFT identities are audited before plots.

## Native concurrency-limit follow-up (12:03 UTC)

After the full primary TTFT/TPOT-factor groups completed, telemetry showed the
primary 128-request engine limit binding: at 32x load, model_1's median running
batch was 128. The pinned `tp_worker.update_memory_info` instead derives the
default from native token capacity and request-pool size when no override is
provided. Physical memory was below device capacity, which does not itself
identify a compute, bandwidth or scheduling bottleneck.

`native_limit_sensitivity.py` preserves the primary results and separately runs
PRISM at original SLOs first, then static and full-accepted-set PRISM at 16x load
and factor-5 SLOs. It removes the backend override and raises the client limit
to 8192, above every offered request in these replays. The intended-arrival
120-second timeout, model mapping, source window and memory budget remain.
Both limits change, so their individual causal effects are not isolated.
This is an exploratory two-method comparison, not a replacement of the five
primary methods or proof of matching the paper's concurrency/KVPR. It takes
priority over the remaining rate and one-GPU points within the unchanged
12:18 job cutoff and 12:20:13 host stop. The source-based change and primary
telemetry are recorded in `results/concurrency-limit-audit.json`.

## Post-primary mechanism diagnostics (selected at 05:53 UTC)

The first 16 requests/s Figure 8 cases queued for tens of seconds. A separate
optional sweep repeats all ten policy/SLO combinations at exactly 2 requests/s
with the same two 3B models, lengths, duration and reference thresholds. The
eightfold reduction is an exploratory response to measured overload, not an
empirically verified H100-to-L4 equivalence or a replacement of the primary data.
A second optional diagnostic enables MPS for the two native Figure 14 modes at
8 requests/s and compares with the earlier MPS-off cases; timing/order effects
remain uncontrolled. Both are queued after the primary matrix and full baseline
retries, use the existing host, and refuse to start new cases after 12:00 UTC.
`mechanism_sensitivity.py` records the complete protocol before execution.

The public artifact's TTFT range (21.9–48.6 ms) does not match the v3 paper's
reported 40–130 ms range. We retain the auditable artifact values unchanged and
do not claim those are the unpublished v3 per-model thresholds.

Figure 14 retains the native configuration: static pools charge 0.6 GiB per-engine
working headroom, whereas elastic allocation uses native physical-free-memory
accounting. Saturated latency differences therefore combine capacity, admission,
queueing and allocator effects; they do not isolate mapping overhead. Every
latency curve has a completion/throughput companion, including cap rejections.

The policy adapter migrates by activating a destination then draining source
requests. It does not reproduce the paper's in-flight KV transfer over NVLink.
The measured L4 host has PCIe host-bridge links between GPUs.

## Admission-budget consistency repair (06:01 UTC)

The allocator already enforced the controlled 16 GiB weights-plus-mapped-KV
budget, including actual ballast. The native GPU admission resource manager
still estimated headroom from its physical GPU fraction and actual weight
metadata, ignoring that smaller logical bound. This could admit work that the
controlled allocator could not immediately satisfy, and its arrival telemetry
was native estimated headroom rather than controlled-budget headroom.

Runtime preparation installs a cap: effective admission
headroom is max(0, min(native estimate, logical unmapped bytes)). Native safety
reserves remain effective; cached mapped pages remain charged, as in upstream.
It is conservative and does not count unused token slots within already mapped
slabs. CPU tests verify both independently binding limits, ballast/KV charges,
release recovery, and patch idempotence. Per-case events report both estimates
and the effective value. Figure 5 and subsequent phases use this correction.
The original scale-1 comparisons and initial two-model phase are preserved with
their earlier sources; they are not silently pooled with corrected runs.
Figure 14 has no controlled spec and is unaffected. Host-local before/after
source archives and `results/admission-budget-repair.json` identify the change.

## Trace-window revision before Figures 5, 7 and 15 (06:09 UTC)

Input-only inspection showed the first 120 and 180 seconds offer traffic for
only five configured slots and precede the large model_4 demand increase. Before
any affected case ran, Figure 5 moved to source seconds [150,270); Figures 7 and
15 moved to [120,300). The latter contains four model_4 arrivals in its first
90 seconds and 80 in its second half after the controlled resampling, while
model_1 falls from 52 to 31. This tests the placement response to shifting load.

All methods use identical windows, source lengths, within-window arrival gaps
and absolute SLOs. Times are rebased to zero without compression. Figure 5 has
four traffic-bearing models at rate 1; Figures 7/15 have five, although eight
instances remain configured. The full 600-second scale-1 comparisons still cover
all eight slots and are retained separately. Selection used source arrivals,
not GPU outcomes from these unstarted cases. `transition-window-protocol.json`
records the deployment and the guard that no Figure 5/7/15 case existed yet.
The case count and sweep axes are unchanged. Each phase now retains its own
manifest instead of overwriting the only copy of the planned case list.

## Figure 6 capacity repair and resumable queue (06:22 UTC)

The first static Figure 6 attempt had no benchmark requests. Its second 3.516 GiB
KV pool waited indefinitely because native initialization required that pool plus
a 2.28 GiB reserve, while only 5.28 GiB remained. Both Figure 6 methods now use
a common 18 GiB weights-plus-KV budget (static pools 3.016 GiB each), leaving
more runtime headroom. The plot reads its common normalization budget from the
recorded runtime specs and rejects unequal budgets. Figure 8 retains 19 GiB;
Figure 14 retains native accounting.

The stopped queue's no-traffic Figure 6 attempt and interrupted Figure 14 static
12 requests/s attempt (720 recorded requests but no final summary) were moved
into `failed-attempts` with explicit invalidation records. Both are rerun; no
measurements are silently overwritten or used as valid comparisons. The new
`run_remaining.sh` owns the GPU lock, first runs a fresh cancellation/recovery
probe with corrected admission, resumes completed-case-aware Figure 6/8/14,
retries full MuxServe/QLM, then runs Figures 7/15 before the large Figure 5 grid.
Optional diagnostics remain last. The old waiting retry/supplemental units were
stopped before taking the lock. New commands have a 12:18 UTC cleanup deadline;
the independent 12:20:13 UTC host/AWS stop guards remain unchanged.

The fresh GPU recovery probe with the admission cap passed before v5 resumed:
656 tokens preceded the forced timeout, the follow-up completed, and the final
controller head set was empty. Its 47 admission samples record the native,
logical and effective bounds. Both repaired Figure 6 modes completed 120/120
requests. These checks establish recovery and request accounting, not a
scheduler performance advantage.

## Owned-process cleanup repair (07:08 UTC)

An idle 264 MiB CUDA context from the completed original-PRISM case remained in
container PID 7096, reparented to PID 1 in its original process group 6830.
It was identified using its benchmark-output environment field. It remains
untouched during the active comparisons; physical memory samples include it.
The runtime previously stopped its group only while the parent was alive, and
could miss surviving workers after the parent exited. Future invocations now
retire the owned group regardless of the parent's exit state, including workers
that ignore SIGTERM. An actual Linux process-group regression test verifies
orphan cleanup and survival of an unrelated process group. The already running
full QLM case retains its imported runtime; all subsequent Figure 5/7/15 cases
use the new cleanup path. Scheduling, inference and SLOs are unchanged.
`results/process-group-cleanup-repair.json` records the source hashes and deployment.

## Baseline dispatch cadence correction before Figure 5

The first full QLM/ServerlessLLM runs inherited Prism's five-second global
control loop. Source review found a one-second ServerlessLLM loop and no fixed
five-second sleep in QLM's public queue. Subsequent time-sharing ports use one
second; QLM's value is a declared solver-bounded adaptation. The native Prism
interval stays at five seconds. CPU execution of both actual controller branches
checks the override and unchanged default. `baseline_cadence.py` repeats both
600-second absolute-SLO comparisons in a separate directory before Figure 5.
Earlier results remain intact and are labelled with their five-second driver.
All of this runs under the existing deadline and on the existing host.

## Resumed final-token timing correction (08:53 UTC)

The first one-second full QLM run completed 676/678 requests. Two rejected
records had no native finish timestamp: both had been evicted with exactly one
output token remaining. The pinned generation-prefill path calls
`check_finished()` without `set_finish_time()`, and the prior adapter appended
its resumed decode timestamp after `stream_output()` had serialized metadata.
The port now completes those clocks before serialization, retaining the original
first-token time and all eviction delay. It refuses to conceal gaps longer than
one decode step. A regression test checks the serialized copy, not merely the
request object after streaming.

The grid was stopped, its first three completed cases and one interrupted case
were preserved under `failed-attempts/before-final-token-timing`, and all Figure 5
cases restart with the same source hashes. The earlier full QLM run remains there
as well. This is a correctness-driven replacement, not selection of the better
performance trial. `final-token-timing-repair.json` records the exact hashes and
SSM deployment. The replacement full QLM run must pass native token-timeline
auditing before the grid proceeds. No SLO, request plan, or budget deadline changed.

## Eviction lifecycle repair and identical-condition reuse (09:12–09:17 UTC)

The timing-repaired full QLM attempt lost its serving process during model
eviction at about replay second 408. The controlled allocator correctly refused
to release residency while mapped KV remained. That run's 425 successes and
253 transport failures are invalid comparative evidence and are preserved with
an explicit invalidation record. The native normal-loop retract path did not
filter requests that had just finished, allowing already-freed request/KV slots
to be processed again. The port now filters completed batch members before
native retraction. It also preserves the generated prefix and CPU KV of a
restored waiting request if it is evicted again before its next GPU step.

The common runtime now rejects any serving-parent exit during replay, even
when the client has recorded every offered request as success or failure. The
offline auditor independently checks the saved pre-cleanup parent exit code.
These are correctness gates, not SLO improvements. The fresh forced CPU-KV
probe passed 3/3 requests with exact 1,024-token parity before another full QLM
repeat. Deployment hashes are in `results/eviction-lifecycle-repair.json`.

The restarted Figure 5 grid has 65 plotted settings but 55 unique conditions:
for each of five methods, TTFT factor 5/TPOT factor 5/two GPUs appears in three
panels. Those identical settings now share one measured trial, chosen by the
lexicographically first case name independently of outcomes. Every load, SLO
factor and GPU-count value remains. No requests, model settings, or SLOs change.
`results/shared-figure5-protocol.json` records all ten aliases before the new
grid starts. The 55 unique cases use deterministic seed-243 order. The atlas
reports distinct trial count and supported plot points separately; comparison
counts deduplicate reused pairs. Reuse supplies no independent repetitions or
uncertainty estimate. This reduces redundant GPU time within the unchanged cap.

The active queue is `prism-verified-grid-v7.service`, running
`run_verified_grid.sh`; v5 and v6 are stopped. It validates forced preemption
and the full original-SLO QLM replay before restarting Figure 5.

## Exploratory accepted-set dispatch check (10:57 UTC)

Rereading Algorithm 2 after the rate-8 primary result highlighted a fidelity
limit: the conservative adapter admits at most one selected request per model
per dispatch tick, although the pseudocode returns the full accepted set S.
`dispatch_sensitivity.py` tests full accepted-set admission within the same
resource bound, backend-empty gate, and already-late fallback. The first
120-second replay uses unscaled absolute reference SLOs; the second matches the
primary rate-8 factor-5 case. These are explicitly exploratory, not predeclared
paper reproductions, and do not overwrite the primary matrix or its losses.
The case and controlled spec record `local_dispatch_policy`; admitted-set events
record the number dispatched and remaining budget. A native-queue CPU test
checks deadline order, two same-model admissions, and preservation of the
third request when the resource limit binds. The unchanged primary grid
resumes after both checks. Both spending guards retain the same cutoff.
