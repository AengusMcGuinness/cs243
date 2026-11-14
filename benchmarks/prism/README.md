# Scaled Prism reproduction on four L4 GPUs

Work is on `prism-benchmarks` in `/home/aengus/243/cs243`. The selected topology
is **one `g6.12xlarge` with four L4 GPUs**, following the user's clarification.
This directory is separate from the hybrid-cache/Mooncake prototype and its
earlier parity failures. It uses the original Prism research runtime.

**Current state: the four primary original-SLO cases have completed.**
Oregon On-Demand instance `i-02f10a79e2c03b002` has four healthy L4 GPUs.
It launched without user data, and the user subsequently authorized manual
setup and experiment execution. The latest instruction caps tonight's work at
**$60**, with no more machines. A conservative cutoff stops this host at
**2026-11-14 12:20:13 UTC** (11 total host hours, at most $50.6176 compute,
leaving $9.3824 for storage/transfer and the earlier failed attempt). Results
remain on EBS if the budget expires before completion. On completion, preserve
and push results, then terminate as requested. The acquisition loop has exited;
email remains success-only. The instance costs $4.6016/hour while running.

The pinned CUDA allocator built successfully. Static and elastic smoke runs
each completed all 26 requests with valid token counts and timing data.
Two full output sequences differed under concurrent replay, so the report
gate withheld figures. Serial allocator diagnostics passed for both model
sizes. Repeating the static baseline also changed the same two sequences at
the same positions, indicating batching-related numerical variation. The
four 600-second original-reference-SLO cases each completed 753/753 requests
on two active L4s, using the requested two-3B/six-1B BF16 mix. TTFT attainment
was 12.2% for native PRISM, 20.5% for static, 21.0% for elastic, and 12.0% for
elastic with local scheduling. TPOT attainment was 0% in every mode. The
unchanged reference targets were not recalibrated. This provisional mapping
did not reproduce the paper's advantage. These are single-trial raw
public-artifact observations; exact loaded-output parity remains unestablished,
and validated paper-figure export is withheld. The separate controlled-pressure
candidate is undergoing architecture validation at the same reference targets.
The local benchmark suite passes all 49 tests. See [execution status](results/STATUS.json)
and [manual run evidence](results/manual-run-20261113.json).
The predecessor failed during Docker package installation and terminated;
its separate [failure evidence](results/first-allocation-20261113.json) is retained.

The experiment tests whether elastic GPU memory and coordinated scheduling
improve TTFT/TPOT SLO attainment under changing multi-model load, at fixed GPU
count. A positive result is not assumed. This is a **scaled artifact
reproduction**, not an exact reproduction of the published numbers.

The primary protocol now **keeps the authors' absolute SLO tables fixed**;
it does not recalibrate them to make L4 results look better. See the
[all-15-figure gallery](../../report/prism_figures/index.html),
[figure protocol](FIGURE_PROTOCOL.md), and
[machine-readable coverage](../../report/prism_figures/coverage.json).
Figures 3/4 are vector redraws; Figures 1/13 currently have explicitly labeled
bundled-trace diagnostics. The [L4 smoke-memory diagnostic](../../report/prism_figures/l4-smoke-memory.png)
is measured GPU data with separate [provenance and limitations](../../report/prism_figures/l4-smoke-memory.json).
The [original-SLO diagnostic](../../report/prism_figures/l4-original-slo-diagnostic.png)
shows all four primary measurements, with [parity checks and provenance](../../report/prism_figures/l4-original-slo-diagnostic.json).
Paper performance panels remain unvalidated.

## What is pinned

The local paper is [Prism v3](../../papers/prism.pdf),
[arXiv:2505.04021v3](https://arxiv.org/abs/2505.04021v3). The public research
artifact was located during this task; it is more complete than the separate
production kvcached library used by the earlier project.

| Component | Pin |
| --- | --- |
| [Authors' Prism runtime](https://github.com/Multi-LLM/prism-research) | `prism/`, commit `595ec1f170e75a43897a7a2ad58ac5a9820aa2e8` |
| [Matching legacy allocator](https://github.com/ovg-project/kvcached/tree/prism/shm) | `prism-kvcached/`, commit `d78649d0c2b7d2ff32eb48a423df7bf60054f4c9` |
| SGLang base container | `lmsysorg/sglang@sha256:703a5b23080fd92454dc2cc938005f3f52d08aea808715568769b90143602c21` |
| Bundled trace | SHA-256 `e36022a9eb4bb40f5acb2bcf2c5db00213e42275523dc1440c0c9f49de93f2c8` |
| Small model | Llama-3.2-1B-Instruct, revision `9213176726f574b556790deb65791e0c5aa438b6` |
| Larger model | Llama-3.2-3B-Instruct, revision `0cb88a4f764b7a12671c53f0838cd831a0843b95` |

[artifacts.json](artifacts.json) includes the model shard hashes, computed from
the existing local snapshots. Runtime preparation verifies those hashes and
KV geometry before accepting a model. Models use real BF16 weights; there is
no dummy-weight or quantized path. Llama access must already be licensed; the
bootstrap reuses the project's private S3 snapshots without placing tokens in
user data. Each alias is an independent model instance with separately charged
GPU weights, even though aliases share a checkpoint and CPU storage.

The 8-model experiment uses **two 3B and six 1B BF16 instances**, chosen using
estimated weight, runtime, and cache footprints. **This mapping is provisional:**
we have not established that it preserves Prism's weight-to-KV ratio,
concurrency, or compute-versus-memory bottleneck. Parameter count alone does
not establish equivalent scaling. Slots 1 and 4 use 3B; the other six use 1B.
The separate two-model memory diagnostic uses two 3B instances.

The [KVPR audit](results/kvpr-audit.json) now establishes a concrete mismatch
in that mapping. The historical eight-slot artifact maps slots 1/4/5 to 8B,
slot 2 to 3B, and slots 3/6/7/8 to 1B. BF16 KV bytes per token are 128 KiB
for its 8B, 112 KiB for 3B, and 32 KiB for 1B. Our substitutions therefore
retain 87.5% of per-token KV demand in slots 1/4, 25% in slot 5, about 28.6%
in slot 2, and 100% in the unchanged slots. Those are not proportional changes.

Section 6.1 defines per-GPU KVPR as the sum of each resident model's token
rate times KV bytes/token divided by its TPOT SLO, all divided by shared KV
capacity. Keeping the SLO fixed therefore does not preserve KVPR when both
the numerator and remaining memory change. The audit's offered-token proxy
retains about 76.9% of the aggregate SLO-weighted numerator over the bundled
trace, but that is **not measured KVPR**: it assigns requested output tokens
to arrival windows, whereas the paper counts admitted input and actually
generated decode tokens. Actual rates, residency, and physical headroom remain
unmeasured. A single request-replication multiplier cannot exactly compensate
for all these different per-slot factors. This also does not establish the
mapping of the unavailable full paper-v3 trace/catalog.

A [conditional scaling proposal](results/scaling-proposal.json), generated by
`python3 -m benchmarks.prism.scaling_proposal --out PATH`, instead uses three
Qwen2.5-1.5B, one Qwen2.5-0.5B, and four SmolLM2-135M BF16 instances.
Their parameter counts, KV geometry, immutable revisions, and weight-file hashes are pinned in
[model-candidates.json](configs/model-candidates.json). The eight independent
weights total 10.549 GiB. The separate `pressure` profile implements this design;
the requested two-3B/six-1B first experiment is unchanged. New checkpoints are
downloaded and verified on the host before the controlled-profile preflight.

For a common memory scale alpha=0.2, the design explicitly adds 1.523 GiB of
resident-model memory ballast in total, so each instance's weight charge is
20% of its reference weight. That ballast must actually occupy memory and be
loaded/freed with residency in every compared mode; changing controller
metadata alone would not enforce the design. Per-GPU shared KV capacity is
also capped at 20% of the corresponding reference resident set's capacity.
For an **illustrative**, unmeasured 80-GiB reference budget this gives a
16-GiB model-plus-cache budget per L4, or 18.4 GiB including the current
0.6-GiB/engine overhead estimate for four engines. These overhead estimates
and native model compatibility still require GPU validation.

With absolute SLOs unchanged, target observed token-rate factors are 0.914286
for original 8B slots, 1.866667 for the original 3B slot, and 0.284444 for
original 1B slots. These make the KVPR numerator and denominator both scale
by 0.2 for any corresponding resident set. They are targets for **admitted
input plus generated output token rates**, not a claim that multiplying
offered requests yields those exact rates. Non-integer request resampling
changes relative popularity and finite traces' active groups; the two-request
tail slot cannot support reliable statistics after thinning. Original traces,
adequate exposure, and observed rate/headroom measurements are needed.

This is a controlled memory-pressure experiment with explicit artificial
reservations. It is not an off-the-shelf model swap that reproduces the whole
system: equal KVPR alone does not ensure equal concurrency, compute/bandwidth
limits, latency, activation costs, or SLO attainment. The proposal requires
new memory-budget enforcement and the paper-v3 scheduler before it can be
executed as described. Its CPU algebra checks do not establish empirical
equivalence to the paper.

## Paper benchmark coverage and limits

| Paper experiment | Prepared scaled experiment | Fidelity limit / remaining work |
| --- | --- | --- |
| Fig. 5: load, SLO, and GPU-count sweeps | Figure-specific rate grids and separate TTFT/TPOT scales; 8 slots for rate/SLO, 18 for GPU supply | Original production traces and named baselines are missing; L4 GPU axis is 1–4 |
| Fig. 6: cross-model memory sharing | Two 3B instances, fixed vs. elastic pools, per-request output and physical memory telemetry | Uses bundled ranks 2/14; the exact two-model paper trace and 20-second phase transition are unavailable |
| Fig. 7: global placement ablation | Identical resident configs and worker pools, toggling only the controller | Public controller differs from v3 KVPR; CUDA validation remains necessary |
| Fig. 8: local admission ablation | Model 1 TTFT scale fixed at 8, Model 2 scales 1–5; native waiting-queue instrumentation | Source queue uses an older slack heuristic, not paper v3 Algorithm 2 |
| Fig. 9: catalog/resource scaling | Plot layout and GPU-target censoring logic | Exact 58-model SLOs/catalog absent; no invented 16–32-H100 measurements |
| Fig. 10: optimized model activation | 1B/3B native activation RPC benchmark, preinitialized vs. parallel service | HTTP timing scope differs from direct load-only timings; naive/8B/14B/70B series are absent |
| Fig. 11: production throughput/revenue | Unavailable | Requires private companies' production workloads and billing data |
| Figs. 12/13: request shifts and volatility | Raw-trace statistics with complete-hour/day checks | Four original production traces are absent; bundled diagnostics are separate |
| Figs. 14/15: overhead / parameter sensitivity | Constant-rate 3B/3B workload; idle/history-window parameter overrides | L4 replaces A100/H100; public history policy differs from v3 KVPR |

The matrix includes `static` (equal fixed memory partitions), `elastic`
(fixed placements, elastic memory), `local` (elastic + native GPU queue), and
`prism` (native controller, worker pool, and model service). These are
**mechanism baselines and ablations**, not substitutes for MuxServe++, QLM,
or ServerlessLLM. The authors' modified versions/configurations of those
baselines are not present. No speedup over those systems can be claimed.

There are further source-versus-paper differences. The public global policy
uses request/memory history, rather than a literal implementation of v3's KVPR
Algorithm 1. Recorded runtime patches expose the idle and history settings;
defaults are 45s/60s following the paper text (upstream defaults were 50s/30s).
Its GPU-local queue prioritizes `arrival + SLO - estimated_prefill` and admits
by estimated bytes; it does not implement the Moore–Hodgson selection in v3
Algorithm 2. Pins make these differences reproducible; they do not erase them.

## Run

Initialize the two new submodules from the project root:

```bash
git submodule update --init prism prism-kvcached
python3 -m pytest -q tests/test_prism_benchmarks.py tests/test_prism_paper_figures.py tests/test_prism_controlled.py
```

The streaming transport test additionally requires `aiohttp==3.11.10`;
without it that test is explicitly skipped. The recorded local test run used
`/tmp/prism-bench-tests/bin/python`. The latest counts and run are
saved in [JUnit XML](results/cpu-tests.xml).

[bootstrap.sh](bootstrap.sh) is the actual EC2 user-data payload. It pins and
builds the original CUDA 12.1 runtime, downloads the existing private model
snapshots, starts a Redis version supporting multi-pop, and checks GPU/runtime
imports. It has **not executed on EC2 yet**. The intended launch is:

- `g6.12xlarge`, one-time Spot, current cap $2.50/hour;
- Ubuntu 22.04 Deep Learning Base NVIDIA-driver AMI;
- 200-GiB encrypted gp3 root disk, deleted on termination;
- IMDSv2 required, existing project SSM instance profile, no new public service ports;
- shutdown configured to terminate, with a four-hour boot deadline;
- results/checkpoints uploaded every five minutes to the existing private bucket.

Current Spot prices observed during preparation were $1.7347/hour in
`us-east-1b`, $1.981/hour in `us-east-1f`, and $2.7189/hour in `us-east-1a`.
Prices and capacity must be rechecked before retrying. These are observations,
not reservations or a cost guarantee. The existing us-east-1 G/VT Spot quota
is 48 vCPUs. At the November 12 readiness check, the five newly requested
quotas were still zero with support cases open: On-Demand in us-east-1,
and On-Demand plus Spot in us-east-2 and us-west-2, each requesting 48 vCPUs.
Request and case IDs are in [quota-requests.json](results/quota-requests.json).
No IAM policies were changed.

The harness is prepared for an initial GPU validation session, but the native
CUDA installation, real inference, output parity, and shared physical memory
budgets are not yet validated. The bootstrap now downloads a content-addressed harness and runs
[job_pipeline.sh](job_pipeline.sh). Regional AMIs, subnets, and dedicated
security groups with no ingress are recorded in [deployment.json](results/deployment.json).
Quota approval does not allocate a host: the local 30-minute continuation checks
capacity and the launch gates, then may allocate the campaign’s single host. Full paper-figure reproduction also
remains blocked by missing original traces and baseline implementations.

The automatic pipeline runs inside `prism-runtime` from `/workspace`.
For manual diagnosis after stopping that pipeline, the equivalent commands are:

```bash
# The instrumentation exports token IDs without requiring logprob computation.
python3 -m benchmarks.prism.campaign prepare --out results/preflight

# Authors' reference thresholds are the default; no L4 SLO calibration is substituted.
python3 -m benchmarks.prism.campaign run --profile smoke --duration 60 \
  --out results/smoke

# First experiment: two 3B + six 1B BF16 instances in all four serving modes.
# Unchanged absolute targets (scale 1) run before the predeclared artifact
# default (scale 5); mode order is randomized within each stage.
python3 -m benchmarks.prism.campaign run --profile original-slo --duration 600 \
  --slo-source reference --out results/original-slo

python3 -m benchmarks.prism.report results/original-slo --out results/original-slo-report
```

The frozen 8-model source plan has 753 requests in `[0, 600)` seconds, with
the upstream rank mapping `[2,14,3,10,5,19,23,24]`. Load scaling duplicates
requests at their original arrival times, instead of silently compressing
time. Primary replay now preserves all original input/output lengths. The
old 512-token output cap shortened 137/753 requests and was removed; all
selected original lengths fit the 4096-token context limit. Oversize external
requests fail explicitly instead of being silently truncated. Materialization
uses the proxy tokenizer to produce exactly the requested number of input
IDs; this does not preserve original prompt semantics. The source itself
contains repeated `Hello` prompts.

The 8-/18-slot numeric SLO tables are extracted directly from the pinned
authors' source, with TPOT milliseconds converted to seconds once. Logical
slots keep those reference thresholds even when their physical models shrink.
Separate metric and model scales are recorded in each case's
`effective-slos.json`; there is no hidden Model 2-to-Model 4 remapping.
The public 18-slot source comments that its table is P99 despite its P95 name;
the paper states P95. That provenance mismatch is retained, not silently fixed.

**Run the original SLO experiment first.** Do not recalibrate in anticipation
of slower hardware. The `original-slo` profile rejects calibrated targets and
never invokes calibration. It contains eight 600-second cases (80 minutes of
offered workload, plus startup/drain), with unchanged request lengths and
arrivals. The four-L4 host runs this eight-model colocation comparison on two
active GPUs; GPU-count sweeps use up to all four.

Missing an SLO is a valid measurement, not by itself grounds for recalibration.
Consider a separate L4-relative experiment only if correct runs yield uniformly
near-zero attainment across methods and the predeclared SLO settings, making
the comparison uninformative. First rule out server failures, output mismatches,
client overload, or unfair memory budgets; check dedicated low-load raw latency
against the unchanged targets to distinguish a hardware latency floor from
queueing. Record that evidence and retain the original results. A failure at
scale 1 alone is insufficient when the artifact's scale-5 comparison is useful.

`calibrate` remains available for that conditional, separate hardware diagnostic.
Using its output requires `--slo-source diagnostic-l4 --slos PATH`; primary
figure export rejects those calibrated targets. Rare tail slots have only a
few samples, so their diagnostic P95 estimates remain exploratory.

Smaller models need not require looser SLOs. Equivalent latency would require
the relevant work and the hardware's limiting throughput to shrink by matching
factors. Weight capacity, memory bandwidth, arithmetic throughput, KV geometry,
batching, and fixed runtime overhead do not share one scaling factor. For
example, halving weight bytes but quartering bandwidth doubles the idealized
time to stream those weights. This is an illustration, not a measured L4/H100
ratio. See [NVIDIA's performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html).
The proposed model mix may meet the original targets; measurement decides.

The full matrix is generated without starting GPUs:

```bash
python3 -m benchmarks.prism.campaign matrix --profile figures --repeats 3 \
  --out results/planned-order.json
```

The figure matrix has 180 cases per repeat and at least 30.79 host-hours of offered workload,
plus initialization/draining. **It cannot fit in one four-hour allocation.**
Run selected cases in separately bounded allocations using repeated
`--case NAME` arguments, preserving the recorded randomized order and all
per-case artifacts. Original-trace cases require per-figure plans supplied with
`--trace-dir`; run `campaign audit` to list missing inputs before provisioning.
Three repeats are recommended
for any claimed gain; the default one-repeat pilot is exploratory.

## Measurement and validity

Every offered request gets a result, including overload, transport failures,
HTTP errors, malformed/incomplete streams, wrong lengths, and aborts. TTFT
starts at intended arrival, including client launch delay. TPOT uses native
prefill/finish timestamps and actual completion-token counts, with a
`tokens - 1` denominator. Client-observed TPOT and the first observed token
count are also recorded to expose stream coalescing. Single-token
responses have undefined TPOT and are reported explicitly. Wall-clock rates
and rates excluding idle HTTP-service gaps are separate; active HTTP time is
an approximation of the paper's active serving time.

Generated token IDs, actual lengths, intended-arrival timing, commands,
materialized plans, model hashes, startup time, source pins, random order,
GPU memory/utilization, and mapped KV bytes are preserved. Native output-ID
instrumentation exports token IDs and counts live token allocations without
extra CUDA copies or synchronization. Queue/arrival samples support the
memory and arbitration figures. Before/after source hashes are recorded.
`prepare` also adds local snapshot metadata, exposes the two scheduler
parameters, and guards optional-controller telemetry in the native handlers.
These patches and the CUDA paths remain untested on a GPU.

Static pool sizes currently use estimated weights and 0.6 GiB of working
headroom per resident engine. Elastic allocation uses the legacy allocator's
physical-memory admission checks; these are not a proven common 19-GiB hard
cap across processes. **Measure actual overhead, tune/validate the static
partitions, check aggregate physical budgets, and verify native outputs before
claiming a fair memory-sharing gain.** The new global/no-global pair has
matched worker-pool settings and initial placements, but still needs GPU validation.

The report script refuses to fabricate missing plots and withholds figures
when matched output parity fails. It records common-success coverage and
counts failed requests in SLO denominators. It does not treat passing CPU
tests or plotting exploratory measurements as evidence that Prism's published
performance claim has been reproduced.


## Implemented controlled profile and remaining validation

`--profile pressure` runs the separate three-Qwen-1.5B / one-Qwen-0.5B /
four-SmolLM2-135M design with scale-1 reference SLOs. It requires a measured
prefill profile for the local/global scheduler modes. The first pipeline runs
only scale 1 for the original Llama experiment; it does not automatically run
scale 5 or recalibrate any SLO. The historical scale-5 cases remain available
for an explicitly selected sweep.

The adapters are applied to the deployment checkout and their source hashes
are recorded. The pinned submodule commits remain unchanged. They implement:

- Algorithm 1’s existing-pressure comparison (line 6), with explicit capacity
  and worker-slot feasibility guards; tau=0 is an exposed adaptation because
  no numeric migration threshold was supplied by the paper/artifact.
- Admitted prompt plus actually generated output token accounting over 60s;
  requested output length is never used as observed throughput.
- Destination activation before nonpreempting source drain. A failed activation
  leaves the source serving. One transition occurs per controller iteration.
- Algorithm 2’s Moore–Hodgson subset selection using measured dedicated prefill
  estimates. Deferred requests stay queued. An explicit late-work fallback
  serves one request when no request can still meet its deadline. Conservative
  backend-queue gating and one dispatch per model per tick are adaptations,
  and their effect on concurrency must be measured.
- A per-GPU process-shared ledger for resident weights, physical ballast, and
  mapped KV, protected across allocation/availability checks. Runtime overhead
  is outside the 16-GiB logical budget and must be measured on L4.

SmolLM2’s 384-byte per-layer KV cell does not divide the allocator’s 2-MiB
slab. The controlled adapter groups three native CUDA pages into a 6-MiB
logical slab, including worker-pool virtual address sizing. CUDA page size and
alignment stay at the original 2 MiB. This increases logical allocation
rounding. Speculative preallocation is disabled and budget reservations serialize
allocation across engines in all controlled elastic modes. These choices add
runtime overhead and are not claimed to reproduce paper performance.

`gpu_preflight.py` tests every substituted architecture under static and elastic
memory with complete output parity. Its serial dedicated HTTP TTFT provides a
conservative prefill-rate estimate, including framework/transport overhead;
it is not a kernel-only speed measurement and does not change SLOs. The GPU
preflight, ballast lifecycle, page mapping, migration, actual peak overhead,
and end-to-end pressure equivalence have **not yet passed on CUDA**.

Noninteger resampling preserves request lengths and arrival timestamps but
changes popularity/active groups. The two-request tail slot remains statistically
inadequate. The 80-GiB reference capacity is illustrative, not measured usable
H100 memory. The controlled experiment establishes a conditional algebraic
scaling target; it does not establish matched compute, latency, concurrency,
actual token rates, or full paper-v3 fidelity.

## Polling removed

At the user's request, the local timer/service and SNS allocation-email topic
were removed. No background polling or automatic retries remain. The timer had
fired twice but both CLI attempts failed before polling because the desktop
chat held an active-writer lock. Launch history and diagnostic logs are retained.
Manual launch preparation still uses `launch_payload.py` and the existing
$2.50/hour Spot cap and four-hour host deadline.

On 2026-11-13, the user separately authorized one Oregon On-Demand
`g6.12xlarge` at $4.6016/hour, with the same four-hour deadline plus storage/data
charges. All four Oregon zones and an automatic-zone attempt returned
`InsufficientInstanceCapacity`; no instance or benchmark volume was allocated.
The authorization and prepared payloads are recorded in
`results/on-demand-launch-plan.json`; API outcomes are in
`results/on-demand-attempts-20261113.json`. This did not re-enable polling.

## Automatic acquisition (2026-11-13)

At the user's renewed request, `launch_when_available.sh` now runs a standalone
AWS SDK helper, `acquire.py`. The latest user instructions are: start a pass every
60 seconds when API calls finish in time, send email only after allocation,
and launch with **no EC2 user data, no setup/benchmark commands, and no automatic
shutdown**. Slow passes never overlap; the SDK retains standard retry backoff.
The active configuration permits only Oregon On-Demand at $4.6016/hour and one
replacement `g6.12xlarge` with four L4 GPUs. Its 200-GiB root disk is encrypted.
The user explicitly approved leaving it running until they stop it. Compute
billing therefore continues until manual stop/termination; storage is separate.
OS-initiated shutdown stops the instance instead of terminating it. This does
not invoke Codex or automatically run PRISM.

The installed user service is `prism-acquire.service`; it has no automatic restart
on exit. After allocation it records the instance ID durably, submits the SNS
email, and exits. Restarting the script cannot allocate a replacement. If email
submission fails, subsequent passes only retry the notification. SNS email is
at-least-once; an ambiguous publish response can cause a duplicate notification.
Unsuccessful or blocked passes write to the local journal and send no email.
The earlier optional failure-email mode is disabled in the active configuration.
If submitting the allocation email fails, the instance ID remains saved and
subsequent passes retry only the notification, without launching another host.

The active helper locks `results/replacement-state.json`; the original
`results/poll-state.json` retains the first allocation's history. Only the
explicitly authorized, terminated predecessor `i-0564c4d432882c507` is exempt
from the one-allocation guard. Ambiguous launch responses retain the same EC2 client token and
payload. They block switching zones; intents older than six hours require manual
reconciliation. An allocated host is never automatically replaced, even if it
terminates or its experiment fails. Do not delete this state to force a retry.

```bash
# Inspect the background service and its journal.
systemctl --user status prism-acquire.service
journalctl --user -u prism-acquire.service -f
# Stop retries (does not terminate an already allocated EC2 instance).
systemctl --user disable --now prism-acquire.service
# Read-only account, subscription, price and quota check.
bash benchmarks/prism/launch_when_available.sh --check
```

The private configuration is `~/.config/prism-launcher/config.json` (mode 0600).
Credentials come from the existing `legion` AWS profile; no keys are copied into
the repository. The helper uses the dedicated environment at
`~/.local/share/prism-launcher/venv` with `boto3==1.40.70`. For foreground operation,
run `bash benchmarks/prism/launch_when_available.sh`; `--once` performs one pass.
The computer must remain powered on and online, with valid AWS credentials.
User-service lingering is enabled, so the job can survive logout and reboot.

Verification: 30 bootstrap/acquisition tests cover budgets/quotas, replacement
guards, durable allocation, ambiguous responses, notification failures, the
one-minute loop, silent failures, and manual launches with no user data.
The actual local SDK and confirmed SNS subscription worked for the first
allocation. New success-email delivery can only be checked after allocation.
