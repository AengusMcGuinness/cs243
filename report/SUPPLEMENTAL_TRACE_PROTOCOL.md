# Adaptive half-rate supplement, separate physical cohort

**Status, November 6:** prepared, not run. Final primary recovery found exact
output-hash mismatches in 116/518 common-success comparisons. Defer this
performance-only supplement until a separate baseline-repeat/batching/cache
diagnostic explains those discrepancies. No supplemental GPU is allocated.

This protocol was declared at **2026-11-06 03:20:37 UTC**, after inspecting
the primary `w3-independent` and `w1-joint-pooled` overload outcomes and before
any matched primary static comparison. It is an **adaptive supplemental
experiment**, not part of the primary protocol fixed before GPU outcomes.
The primary 12 cases, runtime files, and plans remain unchanged.

The question is whether the same memory-sharing implementation behaves
differently when the fixed workload arrives more slowly, and how static and
joint-pooled compare in that condition. This single extra load point is not
a saturation curve or proof that a favorable workload generalizes.

The supplement uses only the primary middle window, all **82 requests**.
Its source plan SHA-256 is
`8780c3686f419cb22b9899b1deda8e9efe9725a2e0dc9fcee59e56e8beb020e8`.
Offsets and the arrival observation span are multiplied by two, making the
span **600 seconds**; source time scale changes from 3 to 1.5. Every request
identity, model mapping, input/output token count, prefix hash, prompt seed,
and inclusion rule stays identical. The derived plan SHA-256 is
`a9cf3c2c4dd538cde79fd307f4068a3f84808f85a478a5d8c368f432b4ef7fb7`.
The original sampled/composed proxy-model and synthesized-token limitations
still apply; no new production trace or production semantics are claimed.

Run **three paired repetitions** on one new physical `g6.4xlarge` with one L4
and 16 visible vCPUs, after all primary cases finish and their instance is
verified terminated. Seed 243 fixes order before supplemental outcomes:

1. `r1-static`, then `r1-joint-pooled`.
2. `r2-static`, then `r2-joint-pooled`.
3. `r3-joint-pooled`, then `r3-static`.

Each case starts fresh vLLM processes and its own Store namespace. All source,
model, budget, layout, scheduling, calibrated-cost, and policy settings come
from the exact primary `CONFIG.json`: 4 GiB aggregate GPU KV, 6 GiB Store,
2 GiB staging per engine, H=600, reclaimable Store admission, synchronous
scheduling, 16-token blocks, maximum context 16,416, maximum sequences 32,
and no staged-buffer prewarm. Static keeps fresh/numpy/local-first settings;
joint-pooled keeps pooled/buffer/global-first settings. Previous 8-vCPU L4
cost coefficients remain unchanged, including their calibration limitation.
Doubling arrivals also doubles prefix-return ages while H=600 stays fixed.
The policy can therefore make different recency-based retention decisions,
in addition to experiencing different queueing pressure. This is its natural
behavior at the new arrival rate, not an isolated compute-load-only ablation.

Client workers remain 16, max pending 64, and per-request arrival-relative
deadline 120 seconds. The 5-second TTFT and 100-ms average TPOT SLOs, plus
the 1-second TTFT sensitivity, remain fixed. All offered requests and failures
remain in the denominator. Process timeout expands from 600 to 900 seconds
to accommodate the longer observation and drain; that outer safety envelope
does not alter the per-request deadline. Total case timeout stays 1,200 seconds.

Compare policies **within each paired repetition**, reporting shared-success
output parity and its coverage, failed requests, latency conditional on success,
all-offered SLO attainment, and startup-inclusive/workload costs. Do not pool
three repetitions' latency samples and label the result a median p95. The new
physical host confounds any direct before/after attribution to arrival rate;
compare static versus joint-pooled within this new cohort. Source/host/CPU/GPU
identity, actual geometry, physical-growth bounds, background work, and all raw
records must accompany results. No positive outcome is assumed.

`supplemental_trace.py` reuses the frozen checkpoint module's upload/archive
primitives, while its own summary expects six cases and checks each pair
separately. Native checks can reuse `validate_trace_system.assess_case` without
its 12-case top-level validator: create a temporary per-repetition projection
containing symlinks for the actual `rN-*` case IDs and an additional
`cases/w2-static` symlink to that repetition's static case. Keep original
`CASE.json`, case IDs, environments, source hashes, and frozen plans untouched.

The runner is **only for that new dedicated host**, after separate bootstrap
and GPU validation. Root supplies exact primary configuration, terminal-case
state, a termination record such as
`{"instance_id":"i-PRIMARY","state":"terminated","observed_utc":"..."}`,
and the observed new host identity/type JSON. Example launch environment:

Deployment must first restore the exact **source-checkpoint02** serving roots;
all 70 runtime hashes must match the original primary `CONFIG.json`. The
current checkout's benchmark README already differs from those sealed hashes,
so copying the latest serving roots would invalidate the intended comparison.
Overlay only these new `report/` supplemental files. Keep the independent
expiry timer and idle guard installed on the new host; its idle guard may
recognize `run_supplemental_trace.sh` as well as the existing active
`run_multi_remote.sh`/`trace_replay.py` processes.

```sh
export SUPPLEMENT_PRIMARY_CONFIG=/home/ubuntu/primary-CONFIG.json
export SUPPLEMENT_PRIMARY_STATE=/home/ubuntu/primary-FINAL-STATE.json
export SUPPLEMENT_PRIMARY_TERMINATION=/home/ubuntu/primary-termination.json
export SUPPLEMENT_HOST_RECORD=/home/ubuntu/new-HOST.json
export BENCH_HOURLY_COST=OBSERVED_NEW_HOST_EBS_IPV4_RATE
export BENCH_DEADLINE_EPOCH=EXISTING_NEW_HOST_ABSOLUTE_DEADLINE_EPOCH
export BENCH_ARCHIVE_PREFIX=runs/optimization-20261106/attempt03
bash report/run_supplemental_trace.sh
```

It waits at most five minutes for `CS243_OPT_READY`, checks that this is a
different instance with one L4/16 CPUs, freezes all six cases and source
hashes, verifies the same GPU/CPU identity before every case, and records all
startup/resource/timed-work/cleanup evidence through the original runner.
Each completed or failed case is checkpointed privately with bounded SDK
timeouts/retries and SHA metadata/size verification. Final evidence includes
all results and the full frozen runtime source map, including these report
helpers. A 300-second archive reserve prevents starting late cases; every
normal or failed exit requests the existing expiry/shutdown service. The
independent absolute host deadline remains in force. Root must provide actual
new-host pricing; the scripts do not invent it or allocate AWS resources.
