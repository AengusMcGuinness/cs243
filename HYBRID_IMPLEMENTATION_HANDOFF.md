# Resumed retention follow-up — November 5, 2026 UTC

L4 setup completed: all **65 CPU tests** and native CUDA mapping/restore/fault
checks pass on the new host. The 42-case retention ablation is running as
`cs243-retention-l4.service`; seven completed cases were retrieved at the first
data checkpoint. All six cases in trial 1 pass actual geometry, physical-budget,
reclaim/idle and complete baseline-output parity checks. Current control results
reproduce the earlier retention failure; do not claim the fixes have won.
See `l4/raw/results/retention-l4/FIRST_TRIAL_VALIDATION.json` and the explicitly
partial `RETENTION_SUMMARY.json`. The new summarizer also reproduces every old
campaign median, providing a parser regression check.

All eight larger weight shards are acknowledged in private S3, with sizes and
ETags saved in `larger-models-s3.json`. L40S bootstrap and run templates are
prepared but no L40S has been launched. They add paired BF16 memory preflight,
42 single-model length trials (cold/local/restore), separate 8K/32K cost
calibration, 42 8K retention cases, and 18 separate 32K burst/idle cases. Review
the hourly cost substitution and create the L40S case-checkpoint script before
starting its template. The L4 uploader now includes sealed plans in each case
archive; checkpoints and success/failure final archives trigger termination.

The 24-vCPU request is CASE_OPENED, support case `179389292500670`. Applied
quota remained 16 at the last lookup. Support API cannot add a justification
on this account (Premium Support required); the quota request itself succeeded.

Earlier launch checkpoint:

AWS login and the applied 16 G/VT Spot vCPU quota are verified. Current task GPU:
`i-03f36da9eb2d1cb19`, g6.2xlarge L4, us-east-1a, launched 15:31:38 UTC.
Root `vol-0c43a0b0a752e5a56` is encrypted/delete-on-termination; OS shutdown
terminates the instance. The boot-time four-hour shutdown and both absolute
expiry/ten-minute idle timers are verified. Setup is running as
`cs243-bootstrap.service`; no serving experiment has run yet. A first-boot
timer-stop failure was repaired with the committed `|| true` initialization
fix; the same fix is applied on the host. See `benchmarks/results/retention_20261105/l4/`.

The user authorized another quota increase if useful. Requested **24 vCPUs**
to overlap this 8-vCPU L4 with the planned 16-vCPU L40S. Request
`0cb9bc7e0eac437cad7a9ada16420ea7uajVrMpn` is PENDING at 15:35 UTC.
Continue sequentially until the applied quota permits overlap. Do not touch
the unrelated cs263 t3.micro `i-0d859b411f4481065`.

Historical prelaunch checkpoint:

The user resumed and authorized AWS sign-in again. No new GPU has been launched
yet; browser authorization is pending. The completed prepared-host runner now
wires physical validation and final parity/resource/SLO evaluation before marking
success. Plan checks seal 42 cases; the full CPU suite passes **65 tests**.
The optional prefix-manifest audit measures acknowledged Store blocks and the
contiguous saved prefix immediately after a burst, without warming GPU data.
Protocol and hardware/budget assumptions: `benchmarks/RETENTION_EXPERIMENTS.md`.
Llama 8B downloaded and validated (fingerprint
`ab8cd53b370c70874c8c75b3a5a0b12147a65a5810c82c969217d9096a548eff`);
Qwen 7B is also fully downloaded and validated (fingerprint
`8ede38c760e2b1d0b0fd5f5b1d18b2f845bbddbfe2dba03ceda2402abf6814b0`).
Larger single-model sweeps can set `BENCH_GET_TIMEOUT_S=30` to accommodate
full 32K restores without silently hitting the old five-second deadline.
GPU performance remains unmeasured.

---

## Earlier pause checkpoint

User explicitly requested a pause while AWS authentication is unavailable.
No instances were launched for this follow-up. The AWS MCP connector fails with
Unknown tool; the local AWS login refresh token is expired. An authorized
`aws login --remote` was started and then cancelled on pause. Do not resume
authentication, downloads, provisioning, or benchmarks until the user resumes.

Partial implementation is checkpointed: the planner can credit unpinned,
acknowledged, whole Store objects above other models' floors; queued demotions
consume that credit. `BENCH_STORE_ADMISSION_MODE=free` preserves the old rule.
The recency horizon is configurable through `BENCH_RETURN_HORIZON_S` (default
60 seconds); this is still a heuristic, not a learned return predictor.
The full CPU suite passes **61 tests** using `/tmp/cs243-test-venv/bin/python`.
These changes have not run on a GPU. Do not claim improved retention or latency.

`benchmarks/run_retention_experiments.py` is an unfinished, unexecuted prepared-
host runner for 42 physical cases: baseline, old/new independent admission, and
four joint admission/horizon combinations, three trials with burst/idle pairs.
It explicitly reuses static baseline evidence across variants. Before running,
finish wiring `validate_campaign.py` and final evaluation checks; inspect and
test its plan/resume behavior. No experiment results have been generated.

Planned larger snapshots (download access verified, downloads stopped on pause;
partial Hugging Face downloads remain under ignored `weights/`):

- meta-llama/Llama-3.1-8B-Instruct at
  `0e9e39f249a16976918f6564b8830bc894c89659` (~16.06 GB weights).
- Qwen/Qwen2.5-7B-Instruct at
  `a09a35458c702b33eeacc393d103063234e8bc28` (~15.23 GB weights).

On resume: finish and test the harness; authenticate and verify the applied
regional G/VT Spot quota; run the L4 3B retention comparison with the previous
4 GiB GPU-KV / 6 GiB Store budgets; then calibrate and compare the pinned 8B/7B
pair on one L40S (g6e.4xlarge, 16 vCPUs / 128 GiB host RAM). Budget the larger
pair explicitly: the Qwen six-prefix 8K warm set is ~2.63 GiB, so the prior
2 GiB/model static share is insufficient. A candidate is 6 GiB total GPU KV
and 12 GiB Store, subject to measured startup/activation/restore headroom.
Use new result namespaces, measured costs, parity and physical-budget gates,
per-case S3 checkpoints, an absolute termination deadline, and the idle guard.
The safety script now recognizes the new runner/bootstrap process names.

The historical report and all completed measurements below remain unchanged.

---

# Completed continuation — November 5, 2026 UTC

The current results supersede the historical checkpoints below. The 57-test
CPU suite and native L4 CUDA/fault checks pass. All 51 controlled prefix trials
and all 18 calibrated policy cases pass; 1,512 policy requests complete with
full output parity. Profiling improved restore from 167 to 661 MB/s. Isolated
Qwen 3B ~32K restore is 1.43s vs6.62s recompute, but the static baseline still
wins the complete measured co-location trace. See the updated report and
`benchmarks/results/l4_profile/campaign01/README.md` for actual limits.

All work and evidence are checkpointed to Git/private S3. The benchmark GPU
`i-0a9ed1dcaec755bf9` is confirmed terminated and root volume
`vol-01b7eecece527f9c3` is deleted. The unrelated t3.micro was not modified.
The requested 16 G/VT Spot vCPU increase remains CASE_OPENED (support case
179384688600444). No additional capacity was needed to finish.

---

## Historical checkpoints

# Hybrid implementation checkpoint — 2026-11-04

User requested this checkpoint before restarting with network access enabled.

## Final validation checkpoint — November 4 (UTC November 5)

This section supersedes the operational notes below.

- All GPU workloads finished, and raw results were recovered locally and to
  private S3. Termination of `i-00c3f489539c99ad6` was requested successfully at
  `2026-11-05T01:21:32Z`; the last lookup still showed `shutting-down` with the
  120 GiB root volume marked delete-on-termination. Verify final cleanup from
  `benchmarks/results/hybrid_l4_adapter/setup.json` before launching anything.
- Latest code is pushed on `hybrid-kv-cache`: `7025cba` contains the initial L4
  correctness work, and `b972cc7` adds model-aware DRAM retention. The final
  data/documentation checkpoint follows those commits.
- Final runtime SHA-256:
  `59dce188e3f3da2a03b125a696c2caac713ef742736b9c9d136a7524e1091d95`.
  GPU-host tests: **43 passed**, native CUDA mapping/readback passed, and dense
  CUDA multi-group restoration plus corruption/missing/null rejection passed.
  Evidence: `adapter06/` and SSM `672470a1-040c-4e70-a39b-d1f675b03a98` (Success).
- The corrected joint burst run completed all 512 requests. Qwen fell from
  2,000,683,008 to 12,582,912 mapped bytes (158 additional physical unmaps),
  retained all 64 DRAM bundles, restored all 64 with no recomputations, and
  matched every warm output. Its matched 96.38-second idle control completed
  320 requests, with no pre-return residency/unmap change and exact parity.
- Both return scans restored 64 bundles: the warm working set also experiences
  capacity/order effects. Burst/idle p95 return TTFT was 791.1/1,104.3 ms;
  these one-off probes do not show a calibrated joint-policy advantage.
  Clean small-model pressure probes remain slower than same-host baselines.
- Burst/idle runtime hash: `e49739adb483f97d105392fc9382b8a8138b47300645914aeb9ce7cf538c116a`.
  The final runtime adds the CPU-tested exclusion of pending deletions from
  retained floor accounting. Do not pool timings across revisions.
- Full summaries and parity gates: `benchmarks/results/hybrid_l4_adapter/VALIDATION.json`.
  Completed S3 archives: `runs/adapter02-results.tar.gz` through
  `runs/adapter06-results.tar.gz`. Exact source archives for the original,
  floor, and final runtimes are under `artifacts/adapter-runtime-<sha256>.tar.gz`.
  SQLite/WAL files remain in those archives and locally, excluded from Git.
- Remaining research scope: calibrated costs, balanced repeated policy trials,
  realistic/larger-model workloads, boundary variants, and Conductor/SSD/multi-host
  stages. The old report PDFs still document the earlier checkpoint.

## Latest continuation — L4 adapter validation, November 4 (UTC November 5)

Follow-up after checkpoint push `7025cba`: the first two-model joint run did
physically reclaim Qwen (2,000,683,008 -> 12,582,912 mapped bytes; 158 additional
confirmed unmaps), but restored zero bundles because Llama's burst replaced all
Qwen Store entries through global LRU. This is a failed retention probe, not a
successful hybrid return. New model-aware DRAM floors now apply equally to both
adapter policies; replacement can borrow only acknowledged bytes above another
model's floor. Concurrent deletion claims cannot double-spend that floor.
The local suite has **43 passing tests**. Corrected burst/idle workflow
`84aba81a-ee8a-4a6e-adbd-b7d0ccee5027` is running and archives to
`runs/adapter05-results.tar.gz`. Its deployed floor runtime is
`e49739adb483f97d105392fc9382b8a8138b47300645914aeb9ce7cf538c116a`;
the subsequent local deletion-accounting refinement is separately CPU-tested.
The obsolete pre-floor idle command `0e730fac-cbd6-4b86-9675-3290ee41fadd` was
cancelled before producing a result. Do not treat the older workflow or GPU
performance status statements below as current conclusions.

This section supersedes the historical snapshots below. The user requested a
commit and push of partial progress while GPU tests continue.

- Active task-owned GPU: `i-00c3f489539c99ad6`, one NVIDIA L4 on `g6.2xlarge`,
  `us-east-1c`, launched `2026-11-05T00:35:54Z`. The four-hour termination timer
  is active (deadline approximately `04:37:16Z`). Leave the unrelated t3.micro
  alone. Spot price at launch was $0.8861/h; compute bid cap is $0.95/h.
- Models were transferred through private S3 artifacts and match both recorded
  fingerprints. Reused the existing task IAM profile, bucket, AMI, and SG.
  Shell networking and authenticated GitHub HTTPS access work.
- Fixed native hash-index lookup, actual donor reserve trimming, reserve growth
  accounting, batched dense GPU copies, demand-read starvation, WAL checkpoint
  churn, timeout invalidation/read-pin lifetime, lease-safe native deletion, and
  duplicate pending PUT admission. The CPU suite has **41 passing tests**.
- Real CUDA/Mooncake smoke passes multi-group restore, neighboring-block
  isolation, missing/corrupt/null-group rejection, and model key isolation.
- Latest Llama independent and Qwen joint pressure probes completed 128 requests
  each with exact full-set baseline output hashes in both passes. They restored
  5,040 Llama blocks and 64 Qwen multi-group bundles, respectively, without
  transfer failures/recomputations in these clean probes. Confirmed native
  physical unmap counters are captured separately from logical eviction.
- Serving-level native-object removal (3,577 objects) and corruption (3,579)
  probes completed and preserved all cold/return output hashes. Full-set baseline
  comparisons are in the validation summary under the new results directory.
- **Performance remains worse than baseline.** Llama return p95 TTFT is 2,301 ms
  versus 149 ms baseline; Qwen is 1,044 versus 199 ms. These are one-off probes,
  not a balanced policy study. Policy costs remain uncalibrated placeholders.
- Raw text results are in `benchmarks/results/hybrid_l4_adapter/`. Full SQLite
  databases/WAL files are retained locally and in S3 archives, excluded from Git.
  Canonical bucket: `cs243-hybrid-060795944533-us-east-1`; completed archives:
  `runs/adapter02-results.tar.gz`, `runs/adapter03-results.tar.gz`, and
  `runs/adapter04-faults.tar.gz`.
- Exact deployed runtime SHA-256:
  `fdfa234511dba9cba713fbe3ddd074efb645004092bd80d1d73e9aff9d989eed`.
  Immutable S3 artifact: `artifacts/adapter-runtime-<sha256>.tar.gz`.
- Current SSM workflow: `cd25f932-b034-44f7-89b7-e762985edf3c`. Fault probes
  are complete; two-model joint warm/burst/return is running, followed by the
  independent control. Results upload to `runs/adapter04-results.tar.gz` on exit.
  Inspect status and raw metrics before claiming cross-model reclaim/parity.
- Next: finish those runs, check Qwen physical unmaps and DRAM restores across
  the Llama burst, preserve results, update summaries, and terminate this GPU.
  Broader repeated/calibrated performance evaluation and Conductor/SSD remain
  later stages. The older report PDFs still describe the previous checkpoint.

## Latest verified status — November 4, after GPU shutdown

This section supersedes the older operational snapshots below.

- The L4 `g6.xlarge` host `i-023d91a2bda21a775` entered `shutting-down`
  with `Client.InstanceInitiatedShutdown`; a subsequent EC2 lookup returned
  no instance. No replacement GPU has been launched. Its timer deadline was
  21:03:44 UTC. Preserve the S3 bucket and saved results.
- Baseline and corrected native composition both completed all 128 Llama
  pressure requests, with full-set exact output-hash parity in both passes.
  Compact non-contiguous layout recovered **6,144 DRAM hits**, with zero
  Store allocation failures. Return throughput was 175.2 vs 144.2 tokens/s,
  but p95 TTFT was worse, 168.5 vs 143.0 ms. This is one correctness probe
  per configuration, not a repeated hybrid performance result.
- Both raw runs are recovered locally under
  `benchmarks/results/hybrid_l4_g6x/smoke01/` and in the canonical S3 archive
  `runs/hybrid_l4_g6x/smoke01.tar.gz`. `SMOKE_SUMMARY.json` records comparison
  and parity. The separate `smoke01-failed.tar.gz` is a redundant archive
  made during a mistaken teardown diagnosis; the baseline workload succeeded.
- Native mapping instrumentation built on the pinned kvcached source and
  passed real CUDA readback: 3 maps, 3 unmaps; reserve release did not count
  as physical unmap. SSM command `ea80fb0f-e179-409d-ad41-74449150ca91`
  returned Success / exit 0. Local submodule source remains unchanged.
- Independent adapter command `d4834fa2-df3a-4fb6-8114-60feb0e3bda1`
  was submitted after the shutdown deadline. Its final status is Failed,
  response code -1, with no stdout/stderr and no smoke02 archive. There is
  **no adapter GPU correctness or performance result**. Relaunch is needed.
- Both local and remote model fingerprints matched; model access is resolved.
  Latest runtime archive: `artifacts/runtime-b901122f0fa56e02.tar.gz.hex`.
- `report/report.tex` includes these GPU checks and their limits; its 10-page
  PDF was rebuilt with two successful LaTeX passes. The current CPU suite has
  **33 passing tests**. This revision, implementation, and results are being
  checkpointed on `hybrid-kv-cache`, following parent checkpoint `ce66650`.
  Saved origin refs are `kv-benchmarks=11a01e2`, `main=254a3bb`; live remote
  heads could not be verified (shell network failure; app private-repo access
  unavailable). Do not claim these changes have been published to GitHub.
- Remaining: actual adapter restore/fallback validation, Qwen state boundary
  correctness, joint vs independent policy with physical cross-model reclaim,
  calibrated costs, repeated burst/idle and shared-prefix cases, larger-model
  or realistic traffic evaluation, and measured novelty assessment.

## ACTIVE GPU HOST — latest continuation, 2026-11-04

This section supersedes all earlier statements that no GPU was launched or
that model folders are empty. Preserve this state across restarts.

- Active benchmark instance: **`i-023d91a2bda21a775`**, `g6.xlarge`, one L4,
  `us-east-1b`, public IP `3.83.110.222`. Use the AWS MCP connector and SSM Run
  Command; shell networking is still restricted. Leave the unrelated t3.micro
  alone. `g6.2xlarge` Spot attempts failed capacity in a/b/c/d/f; the smaller
  host succeeded. It has 15,363 MiB host RAM and 23,034 MiB GPU RAM, so verify
  headroom before attempting a two-model comparison.
- It launched at `2026-11-04T19:02:39Z`. `cs243-expiry.timer` is confirmed to
  fire at **`2026-11-04T21:03:44Z`**, shutting down the instance; EC2 is set to
  terminate on instance-initiated shutdown. Root EBS is encrypted, 100 GiB,
  delete-on-termination. Compute bid cap is $0.95/h; actual price still needs
  recording. Terminate the host explicitly after results are saved if done
  before the timer. Do not leave it running unintentionally.
- New task-owned resources: private encrypted S3 bucket
  `cs243-hybrid-060795944533-us-east-1`, IAM role/profile
  `cs243-hybrid-ssm-20261104` under `/cs243/`. The role has
  AmazonSSMManagedInstanceCore, GetObject for `artifacts/*`, and PutObject for
  `runs/*`. Resource details are in
  `benchmarks/results/hybrid_setup/active_resources.json`.
- Bootstrap is complete: vLLM 0.30.0, pinned kvcached source/0.1.6, Mooncake
  CUDA13 0.3.13.post1, and NVIDIA driver 595.112.07/CUDA 13.2.
  `/home/ubuntu/cs243-bootstrap-ready` exists. Root bootstrap log:
  `/var/log/cs243-bootstrap.log`.
- Both local model snapshots arrived through the user's rsync, passed full
  structural checks, and were fingerprinted. The GPU host fetched the same
  pinned revisions and produced **identical fingerprints**. Llama: 146 tensors,
  2,471,645,608 safetensors bytes,
  `fcf59a05526337db392461bd73638d8414b529ad6505e6bbfe1862e966efeddd`.
  Qwen: 488 tensors, 1,746,942,600 bytes,
  `c0b50fdc000273ecc475807d1c14c25dff3bbd2d30b256b621cd3563c1024288`.
  Remote paths are `/home/ubuntu/weights/{Llama-3.2-1B-Instruct,Qwen3.5-0.8B}`.
  A local HF login was encrypted to an ephemeral host public key for the
  download; the remote download script deleted token and private-key files
  afterward. No plaintext credential was put in tool output, user data, Git,
  or S3. Download SSM command `e0d04254-9ddb-4361-9aeb-4e00b152db03` succeeded.
- **A Llama pressure baseline is running** via SSM command
  **`c304df80-7299-4276-a8f1-5e21f7aeeb94`**. Inspect its invocation before
  starting another GPU workload. Output root:
  `/home/ubuntu/results/hybrid_l4_g6x/smoke01/pressure/baseline-llama`.
  Settings: 1 GiB KV, SHA256, block size 16, synchronous scheduler, 200k prefix
  cap for relevant modes. It was compiling kernels at the latest check.
  On success the command uploads `runs/hybrid_l4_g6x/smoke01.tar.gz` to the
  artifact bucket. Failure paths may need a separate results upload.
- Deployed runtime archive for this baseline:
  `artifacts/runtime-142b9180d6c4ddcb.tar.gz.hex`. Newer local changes below
  are NOT deployed yet; avoid overwriting source during a live workload.
- Added snapshot verification and five tests. Latest full CPU suite before
  native metric work: **32 passed**. Added final adapter-write drain and bounded
  process-group cleanup to runners, plus an explicit
  `BENCH_LLAMA_CONTIGUOUS_LAYOUT` override for the corrected composition probe.
- Added `benchmarks/patch_native_metrics.py` and
  `benchmarks/native_mapping_smoke.py`, plus optional connector telemetry for
  confirmed map/unmap counters. The patch was context/idempotence checked on
  temporary copies of the pinned C++ source, but is **not built or GPU-tested**.
  Apply/rebuild only between workloads, then run the real CUDA smoke test.
  It counts complete acknowledged physical page-bundle mappings/unmappings;
  returning a mapped page to a reserve must not count as an unmap.
- Next: obtain baseline output; run corrected native composition with
  `BENCH_LLAMA_CONTIGUOUS_LAYOUT=false`, then adapter pressure correctness.
  Inspect startup/API errors before claiming a working adapter. Preserve all
  GPU raw data and keep it separate from the older g6.2xlarge measurements.

## Continued work and latest access check — 2026-11-04

- Added `benchmarks/evaluate_hybrid.py` for seeded three-trial plans, pressure
  correctness, targeted burst/matched idle controls, and Qwen shared-long cases.
  It preserves raw failures, computes p95/SLO/cost metrics, checks full-set
  parity, and requires explicit measured geometry/budget/reclaim evidence.
- Added `benchmarks/resource_monitor.py` and wired it into both runners for
  process-tree PSS/RSS and whole-GPU samples. Burst gaps now retain fractional
  seconds. See `benchmarks/EVALUATION.md` for execution and limitations.
- Added eight evaluation/measurement tests and made the connector identity
  test independent of hostname DNS. Latest result: **27 passed** with
  `/tmp/cs243-test-venv/bin/python -m pytest -q tests/test_hybrid.py tests/test_evaluation.py`.
- AWS connector access succeeds in this session. Fresh CloudTrail queries
  confirmed both recorded successful TerminateInstances calls; evidence is in
  `benchmarks/results/hybrid_setup/aws_termination_check.json` when available.
  The us-east-1 active-instance query found only the unrelated t3.micro. No
  instance was launched and no AWS resources were changed.
- A Hugging Face credential file is now present. Attempts to download both
  pinned snapshots with `hf download` failed `Temporary failure in name
  resolution`; no safetensors/config files were downloaded. Do not describe
  that failure as an authentication or license rejection. GPU evaluation is
  still unrun. Shell networking remains restricted even though AWS MCP works.
- Remaining campaign work includes runtime calibration, pending-write drain
  before final snapshots, safe interruption/cleanup/restart handling, actual
  geometry/budget evidence capture, real trace or larger-model evaluation, and
  GPU integration/correctness testing. Do not equate a generated schedule with
  a completed evaluation. The full-suite plan has not started any servers.

## Resumed session — 2026-11-04

This section supersedes the earlier access and verification notes below.

- Authenticated GitHub access works through `gh api` and HTTPS Git with
  `-c credential.helper= -c 'credential.helper=!gh auth git-credential'`.
  The private repository was read successfully. The GitHub connector still
  returns 404 for it. The configured SSH transport fails on the system SSH
  config's owner/permissions; use HTTPS without changing keys or SSH policy.
- AWS MCP `GetCallerIdentity` succeeds for account `060795944533`, matching
  the local AWS login-session configuration. In `us-east-1`, CloudTrail records
  successful `TerminateInstances` calls for `i-0a2028f27079a5495` at
  `2026-11-03T15:23:01Z` (event `aebc36b7-4c6a-4ba6-b8a6-e6fbb1ee8533`)
  and `i-06a593e3dd90d5ecf` at `2026-11-03T21:17:59Z`
  (event `3b697bed-0961-4479-a021-90d1af03e9d0`). Responses entered
  `shutting-down`; current instance lookups return no reservations for either
  ID. No AWS resources were changed or launched in this resumed session.
- Both pinned submodules and Mooncake's pybind11 submodule are initialized.
  Their AGENTS instructions were read. A read-only vLLM v0.30.0 source checkout
  is at `/tmp/cs243-vllm-030`, commit
  `ced6857afa0ea7b2e3f0846a62e1394e90f15607`.
- Fixed a concrete Store-key mismatch: workers retain UniformType specs while
  vLLM collapses them for the scheduler. The scheduler now adopts complete
  worker storage identity through vLLM's existing handshake. Missing or
  incompatible handshakes fail before lookup.
- Engine attachment now resolves the current scheduler connector rather than
  capturing a prior connector. Idle callbacks stop publishing after shutdown;
  the watcher is joined. The prototype requires EngineCoreProc's input loop.
- Null restore destinations reject the complete load before GPU writes.
  Qwen's sparse align-mode state remains **unvalidated**; the synthetic
  multi-group tensor test does not prove Qwen boundary reuse.
- Controller plans account for pending donor commands and Store demand;
  expired/stale commands may retry the same unchanged page version. Native
  pool/operation snapshots are saved in `native_samples` and exported by
  `hybrid_metrics.py`. Resident telemetry includes mapped reserved pages.
  Native manager page releases are not physical unmaps; cumulative native
  map/unmap counters remain unavailable through the audited operation API.
- `/tmp/cs243-test-venv/bin/python -m pytest -q tests/test_hybrid.py`:
  **19 passed**, using PyTorch `2.15.0+cpu`, pytest 9.2.0, and stubbed vLLM
  interfaces for the connector tests. Python compilation, shell syntax, and
  whitespace checks pass. This is not validation of the pinned GPU runtime.
- Design/report source now describes the experimental implementation, corrects
  the aggregate 6 GiB Store interpretation, and removes projected hybrid
  latency gains from the conclusions. `report/report.pdf` was rebuilt with
  two pdflatex passes (10 pages). Missing siunitx/enumitem packages were
  installed only under `/tmp/cs243-texmf`; set
  `TEXINPUTS=/tmp/cs243-texmf/tex//:` to rebuild in this session. Historical raw
  results are unchanged.
- Both model directories are empty in this checkout. There is no token file
  at the usual local Hugging Face locations, and the pinned Llama config URL
  returns HTTP 401. An asynchronous user question asks for snapshot paths or
  existing authorized Hugging Face setup, **not tokens**. No working NVIDIA
  driver is available locally. GPU validation remains blocked on model access
  and a prepared remote GPU host. Do not claim GPU parity or performance.

Continue with a matched-geometry, synchronous Llama pressure/GET correctness
run once model access is available, followed by Qwen boundary-state validation.
Full campaign orchestration, calibrated costs, SLO/cost validity gates, and
cumulative physical-map/unmap instrumentation remain unfinished.

## Checkout

- Repository: `/home/aengus/243/cs243`.
- Working branch: `hybrid-kv-cache`, based on `origin/kv-benchmarks` at
  `11a01e2`. `main` contains only the earlier infrastructure setup.
- The parent `/home/aengus/243` directory is not a Git checkout.
- Do not interpret this checkpoint as a completed or GPU-validated hybrid.

## What was implemented

- `hybrid_cache/core.py`: stable namespace/model/prefix keys, checksummed
  multi-buffer bundles, a shared SQLite admission catalog, acknowledged-write
  publication, bounded asynchronous owned-buffer PUTs, GET timeouts, read pins,
  conservative accounting after deletion failures, and page/block/byte counters.
- `hybrid_cache/control.py`: shared whole-page candidate plans across models,
  independent and joint policies, model floors, residence time, and command
  versions. kvcached's native allocator remains the physical-budget authority;
  controller plans are not allocation leases.
- `hybrid_cache/connector.py`: an **experimental, unexecuted** external vLLM
  connector for the pinned stack. Hooks kvcached `_evict_block_ids`, snapshots
  all available cache groups through an ordered worker RPC before freeing,
  serializes dense tensor contents rather than stride-sized regions, and uses
  vLLM load-error reporting with `kv_load_failure_policy=recompute`.
  An idle engine polls controller commands on its scheduler thread.
- The connector currently requires vLLM 0.30.0, kvcached 0.1.6 at the pinned
  source, a single local worker, synchronous scheduling, equal group block
  sizes, and all groups prefix-cacheable. It rejects unsupported configurations.
  CPU snapshots are the transfer-lifetime boundary: background I/O never gets
  GPU addresses. No asynchronous GPU scheduling support is claimed.
- `benchmarks/prepare_hybrid.py`: per-run namespaces/configuration and full
  safetensors/tokenizer/config content fingerprints. Aggregate Store capacity
  is divided among engine contributions; admission uses 80% for headroom.
- `benchmarks/hybrid_metrics.py`: reads catalog/counter snapshots.
- `benchmarks/run_config.sh` plus edits to both remote runners: new
  `independent`/`joint` modes, configurable paths/model snapshots, explicit
  aggregate GPU KV/Store budgets, optional matched block sizes, stable hashes,
  recomputation fallback, adapter snapshots, and refusal to overwrite outputs.
  Old `hybrid` remains the original flag composition; `composition` aliases it.
- `tests/test_hybrid.py`: 14 CPU tests for identity, dense interleaved payloads,
  complete-group validation, concurrent budget reservations, stale completion,
  native failure, deletion failure, staging backpressure, buffer ownership,
  timed-out read pins, and donor/tier policy constraints.

## Diagnosis found

The recorded Llama pressure composition logged `pools=16 page_bytes=32768`
and transferred 8,388,608 bytes per Store key. Dense logical payload is
16 × 32,768 = 524,288 bytes: a factor of 16 less.

The vLLM 0.30.0 `RankLocalStoreLayout.register_kv_caches` fallback records
`cache.stride(0) * cache.element_size()` as both address stride and transfer
length for each layer view. For interleaved Llama views that stride includes
all layers, causing repeated overlapping transfers. This source-derived
explanation and the CPU layout reproduction support write amplification as a
cause of churn, but a corrected live run must still confirm the GET-hit fix.

The multi-model Master actually reported **6 GiB total** (two 3 GiB embedded
segments), despite earlier prose calling it a 3 GiB Store. Preserve historical
raw files; correct the report/design interpretation when updating them.

## Verification completed

`python3 -m pytest -q tests/test_hybrid.py`: 14 passed.

Python compilation and `bash -n` succeeded for the new package/helpers and
modified shell runners. These checks do not validate vLLM integration, CUDA
page lifetime, model output parity, or Mooncake wheel behavior.

## Environment and access

- The user successfully cloned the repo in another pane and reports successful
  login. Do not ask them to replace or upload keys.
- This agent shell repeatedly failed DNS resolution for GitHub and AWS STS;
  STS failed with `Could not connect to the endpoint URL`, not an expired-login
  response. The sandbox had restricted network access. Authentication was not
  independently verified from this shell.
- `gh auth status` in this restricted shell reported an invalid credential;
  this was not sufficient evidence that the user's working-pane login failed.
- The separate GitHub connector listed account `harve27` and could not access
  private `AengusMcGuinness/cs243`, but could read public kvcached/vLLM source.
- `kvcache/` and `mooncake/` submodules were empty at the last check. A pending
  request asked the user to initialize them from their working pane. Recheck.
- Pinned reference source was fetched through the connected GitHub API into
  `/tmp/cs243-reference/` (not committed). It includes kvcached patches,
  manager, model runner, page eviction index, and vLLM connector/layout files.
- No PyTorch/vLLM package or working NVIDIA driver was available locally.
- **No EC2 instance was launched. No AWS resources were changed. No GPU
  evaluation was run. Spot termination is still independently unverified.**
- Previous hosts to verify from `benchmarks/HANDOFF.md`:
  `i-0a2028f27079a5495` and `i-06a593e3dd90d5ecf`, region `us-east-1`.
  Leave unrelated `i-0d859b411f4481065` alone.

## Required continuation

1. Verify AWS identity/connectivity and recorded termination, then initialize
   pinned submodules and read their AGENTS instructions. Review the unexecuted
   connector against the installed vLLM/kvcached APIs before a GPU smoke test.
2. Audit engine construction/binding and worker RPC ordering; synchronous-only
   restrictions are intentional. Test Llama first, then Qwen atomic state
   bundles. Use exact greedy parity on matched geometry and forced eviction.
3. Tighten runtime observability and bounds: current page counters describe
   page bundles, partial retention, or destination bundles touched; native
   physical-unmap counters still need explicit capture. Host staging accounting
   bounds in-flight payloads, not all temporary serialization copies or RSS.
   Policy cost defaults (10/2/1 ms) are placeholders, explicitly marked
   uncalibrated. Measure costs before interpreting policy performance.
4. Review controller freshness, startup/shutdown polling, Store fragmentation,
   failover and queued work behavior on the actual stack. Review/report any
   remaining integration issues; do not promote this checkpoint to baseline
   status just because unit tests pass.
5. Finish the decisive evaluation campaign/summarizer. The existing runners
   now support adapter modes, but randomized repetitions, cost/SLO accounting,
   resource/parity validity gates, process RAM sampling, and full campaign
   orchestration remain to implement. Match synchronous scheduling across
   **all** compared systems using `BENCH_SYNC_SCHEDULING=1`. Match/check actual
   GPU memory as well as configured GPU KV bytes; static vs elastic settings
   alone do not prove equal budgets. Record the full Store segment capacity
   separately from admission and per-engine staging budgets.
6. Run single-model pressure/GET correctness, then the targeted burst and
   matched idle gap controls, three balanced trials, Qwen shared-prefix cases,
   and larger models or trace traffic. Preserve fresh output directories.
7. Update `HYBRID_KV_CACHE_DESIGN.md`, `benchmarks/HANDOFF.md`, and
   `report/report.tex`/PDF. These historical documents have **not** yet been
   updated with implementation or new performance claims. There are no measured
   hybrid performance results to insert yet. Remove projected benefits as
   conclusions; report blocked/unmeasured results honestly.

The closest prior systems were reopened in primary sources this session:
Aegaeon (SOSP 2025 PDF), Mooncake/HiCache design, LMCache arXiv:2510.09665,
PEEK arXiv:2607.02525, MSched arXiv:2512.24637, and predictive multi-tier
management arXiv:2604.26968. Keep the claim restricted to a **tested** donor-model
plus completed-prefix tier decision versus the independent adapter. Integration,
tiering, proactive migration, and queue-informed eviction already exist.
