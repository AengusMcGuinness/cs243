# Optimization results — November 6, 2026 UTC

Current branch: `optimize-representative-workloads`, based on main `cb747d9`.
The requested noon Eastern deadline has passed. Local AWS authentication
expired during the primary run; the host continued, archived all results, and
terminated independently. GitHub and AWS authentication now work.

- All 12 primary trace cases finished at 04:35 UTC on one L4 g6.4xlarge,
  16 visible vCPUs, 64 GiB. All runner exits are 0; wrapper exit 1 preserves an
  earlier S3 HEAD-verification permission error. All final archives verified.
- **Native/system comparison passes; exact client output parity fails.**
  116/518 common-success pair comparisons differ across all nine adapter cases.
  Cause unresolved; no repeated-baseline control or raw output tokens exist in
  this campaign. Do not present it as a validated speedup or silently waive parity.
- Provisional all-offered SLO counts: static43/263, independent25/263,
  joint-fresh25/263, joint-pooled26/263. Completed counts188/168/185/186.
  Failed/deadline requests remain in denominators; successful-only p95 excludes
  them. Three different source windows are not identical-workload repetitions.
- CPU117 and native CUDA smoke checks pass. Paired warm transfer-path latency
  decreases4.0–18.4%; excludes StoreGET/validation/serving. This remains a valid
  component result, separate from the trace parity failure.
- Central report: report/midterm_report.pdf/tex (four pages). Detailed current
  readout: report/trace_campaign_results.md. The longer engineering report
  preserves historical validated studies and adds this provisional readout.
  Separate audits cover output parity and measured allocation/cache behavior.
- Final private archive: runs/optimization-20261106/attempt02/final.tar.gz,
  62,131,122 bytes, SHA256
  fb6d9196c44f55bc9cdea0ff48907dd25ee825dbfcaee31374abf9b1ecc2adaa.
  Receipt verified04:35:13UTC. Raw archive locally under
  /home/aengus/.cache/cs243/optimization-attempt02/final/.
  All12compactcases, summary, separate gates and file hashes published in
  benchmarks/results/optimization_20261106/attempt02/.
- Cleanup verified19:52UTC in us-east-1: instance i-0e432f2c694e7ca2f and
  rootvol-0d5f5c24612aac834 absent. Exact termination time not recovered.
  Only unrelatedcs263 remains active there; untouched. Temporary inline role
  policy cs243-optimization-checkpoint-read-20261106 removed; original
  cs243-hybrid-artifacts policy preserved. RESOURCE_CLEANUP.json records this.
- No new GPU is allocated. Six-case adaptive half-rate supplement is prepared
  but unrun. Defer until baseline repeat/batching/cache diagnostics explain
  output differences. It uses a new physical cohort, fixed middle window,
  doubled arrival offsets, unchangedH600 (thus also different retention ages).
  Source-checkpoint03 artifact remains local/unuploaded and has no results.
- A separate raw-output diagnostic is prepared in report/TRACE_PARITY_PROTOCOL.md
  and report/diagnose_trace_parity.py. Eight focused CPU tests pass; no GPU
  execution yet. Uses exact primary window2 prompt hashes, raw SSE/text, and
  separately labeled token/logprob instrumentation after live API schema checks.
  Requires existing endpoints and operator-supplied server provenance; it
  neither launches servers nor proves cold/restore state itself.
- Runtime/config were frozen throughout primary. Any new diagnostic must have
  separate IDs, provenance, raw text/tokens and bounded archival/termination.
  Do not alter archived evidence or claim output variation exonerates the cache.
- FAILURE.md on failures at1ef8608 compares the old study with Dylan's
  report/analysis_issues.md pinned6afa665. That audit remains separate.

---

# Historical completion — November 5, 2026 UTC

All requested implementation/evaluation follow-up is complete. No GPU work is
active or pending. Earlier operational checkpoints below are historical.

- Final L4 retention matrix42/42valid, fresh static controls6/6valid; all957
  original-case primary files remain byte-identical. Source/layout/fingerprints,
  trace/scheduler settings, and outputs match the original baseline controls.
- Larger-model policy comparisons42/42at8K and18/18at32Kvalid. All93controlled
  prefix trials restore complete expected prefixes with output parity; four
  separate larger-model profiles also pass. Repository CPU68, original pinned
  recovery runtimeCPU65/tmpfs1.74s, nativeL4/L40SCUDAfaultchecks allpass.
- Static allocation has highest observed SLO-good requests/$ on tested traces.
  L4longerhorizon reduces repeatedprefill84.4%->28.4%, but returnp95stays2.87s
  vsstatic91.4ms. Larger8Kjoint~1.3svsstatic79ms;32K5.01svs116ms.
- Seven safe load-failure retries affect TWO original independent-policy Qwen
  return requests (4legacyr2,3headroomr1). All outputs match; retry costs retained.
  Logs conflate early batch rejection reasons; no native GET/Store-miss delta.
  LOAD_RETRY_READOUT.json documents scope. Joint and larger returns have none.
- Recovery g6.4xlarge exposes8vCPUs/sameL4 but64vs32GiB RAM. Six fresh controls
  show+0.9%burst/+0.8%return drift, not elimination of policy-specific confounds.
  Common rate0.813734/h; new actual-launch estimate1.217734/h (factor0.668236
  on replacement good/$). HOST_COST_ADJUSTMENT.json preserves both normalizations.
- Latest L4i-0307a51e310c36e80 terminated, rootvol-0f670acee298ce522 deleted,
  Spotrequestsir-6vfzn91j cancelled. L40S and prior failed/original hosts also
  removed. RESOURCE_AUDIT_FINAL.json22:03UTC covers all17enabledregions: zero
  owned benchmark instances and zero project volumes. Unrelatedcs263 untouched.
- Full final archive runs/retention-20261105/l4-resume/final.tar.gz138909949B,
  SHA25668fde4ea5436365fbbd58bd7a2863f120ba0f837106a3b6015e1cb981812dc34,
  wrapperexit0, matrixvalidated. Larger final archive179646822B SHA256
  506b76e08f6420990a67c70c05cf20604783b50148544f8e5394037cfad710ec.
- Canonical L4 raw matrix:l4/raw/results/retention-l4 (original30notduplicated).
  Recovery summaries/proofs/costs:l4-resume/. Larger:l40s/attempt03/.
  Full logs/catalogs/runtime archives remain privateS3; local caches outsideGit.
- Central report:report/hybrid_report.pdf/tex. Helpers regenerate validated
  summaries, tables, figures and host comparisons. Its further-work section
  proposes future research, not unfinished tasks in this evaluation campaign.
- AppliedG/VTSpotquota16; request24stillCASE_OPENED(case179389292500670).
  No more quota/model access is required to finish this completed campaign.

---

# Historical operational checkpoints (superseded)

# Active retention experiments — November 5, 2026 UTC

Latest checkpoint: 21:49 UTC. The work remains active. Do not mistake the
historical completion sections below for the current campaign's status.

**Latest completed larger-model result:** all 60 policy cases are finished:
42 at8K and18 at32K. Final archive recovered locally and both complete local
replays/summaries pass (FINAL_8K_REVALIDATION.json, FINAL_32K_REVALIDATION.json,
LONG_RETENTION_SUMMARY.json). Wrapper exit0. Archive179,646,822bytes, SHA256
506b76e08f6420990a67c70c05cf20604783b50148544f8e5394037cfad710ec,
S3runs/retention-20261105/l40s-attempt03/final.tar.gz, acknowledged20:53:19UTC.
L40S automatically began shutdown; Spotrequestsir-k6rfnnqh cancelled.
Explicit TerminateInstances(Force=True, SkipOsShutdown=True) acknowledged20:57UTC
because AWS still showed shutting-down; all evidence already saved/validated.
Confirm final instance termination and rootvol-0c6be1bf2c86c106a deletion.

32Kmedians: static burst35.24s/return116.5ms/good per workload$1708;
independent85.85s/7918.6ms/643; joint36.97s/5008.7ms/1378.
Full-run good/$771/431/675 respectively. Joint repeats99.3% prefill and keeps
zero ready Qwen Store objects after burst. All1296requests have baseline parity.
The report includes completed32Ktable and explicitly leaves L4 recovery pending.

**Latest progress:** all6Horizon cases pass on-host and local replay;
HORIZON_REVALIDATION.json and INTERIM_RETENTION_SUMMARY.json hold36/42locally
recovered matrix cases. The summary correctly marks fullcomparison invalid
until all42exist. Horizon3-trial medians: burst22.783s, returnp952875.8ms,
returnprefill28.35%, common-rate workloadgood/$4266 vs originaljoint4070 and
static5384. Higherlaunchcost applies0.668factor to replacement rows. Horizon
preservesmoreusefulDRAM butstillfarworsethanstatic; nofinalcombinedclaim yet.
At21:49UTC3combinedcasesexist andr2idle isrunning:9/12new,39/42total, plus
all6freshcontrols. Threeindividualruns remain; expectedrawcompletion~21:55UTC.
Quota still16. Alllegacy/headroom/horizonremotevalidation metadata recovered
asubuntu to S3metadata/horizon-reports.tar.gz and canonical localmatrix.
Afterfinalarchive: route members perlayout below, verify original30primary
request/resource/manifest bytes, replay42+6, regeneratefullsummary/table/plot,
updatecentralreportandfurtherwork, terminate/verifyrootdeleted/all-regionaudit.

**Resumed matrix progress:** at21:37UTC3/12newcases were archived (r2idle
running), so33/42L4matrixcases exist plus all6freshcontrols. FirstH600burst
locallyvalid: burst22.765s, returnp952834.9ms, prefill28.35%, external34704tokens,
GPUhits512tokens, localcompute13936tokens of49152. Restored2169blocks; Store
Qwenready1.406GB, GPUmapped905,969,664B, no loadfailurefallback. This is ONE
trial; wait for3medians. FIRST_HORIZON_REVALIDATION.json records proof.

**Canonical local layout (important):** resume measurements go into existing
l4/raw/results/retention-l4 alongside the original30, avoiding duplicate Git
copies. Freshcontrols remain l4-resume/raw/results/l4-recovery-baseline, with
relative symlink l4/raw/results/l4-recovery-baseline. RECOVERY_LAYOUT.json maps
this. l4-resume/raw/results/retention-l4 was only scratch and is now moved to
/home/aengus/.cache/cs243-checkpoints/l4-recovery-matrix-scratch (notGit).
When recovering finalarchive, route members results/retention-l4/* and new
results/retention-l4-resume-exit-code.txt to l4/raw; route freshcontrols,
bootstrap-l4-resume, lifecycle to l4-resume/raw. Do NOT blindly extract fresh
controls into l4/raw through its outward-pointing symlink. Keep cs243/runtime
members only in the private archive/cache, not Git. Preserve original30raw
request/resource/manifest bytes; only validation reports are refreshed.

**Recovery controls complete:** all six fresh static controls pass on-host
and local replay, plus cross-host source/geometry/fingerprint/trace/scheduler
and full-phase output equality. Source helper report/compare_retention_controls.py
rejects partial cohorts. CONTROL_REVALIDATION.json, HOST_CONTROL_COMPARISON.json,
CONTROL_SUMMARY.json are recovered. All504requests have original baseline parity.
Static burst22.36->22.57s(+0.9%), return91.4->92.1ms(+0.8%); idle91.79->91.36ms.
Common-rate good$/workload5419 for new static; actual launch-rate adjustment
multiplies new-host values by0.6682363158 (cost-basis.json). Do not pool controls
with original3trials or claim physical-host/RAM confound is removed.
At21:28:12UTC the wrapper revalidated/skipped all original30cases and began
horizon r1jointburst. Only the12newhorizon/combined cases remain. Bootstrap
passed65tests/tmpfs1.74s, CUDAfaultchecks, pinnedmodels; proof is onGit/S3.

**Active L4 recovery:** i-0307a51e310c36e80, g6.4xlarge us-east-1a,
launched21:06:23UTC, Spotrequestsir-6vfzn91j, rootvol-0f670acee298ce522.
All five g6.2xlarge AZs lacked Spot capacity after quota released. g6.4xlarge
with CpuOptions CoreCount4/ThreadsPerCore2 exposes8vCPUs, matching original;
sameL4/GPU/Store/staging budgets but64vs32GiB physical host RAM. Six fresh
static controls remain mandatory; report host/RAM confound explicitly. New
launch rate1.2177342465753425USD/h vs sealedcommon0.8137342465753425: disclose
both common-rate and actual-host-adjusted costs. See HOST_SUBSTITUTION.json
and cost-basis.json. No performance source/flag changes.

Bootstrap and retention units running asubuntu;21:08 SSM confirms8CPUs,
committed userdata matches EC2exactly, absolute archive00:57:24UTCNov6 and
idle10minguards active, boot+4h fallback. Servicecs243-retention-l4.service.
Runtimeoriginalbc7650f, sourcehash30; preloadoriginal30cases, ownershipfixed;
bootstrap CPU65oldruntime tests use tmpfs, thenCUDAfaulttests+modelsvalidate.
First6freshstaticcontrols, then12horizon/combinedcases. Case checkpoints and
finalarchive runs/retention-20261105/l4-resume/final.tar.gz automatic; normal
success/failurearchives and terminates immediately. Readonly diagnostics only
asroot; all write-producing validators asubuntuorlocally.

Oncecomplete: recoverallresults, replay42matrix+6controls, verifyhostboundary
metadata, report returnprefill/DRAM/latency/good$ with host/RAM/cost caveats.
Then confirm termination/rootdeletion/all17regionownedinstanceaudit. Keep
privateS3archives, never touch unrelatedcs263 i-0d859b411f4481065.

Earlier operational details below are retained for reproducibility; this
checkpoint supersedes statements that larger-model trials remain unfinished.

The first L4 completed **30 of 42 cases** (18 legacy, 12 admission/headroom).
All 30 pass independent local geometry, budget, reclaim/idle and full baseline
parity revalidation; see `benchmarks/results/retention_20261105/l4/OFFLINE_REVALIDATION.json`.
A root SSM diagnostic accidentally wrote four case validation files as root.
The ubuntu runner then failed to overwrite a validation file, archived all
results, and automatically terminated. This was an operational mistake, not a
measurement failure. Full evidence and recovery instructions are in
`l4/RECOVERY.json` and `l4/shutdown-services.txt`. Preserve the 30 successes;
resume the remaining 12 horizon/combined cases with original source and flags,
correct ownership, and six fresh baseline control cases on the replacement host.

The original L4 `i-03f36da9eb2d1cb19` is terminated; root volume
`vol-0c43a0b0a752e5a56` is confirmed deleted. Its immutable final archive is
`runs/retention-20261105/l4/final.tar.gz` in private bucket
`cs243-hybrid-060795944533-us-east-1`. A role-readable recovery copy is under
`artifacts/retention/l4-resume-input-20261105T165258Z.tar.gz`.

**Prior L40S attempt:** attempt 2 (`i-040267f2ab7a0b6f9`) passed
all 68 CPU tests and native L40S CUDA/fault checks, then correctly failed
preflight: the wrapper advertised 32K max context to Llama with a 3-GiB static
KV share (which can serve at most 24,560 tokens). No performance case ran.
It archived to `runs/retention-20261105/l40s-attempt02/final.tar.gz` and
triggered shutdown at 17:51 UTC. Force termination and Spot request cancellation
(`sir-bxp7mkpg`) were issued. Termination and disk deletion are now confirmed.
Attempt 1 is already terminated/deleted. Evidence is under `l40s/attempt02/`.

**Completed larger-model attempt 3 (termination being verified):** `i-0e532b22eb5dec654`, g6e.4xlarge, us-east-1c,
launched 18:00:02 UTC. Root `vol-0c6be1bf2c86c106a` is encrypted/delete-on-termination.
The archive timer was moved to **21:55:00 UTC** so its bounded backup
can finish before the original boot-time four-hour shutdown backstop. The idle
guard is active; benchmark source is unchanged. See SAFETY_DEADLINE_ADJUSTMENT.json. Bootstrap passed all
68 CPU tests and native CUDA/fault checks at 18:08:34; paired preflight is now
starting. Both larger models are pinned and snapshot-validated. Its wrapper
uses max context 16,416 for paired 8K tests and 32,768 for single-model sweeps
and the paired 32K trace. The 32K trace now has 8.25 GiB aggregate GPU KV
(4.125-GiB static shares), leaving room for vLLM's null block and the donor
model's minimum mapped native page when two long Llama requests are active.
The original nominal 8-GiB budget cannot hold both full Llama requests plus
that donor page. This changes before any compared trial. Actual request
lengths and concurrency are unchanged. See the recorded capacity arithmetic. CPU checks
against pinned model configs reject the original bad case and accept every
corrected stage; `check_context_budget` repeats this check before GPU serving.
See `l40s/attempt03/PREFLIGHT_CAPACITY_CHECK.json`. The cache-policy source and
runtime archive remain unchanged from attempt 2:
`7defd02cf59e37d3420b8b65195b213e5dfe2664559c2419d271ab747ecd0763`.

The third wrapper gives a failed campaign a five-minute diagnostic window
AFTER saving its archive, then automatically terminates unless actively
recovered. Its systemd campaign unit must therefore omit immediate OnFailure
shutdown; bootstrap failure still terminates immediately. Successful completion
terminates immediately. Absolute four-hour and ten-minute idle safeguards remain.
Never leave a diagnostic-window node running without its expiry timer.

L40S pipeline: paired memory preflight, 42 regular length-sweep trials, separate
8K/32K calibrated costs, four instrumented diagnostic trials, 42 8K retention
cases, then 18 32K retention cases. Per-case/stage S3 checkpoints are enabled.
Do not modify sealed benchmark source during trials or run write-producing
validators as root. All larger weights are in private S3; no HF access is needed.

L4 recovery is fully prepared in `l4-resume/`: all 30 sealed source hashes match,
original flags are preserved, results ownership is corrected before validation,
and six separate fresh static controls will quantify replacement-host variation.
Bootstrap runs CPU correctness tests in tmpfs; performance cases use the normal
disk-backed catalog. The three recovery scripts are uploaded under
`artifacts/retention/l4-resume-*`. No recovery instance has been launched yet.

The complete larger-model **8K matrix now passes all 42 cases**, with on-host
actual/evaluation gates true and independent local replay 42/42 valid. See
attempt03/RETENTION_SUMMARY.json and MATRIX_LOCAL_REVALIDATION.json. Three-trial
burst/return medians: static 13.45s/79.2ms; independent original34.66s/3352ms,
credit35.44s/3369ms; joint original13.23s/1313ms, credit13.30s/1327ms,
horizon13.25s/1319ms, combined13.40s/1327ms. All joint settings repeat99% of
return prefill, with no ready Qwen Store objects after the burst. Static has
highest good/$ in both workload and full-run normalization. Whole-GPU mapped
bytes and Store bytes do not establish usable contiguous GPU/Store prefixes.
The report now includes the full matrix/table and min-max figure. The separate
18-case32K matrix began19:59:07UTC; the first complete burst/idle trial (all three modes) finishes20:17:31UTC
and passes independent local replay6/6. FIRST_32K_REVALIDATION.json records
this preliminary evidence. Sampled peak is40464MiB for adapters and41746MiB
for static, under45000. First-trial returnp95: static116.3ms, independent
7918.6ms, joint4635.0ms. Do not call these final medians. Second-trial joint
burst is running. L4 recovery remains unlaunched pending quota release.

L40S isolated evidence is now complete: all **42 regular full-prefix trials**
and **four separate profile trials** pass inspected payload/parity gates.
Paired preflight peaks at 39,444 MiB with exact parity. The 8K policy matrix
started at 18:23:22 UTC; all first six cases were recovered and locally validated: **6/6 pass**
actual geometry, memory budgets, cross-model reclaim/idle and full output parity.
See FIRST_TRIAL_VALIDATION.json. First-trial burst/return results (not final
medians): static 13.4s/79.7ms; independent 36.8s/3352ms; joint 13.2s/1318ms.
Qwen computes 100% of return prompt tokens in joint, 96.5% in independent.
Keep running the remaining repetitions/variants; do not declare a final win/loss
from this one trial. Do not call assess_run as root.

Larger-model medians: Llama 8B 8K cold/restore 680/585 ms, 32K 4429/4042 ms;
Qwen 7B 8K 664/375 ms, 32K 3549/2219 ms. First sampled median restore wins
are 4K and 1K. Min/max ranges are wide (Llama32K 3.07--5.78s). All raw sweep
and profile checkpoints are recovered locally; see SWEEP_VALIDATION.json,
PROFILE_READOUT.json and the new report/figures/hybrid_l40s_break_even files.
Regular timing and traced first-use timings are separate.

The measured 8K/32K costs rule out joint DRAM demotion for either larger model
at any p<=1, because demotion exceeds avoided prefill minus restore. However,
the horizon CAN still change donor ranking even with DROP actions, so do not
skip the planned ablations. Native page bundles are actually Llama 64 MiB and
Qwen 56 MiB (one combined KV buffer), confirmed in calibrated worker geometry;
prelaunch arithmetic was updated accordingly. The 8.25-GiB 32K budget remains.
The report now includes completed larger sweeps and explicitly pending policy
comparisons. Earlier reports' 25-GB/s PCIe assumption is corrected: both AWS
snapshots show Gen4 x8; direct L4 H2D measured 13.4 GB/s.

The L4 recovery scripts now record instance provenance and HOST_BOUNDARY.json,
require six fresh static controls to validate before the completed matrix is
marked valid, and attach execution-host metadata to new cases. Updated scripts
were reuploaded to their artifacts/retention/l4-resume-* keys at 18:31 UTC.
The original 30 source hashes and BENCH flags remain unchanged. No L4 recovery
instance is launched yet. Read its current userdata.sh when launching: the
archive deadline is now +3h50m, ahead of its boot-time +4h backstop. All other regional Spot quotas and east-1 On-Demand
GPU quota are zero; the pending 24-vCPU increase is the only overlap route.


Applied G/VT Spot quota is still **16 vCPUs**; the requested **24** remains
CASE_OPENED, support case `179389292500670`, request
`0cb9bc7e0eac437cad7a9ada16420ea7uajVrMpn`. Run L4 recovery after L40S ends
unless the increase is applied. No duplicate quota request is needed. Do not
modify unrelated cs263 t3.micro `i-0d859b411f4481065`.

The report PDF currently marks these follow-up trials as pending; update it
with completed validated results, limitations, and the final cleanup audit.
Earlier static-baseline results remain superior on the tested trace; do not
claim a policy win from partial cases or isolated restore speedups.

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
