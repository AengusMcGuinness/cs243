# Restore profiling and follow-up campaign (2026-11-05 UTC)

Authorized work: profile restore, repair warm/idle capacity, optimize measured stages,
measure length/model break-even, calibrate and repeat policy comparisons, update report,
commit/push. User authorized requesting additional Spot vCPUs.

Active AWS host: i-0a9ed1dcaec755bf9, g6.2xlarge L4, us-east-1b, launched
02:48:12 UTC. Automatic six-hour termination timer at 08:49:14 UTC. Terminate after
archiving results. Unrelated t3.micro i-0d859b411f4481065 must remain untouched.
Bucket: cs243-hybrid-060795944533-us-east-1. SSM instance profile already configured.
Spot quota 8; request 16: f26d7aa4ce214015b5971c424dff4085gytwpx8F,
support case 179384688600444, CASE_OPENED. Use AWS MCP APIs, not local CLI.

Finished original restore profile: SSM 64ea09c1-63bc-4196-b2dc-c044a42b3b21.
Full evidence: s3://cs243-hybrid-060795944533-us-east-1/runs/profile02-results.tar.gz.
Native GET 0.882s; catalog pin/unpin 7.101s; restore requests 12.177s, 2.030GB,
166.7 MB/s. Inclusive timings overlap. Direct transport is not 170MB/s.

Running packed/leased restore profile: SSM 6ee18912-1604-4423-a534-710f14cdb8f7.
Archive on EXIT: runs/profile03-results.tar.gz. Remote results/profile03.
Remote source from artifacts/profile-runtime-packed.tar.gz. Do not overwrite
source while its workload is running.

Local tests: 49 passed after adding atomic batch pins, timeout pin ownership,
zero-copy validated unpack, both restore modes, packed pinned host slab.
Default generated config packed; missing restore_mode retains legacy behavior.
Packed slab and CUDA source retained through existing explicit completion fence.
Need native CUDA smoke for packed mode plus full-set serving parity.

Larger model downloads in progress (local hf processes):
Llama-3.2-3B-Instruct 0cb88a4f764b7a12671c53f0838cd831a0843b95,
Qwen2.5-3B-Instruct aa8e72537993ba99e69dfaafa59ed015b17504d1.
Configs fetched separately. Validate complete shards before transfer. Store large
archives under weights/.transfer (workspace disk); /tmp is a small tmpfs.
S3 single PUT limit 5GB; transfer individual shards or split archives. Do not
print or transmit plaintext HF credentials.

Next: retrieve profile03; packed CUDA/fault tests; restore sweep with controlled
GPU reset (native mixin reset calls hooked eviction); matched small warm working
set and idle; model-specific measured costs; >=3 trials independent/joint;
actual budget checks, exact parity; report updates; terminate host; commit/push.
Current controller's GPU target is soft. Do not claim matching actual GPU KV
budgets without enforcing or measuring it. Do not set validation flags from
requested settings alone. Full timings non-additive, no cherry-picked parity.

## Update 03:35 UTC

Pushed 0ab394b and e8d7ec9 (report TeX/PDF now contains profiling results).
52+ CPU tests; latest suite 54 passed. Packed CUDA smoke passes on L4.
Original 167 MB/s -> request leases/packed 470 -> threaded checksum/read 661.
All three profiles exact 128-request cold/return parity. Full traces in S3.
1B controlled sweep complete (sweep04): 18/18 clean full-block restores.
Median first sampled break-even 4K (152 vs190ms); 16K 659 vs1049ms.
All larger weights verified matching original fingerprints on EC2.
Active SSM ba0555c3-cbeb-440a-9a43-2ad13ae2b607 (large01): larger sweeps done,
finishing old hard-budget small-model idle probe. Archive runs/large01-results.tar.gz.
Separate completed-sweeps archive being uploaded runs/large01-sweeps.tar.gz.
Llama3B 8K warm restore ~526ms vs1147ms cold, first-use slower. Qwen3B
32K ~1245ms restore vs6620ms recompute. Need use actual three-trial medians.

Important hard-budget fix in LOCAL source not yet deployed: native allocator
available_size includes free driver memory, so subtracting reusable cached
slots can under-reserve growth unless the native allocator is capped too.
Now set_memory_limit(resident+lease) before original_allocate. Do not claim
matching until a pressured real-GPU budget audit passes. 54 CPU tests passed
including zero-growth lease -> native cap before cache reuse.

Local follow-up source also adds worker geometry inspection (BENCH_INSPECT=1),
measured-cost validation, snapshot skip for already-acknowledged Store objects,
and drains commands/read pins/leases at warm and post-burst boundaries.
Next deploy this source only after large01 finishes; run hard idle + pressured
probe with geometry inspection, calibrate costs from both 3B 8K sweep medians.
Then repeated randomized targeted campaign, baseline/independent/joint, >=3
trials, matched idle gaps, long warm set fitting static half and elastic pool.
Suggested larger campaign GPU KV 4GiB, Store6GiB, warm6 x8192 Qwen tokens,
burst16-24 x8192 Llama tokens concurrency4, moderate32 each512; maxseq32.
Use evaluate_hybrid --suite targeted --modes baseline independent joint.
Actual native max aggregate KV <=4GiB must be verified, not inferred.
Full five-mode native-composition comparisons do not yet enforce the common
KV cap; do not silently mark them budget-matched.

## Update 03:40 UTC

large01 finished: all 15 Llama3B and18 Qwen3B sweep cases restored every full
16-token block, exact cold/local/restore parity. Archives downloaded and
retained under results/l4_profile/large01. 1B sweep04 also retained.
Small-model idle-hard control clean:16warm/16return, zero Store restores on
return; resident peak1.590GB (<2GiB). That did not pressure the hard limit.
Measured 3B 8K costs exported benchmarks/calibration/l4-3b-8k.json. Llama
prefill/restore/demote68.90/37.16/127.00ms per56MiB page; Qwen
258.63/51.39/178.01ms per72MiB page. Demotion cost is synchronous reset,
excluding asynchronous Store write drain. Model geometry validated at startup.
New native cap+worker inspection source deployed for BUDGET01: active SSM
6a719558-c3fa-4cc4-bf03-06150e5177f1, archive runs/budget01-results.tar.gz.
Two BF16 3B models,4GiB hardKV,6GiB Store,2GiB staging/engine, warm6x8192
Qwen/concurrency2; Llama burst16x8192/concurrency4. BENCH_INSPECT=1 and
BENCH_HARD_GPU_BUDGET=1, measured costs. Check native peak<=4GiB and
source-matched geometry. Pendingquota16stillCASE_OPENED.
After successful probe: freeze runtime, randomized3trials baseline/independent/
joint with matched idle gaps, then validateactualgeometry/budget/parity/reclaim.
Need per-case S3 checkpointhook/driver resume for reliability if campaignlong.

## Critical update after user "continue"

Pushed d44f9b0 with full three-model sweeps, plots and revised report. CPU suite
now56 passed. Native-cap pressure probe budget02 (SSM17f6ee0a...) passed actual
4GiB peak (4,269,801,472bytes), source geometry and clean request completion.
However Qwen retained only~679MB after warm: zero-growth reuse evicted local
warm prefixes even though shared budget had free capacity. That is exploratory
validation, not a valid matched warm/idle campaign.

LOCAL + DEPLOYED budget3 now first atomically tries physical growth preserving
cached prefixes. If unavailable, it falls back to cached-slot reuse and plans
only the remaining cross-model shortage. Scheduler preflight advertises logical
capacity; every real allocation still acquires a byte lease and sets native cap.
This avoids both growth deadlock and premature warm eviction. Separate CPU
regressions cover native cap, scheduler preflight, preserving warm slots while
shared free space exists, and races among engine leases.

Active job budget03:88c48114-a0d8-449f-ae56-9f0b1be4e866, source
artifacts/profile-runtime-budget3.tar.gz. Runs3B independent burst then fresh
matched-duration idle. Archive runs/budget03-results.tar.gz. Gate requires
actualpeak<=4GiB, parity, zero idle Store restores, and complete GPU prefix hits.
Shared environment persisted in functions store campaignCommon; also recover
from job script. Costs benchmark/calibration/l4-3b-8k.json. Staging2GiB/engine.
Budget01 was intentionally stopped143 after native caps stalled scheduler
admission (fixed via logical preflight). Keep failed probes as exploratory.

Pricing verified API: Spot0.7682/h,160GiB gp3 at0.08/GBmonth/730h,
IPv4 officialpage0.005/h -> host+EBS+IP0.7907342465753425/h (script-derived).
Evidence results/l4_profile/aws-cost-basis.json. Not invoice; excludes S3 etc.
Spot quota16 request stillCASE_OPENED. No need for bigger instance for two3B.

Campaign prepared code supports --modes baseline independent joint, source-hash
sealed plans, skipping completed manifests on resume, and BENCH_CASE_CHECKPOINT
JSON argv hook to archive between cases. Need write remote checkpoint shell,
actual validation helper + campaign, then three randomized paired burst/idle
trials (18cases), TTFT SLO1000ms prechosen, KV4GiB/commonGPU22000MiB.
Do not run campaign until budget03 warm/idle gates pass. Freeze runtime then.

Raw sweep JSON formatting compacted locally (identical parsed data) to avoid
400k token-ID lines in Git; plot validator still passes51/51. No data removed.

## Overnight safeguards and final campaign

User asked ETA and explicitly requested no idle hosts or uncommitted/lost work.
Pushed ff71191. Added install_remote_safety.sh, activated on host and VERIFIED:
EC2 instanceInitiatedShutdownBehavior=terminate; ten-minute no-benchmark watchdog;
absolute cs243-expiry.timer at2026-11-05 06:10:00 UTC (1:10AM Eastern), archives
before shutdown with bounded timeouts. Successful campaign also requests shutdown
immediately after final S3 archive. Must still verify terminated/EBSgone.
Latest local suite57passed.

budget03 PASSED: actual native4GiBpeak, burst warm/return exact parity, fresh
matched idle zeroStore restores and49,056/49,056 expectedGPUcachedprefix tokens.
Archive downloaded under results/l4_profile/budget03 (not yetcommitted).

FINAL SSM campaign job launched (see latest tool result): source
artifacts/profile-runtime-campaign2.tar.gz, output results/campaign01 plus
prewarm01. All modes force identical physical layouts (LlamaBLNHC/QwenLBNHC),
inspect actualgeometry, source-sealed schedule. First prewarms static baseline,
requires all-phase exactparity againstbudget03 andactualstaticKV<=4GiB, then
runs18cases:3trials x baseline/independent/joint x burst/matchedidle.
TTFTSLO1000ms chosenbeforecampaign; cost0.7907342465753425/h; totalGPUcap22000MiB.
Each completed case uploaded runs/campaign01/rN/targeted/MODE/CONDITION.tar.gz.
Final archive runs/campaign01-results.tar.gz includesprewarm. New validate_campaign
helper derives flags fromrealworker layout/blockspec/dtype/shapes, native audit,
Storecapacity, physicalreclaim andcleanidleGPUhits. Driver then reassesses all
phases/full-set parity/resources. Onfullyvalid success autoarchive+terminate.
On failure archives andleaves only10minwatchdog window foractivefixes.
Do not overwrite running source. Report/local analysis edits safe.

FINAL campaign SSM:6fff3cee-1253-48e0-88f0-02b9b33c0c3c (started04:18UTC).
Prewarm PASSED all-phase exactparity andstaticKV4,293,918,720bytes.
First case r1/targeted/independent/burst running asof04:23UTC. No source
changes on remote while running. Archive source campaign2 includes explicit
LlamaBLNHC/QwenLBNHC layouts, now required by actual-geometry validator too.
Latest pushedcommit e533de9. Current hardstop06:10UTC archives+terminates;
ten-minuteidlewatchdog active. User was told estimated60–90min around04:09UTC,
verified safeguards at04:12, no reply needed. Expected finish05:20–05:40UTC.
All completed cases checkpoint individually; onfullyvalidated finalsuccess,
job uploads runs/campaign01-results.tar.gz then starts shutdown service.
Ifjobfails,10minidlewatchdog archives/terminates unlessactiveworkresumes.

## COMPLETE, 2026-11-05 05:12 UTC

SSM6fff3cee... SUCCESS: all18cases passed actual-validation and full assessor;
1,512requests exactbaseline/warmreturn parity. Final archive confirmed27,083,897
bytes at runs/campaign01-results.tar.gz and downloaded locally. Root successfully
triggeredshutdown. EC2 remainedshutting-down briefly; explicitterminate and
Force+SkipOsShutdown were issued after archive verification. State nowTERMINATED,
rootvol-01b7eecece527f9c3 DELETED. All17enabledregions audited: no remaining
cs243benchmarkinstances. Unrelatedt3notmodified. ResourceauditfinalJSON saved.
Spotrequest16stillCASE_OPENED. No newAWSresources needed.

57CPUtests pass finalcheck; current Python/shell/calibration sourcehashesmatch
sealed runtimeplan. All51controlledsweeptrials pass fullprefix restoration/parity.
Report regenerated at report/hybrid_report.{tex,pdf},7pages, with executable
figures andgeneratedpolicytable. Complete campaign data/analysis arelocal andS3.
Summary: baseline/independent/joint burstmedians22.38/43.65/21.52s; Qwen return
p95medians91.6/2863.7/2911.9ms. Joint saveszeroLlama demotion bytes vsindependent
~12.32GB butdropswarmQwen viarecencyproxy. StaticbestSLO/$. Not a policywin.
Final checkpoint is being committed and pushed; the work is complete. User can sleep;
allownedcompute/volumecharges stopped andcompleteevidence durable.
