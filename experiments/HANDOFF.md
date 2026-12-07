## 2026-12-06 — Session 1: infrastructure setup

### Done
- Created branch `dylan/prism-pd` from `prism-mooncake`
- Created `experiments/CONTEXT.md` (project constraints) and this file
- Created `terraform/dylan/` with 7 scripts:
  - `check-quota.sh`: quota, usage, AZ offerings, Spot prices, verdict
  - `budget.sh`: create $400 AWS Budget with email alerts (needs email arg)
  - `spend.sh`: month-to-date EC2 cost from Cost Explorer
  - `launch.sh`: capacity-hunting launcher with shutdown timer, terminate-on-shutdown
  - `extend.sh`: reset shutdown timer on running box
  - `teardown.sh`: terminate all cs243-dylan resources, audit all regions
  - `sync.sh`: rsync results off instance
- Added "Dylan's account" section to `terraform/SETUP.md`
- Imported SSH key pair `cs243-dylan` to us-east-1
- Created security group `cs243-dylan-sg` (sg-026f212c247f9d0f4)

### Quota status (checked live)
- On-Demand G/VT (L-DB2E81BA): applied=0, requested 48 today (CASE_OPENED)
- Spot G/VT (L-3819A6DF): applied=8, requested 48 today (CASE_OPENED)
- g6.xlarge (4 vCPU) and g6.2xlarge (8 vCPU): fit in Spot quota of 8
- g6.12xlarge (48 vCPU): BLOCKED until quota approved
- Cheapest Spot: g6.12xlarge us-east-1b $0.91/h, g6.xlarge us-east-1a $0.66/h

### Dry-run test
- `launch.sh --type g6.xlarge --market spot --hours 1 --dry-run` succeeded
  in us-east-1a. Permissions, AMI lookup, SG creation, key pair all working.

### EC2 spend
- Month-to-date: $0

### Open
- Budget cs243-dylan created: $400, alerts at 50/80/100% to dylangbruckner@gmail.com
- Quota requests pending — cannot launch g6.12xlarge until approved
- No experiments run yet

### Instance state
Nothing running.

## 2026-12-06 — Session 2: environment build and AMI

### Done
- Launched g6.2xlarge Spot (1× L4, 32 GB RAM) in us-east-1a: `i-02e86a0dd5d2c54e9`
- On the box: cloned repo at `dylan/prism-pd`, init submodules
- Ran `setup_box.sh`: Prism fork (46e1de5), SGLang, kvcached, patches, configs
- Ran `workload_box.sh`: ShareGPT download, multi-turn prompts generated
- Ran `setup_kvstore.sh`: Mooncake wheel 0.3.14 (TCP), KV store patches
- Downloaded 2 model weights: Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct
  (8 model instances in configs, but only 2 unique architectures)
- Unit tests passed:
  - `PRISM_KV_STORE=local python3 test_kv_store.py`: 0 mismatches, 26 chunks, PASS
  - `PRISM_KV_STORE=mooncake python3 test_kv_store.py`: 0 mismatches, 26 chunks, PASS
- Smoke test passed: `bash smoke_kv.sh mooncake 0`
  - Cached tokens on repeat after deactivation/reactivation: 384, 1344, 3072
  - Matches `results/smoke_mooncake.txt` exactly
  - Greedy output identical on all repeated prompts
- Outputs saved in `experiments/env_check/`

### What failed and how it was fixed
- First smoke test: `mooncake_master` crashed on startup because metrics port 9003
  was held by the mooncake_master from the unit test. No code change needed —
  killed stale process, retried, passed. Not a reproducible issue on a fresh boot.

### AMI
- `ami-073e6330364324673` — `cs243-dylan-env-20261206`
- Cleaned before baking: HF token, git credentials, shell history, temp logs removed
- Use with `launch.sh --ami ami-073e6330364324673` to skip all setup

### Setup time
- setup_box.sh: ~6 min (clone, bootstrap, build kvcached C++ ext, download models)
- workload_box.sh: ~1.5 min (ShareGPT download + workload generation)
- setup_kvstore.sh: ~30 s (Mooncake wheel + patches)
- Tests: ~4 min (unit tests ~1 min, smoke test ~3 min)
- Total wall time: ~12 min

### EC2 spend
- g6.2xlarge Spot at ~$0.88/hr, ran ~1.5 hr
- Month-to-date from Cost Explorer: $0 (Spot billing lags ~24h)
- Estimated session cost: ~$1.32

### Instance state
Nothing running. Terminated via teardown.sh; audit clean across all regions.

### Notes for later sessions
- Boxes launched from the AMI load data lazily from the snapshot: the first read of model weights is slow. Before any timed run, warm the disk (e.g. `cat` the model files under ~/.cache/huggingface/hub to /dev/null) and do one untimed server start.
- Kill stale mooncake_master / sglang processes before every run (the first smoke test failed on a leftover metrics port 9003). Queue scripts should do this automatically between runs.
- The repo on the box uses an SSH remote: `git pull` there needs `ssh -A` agent forwarding from the laptop.
- 2026-12-06 evening: On-Demand G/VT quota approved at 48 (g6.12xlarge On-Demand OK). Spot still 8, request open.

## 2026-12-06 — Session 3: experiment plan

### Done
- Wrote `experiments/PLAN.md`: three-phase plan for Dec 8–10 on one g6.12xlarge.
  - Phase 1 (Night 1, ~2 hr): A/B on long-context 2×/3× with 2 seeds — prismfix vs ours vs ours+cap — to calibrate the TPOT admission cap.
  - Phase 3 (Night 1–2, ~6–10 hr): professor's PD experiment — 3 arms (S-Partition, kvcached-only, ours+cap) inside disaggregated pools, long-context, 2× and 4× (6× optional), 3 seeds.
  - Phase 2 (Night 2–3, ~17 hr): prismfix vs ours+cap across 4 workloads (long-context, short-answer, multi-turn, burst/return), loads 1×–4×, 4 seeds, plus ablations.
- Budget: ~30 box-hours, $139 On-Demand / $28 Spot, well within $400.
- Cut priorities defined: burst/return and multi-turn workloads first, then 1× cells, then 6×, then seeds beyond 2.

### Open
- ours+cap admission cap not yet implemented; calibrate from Phase 1 results on Night 1.
- PD arms for S-Partition and kvcached-only need run_pd.sh modified to support static/elastic server modes in each pool.
- Spot quota still pending (8 vCPU, need 48 for g6.12xlarge).

### Instance state
Nothing running.

## 2026-12-06 — Session 3b: plan refinements

### Done
Updated CONTEXT.md to allow two server stacks per box (at most one using
Mooncake store) and updated PLAN.md with several refinements: moved Phase 1
A/B to Dec 7 evening (Session 5, attended; on-demand quota now approved),
added Session 6 (Dec 8 daytime) for PD arm smoke tests, restructured the
night schedule so Night 1 runs Phase 3 core then starts Phase 2 long-context,
Nights 2–3 cover remaining Phase 2, ablations, optional PD 6×, and reruns.
Removed the mid-night "calibrate cap" block since cap is set during Session 5.
All three PD arms now share one SLO baseline (`base_long.json`) for fair
comparison. Re-estimated PD 4× at ~33 min/run (25-min BENCH_TIMEOUT + startup),
raising Phase 3 core to 6.9 box-hours and total budget to ~$142 On-Demand.
Cut order updated: seeds beyond 3 (not 2), optional PD 6× before ablations.
Added SLO baseline file assignments per Phase 2 workload (burst/return needs
a ~22 min measurement before its first run). Renamed cap env var placeholder
to `PRISM_TPOT_CAP` to match Session 4 prompt convention.

### Instance state
Nothing running.

## 2026-12-07 — Session 4 (Night 0): cap-independent overnight runs

### Done
- Launched g6.12xlarge On-Demand `i-097dc54995ca4dd1a` in us-east-1c, 7 hr timer.
  Shutdown behavior set to **stop** (not terminate) so disk survives for sync.
- Rsynced code from local checkout (no git on box, no GitHub auth needed).
- Warmed disk (model weights lazy-loaded from AMI EBS snapshot), killed stale processes.
- Generated workloads on box (workload_box.sh + longctx_box.sh).
- Wrote `queue_dylan_night0.sh` and started in tmux session `night0`.
- Fixed MASTER_PORT collision: concurrent forks set MASTER_PORT=29500 / 29502
  so torch.distributed TCPStores don't fight. Also killed stale lock holders
  from aborted first attempt (timeout/pt_main_t held mooncake.lock).

### Queue contents (queue_dylan_night0.sh)
- **(a)** Phase 1 pairs: prismfix || ours on GPUs 0,1 / 2,3, long-context,
  2x and 3x, seeds 0,1 (8 runs, ~1.5 hr)
- **(b)** Burst/return SLO baselines if burst_prompts_s0.json exists
- **(c)** PD smoke test: run_pd.sh with prism path, long-context 2x seed 0
- **(d)** Optional: prismfix || ours at 1x and 4x, seeds 0,1 (8 runs)
- **(e)** `sudo shutdown -h now` (box stops)

### 12-doc runs (INVALID for comparison — wrong workload)
All `lc-*` results used default `make_longctx_workload.py` arguments
(`--docs 12 --zipf 1.0`), not the fair comparison's `--docs 60 --zipf 0.6`.
With 12 docs at Zipf 1.0, radix cache serves 92-95% of tokens, store adds
nothing, systems tie at ~0.989 TTFT. README line 309 documents this as a
known failure mode. **Note for future sessions**: `make_longctx_workload.py`
defaults (`--docs 12 --zipf 1.0`) are NOT the fair-comparison settings.
Always pass `--docs 60 --zipf 0.6` explicitly.

Invalid runs: lc-prismfix-r2-s0, lc-ours-r2-s0, lc-prismfix-r3-s0
(others were SKIPPED after STOP_QUEUE).

PD smoke (12-doc, `pd-smoke-2x-s0`): OK with 18 controller actions.
Valid as a PD functionality test (workload doesn't affect PD plumbing).

### Workload fix
- Generated correct workloads in `workloads_60/`:
  `longctx_box.sh . workloads_60 --docs 60 --zipf 0.6`
- Killed original queue before it reached `shutdown -h now`.
- `queue_night0_fix.sh` running in tmux session `fix` with correct workloads.
  Order: (a) lc60 prismfix||ours 2x/3x seeds 0,1; (b) burst/return baselines
  (if burst_prompts_s0.json exists); (c) PD smoke with 60-doc workload;
  (d) lc60 1x/4x if time; (e) `sudo shutdown -h now`.
- Results go to `lc60-*` and `pd60-*` prefixes.

### Results location on box
- `~/n0_results/` — lc-* (12-doc, invalid), lc60-* (60-doc, correct),
  pd-smoke-2x-s0 (12-doc PD smoke, valid as functionality test),
  pd60-smoke-2x-s0 (60-doc PD smoke)
- Sync with: `bash terraform/dylan/sync.sh ubuntu@52.201.60.50 /home/ubuntu/n0_results night0`

### PLAN.md changes
- Phase 1: prismfix || ours runs tonight (Night 0, unattended). Session 5
  (Dec 7 evening, attended) runs ours+cap || prismfix and KV-token-cap
  variant || prismfix as concurrent pairs, same co-tenant conditions.

### Instance state
Running (tmux session `fix`). Will stop on fix queue completion (~5.9 hr on timer).
Instance ID: `i-097dc54995ca4dd1a`, IP: `52.201.60.50`.
