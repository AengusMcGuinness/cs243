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

## 2026-12-07 — Session 4a: TPOT cap implementation and smoke test

### Design

Three new modules in `prism_repro/kvstore/`, installed by `patch_kvstore.py` into the
Prism fork's scheduler:

1. **`step_logger.py` (PRISM_STEP_LOG=1)**: per-step instrumentation. After each
   scheduler forward step, logs a JSON line with timestamp, GPU id, model, step type
   (prefill/decode/mixed), step time (ms), batch size, and total KV tokens. Writes to
   `{PRISM_STEP_LOG_DIR}/{PRISM_STEP_LOG_RUN}_steplog_g{gpu}.jsonl`. Overhead: one
   `json.dumps` + buffered write per step.

2. **`tpot_cap.py` (PRISM_TPOT_CAP=1)**: per-GPU decode-pressure controller. Models on
   the same GPU share state via `/dev/shm/prism_tpotcap{IPC_SUFFIX}_g{gpu}.json`. Tracks
   a rolling p90 decode step time (window PRISM_TPOT_WINDOW=100). Target = tightest
   TPOT SLO among the GPU's models × 2 (the SLO attainment scale) × PRISM_TPOT_MARGIN
   (default 0.85). When p90 > target, models on that GPU stop admitting new prefills
   for PRISM_TPOT_GATE_S (default 1.0 s). Resumes early only if p90 < target ×
   PRISM_TPOT_HYST (default 0.80). Running decodes are never preempted.

3. **`tpot_cap.py` also: PRISM_KV_TOKEN_CAP=N**: simpler ablation — a static per-GPU
   cap on total running decode KV tokens.

4. **`step_stats.py`**: reports per-GPU step-time percentiles, batch sizes, KV tokens,
   per-model breakdown, and a 10-second-bucket timeline from the step log.

### Scheduler patches (patch_kvstore.py #17–19)

- `Scheduler.__init__`: `self._step_logger = None; self._tpot_ctrl = None` — initialized
  to None so every code path is safe before the first activation.
- `update_memory_pool` (each activation): creates `StepLogger` and
  `DecodePressureController` on first activation, rebinds model name on subsequent ones.
- `event_loop_normal`: after each step, logs step timing and reports to the controller.
  Timer set at the top of the loop iteration; step_ms computed at the next iteration.
- `get_new_batch_prefill`: checks `should_gate()` (PRISM_TPOT_CAP=1) and
  `check_kv_token_cap()` (PRISM_KV_TOKEN_CAP=N) before admitting a prefill.

### Knobs

| Env var | Default | Purpose |
|---|---|---|
| PRISM_STEP_LOG | 0 | Enable step logging |
| PRISM_STEP_LOG_DIR | /tmp | Directory for step log files |
| PRISM_STEP_LOG_RUN | run | Run name prefix for log files |
| PRISM_TPOT_CAP | 0 | Enable decode-pressure controller |
| PRISM_TPOT_MARGIN | 0.85 | target = SLO × 2 × margin |
| PRISM_TPOT_WINDOW | 100 | Rolling window size for p90 |
| PRISM_TPOT_GATE_S | 1.0 | Minimum gate duration |
| PRISM_TPOT_HYST | 0.80 | Resume when p90 < target × hyst |
| PRISM_KV_TOKEN_CAP | 0 | Static per-GPU decode KV token cap (0 = off) |

### Unit tests

18 offline tests (no GPU) in `test_tpot_cap.py`: target computation, gating triggers,
hysteresis, resume, rebind, stats, missing model, mixed steps, KV token cap, step logger
write/disabled. All pass on local machine and on the box.

### Smoke test (g6.2xlarge Spot, 1× L4)

Instance `i-0b07a6f861bc9a8a6`, us-east-1a, launched from AMI
`ami-073e6330364324673`. 2 models (Qwen2.5-1.5B + 0.5B) on GPU 0, long-context
workload at 3× with TIME_SCALE=0.5 (~300 s trace), SLO baselines from
`base_long.json`. Code synced via rsync (not git).

**What was fixed during the smoke:**
- `_step_logger` AttributeError: the event loop checked `self._activated` but
  `_step_logger` was set in `update_memory_pool`, which runs after `_activated = True`.
  Fixed by initializing `_step_logger = None` in `__init__` and checking `is not None`.
- `run_ref.sh` OUT variable not exported from the smoke script (runs wrote to
  `~/ref_results/` instead of `~/tpot_smoke/`). Fixed with `export OUT=`.
- Solo baseline BENCH_TIMEOUT too short (300 s for a 600 s trace). Switched approach:
  skipped solo baselines, used existing `base_long.json` SLOs directly.

**Results: cap OFF vs cap ON (3× load, 2 models on 1 L4)**

| Metric | cap OFF | cap ON |
|---|---|---|
| Decode steps | 13,184 | 15,437 |
| p90 decode step time (ms) | 32.9 | 32.6 |
| p95 decode step time (ms) | 38.4 | 39.2 |
| p90 decode batch size | 42 | 48 |
| max decode batch size | 75 | 248 |
| p90 KV tokens | 6,233 | 6,765 |

**Step log row counts per model:**

| Model | cap OFF | cap ON |
|---|---|---|
| model_1 | 10,800 | 11,100 |
| model_2 | 3,350 | 5,300 |
| Total | 14,150 | 16,400 |

Both models present in every step log — no model is missing.

**Gating:** engaged in the cap ON run. 297 GATING/RESUME events logged. The target
was 17.3 ms (model_2's SLO: 10.2 ms × 2 × 0.85 = 17.3), the tighter of the two
models. Gating repeatedly triggered when p90 exceeded 17.3 ms. Example log lines:
```
tpot_cap: GATING gpu=0 p90=17.6ms > target=17.3ms, gate for 1.0s
tpot_cap: GATING gpu=0 p90=23.0ms > target=17.3ms, gate for 1.0s
```

**Interpretation:** with 2 small models on 1 L4, decode pressure was moderate (p90
~33 ms). The gate engaged because model_2's tight SLO (10 ms solo, 17 ms target)
was crossed. The cap run completed normally — no hangs, no preemptions. The step
log captured every step from both models. The mechanism works; calibration of the
margin for the full 8-model 4-GPU setup will happen in Phase 1 (Session 6).

### Spend

- g6.2xlarge Spot: ~$0.88/hr, ran ~1.5 hr (workload gen + 3 patch iterations + smoke)
- Estimated session cost: ~$1.32

### Instance state
Nothing running. Instance `i-0b07a6f861bc9a8a6` terminated by ID (not teardown.sh —
another instance is running overnight).

## 2026-12-07 — Session 4b: AIMD admission controller (replaces on/off gate)

### Why the Session 5 gate failed

The on/off gate from Session 5 didn't work: p90 decode step was unchanged (32.9 vs
32.6 ms), max batch rose 75 → 248. Problems:
- Target (17.3 ms, from the 0.5B model's SLO) was below the ~33 ms achievable on a
  shared L4, so it gated constantly.
- Releasing the gate admitted the whole backlog at once.
- It controlled raw step duration, not the inter-token time a request experiences.

### New design: per-model AIMD on KV token limit

Replaced `tpot_cap.py` entirely. Same env var (`PRISM_TPOT_CAP=1`), new mechanism:

**Signal:** per model, the experienced inter-token time = wall time between
consecutive decode steps of that model (includes waiting behind co-located models).
Rolling p90 over a ~2 s window (`PRISM_TPOT_WINDOW_S`).

**Target:** each model's OWN TPOT SLO (`base_long.json` tpot_ms × 2) ×
`PRISM_TPOT_MARGIN` (default 0.9). No GPU-wide min.

**Actuator:** adaptive per-model limit on running decode KV tokens (AIMD).
- Start unlimited until the first violation.
- Over target: `limit *= PRISM_TPOT_MD` (default 0.8), floor = 2 × avg request KV.
- Under target for `PRISM_TPOT_AI_WAIT` (default 2.0 s): `limit += avg_req_kv`.
- Admit a waiting prefill only if `running_kv + request_kv <= limit`.
- Bounds admission continuously — no gate, no backlog flush.

**Static ablation:** `PRISM_KV_TOKEN_CAP=N` is now per-model (not per-GPU).

### Step logger changes

Now also logs `tpot_ms` (experienced inter-token time) and `kv_limit` (current AIMD
limit) in each step log line. `step_stats.py` reports per-model experienced TPOT
p50/p90/p99, AIMD KV limit distribution, and time spent at the limit.

### Smoke results (g6.2xlarge Spot, 1× L4, 2 models, 3× load)

Instance `i-04429a284b8096782`, us-east-1a. 3 runs: cap off, AIMD on, static cap
at nocap p50 KV tokens (3076). All completed OK.

**Per-model experienced TPOT p90 (ms):**

| Model | SLO target | cap OFF | AIMD ON | static (3076) |
|---|---|---|---|---|
| model_1 | 45.0 | 37.8 | 34.7 | 28.1 |
| model_2 | 18.4 | 23.2 | 23.2 | 23.6 |

**Per-GPU decode batch size:**

| Metric | cap OFF | AIMD ON | static (3076) |
|---|---|---|---|
| p50 | 21 | 15 | 11 |
| p90 | 42 | 35 | 19 |
| max | 72 | 61 | 35 |

**Per-GPU decode KV tokens:**

| Metric | cap OFF | AIMD ON | static (3076) |
|---|---|---|---|
| p50 | 3,076 | 2,340 | 1,568 |
| p90 | 6,240 | 5,048 | 3,614 |
| max | 23,133 | 9,437 | 5,519 |

**AIMD behavior:** 134 multiplicative decrease events. model_2 limited to ~1000
KV tokens (at floor); model_1 oscillated 1000–26801. model_1 spent 344 s at limit,
model_2 spent 142 s.

**Step log row counts per model:**

| Model | cap OFF | AIMD ON | static |
|---|---|---|---|
| model_1 | 10,300 | 12,850 | 21,650 |
| model_2 | 3,350 | 4,050 | 3,400 |
| Total | 13,650 | 16,900 | 25,050 |

**Interpretation:**
- AIMD lowered model_1's experienced TPOT p90 from 37.8 → 34.7 ms (8% improvement).
- Max decode batch dropped 72 → 61; max KV tokens 23k → 9.4k (59% reduction).
- model_2's TPOT was unchanged (already near its achievable minimum on shared GPU).
- Static cap at p50 was more aggressive: model_1 TPOT p90 28.1 ms, max batch 35,
  but at the cost of much higher step count (25k vs 13.6k) — more frequent, smaller
  batches mean more scheduling overhead.
- All three runs completed all requests — no stalls.
- The AIMD mechanism works: it limits admission continuously without backlog flush,
  converges under steady load, and the limit self-adjusts per model.

### Unit tests

20 tests in `test_tpot_cap.py`: target computation, unlimited-until-violation, MD on
violation, no burst after violation clears, limit converges under steady load, admit
check, AI rate limiting, experienced TPOT calculation, per-model independence, static
cap per model, step logger with tpot_ms/kv_limit fields. All pass.

### Spend

- g6.2xlarge Spot: ~$0.88/hr, ran ~1.5 hr (workload gen + disk warm + 3 smoke runs)
- Estimated session cost: ~$1.32

### Instance state
Nothing running. Instance `i-04429a284b8096782` terminated by ID.

## 2026-12-07 — Session 5 (in progress): Phase 1 cap calibration

### Merge and setup
- Merged `dylan/tpot-cap` into `dylan/prism-pd`, resolved HANDOFF.md conflict
  (chronological order, first cap entry renamed Session 4a). Added
  `experiments/**/*steplog*.jsonl` to .gitignore. Pushed. Worktree removed.

### Night 0 results recovery
- Instance `i-097dc54995ca4dd1a` (g6.12xlarge, us-east-1c): InsufficientInstanceCapacity,
  cannot restart. Detached root volume, attached to t3.small, rsynced `~/n0_results/`
  to `~/cs243-runs/20261207-dylan-night0/`. Volume reattached, t3 terminated.
- Recovered: lc60-prismfix-r2-s0, lc60-ours-r2-s0, lc60-prismfix-r3-s0 (3 of 8 lc60 runs),
  plus 3 invalid 12-doc runs and pd-smoke-2x-s0.

### Night 0 lc60 results (60-doc, Zipf 0.6)

| System | Load | Seed | TTFT att | TPOT att | Both att | Cache% |
|---|---|---|---|---|---|---|
| prismfix | 2x | 0 | 0.675 | 0.660 | 0.569 | 71.2% |
| ours | 2x | 0 | **0.725** | 0.548 | 0.450 | 81.8% |
| prismfix | 3x | 0 | 0.525 | 0.861 | 0.462 | 64.6% |
| ours | 3x | 0 | MISSING | — | — | — |

Pattern confirmed: ours +5pp TTFT, −11.2pp TPOT at 2x. TPOT cap needed.

### Night 0 timing diagnosis
- Fix queue started 53 min late (invalid 12-doc queue + PD smoke consumed time).
- **5-hour hang** after 02:05 UTC: lc60-ours-r3-s0 (3x, mooncake) hung during/after
  BENCH_TIMEOUT. Held `mooncake.lock`, blocking lc60-ours-r2-s1 on the other
  GPU pair via `flock`. Both queue subshells stalled until the 7-hr shutdown timer.
- Measured slot durations: 2x = 13 min, 3x = 17–25+ min. PLAN.md 14 min/slot
  holds for 2x only; use 20 min/slot for 3x.

### Watchdog (run_ref.sh rewrite)
Three execution layers (outermost first):
1. **flock -o -w 2700**: mooncake lock, outermost. `-o` closes fd before exec so
   children don't inherit. 45-min bounded wait; marks LOCK_TIMEOUT on expiry.
2. **Watchdog** (RUN_WATCHDOG, default 2400s = 40 min): starts AFTER lock acquired.
   Kills inner run's process group on timeout. Writes HUNG status with bounded
   request count. Cleans up: port-bound processes, /dev/shm, nvidia-smi GPU check.
   Does NOT fuser -k mooncake.lock (would kill the other run waiting on it).
3. **Inner run**: server startup, benchmark, teardown (unchanged).

Tested: `test_watchdog.sh` — 8/8 pass. Run A hangs holding lock, run B waits;
A killed by watchdog at 60s; B gets lock within 7s and completes OK (not killed).

### Queue script: queue_phase1.sh
- Block A: backfill Night 0 missing runs (ours 3x s0, all seed 1) with PRISM_STEP_LOG=1
- Extract per-model p50 decode KV tokens from 3x ours step logs
- Block B: AIMD cap pairs (PRISM_TPOT_CAP=1) at 2x/3x, seeds 0,1
- Block C: static cap pairs (PRISM_KV_TOKEN_CAP=p50) at 2x/3x, seeds 0,1
- Block D: ours || prismfix 2x s0 re-run with step logging (at end)

### Fallback regions (no launches — quota only)

| Region | Quota request ID | AMI | SSH key |
|---|---|---|---|
| us-east-1 | (approved, 48 vCPU) | ami-073e6330364324673 | cs243-dylan |
| us-west-2 | 192ad0a93da14f77bdfa6030b643132cebaHnYXd (PENDING) | ami-0200ce17ad03bbf94 (copying) | cs243-dylan |
| us-east-2 | c858ae32f375494d8767315c957db55b06zeD1ps (PENDING) | ami-0745dec12205dfe09 (copying) | cs243-dylan |

Scripts updated: `launch.sh`, `teardown.sh` now accept `--region` flag (default us-east-1).
`check-quota.sh` already takes regions as positional args.

### g6.12xlarge capacity
Hunting in us-east-1 every 5 min (all 5 AZs). No capacity since session start.
Deadline: 2 PM ET — if still unavailable, decision point on moving to g5.12xlarge.

### Phase 1 runs (g6.12xlarge `i-07177935ebf8b3239`, us-east-1d)

Launched at ~13:50 UTC. Prism fork path: `~/prism-exp/prism-research`.
Config path: `~/prism_repro/ref/configs/prism.json` (copied from old checkout).

**Queue bugs found and fixed:**
1. Config dir missing on new box (prism.json not in rsynced tree; copied from
   `~/cs243/prism_repro/ref/configs/`). Added preflight check.
2. `guard.sh` watchdog `sleep 2400` inherited `$()` pipe fd, blocking queue
   subshells after each run. Fixed: redirect run_ref.sh to file instead of
   capturing with `$()`.

**Scheduler re-patch record:**
- Re-patched at 16:17 UTC with updated `patch_kvstore.py` (adds `oldest_wait_s`).
- OLD scheduler (no `oldest_wait_s`): A1, B (AIMD v1), C pairs 1-2 (static s0).
- NEW scheduler: C pairs 3-4 (static s1), A2, D, E (AIMD v2).
- Static runs unaffected: `PRISM_TPOT_CAP` off, `oldest_wait_s` path unreachable.

**All runs completed OK** (no HUNG, no BENCH_FAILED).

### Phase 1 decision: no cap beats uncapped ours

| System | 2x s0 | 2x s1 | 3x s0 | 3x s1 | Mean |
|---|---|---|---|---|---|
| prismfix | 0.569 | 0.471 | 0.462 | 0.351 | **0.463** |
| ours (uncapped) | 0.450 | 0.288 | 0.381 | 0.509 | **0.407** |
| AIMD v2 | 0.417 | — | 0.327 | — | 0.372 |
| AIMD v1 | 0.317 | — | 0.338 | — | 0.328 |
| static 4307 | 0.169 | 0.163 | 0.130 | 0.138 | 0.150 |

All caps destroyed TTFT more than they helped TPOT. The caps gate inside
SGLang's engine (`get_new_batch_prefill`), below the deadline-ordered
GPU-scheduler queue, so blocked requests wait in FIFO order and miss TTFT.

**Decision:** primary system = **uncapped ours** for Phases 2 and 3.
Cap is an ablation. AIMD v2 (best cap) used for PD cap ablation at 4×.
PLAN.md updated: `ours+cap` = AIMD v2 env vars frozen; PD+ours+cap renamed
PD+ours (uncapped); PD cap ablation added (4 runs, ~2 hr).

### Instance state
Running: `i-07177935ebf8b3239` in us-east-1d. 6-hr timer from ~13:50 UTC.
`i-097dc54995ca4dd1a` stopped in us-east-1c (Night 0 disk preserved).

## 2026-12-07 — Session 6: PD arm smoke tests

### Done
- Merged `origin/dylan/prism-pd` (Phase 1 decision, preflight.sh, AIMD v2) into
  `dylan/pd-arms`. Rsynced code to box, re-patched scheduler (15 patch markers).
- Generated decode-pool configs: `static_decode.json` (8/9 GiB), `elastic_decode.json`
  (14 GiB cap). Both ran without OOM on 22 GiB L4s.
- Smoked all 4 PD arms at 2× with TIME_SCALE=0.5 (~5 min trace):

| Arm | Status | Both-SLO | Handoff rate | Requests |
|---|---|---|---|---|
| PD+S-Partition | partial (timeout) | 0.143–0.371 | 60.3% | 1165/1508 |
| PD+kvcached-only | partial (timeout) | 0.130–0.505 | 58.8% | 942/1508 |
| **PD+ours (uncapped)** | **OK** | **0.384** | **93.8%** | 1508/1508 |
| PD+ours+cap (AIMD v2) | OK | 0.273 | 94.3% | 1508/1508 |

- spart/kvcached timed out at BENCH_TIMEOUT=600s (trace 300s + startup; without
  Prism's scheduler, throughput is lower). Functional: requests completing, store
  handoff working (decode_cached tokens confirmed in proxy log).
- ours/cap completed all 1508 requests. 93-94% handoff rate from prefill to decode.
- **Decode-pool budgets confirmed**: 8/9 GiB (spart), 14 GiB (kvcached), no OOM.
  PLAN.md per-role budgets table updated.

### Watchdog test on real box
- PD+ours with RUN_WATCHDOG=120: fired at 128s wall time.
- Status: `HUNG watchdog=120s both_slo=0.038-0.999 (59/1508 finished)`
- All sglang/mooncake processes killed, ports 30000/31000/31200 free.
- nvidia-smi: GPUs clean (213 MiB each) after a few seconds.
- Follow-up run started without PORT_BUSY.

### Guard.sh fixes (from prior commit)
- Watchdog subshell stdout detached (`exec >/dev/null`) — orphan sleep no longer
  holds `| tee` / `$()` pipe open.
- Sleep inside watchdog is backgrounded + trapped, killable by guard_stop.
- 25/25 test_watchdog.sh pass including pipe-drain tests (fast benchmark via
  `| tee` and `$()` both return in 7-9s).

### queue_dylan_phase3.sh updated
- Arms: spart, kvcached, ours (uncapped) at 2×/4×, seeds 0-2 (18 core runs).
- Cap ablation: ours vs ours+cap (AIMD v2) at 4×, seeds 0-1 (4 runs).
- Optional 6× (9 runs).
- Sources preflight.sh. Writes output to per-run files (not `| tee`). No shutdown.
- Uses final decode budgets (8/9 GiB, 14 GiB).

### Store-attach bug (fixed)
The original `kv_store.py` attach was only patched into `update_memory_pool`
(Prism's model activation path). In static/elastic mode, models are loaded at
startup in `__init__` and never go through `update_memory_pool`, so the KV store
was never initialized. Result: spart/kvcached handoff rate 58-60% vs ours 93-94%.

**Fix** (patch_kvstore.py #18b): add a second attach point at the end of
`__init__`, gated on `self._activated` (True in static/elastic, False in Prism
worker-pool mode — no double-attach). After fix: spart 78-88%, kvcached 92.7%,
ours 94.7%. Remaining gap (spart ~80% vs ours ~95%) is from small static pools
running out of space for write-through. This is a real difference in the
memory-sharing strategy, not a bug.

### MASTER_PORT fix
Consecutive PD runs hit EADDRINUSE on torch.distributed's MASTER_PORT (29500)
from TIME_WAIT sockets. Fix: both run_pd.sh and run_ref.sh now pick a fresh
free port per server (bind to port 0, read the port, release).

### Verification sequence (back-to-back, no manual cleanup)

| Run | Status | Handoff | Requests | kv_store inits |
|---|---|---|---|---|
| PD+ours | OK | 94.7% | 1508/1508 | 34 (prefill) + 33 (decode) |
| Watchdog (120s) | HUNG, bounds | — | 142/1508 | — |
| PD+S-Partition (follow-up) | timeout (progressing) | 78.1% | 1004/1508 | 16+16 |

All 3 ran back-to-back with no manual cleanup between them. spart started
after watchdog without STARTUP_FAILED and progressed normally.

### Baseline throughput analysis (errors vs slowness)
spart/kvcached timeout is **throughput**, not errors. Zero rejected/unfinished
requests in proxy logs. Server logs show "Failed to allocate N tokens, retrying"
(KV pool full under load) — expected for small static pools without Prism's
scheduler. No OOM crashes, no CUDA exceptions, no worker deaths.

### Phase 3 runtime re-estimate
Baseline arms will hit the 50-min watchdog at 4× (and possibly 2×). Revised
total: ~13.7 hr for core grid + cap ablation (was 6.9 hr). See PLAN.md.

### Instance state
Running: `i-07177935ebf8b3239` in us-east-1d. Timer extended 8 hr (to ~05:20 UTC).
Verification results in `~/pd_verify/`. Phase 3 queue ready but not started.

## 2026-12-07 — Session 7: Night 1 (Phase 3 queue)

### Setup
- Merged `origin/dylan/pd-arms` (fb2cdbe) into `dylan/prism-pd` (fast-forward).
- Budget updated: $800 total, stop at $800, ask before $700.
- Instance `i-07177935ebf8b3239` shutdown behavior changed from terminate to **stop**.
- Rsynced code to box. md5 comparison: all shared files match; remote has
  generated configs (expected).

### Prism fork reset incident
- Ran `git checkout -- . && git clean -fd` on `~/prism-exp/prism-research` to
  get a clean base for re-patching. This reverted two setup-created changes:
  1. **model_info.json** restored to upstream (missing Qwen2.5 profiled entries).
     Prism's GPU scheduler refuses to start without them. Only affects the `ours`
     arm (spart/kvcached don't use `--enable-gpu-scheduler`).
  2. All patch_prism.py and patch_kvstore.py changes (re-applied successfully).
- **Impact:** ours-r2-s0 hit STARTUP_FAILED (GPUScheduler.__del__ during init)
  between ~21:55 UTC and the fix at ~00:30 UTC. spart and kvcached results from
  this window are valid.
- **Fix:** copied `~/prism-exp/setup/model_info.json` back. Verified 28 entries,
  5 Qwen paths. Future ours runs pick up the fix (run_pd.sh re-reads modules).
- **Rule for future sessions:** never `git checkout -- .` or `git clean -fd` the
  Prism fork. To reset, only revert the specific patched files and re-run setup's
  fork steps in order: `patch_prism.py`, the `model_info.json` copy, then
  `patch_kvstore.py`. And never run manual `pkill` while a queue is running.

### PD_SEG_GB change: 4 to 2
- spart-r2-s0 at PD_SEG_GB=4 triggered OOM at ~23:05 UTC. Mooncake store grew
  to 32 GB (20k+ KV keys from slow prefill pool) + 16 sglang workers with ~10 GB
  shared memory each exceeded 181 GB box RAM. Linux OOM killer killed a
  pt_main_thread, then systemd killed the entire user scope (including tmux).
- Changed default to `PD_SEG_GB=2` (halves store allocation). spart-r2-s0 at
  PD_SEG_GB=2 completed OK in 985s with 179/181 GB peak memory.
- All arms now use PD_SEG_GB=2 for store parity.
- `pd-kvcached-r2-s0` ran with PD_SEG_GB=4 (from first queue attempt). Moved to
  `_superseded_pd-kvcached-r2-s0_seg4`; pass 2 re-runs it at PD_SEG_GB=2.

### run_pd.sh port picker change (~22:00 UTC)
- Before: `socket.bind(('',0))` (OS-assigned ephemeral port).
- After: random port 40000-59999 with 5-attempt retry.
- Also added aggressive cleanup (SIGKILL stragglers, wait for GPU memory free)
  and STARTUP_FAILED retry (1 extra attempt per run).
- Runs before the change (spart-r2-s0 attempt 1, kvcached-r2-s0, ours-r2-s0
  attempt 1) used old logic. All later runs use new logic.

### run_pd.sh skip-rule change
- Old: skip only `OK` status.
- New: skip any final status (`OK`, `DEGRADED`, `HUNG`, `BENCH_FAILED rc=124`).
  Re-run only transient failures (`STARTUP_FAILED`, `PORT_BUSY`, `LOCK_TIMEOUT`,
  `MOONCAKE_FAILED`, `PROXY_FAILED`, or missing status).

### Queue design
- `queue_dylan_night1.sh`: wrapper, `SKIP_6X=1`, runs `queue_dylan_phase3.sh`.
- ONE tmux session `night1` running pass 1 then pass 2 sequentially:
  `bash night1.sh; bash night1.sh`. Pass 2 retries failed/missing runs.
- `PRISM_STEP_LOG=1` on all runs. Per-run wall-clock seconds in queue.log.
- pkill patterns narrowed to `sglang.launch_multi_model_server`,
  `mooncake_master.*--rpc_port`, `redis-server.*--port`, `pd_proxy.py`.

### Results so far (pass 1 in progress)

| Run | Status | Wall (s) | PD_SEG_GB | Notes |
|---|---|---|---|---|
| pd-spart-r2-s0 | OK | 985 | 2 | attempt 2 (attempt 1 STARTUP_FAILED port race) |
| pd-kvcached-r2-s0 | superseded | — | 4 | moved aside for store parity |
| pd-ours-r2-s0 | STARTUP_FAILED | — | 2 | model_info.json missing Qwen; fixed |
| pd-spart-r2-s1 | OK | 953 | 2 | |
| pd-kvcached-r2-s1 | PROVISIONAL | — | 2 | stall at 940 requests (see below) |

### Stall detector (added ~00:20 UTC Dec 8)
- run_pd.sh now monitors pd_requests.jsonl during the benchmark. If no new
  completed requests for 10 consecutive minutes, writes `STALLED at N/total
  after Ts both_slo=lo-hi (finished/expected finished)` and kills the benchmark.
- STALLED is a final status (skipped on retry), same as HUNG/BENCH_FAILED.
- kvcached-r2-s0 and kvcached-r2-s1 hit BENCH_TIMEOUT before this existed;
  future kvcached runs will get STALLED in ~12 min instead of ~40.

### kvcached stall — open

All kvcached 2× runs stall at ~940/1508 requests, including Session 6 smoke (942).
- **Both pools stuck**: prefill 152 alloc failures, decode 73.
- **GPU memory**: GPUs 1-3 at 94% (21.5/23 GiB). GPU 0 has headroom (15.2 GiB).
- **Root cause**: decode elastic cap (14 GiB per model) over-commits GPU memory.
  4 models × 14 GiB = 56 GiB cap, but GPU 2 (heaviest decode GPU) has only ~15 GiB
  free after model weights. Once 2-3 models fill their caps, the last can't allocate.
  Requests spin in "Failed to allocate N tokens, retrying..." indefinitely.
- **Store is active**: 16k keys, saves/restores in both pools (65/74). Not a store bug.
  The first kvcached smoke (Session 6, before store-attach fix) stalled at 942 too,
  confirming the store isn't the cause.
- **Root cause**: cross-model memory overcommit with no reclaim. Per-model elastic
  caps sum past GPU memory, and once full, there's no eviction to free space.
- **Plan**: test with decode elastic cap = 10 GiB tomorrow to see if it helps.
- **This is a real limitation of elastic memory on these GPUs**, not a transient failure.
  BENCH_TIMEOUT ends these runs with BENCH_FAILED rc=124, which is a final status.
- **Impact on results**: kvcached attainment is bounded — 940/1508 = max 62.3% both-SLO.
  This is a valid data point (the kvcached strategy exhausts memory before completing the
  trace). Mark kvcached results PROVISIONAL until we decide whether the decode-pool cap
  should be lowered (would reduce per-request KV quality) or if 62% is the fair ceiling.

### Instance state
Running: `i-07177935ebf8b3239` in us-east-1d. Shutdown behavior: stop.
Timer: ~~15:56~~ extended to 02:08 UTC Dec 9 (~18h from now).
Queue started ~23:19 UTC Dec 7. Died at ~03:30 UTC Dec 8 (OOM during kvcached-r4-s1).
Restarted at 14:10 UTC under supervisor (pid 510231).

## 2026-12-08 — Session 8: Queue death diagnosis and supervisor

### Queue death root cause
- **NOT port cleanup** (original hypothesis). The `fuser -k PORT/tcp` and
  `lsof -ti tcp:PORT` only match local ports, so client connections weren't
  hit. However, `lsof -ti tcp:PORT` in guard.sh DID match both listeners
  and established connections (not just LISTEN) — fixed anyway as defense.
- **Actual cause: OOM from Mooncake store**. `mc-tcp-io-0` (Mooncake TCP I/O
  thread) triggered OOM killer at 03:39:25 UTC. OOM killed user `systemd`
  (pid 351238), which killed entire user scope including tmux and queue.
  Same pattern as Night 0 (PD_SEG_GB=4 → systemd killed). This time at
  PD_SEG_GB=2, during kvcached-r4-s1 attempt 2.
- kvcached 4× memory pressure: servers + Mooncake store + sglang workers
  exceed 181 GB box RAM under heavy elastic memory allocation.

### Fixes applied
1. **Port cleanup restricted to LISTEN sockets** (`guard.sh`, `queue_dylan_phase3.sh`,
   `run_pd.sh`): all `lsof`/`fuser` port kills now use `-sTCP:LISTEN` and exclude
   the caller's ancestor process tree (`$$` up to PID 1).
2. **Signal trap handlers** in queue script: logs any signal received with timestamp
   to queue.log (for future diagnosis).
3. **Stall-detect status preservation** (`run_pd.sh`): fixed bug where stall detector
   wrote STALLED to status.txt but the post-benchmark check overwrote it with
   `BENCH_FAILED rc=143`. Now checks for both `^HUNG` and `^STALLED` prefixes.
4. **Reclassified misclassified runs**: pd-kvcached-r2-s2 and pd-kvcached-r4-s0
   changed from `BENCH_FAILED rc=143` to `STALLED` (both were genuine stalls).
5. **Supervisor wrapper** (`supervisor_phase3.sh`): runs under `setsid nohup` (not
   tmux), survives systemd scope kills. Loops queue script until ALL_DONE or
   MAX_RESTARTS=20. Logs exit code/signal on death, restarts after 30s.
   Supervisor auto-sets `oom_score_adj=-1000` on itself and each queue child.
6. **OOM containment** (`run_pd.sh`): each run's heavy processes (sglang, mooncake,
   proxy) run inside a systemd scope with `MemoryMax=total_RAM - 6 GB` and
   `OOMPolicy=kill`. OOM kills only the run's scope, not the queue. Detected via
   dmesg OOM count delta; writes `OOM at N/total both_slo=...` as a final status.
   Scope path read from `systemctl show -p ControlGroup` (not /proc/PID/cgroup,
   which returns the login session scope — caused PIDs to not be in the scope).
7. **Memory sampler** (`run_pd.sh`): background process samples `free -g`, top RSS
   processes, and GPU memory every 30s into `$OUT/memory_samples.log`.
8. **Attempt archival** (`run_pd.sh`): at the start of each attempt, moves existing
   per-run outputs (pd_requests.jsonl, bench.log, server logs, etc.) into
   `attempt_<timestamp>/` inside the run dir. Prevents cross-attempt accumulation.
9. **Safe deploy**: all file updates use `cp` to temp file + `mv` (atomic rename).
   Never `cp` over a running script.
10. **Stale /dev/shm cleanup** (`run_pd.sh`, `cleanup_all`): CUDA IPC shm files
    (`cuda.shm.*`) and semaphores (`sem.mp-*`) accumulated across runs (~200 files
    per session). The files are small (80 KB each) but `df` showed 32 GB used in
    tmpfs — this was live anonymous shared memory from sglang workers (mmap
    MAP_SHARED), not the files. Files are cleaned between runs with blind `find
    -delete` (safe because PD runs are sequential). **For Phase 2 paired runs,
    use lsof-based in-use check instead** — paired stacks have live sibling
    segments. Host memory returns to ~4/181 GB baseline between runs (verified at
    spart-r4-s2 → kvcached-r4-s2 boundary: cleanup.log shows 176G free).

### Phase 2 / valve supervisor decision
No per-run scopes for paired runs. Instead, run the supervisor as a system unit
outside any login session:
```
sudo systemd-run --unit=queue-supervisor --uid=ubuntu \
  -p OOMScoreAdjust=-1000 -p Restart=no \
  bash supervisor_phase3.sh ...
```
The supervisor already restarts the queue itself, so `Restart=no` is correct.
If host memory runs out, the kernel kills a server process; that run fails and
is recorded, and the queue survives via `OOMScoreAdjust=-1000`.

Use this approach for valve runs and tonight's Phase 2 queue. Leave the current
Phase 3 supervisor (pid 510231, setsid) alone until Phase 3 finishes.

**shm cleanup note**: the blind `find -delete` for `cuda.shm.*`/`sem.mp-*` in
run_pd.sh and cleanup_all is safe ONLY because PD runs are sequential. For
Phase 2 paired runs, use the lsof-based in-use check (`lsof +D /dev/shm` once,
delete only files NOT in the open set).

### Request count contamination (corrected)
spart-r2-s0 and spart-r2-s1 had extra entries in `pd_requests.jsonl` from prior
interrupted attempts (the queue retried these runs, appending to the same file):
- spart-r2-s0: 2274 = 766 (attempt 1, killed) + 1508 (attempt 2, final)
- spart-r2-s1: 2214 = 706 (attempt 1, killed) + 1508 (attempt 2, final)

Split by the largest time gap in arrival timestamps. Archived prior attempt entries
to `attempt_prior/pd_requests.jsonl`. Both final attempts have exactly 1508 entries.

Corrected both-SLO:
- spart-r2-s0: 0.326 (was 0.607 with contaminated data)
- spart-r2-s1: 0.306 (was 0.558)

Now consistent with spart-r2-s2 (0.293).

**REPORT_NOTES:**
- All results come from final attempts only. Prior interrupted attempts are
  archived in `attempt_prior/` or `attempt_<timestamp>/` subdirectories.
- Scoring: unfinished requests counted as misses. Expected = 754 × rep.
  Single score per run (lower bound = final answer).
- **kvcached stalls** are memory deadlocks: elastic memory fills across models,
  no reclaim path, ~40% of requests never finish. These are real limitations of
  the kvcached-only strategy.
- **ours stalls** (r2-s0 at 1494/1508, r4-s2 at 2878/3016) are a
  benchmark-client issue, not a server deadlock. All logged requests
  finished. The 14/138 "missing" requests were never sent by the benchmark
  client — the servers were idle (all models deactivated) when the stall
  detector fired. Scored conservatively: unsent requests count as misses,
  worth at most ~0.05 on both-SLO (negligible vs seed variance of ~0.2 at 4×).
- **spart never stalls**: static pools never deadlock. Lower attainment is
  from throughput limitation (no scheduler), not from incomplete runs.

### 96-vCPU note
Approved at 64 vCPU. Second g6.12xlarge not possible. Single box for the rest.

### Phase 3 results (consistent scoring: unfinished = miss)

| Arm | Load | Seed | Status | Both-SLO | Pass/Fin/Exp |
|---|---|---|---|---|---|
| spart | 2× | 0 | OK | 0.326 | 492/1508/1508 |
| spart | 2× | 1 | OK | 0.306 | 462/1508/1508 |
| spart | 2× | 2 | OK | 0.293 | 442/1508/1508 |
| spart | 4× | 0 | OK | 0.189 | 571/3016/3016 |
| spart | 4× | 1 | OK | 0.184 | 555/3016/3016 |
| spart | 4× | 2 | OK | 0.196 | 591/3016/3016 |
| kvcached | 2× | 0 | STALLED | 0.528 | 796/942/1508 |
| kvcached | 2× | 1 | BENCH_FAILED | 0.507 | 764/940/1508 |
| kvcached | 2× | 2 | STALLED | 0.525 | 791/935/1508 |
| kvcached | 4× | 0 | STALLED | 0.223 | 674/1792/3016 |
| kvcached | 4× | 1 | STALLED | 0.195 | 587/1498/3016 |
| kvcached | 4× | 2 | STALLED | 0.178 | 537/1785/3016 |
| **ours** | **2×** | **0** | STALLED | **0.653** | 984/1494/1508 |
| **ours** | **2×** | **1** | OK | **0.564** | 850/1508/1508 |
| **ours** | **2×** | **2** | OK | **0.564** | 851/1508/1508 |
| **ours** | **4×** | **0** | OK | **0.429** | 1295/3016/3016 |
| **ours** | **4×** | **1** | OK | **0.251** | 757/3016/3016 |
| **ours** | **4×** | **2** | STALLED | **0.209** | 630/2878/3016 |

**Means:**
- 2×: ours 0.594, kvcached 0.520, spart 0.308
- 4×: ours 0.296, kvcached 0.199, spart 0.190

**Paired comparison (ours vs baseline, seed-matched):**

| Load | Comparison | Diffs (s0,s1,s2) | Wins | Mean | 95% CI |
|---|---|---|---|---|---|
| 2× | ours − spart | +0.33, +0.26, +0.27 | 3/3 | **+0.285** | [+0.194, +0.376] |
| 2× | ours − kvcached | +0.13, +0.06, +0.04 | 3/3 | **+0.074** | [−0.039, +0.186] |
| 4× | ours − spart | +0.24, +0.07, +0.01 | 3/3 | **+0.107** | [−0.188, +0.401] |
| 4× | ours − kvcached | +0.21, +0.06, +0.03 | 3/3 | **+0.098** | [−0.137, +0.333] |

Ours wins every seed-matched comparison (12/12). At 2× vs spart, CI entirely
positive. Other comparisons directionally positive but CIs cross zero (n=3).

**4× ours seed variance analysis:**
Controller action counts near-identical across seeds (s0=33, s1=31, s2=32).
All actions are deactivate (idle eviction) + activate (inactive reactivation)
+ 3-4 migrations. spart/kvcached have 0 actions (no controller). The seed
variance (0.43/0.25/0.21) cause is not determined — equal action counts
don't imply equal model-to-GPU placements. Different placement sequences
under different request orderings could explain the spread.

**Cap ablation (in progress):**
- ours-cap-r4-s0: in progress
- ours-cap-r4-s1: pending

### Instance state
Running: `i-07177935ebf8b3239` in us-east-1d. Shutdown: 02:08 UTC Dec 9.
Supervisor pid 510231 (setsid, session leader, oom_score_adj=-1000).

## 2026-12-08 — Session 9: Valve-in-kvcached diagnosis, Phase 2 prep

### Merge and push
- Merged `origin/dylan/phase2-prep` (ef348e6) into `dylan/prism-pd`. Two new
  commits: Phase 2 queue, run_ref.sh hardening, supervisor, launcher, and stall
  detector fix. Pushed.
- Rsynced merged tree to box (excludes: .git, __pycache__, workloads, configs,
  *.jsonl, results).

### Night 1 Phase 3: confirmed complete
Both passes finished. Supervisor exited normally (restarts=0). ALL_DONE at
17:53:54 UTC. 20 runs total (18 core + 2 cap ablation). Results synced to
`~/cs243-runs/20261208-dylan-phase3/`. Full stats in `pd_stats_full.md`.

### Phase 3 results summary

| Arm | 2× mean [95% CI] | 4× mean [95% CI] |
|---|---|---|
| ours | 0.594 [0.467, 0.720] | 0.296 [0.006, 0.587] |
| kvcached | 0.520 [0.491, 0.548] | 0.199 [0.142, 0.256] |
| spart | 0.309 [0.267, 0.350] | 0.190 [0.175, 0.205] |
| ours-cap | — | 0.322 [-0.030, 0.674] |

Statuses: spart 6/6 OK, kvcached 0/6 OK (all STALLED/BENCH_FAILED), ours 4/6 OK.

### 4× ours variance note
Corrected in RESULTS.md, HANDOFF.md, generate_results.py: "cause not determined"
replaces "NOT placement-driven." Equal controller-action counts (31-33) don't
imply equal model-to-GPU placements. Per-seed placement logs not compared.

### kvcached+valve stall diagnosis

**Valve infrastructure works in kvcached elastic mode**: Relief poll fires every
100 ms in `event_loop_normal` (`self._activated` always True in elastic mode).
`wait_for_alloc` hooks fire in `alloc_token_slots` after the 20-retry loop.
Valve shm files created (`/dev/shm/prism_valve_g*`).

**But the valve never fires** because the 20-retry loop in `alloc_token_slots`
always succeeds by evicting the calling model's own radix cache:
- `tree_cache.evict(num_tokens, pool.free)` frees cached tokens from the same model
- `pool.alloc(num_tokens)` succeeds on retry
- `wait_for_alloc` is never reached (alloc never returns None after 20 retries)

**And even if the valve did fire, it cannot fix the stall.** Diagnostic from
`pd-kvcached-r2-s0` (Phase 3):

1. **Alloc failures stopped 5 min before the stall**: last at 14:22:53, stall
   detected at ~14:27:46. The retry loop is not the bottleneck at stall time.
2. **model_4 decode scheduler alive but idle**: `restore_nomem: 1` — tried to
   restore a prefix from the store, failed with no memory. Only 1 of its PD
   handoffs completed on the decode side.
3. **Memory held by running decodes, not cached prefixes**: model_1 consumed
   515 restores, 1.78M restored tokens. Its running decodes hold the GPU
   memory. The valve can only evict CACHED (non-running) prefixes.

**Deadlock chain**: decode models fill elastic caps with running decode KV →
new PD handoffs for model_4 arrive → decode can't restore their prefixes
(`restore_nomem`) → no mechanism to evict running decode KV across models →
request hangs forever.

**Decision**: drop `PD+kvcached+valve` arm. The stall is a running-memory
deadlock, not a cached-memory deadlock. Cross-model cached-prefix eviction
(the valve) operates on the wrong layer. PLAN.md Phase 3 arms table updated
to three arms.

### Smoke test timeline
- Smoke (a) kvcached+valve, 14 GiB decode cap, 2× TIME_SCALE=0.5: stalled at
  942/1508 (same as kvcached-only). Zero valve events in `server_internal.log`.
  Zero `mem_valve:` messages. 228 "Failed to allocate" in decode pool, all
  resolved by self-eviction.
- Smoke (b) kvcached 10 GiB decode cap: not run (diagnosis conclusive).

### model_info.json incident
`git checkout -- .` on the fork (Session 7) deleted model_info.json from the
scheduling directory. Reset during this session's re-patch also dropped it.
Restored from `~/prism-exp/setup/model_info.json`. Verified: 113 lines, diff
matches. **Rule**: after any fork reset, always restore model_info.json from
the setup copy.

### Box state for Phase 2
- Fork clean: re-patched without broadcast, model_info.json verified.
- GPUs: all 4 at 0 MiB (no processes).
- Memory: 4/181 GB used (clean).
- Workloads: linked from ~/prism_repro/kvstore/workloads_60/.
- Decode configs: static_decode.json, elastic_decode.json present.
- Box ready for Phase 2 queue launch (7-8 PM ET).

### Instance state
Running: `i-07177935ebf8b3239` in us-east-1d. Nothing running on GPUs.

---

## Session 10 — Dec 8 (Mon) evening

### kvcached PD stall fix

**Root cause** (two layers):

1. `_kv_tried` bug (`kv_store.py:531`): set `True` once, never cleared.
   On `restore_nomem`, `_restore()` returns 0, request stays in
   `waiting_queue` but permanently skipped by `restore_waiting`. In
   non-PD mode this is harmless — request flows through `calc_priority`
   and gets a full prefill recompute. In PD decode mode, the same
   recompute path exists but can also fail if the pool is full.

2. Pool saturation: running decodes fill elastic caps across all models.
   New restores fail (`restore_nomem`), and without cross-model memory
   reclaim (valve/PRISM_REQUEUE), the decode side can't free enough
   memory for new requests. Throughput collapses → stall detector fires.

**pd-kvcached-r2-s0 timeline**: Prefill stopped at 14:22:47 (~12.8 s
before decode). Decode last activity at 14:23:00. model_4 had 0 completed
decode requests — `restore_nomem: 1` meant its sole handoff attempt failed
and the request was never retried. model_1 (515 restores, 1.78M tokens)
consumed the memory. The stall is pool-wide saturation, not one model's
single failure.

**Why ours recovered**: Prism's scheduler + valve reclaims memory across
models. After `_kv_tried=True`, the request still flows through
`calc_priority` for a decode-side recompute. With PRISM_VALVE and
PRISM_REQUEUE, the recompute's KV alloc can wait for cross-model eviction.
kvcached lacks both.

**Fix** (two new env flags, both default off):

1. `PRISM_RESTORE_RETRY=1`: on `restore_nomem`, clear `_kv_tried` so the
   request is retried on the next scheduling cycle. After 60 failures or
   120 s, fall back to normal prefill recompute. Same cap in all modes
   (including PD decode). Exponential backoff between retries (1 s → 10 s)
   prevents re-fetching from the store every scheduling cycle.

2. `PRISM_VALVE_ON_RESTORE=1`: on `restore_nomem`, post a valve `request()`
   for the needed GB before retrying, so other models' Relief evicts cached
   prefixes and trims kvcached pages. Uses `getattr`/`try-except` for pool
   fields — never raises.

Both flags off = all new code unreachable (`_handle_restore_nomem` returns
immediately). Stats output gains 3 zero-valued keys; no behavioral change.

### restore_nomem in ours runs (Phase 3)

All ours runs had `restore_nomem > 0`:
- 2× seeds 0-2: 360, 522, 503 (avg ~462)
- 4× seeds 0-2: 950, 1484, 2199 (avg ~1544)
- 4× capped seeds 0-1: 4867, 3963

Ours runs recovered because `_kv_tried=True` just skips the store restore
— the request still gets a normal prefill recompute via `calc_priority`,
and PRISM_VALVE + PRISM_REQUEUE ensure the recompute's KV alloc can wait
for cross-model eviction. **No re-run needed**: existing ours results are
valid. `PRISM_RESTORE_RETRY` matters for kvcached PD mode where there is
no valve/requeue safety net.

### Phase 3b plan

`queue_dylan_phase3b.sh` — ready to launch after Phase 2 finishes.

Two smoke tests at 2× TIME_SCALE=0.5 (pass = ≥1100/1508, no stall):
1. kvcached + `PRISM_RESTORE_RETRY=1`
2. kvcached + `PRISM_RESTORE_RETRY=1` + `PRISM_VALVE_ON_RESTORE=1`

Then 12 timed runs: kvcached+retry and kvcached+retry+valve at 2×/4×,
seeds 0–2. Same settings as Phase 3 (PD_SEG_GB=2, same decode caps,
supervisor, per-run scopes).

### Phase 2 launch

**Launched**: 18:34:06 UTC Dec 8 via `systemd-run --unit=queue-supervisor-p2`
(OOMScoreAdjust=-1000, Restart=no). Supervisor invocation ID
5200fbc3b7744daa9a3b50e54bfd4137.

Pre-launch verification:
- No `PRISM_VALVE_BROADCAST` anywhere in fork or repo (grep clean)
- `patch_kvstore.py` md5 matches Phase 3 commit 9304192 (zero diff)
- Patched `schedule_batch.py` md5: f9d1f03c03c499a020a6c0f08b9582f5
- Patched `scheduler.py` md5: b7c22112c5b4a046d6f09a092b2532cf
- model_info.json matches setup copy
- 60-doc workloads (seeds 0-3) in place
- All GPUs at 0 MiB, /dev/shm clean (8 stale files removed), no STOP_QUEUE

First pair (lc60 1x s0) health check at ~18:51 UTC (17 min):
- Both servers running (ports 31000, 31200; 2 GPU pairs)
- 783 HTTP 200s on each server (754 requests + health checks)
- GPU scheduler queue_len: 0 (all dispatched)
- Benchmark processes alive (prismfix pid 657734, ours pid 657786)
- Watchdog: 0 lines on both
- KV store active on ours (model_1: 413 saves, 257 restores)

**ETA**: long-context block ~5.3 hr → finishes ~00:00 UTC Dec 9. Short-answer
baselines + block ~4 hr → all done ~04:00 UTC Dec 9. Total ~9.5 hr.

### Phase 3b chained launch

`chain_phase3b.sh` started as `systemd-run --unit=chain-p3b` (OOMScoreAdjust=-1000).
Invocation ID `5cb1cff6aaef4c87b1043259223333f4`.
Waits for `queue-supervisor-p2` to become inactive + ALL_DONE in
`$HOME/phase2_results/queue.log`, then re-patches fork with updated
`kv_store.py` (restore retry + backoff), verifies model_info.json (restores
from setup copy if missing/mismatched, aborts only if still bad), checks GPUs
idle, cleans /dev/shm, runs preflight, launches `queue_dylan_phase3b.sh`.

Per-arm smoke gating: retry smoke gates 6 kvcached+retry runs, valve smoke
gates 6 kvcached+retry+valve runs. Each arm independent. If both fail, queue
exits cleanly with ALL_DONE (no timed runs).

Shutdown: **18:00 UTC Dec 9** (`shutdown -h +1374`).
Phase 2 ETA ~04:00 UTC, Phase 3b ~7 hr → finishes ~11:00 UTC. 7h buffer.

### Box state
- Phase 2 running on all 4 GPUs (queue-supervisor-p2).
- chain-p3b unit waiting for Phase 2 to finish. Will auto-launch Phase 3b.
- No manual intervention needed for Phase 3b launch.

### 1x model_8 tail hang (benchmark fix)

**Symptom**: at 1x load (754 requests), benchmark hangs on 2 model_8 requests
(req_736, req_744) after all other requests complete. 752/754 finish in ~10 min,
then "Waiting for task" until BENCH_TIMEOUT kills the process. No
`output_requests.json` written. Both prismfix and ours identical.

**Cause**: the benchmark's idle-model deactivation threshold fires after all
non-model_8 requests finish. All models except model_8 deactivate. The
scheduler's reactivation of model_8 for the last 2 requests never completes
(Prism scheduler bug: single-model activation after all others deactivated).
Deterministic: `real_trace.pkl` maps the same trace indices to model_8 at
all seeds (selected_ranks = [2,14,3,10,5,19,23,24], model_8 = rank 24).
Same cause as Phase 3 ours tail stalls (pd-ours-r2-s0, pd-ours-r4-s2).

At 2x+, overlapping requests keep model_8 active, so the hang doesn't trigger.

**Fix**: reduced `AIOHTTP_TIMEOUT` from 6 hours to 600 s in benchmark.py
(env override: `BENCH_REQ_TIMEOUT`). Timed-out requests return
`success=False`, benchmark writes results normally. Created
`prism_repro/ref/patch_benchmark.py` for reproducibility.

**All Phase 2 results use a 600 s per-request client timeout; timed-out
requests count as SLO misses.** Phase 3b uses the same timeout (benchmark.py
fix persists through chain re-patch; `patch_kvstore.py` doesn't touch
benchmark.py). Phase 3b results are directly comparable.

Phase 3 results (before this fix) used BENCH_TIMEOUT to kill the benchmark,
losing `output_requests.json` for the rare tail-hang runs. Those runs scored
conservatively (unfinished = miss), which is equivalent to what the 600s
per-request timeout now produces.

Queue updated: Block 3 retries all 1x seeds (s0-s3) that hit BENCH_FAILED.
Clears status and re-runs with the 600s timeout.

### Timeout fix verified

s2 (1x, seed 2): **OK**. 754 total, 752 success, 2 failed (model_8 timeout).
Both arms identical. Wall time 1271s (~21 min) vs old 2503s (~42 min).
s3 running, same fix active. s0 and s1 (old timeout) will be retried by chain.

### 1x retry moved to chain

Block 3 retry in `queue_dylan_phase2.sh` removed (running queue reads old
script). Retries now in `chain_phase3b.sh` Step 2.5: after Phase 2 ALL_DONE
and before Phase 3b, any `lc60-*-r1-s*` with BENCH_FAILED gets cleared and
re-run as a paired slot. Dry run confirmed picks up s0 and s1. Chain-p3b
restarted (invocation 1b3b345925eb40d3bd31eb94834c71a3).

### Phase 2 ETA (revised)

1x pairs: s0,s1 wasted ~41 min each (old timeout). s2,s3 ~21 min each (fix).
Total 1x block: 41+41+21+21 = 124 min (vs original ~52 min).
2x-4x: unaffected (~12 pairs × avg ~20 min = ~240 min).
Short-answer: ~4 hr.
Phase 2 ALL_DONE: ~04:40 UTC Dec 9.

Chain retries s0+s1 (2 pairs × ~21 min = 42 min): done ~05:25 UTC.
Phase 3b starts ~05:30. Phase 3b ~7 hr → ~12:30 UTC.

## 2026-12-09 — Session 11: Phase 3b smoke failure, Phase 2 complete

### Phase 2 complete

ALL_DONE at 04:35:57 UTC. 32 long-context + 32 short-answer pairs.
Long-context 4x: prismfix DEGRADED (2422-2868/3016), ours all OK.
Short-answer: one ours DEGRADED (sa-ours-r1-s2: 717/754), rest all OK.

Chain retried 1x s0+s1 at 04:36-04:59 UTC. Both OK with 600s timeout.
All 32 long-context pairs now OK (s0 s1 retried, s2 s3 had fix from start).

### Phase 3b queue bug: `env` on shell function

Original failure: `env TIME_SCALE=0.5 run_one ...` — `env` treats `run_one`
as external command, but it's a bash function. Error: `env: 'run_one': No such
file or directory`. Both smokes failed instantly with 0 requests.

Fixed: replaced `env TIME_SCALE=0.5 run_one` with `export TIME_SCALE=0.5` +
`run_one` + `unset TIME_SCALE`. Deployed to box.

### Phase 3b smoke 1: kvcached+retry FAILED

Ran by hand after fix. Stalled at 942/1508 — same as Phase 3 kvcached.
`PRISM_RESTORE_RETRY=1` requeues `restore_nomem` requests (model_1: 159
requeued, 0 gave up) but memory never frees. Running decodes hold all KV.
Requeue just postpones failure.

**Same root cause as Session 9**: running-memory deadlock. Not cached-prefix.
Not fixable by retry, valve, or any mechanism that only reclaims cached state.
Would need preemption of running decodes or hard memory limits per model —
both out of scope.

**Decision: Phase 3b abandoned.** Three-arm Phase 3 (spart, kvcached, ours)
is final. kvcached stalls at ~62% are a real limitation, not a bug to fix.

### Shutdown timer
Confirmed `Fri 2026-12-11 01:20:02 UTC` (~36 h). No change needed.

### Box state
- Phase 2 results in `~/phase2_results/`. All OK.
- Phase 3b smoke in `~/pd_phase3b/`. Failed, can ignore.
- GPUs idle. No processes.
- Box available for Phase 2 extras (multi-turn, burst/return, ablations).

### Additional kvcached stall investigation

**Hypothesis tested**: prefill workers exit(1) on alloc failure (the
`ALLOC_RETRY=False` path in schedule_batch.py). Prism never restarts dead
workers, their requests hang forever.

**Partial confirmation**: 5/6 Phase 3 kvcached runs had fatal alloc failures
("out of memory. Try to lower your batch size" + exit(1)) in the PREFILL pool:
- pd-kvcached-r2-s0 prefill: 1
- pd-kvcached-r2-s1 prefill: 2
- pd-kvcached-r4-s0 prefill: 2
- pd-kvcached-r4-s1 prefill: 2
- pd-kvcached-r4-s2 prefill: 1
Decode pool: 0 in all runs (20-retry loop always succeeded).

**But exit(1) is not the dominant cause.** Smoke with `PRISM_REQUEUE=1`
(prevents exit(1) by requeueing failed prefills): stalled at 942/1508,
same as every other variant. 0 requeue events triggered — the 20-retry
loop succeeds before requeue kicks in. The stall is purely from running-
decode memory filling all elastic cap space.

**Missing request analysis (pd-kvcached-r2-s0)**:
- 566 missing requests: 524 model_4, 42 model_3 (both GPU 0 in decode pool)
- Earliest missing: req_416 model_4, arrival=206 (early in trace)
- Largest: 10,836 total KV tokens (~0.9 GiB). Well within 14 GiB cap.
- Not blocked by one giant request. model_4 starves because model_1 and
  model_3 (same GPU 0) fill memory with running decodes.

**Conclusion**: three stall mechanisms investigated, all insufficient alone:
1. Worker exit(1): happens in prefill but 20-retry prevents most. PRISM_REQUEUE=1 doesn't help.
2. restore_nomem: PRISM_RESTORE_RETRY requeues but memory never frees.
3. Running-decode overcommit: dominant cause. No fix without decode preemption.

Phase 3 three-arm framing final. kvcached stalls are a real limitation.

### Admission starvation fix: PRISM_VALVE_ON_STARVE

**Root cause confirmed**: model_4 (and model_3) on decode GPU 0 starved at
admission, not deadlocked at alloc. `get_new_batch_prefill` returned None
because PrefillAdder's memory check failed (GPU 0 at 100% from model_1 +
model_3 cached/running KV). No alloc attempted, so valve/requeue/retry
never fired.

Evidence from requeue smoke: model_4 had exactly 1 prefill batch, 0 decode
batches, 0 alloc failures, 0 running requests. Meanwhile model_1 at 75%
token usage with 1-24 running reqs, model_3 at 100% with 1 req.

**Fix (patch #20)**: `StarveDetector` in `mem_valve.py`. When
`get_new_batch_prefill` returns None with non-empty waiting queue and
`batch_is_full=True`, posts `mem_valve.request()` every 0.5s. Other models'
Relief (requires `PRISM_VALVE=1`) evicts cached prefixes and trims kvcached
pages + `torch.cuda.empty_cache()`. Gated by `PRISM_VALVE_ON_STARVE=1`.

**Smoke result** (kvcached + PRISM_VALVE=1 + PRISM_VALVE_ON_STARVE=1):
- 1195/1508 completed (was 942). DEGRADED, not stalled.
- model_4: 211 completions (was 0). model_3: 44 (was 2).
- 176 starve events, 861 relief events.
- Passed 1100 threshold. Valve broke kvcached admission starvation.

### Variant tuning results

| Variant | Comp/Total | model_4 | Starve | Relief | Config |
|---|---|---|---|---|---|
| Phase 3 kvcached (baseline) | 942/1508 | 0 | 0 | 0 | 14 GiB cap, no valve |
| starve-v1 (seed 0, TS=0.5) | 1195/1508 | 211 | 176 | 861 | 14 GiB, valve+starve, factor=2 |
| B: 10g+f4 (seed 3, TS=0.5) | 1508/1508 | 524 | 312 | 1121 | 10 GiB, valve+starve, factor=4 |
| B: fullscale 2x (seed 3) | 1508/1508 | 524 | 981 | 1616 | same, TIME_SCALE=1.0, watchdog=3000 |
| B: 4x (seed 3, TS=0.5) | 921/3016 | 4 | 68 | 354 | same, 4x load |

**Recommended config for 6 evaluation runs (kvcached+valve arm):**
```
PD_SHARING=kvcached
PD_CFG_DECODE=elastic_decode_10g.json  (10 GiB per-model cap)
PRISM_VALVE=1
PRISM_VALVE_ON_STARVE=1
PRISM_VALVE_FACTOR=4
RUN_WATCHDOG=3000
```

Key changes from Phase 3 kvcached:
1. Decode elastic cap 14 → 10 GiB (less overcommit per model)
2. `PRISM_VALVE=1`: Relief evicts neighbors' cached prefixes
3. `PRISM_VALVE_ON_STARVE=1`: starve detector fires on admission refusal
4. `PRISM_VALVE_FACTOR=4`: evict 4x the shortfall (kvcached pages scatter)
5. `RUN_WATCHDOG=3000`: enough time for full-scale runs

**2x full-scale passes 90% bar at 100%.** 4x struggles (30.5%) — expected
at this memory pressure. model_4 SLO = 0% (all late from starvation delay)
but that's correct scoring: completed-but-late = SLO miss.

**Flags-off safety**: all new code behind `PRISM_VALVE_ON_STARVE=1` (default
off) and `PRISM_VALVE=1` (default off). Phase 2 runs use neither flag.
ours arm uses PRISM_VALVE=1 but not PRISM_VALVE_ON_STARVE=1 (ours uses
Prism worker-pool mode, not elastic, so starve detector is irrelevant).

### Evaluation results (kvcv arm, 2x, seeds 0-2)

| Seed | Status | Completed | model_4 | CUDA OOM | Starve | Relief |
|---|---|---|---|---|---|---|
| 0 | DEGRADED | 885/1508 | 215 | 1 (decode GPU 0) | 120 | 517 |
| 1 | OK | 1508/1508 | 524 | 0 | 485+ | — |
| 2 | DEGRADED | 653/1508 | — | 1 (decode GPU 0) | — | — |
| 3 (tuning) | OK | 1508/1508 | 524 | 0 | 981 | 1616 |

**Torch OOM on seeds 0 and 2.** Valve-driven eviction + reallocation fragments
GPU memory. `torch.OutOfMemoryError: Tried to allocate 70 MiB` with 57 MiB free
on a 22 GiB GPU. The KV token pool (kvcached) has space; torch's activation
allocator doesn't. Crashes the decode server, proxy returns "Internal Server
Error" for all subsequent requests.

Seed 1 and seed 3 (tuning): 100% completion. Seed-dependent memory pressure
patterns determine whether fragmentation triggers OOM.

**4x full-scale (seed 3)**: 956/3016 (31.7%). Below 90%. Skipped in evaluation.

**Conclusion**: kvcv arm unreliable at 2x due to torch OOM fragmentation.
Report as 4-arm Phase 3 with caveat: kvcv results bounded by server crash
on 2/3 evaluation seeds. The improvement over kvcached-only is real (valve
breaks admission starvation) but needs `PYTORCH_CUDA_ALLOC_CONF=
expandable_segments:True` or memory reservation to prevent torch OOM.

### Port collision fix

`run_pd.sh` MASTER_PORT picker now rejects TIME_WAIT ports (checks `ss -tn
state time-wait`). Queue retry increased 2 → 3 attempts with 20s wait +
cleanup between. Eval queue adds 20s pre-cleanup sleep per run. Still hit
1 STARTUP_FAILED per run on attempt 1 (port lingers ~15s after sglang exits),
but attempt 2 always succeeds.

### Instance state
Running: `i-07177935ebf8b3239` in us-east-1d. Shutdown 2026-12-11 01:20 UTC.
GPUs idle. No processes.

## 2026-12-09 — Session 12: Headroom guard for torch OOM

### OOM root cause confirmed (from box logs)

All three OOM'd runs crashed in a Qwen2 MLP forward pass on decode GPU 0
during a decode step (not prefill). The process running the forward pass had
Relief fire in the same process seconds earlier.

**Seed 0** (885/1508): model_1 (Qwen2.5-1.5B) OOM in SiLU activation
(`activation.py:49`, `torch.empty`). 70 MiB requested, 57 MiB free. 4
processes on GPU 0 totaling ~22 GiB. 517 relief events across all 4 models.
In the last 8 seconds before OOM, all 4 models fired relief ~1/second,
each calling `torch.cuda.empty_cache()`. Free memory oscillated 0.41–1.21 GB.
model_1's last relief at 17:53:41.645 left free=0.41 GB; OOM followed within
seconds during the next forward pass.

**Seed 2** (653/1508): OOM in MLP down_proj (`linear.py:1143`, `F.linear`).
12 MiB requested, 1.31 MiB free. 224 relief events. Same oscillation pattern.

**4× seed 3** (956/3016): **also OOM'd** on decode GPU 0.
(`linear.py:380`, `F.linear` in gate_up_proj). 140 MiB requested, 75.25 MiB
free. 284 relief events. Status DEGRADED. The 2× full-scale seed 3 and
4× half-scale seed 3 (B-r4-s3) did NOT OOM.

**Yes, the OOM is caused by our valve's empty_cache().** Without the valve,
Relief never fires and torch's activation cache stays reserved. The valve's
evict+trim path is fine (it frees kvcached's own pages). The problem is
specifically empty_cache() handing activation memory to kvcached's preallocator.
All 4 models on a decode GPU independently poll Relief and independently call
empty_cache(), draining free memory in bursts.

### Fix: PRISM_VALVE_HEADROOM_GB (v2)

New flag, default unset (0) = byte-identical behavior. Three guard layers:

1. **kvcached v0 available_size()** (`patches.py:443`, page_size=1 path):
   returns `min(allocator_free, (physical_free − headroom) / bytes_per_token)`,
   floored at 0. PrefillAdder and decode-reserve checks now stop admitting
   work that would eat activation headroom. Uses `torch.cuda.mem_get_info`
   and `kvcached_allocator.block_mem_size`.

2. **Relief.relieve()**: when HEADROOM_GB > 0, never calls
   `torch.cuda.empty_cache()`. Above headroom: enough free, no need. Below
   headroom: freeing activation cache is worse (kvcached preallocator maps it).
   Evict+trim still run. Logged with `(empty_cache skipped, headroom guard)`.

3. **wait_for_alloc()**: skips `pool.alloc()` when free < headroom, waits for
   more memory via the relief loop.

**Safety**: with HEADROOM_GB unset or 0, all three paths are no-ops.
`os.environ.get("PRISM_VALVE_HEADROOM_GB", "0")` checked at import (mem_valve)
and per-call (patches.py). Phase 2 and ours arm unchanged.

### Test plan (queue_headroom_eval.sh, prepared but not launched)

Step 1: seed 3 smoke at **4× full scale** with headroom=1.5 GB (the tuning
seed OOM'd at 4×). Pass = no torch OOM (completion may be low at 4×).
Step 2: if smoke passes, seeds 0-2 at 2× full scale with headroom=1.5 GB.

Queue uses same kvcv config as Session 11 eval (10 GiB decode cap,
PRISM_VALVE=1, PRISM_VALVE_ON_STARVE=1, PRISM_VALVE_FACTOR=4) plus
PRISM_VALVE_HEADROOM_GB=1.5.

### Phase 2 extras launch

Launched 18:56:37 UTC Dec 9 via `systemd-run --unit=phase2-extras`
(OOMScoreAdjust=-1000). Supervisor invocation 63a5ca312.

Queue order: (1) ablations (store-off, sync-save, prefetch-off; lc60 2x
seeds 0-1; 6 solo runs), (2) multi-turn baselines + 16 paired slots,
(3) burst/return baselines + 16 paired slots.

Workloads generated on box: `workloads_multi/` (ShareGPT base, 4 seeds),
`workloads_burst/` (alternating-burst, 4 seeds). Definitions per PLAN.md §4.

10-min check: first ablation 78%, 1212 HTTP 200s. Healthy.
Shutdown extended to Fri 2026-12-11 18:46 UTC.
ETA: ~04:30 UTC Dec 10.

### Headroom v3: guard moved to memory_pool.py

**Previous patches.py change was dead code.** The box uses `--use-kvcached-v0`
which routes through the fork's `memory_pool.py:406` → `slab_allocator.py`
(editable install at `/home/ubuntu/prism-exp/kvcached-prism/`). The kvcache
submodule's `patches.py` is never loaded.

**Deployment path**: `patch_kvstore.py` #21 patches the fork's memory_pool.py
directly. The v0 `available_size()` path now calls
`self._physical_free_size(headroom_gb)` as a cap when `PRISM_VALVE_HEADROOM_GB`
is set. `_physical_free_size(reserve_gb)` already exists in memory_pool.py and
handles the bytes→tokens conversion correctly (accounts for `layer_num`, K+V,
`block_mem_size`, `PAGE_SIZE`). Flag unset = original `return kv_allocator.available_size()`.

**bytes_per_token for 1.5B**: `cell_size = 28672 bytes` (from server log).
This equals `2 kv_heads × 128 head_dim × 2 bytes × 28 layers × 2 (K+V)`.
`block_mem_size = 1 × cell_size = 28672`. Pool: 10 GB / 28672 = 365,123 tokens.
For 0.5B: `cell_size = 12288 = 2 × 64 × 2 × 24 × 2`.

**trim() works without empty_cache()**: slab_allocator has `trim()` at line 645
(delegates to `page_allocator.trim()`). Relief evict → free → trim unmaps
kvcached pages, returning physical memory. Relief now logs intermediate free
memory: `free {before} -> {after_trim} (trim) -> {after} GB`.

**kvcache submodule reverted** to pinned commit `04ccd1d`.

### Night 3 chain (chain_night3.sh, v2)

Restarted 21:06:45 UTC Dec 9 as `systemd-run --unit=chain-night3`
(OOMScoreAdjust=-1000). Invocation abdf0acd725e4feaab5c071a3ea2daef.
Runs from `~/cs243/prism_repro/kvstore` (the tree Phase 2/3/extras used).

**v1 bugs fixed:**
- Block b had `PD_SHARING=kvcached` — wrong (Phase 3 ours used `PD_SHARING=prism`
  with `cfg_decode=prism.json`, not elastic). Fixed to match pd-ours-r2-s0 run.txt.
- Block c had `elastic_decode_10g.json` (10 GiB) — wrong (Phase 3 kvcached used
  `elastic_decode.json`, 14 GiB). Fixed. Only intended diff: `+PRISM_REQUEUE=1`.
- KVD pointed to `~/prism_repro/` — wrong (Phase 2/extras used `~/cs243/prism_repro/`).

**Dry-run verified env diffs against original run.txt files:**

| Block | Reference run | Intended diff only |
|---|---|---|
| a | Phase 2 lc60-ours-r2-s0 | solo (not paired), different OUT |
| b | Phase 3 pd-ours-r2-s0 | 600s per-request timeout (benchmark.py), new name |
| c | Phase 3 pd-kvcached-r2-s0 | +PRISM_REQUEUE=1 |
| d | kvcv eval pd-kvcv-r2-s1 | +PRISM_VALVE_HEADROOM_GB=1.5 |

Queue blocks after phase2-extras completes:

a. **Ours-solo ablation ref**: lc60 2× seeds 0-1 (run_ref.sh prism, solo)
b. **Ours PD re-runs**: pd-ours-timeout r2-s0, r4-s2 (PD_SHARING=prism, 600s timeout)
c. **kvcached+requeue**: 2×/4× seeds 0-2 (elastic_decode.json 14 GiB, +PRISM_REQUEUE=1)
d. **Headroom smokes + eval**: 2× s3 (≥90%) + 4× s3 (no OOM) → kvcv+hr 2× s0-2

### Chain v3 fixes (03:49 UTC Dec 10)

- `set -eu` → `set -u`: STARTUP_FAILED no longer kills chain (set -e removed)
- Blocks a,b now run unconditionally (ablations + multi-turn completed;
  only burst/return failed in phase2-extras)
- Wait target changed from phase2-extras to burst-eval
- kvcached+requeue r2-s0/s1 from v2: DEGRADED 940/1508 each (same stall,
  confirms admission starvation not worker crash)
- Chain relaunched, waiting for burst-eval (~4 pairs × 15 min = 1 hr)

### Burst/return workload notes

- Uses `PRISM_ARRIVALS` env var (list format), not `PRISM_PROMPTS` (dict).
  Original queue_phase2_extras.sh used PRISM_PROMPTS → TypeError crash.
- SLO baselines: `base_short.json` (same models, same output length range
  16-64 tokens). No separate solo burst baselines.
- Run at 1× only. PRISM_ARRIVALS bypasses --replication, and arrival times
  are baked into the workload JSON.
- burst-eval launched 03:44 UTC Dec 10 (4 paired slots).

## 2026-12-10 — Session 13: Phase 3 extra seeds + Night 4 prep

### Phase 3 extra seeds (running)

Launched 14:05 UTC as `phase3-extra-seeds.service`. Seeds 3-5 for ours +
spart at 4x (6 runs) then 2x (6 runs), then kvcached (6 runs).

First result: ours 4x s3 = 0.246 both-SLO (Phase 3 range: 0.21-0.43). Normal.

ETA: 4x block ~2.5 hr (done ~16:30), 2x ~1.5 hr (done ~18:00), kvcached
~2.5 hr (done ~20:30 UTC).

### Night 4 queue (prepared, not launched)

`queue_night4.sh` waits for `phase3-extra-seeds` to finish, then:
- Block a: PD+kvcached (original) 2x/4x seeds 3-5 (~2.5 hr)
- Block b: Phase 2 paired sa+lc60 2x/3x seeds 4-5 (~2 hr)
- Block c: Phase 3 6x ours+spart seeds 0-2, deadline Fri 10:00 UTC (~2.6 hr)

Dry-run verified: only diff from originals is seed/load/name.
Short-answer seeds 4-5 generated. lc60 seeds 4-5 generated.

Launch command:
```
sudo systemd-run --unit=night4-queue --uid=ubuntu -p OOMScoreAdjust=-1000 \
  -p Restart=no bash ~/cs243/experiments/supervisor.sh \
  ~/cs243/prism_repro/kvstore/queue_night4.sh ~/cs243/prism_repro/kvstore
```

### Night 4 queue (v3, prepared, not launched)

Blocks b-f (block a removed earlier):
- **b**: Phase 2 paired sa+lc60, 2x/3x, seeds 4-5 (8 slots, ~2 hr)
- **c**: Phase 3 6x ours+spart, seeds 0-2 (6 runs, ~2.6 hr)
- **d**: Retries — scan pd_phase3_extra + night4_results for STARTUP_FAILED /
  HUNG / OOM / BENCH_FAILED (not rc=124). PD runs re-run in-place. Phase 2
  pairs (sa-*, lc60-*) re-run as paired slots. Skip kvcached
  STALLED/DEGRADED. (~0-1 hr)
- **e**: kvcv + headroom 0.5 GB. Smoke 2x s3 (pass = ≥1357 + 0 OOM), smoke
  4x s3 (informational), then eval 2x s0-2 if smoke passes. (~2.1 hr)
- **f**: Seeds 6-7 ours+spart 4x. Workloads pre-generated (147/144 MB,
  same as s3 148 MB). On-the-fly fallback still in script. (~1.7 hr)

All blocks skip if deadline (Fri 10:00 UTC) approached.
ETA from ~20:30 start: done ~05:20 Fri, 4.7 hr margin.

Launch command (unchanged):
```
sudo systemd-run --unit=night4-queue --uid=ubuntu -p OOMScoreAdjust=-1000 \
  -p Restart=no bash ~/cs243/experiments/supervisor.sh \
  ~/cs243/prism_repro/kvstore/queue_night4.sh ~/cs243/prism_repro/kvstore
```

### Night 4 launched

Launched 16:55:12 UTC Dec 10 as `night4-queue.service` (invocation d1eef347).
Confirmed: active, waiting for phase3-extra-seeds (which is running spart 2x s3).

### Night 4 block e results

**Smoke 1 (2x s3)**: OK. 1508/1508 completed, 0 torch OOM. **Passes.**

**Smoke 2 (4x s3)**: OOM at 1923/3016. Status `OOM` from systemd scope
kill (host memory), **not** torch `OutOfMemoryError` (grep found 0). The
queue's `oom=0` check saw no torch OOM but the status string started with
`OOM`, so `_sm2_pass` was set to 0. Queue bug: gated eval on BOTH smokes
passing instead of smoke 1 only.

**Fix**: follow-on queue (`queue_followon.sh`) runs kvcv+hr05 2x seeds 0-2
directly, bypassing the smoke gate. Launched as `followon-queue.service`,
waiting for night4-queue.

### lc60-prismfix-r3-s5 failure

858/2262 failed with aiohttp `ServerDisconnectedError` — server crash, not
600s timeout. Added re-run of lc60 3x s5 pair to follow-on queue.

### Follow-on queue (launched 02:36 UTC Dec 11)

`followon-queue.service` (invocation 80c76bf1). Waits for night4-queue.
1. kvcv+hr05 2x seeds 0-2 (3 PD runs × ~25 min = ~1.3 hr)
2. lc60 3x s5 paired re-run (~20 min)
Deadline: Fri 10:00 UTC. ETA: night4 ~03:40, followon ~05:30 Fri.

### Instance state
Running: `i-07177935ebf8b3239` in us-east-1d. Shutdown 2026-12-11 18:46 UTC.
night4-queue active (block f). followon-queue active (waiting).
