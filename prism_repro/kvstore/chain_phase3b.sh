#!/usr/bin/env bash
# Chain Phase 3b after Phase 2 completes.
#
# Waits for the Phase 2 systemd unit (queue-supervisor-p2) to become inactive
# and verifies completion (ALL_DONE in queue.log). Then patches the fork with
# the updated kv_store.py, runs preflight checks, and launches Phase 3b
# through the supervisor with per-run scopes.
#
# Start as a systemd unit:
#   sudo systemd-run --unit=chain-p3b --uid=ubuntu -p OOMScoreAdjust=-1000 \
#     -p Restart=no bash /path/to/chain_phase3b.sh [KVD_DIR]
#
# Env:
#   PHASE2_OUT   Phase 2 output dir (default: ~/phase2_results)
#   OUT          Phase 3b output dir (default: ~/pd_phase3b)
#   DRY_RUN=1    Print what would happen without doing it
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
KVD=${1:-$HERE}
PHASE2_OUT=${PHASE2_OUT:-$HOME/phase2_results}
PHASE2_QUEUE_LOG="$PHASE2_OUT/queue.log"
export OUT=${OUT:-$HOME/pd_phase3b}
DRY_RUN=${DRY_RUN:-0}
POLL_INTERVAL=60

LOGFILE="$HOME/chain_phase3b.log"
mkdir -p "$OUT"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] CHAIN: $*" | tee -a "$LOGFILE"; }
abort() { log "ABORT: $*"; exit 1; }

log "started (pid=$$, phase2_queue_log=$PHASE2_QUEUE_LOG, out=$OUT, dry_run=$DRY_RUN)"

# ---- Step 1: Wait for Phase 2 to finish ----
log "waiting for queue-supervisor-p2 to become inactive..."
while true; do
  unit_state=$(systemctl is-active queue-supervisor-p2 2>/dev/null) || unit_state="inactive"
  if [ "$unit_state" = "inactive" ] || [ "$unit_state" = "failed" ]; then
    break
  fi
  if [ "$DRY_RUN" = "1" ]; then
    log "DRY_RUN: would wait for queue-supervisor-p2 (currently $unit_state)"
    break
  fi
  sleep "$POLL_INTERVAL"
done
log "queue-supervisor-p2 state: $unit_state"

# Verify Phase 2 completed successfully
if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN: would check $PHASE2_QUEUE_LOG for ALL_DONE"
else
  if ! grep -q 'ALL_DONE' "$PHASE2_QUEUE_LOG" 2>/dev/null; then
    abort "Phase 2 did not complete (no ALL_DONE in $PHASE2_QUEUE_LOG)"
  fi
  log "Phase 2 completed (ALL_DONE found in $PHASE2_QUEUE_LOG)"
fi

# ---- Step 2: Prepare the fork ----
PRISM_DIR="$HOME/prism-exp/prism-research"
SETUP_MODEL_INFO="$HOME/prism-exp/setup/model_info.json"
MODEL_INFO_DEST="$PRISM_DIR/python/sglang/multi_model/scheduling/model_info.json"

step2() {
  local action=$1  # "check" or "run"

  # 2a. Re-run the patch (copies kv_store.py and mem_valve.py into the fork)
  log "${action}: patch_kvstore.py $PRISM_DIR"
  if [ "$action" = "run" ]; then
    python3 "$KVD/patch_kvstore.py" "$PRISM_DIR"
  fi

  # 2b. Verify model_info.json — restore if missing/mismatched, abort only if still bad
  log "${action}: verify model_info.json"
  if [ "$action" = "run" ]; then
    if [ ! -f "$SETUP_MODEL_INFO" ]; then
      abort "setup model_info.json not found at $SETUP_MODEL_INFO"
    fi
    # First check: copy if missing or mismatched
    if [ ! -f "$MODEL_INFO_DEST" ] || ! diff -q "$SETUP_MODEL_INFO" "$MODEL_INFO_DEST" >/dev/null 2>&1; then
      log "model_info.json missing or mismatched — restoring from setup copy"
      cp "$SETUP_MODEL_INFO" "$MODEL_INFO_DEST"
    fi
    # Second check: verify copy succeeded
    if ! diff -q "$SETUP_MODEL_INFO" "$MODEL_INFO_DEST" >/dev/null 2>&1; then
      abort "model_info.json still mismatches after restore from $SETUP_MODEL_INFO"
    fi
    log "model_info.json verified (matches setup copy)"
  fi

  # 2c. Check GPUs at 0 MiB
  log "${action}: check GPUs idle"
  if [ "$action" = "run" ]; then
    local busy
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    if [ "$busy" -gt 0 ]; then
      log "WARNING: $busy GPU processes still running, waiting 60s..."
      sleep 60
      busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
      if [ "$busy" -gt 0 ]; then
        abort "$busy GPU processes still running after 60s wait"
      fi
    fi
    log "GPUs idle (0 compute processes)"
  fi

  # 2d. Clean /dev/shm
  log "${action}: clean /dev/shm"
  if [ "$action" = "run" ]; then
    find /dev/shm -maxdepth 1 -name 'cuda.shm.*' -user "$(id -un)" -delete 2>/dev/null || true
    find /dev/shm -maxdepth 1 -name 'sem.mp-*' -user "$(id -un)" -delete 2>/dev/null || true
    find /dev/shm -maxdepth 1 -name 'prism_valve*' -user "$(id -un)" -delete 2>/dev/null || true
    find /dev/shm -maxdepth 1 -name 'prism_actlock*' -user "$(id -un)" -delete 2>/dev/null || true
    log "/dev/shm cleaned"
  fi

  # 2e. Preflight
  local REF="$KVD/../ref"
  local C="$REF/configs"
  local W="${WL_DIR:-$KVD/workloads_60}"
  log "${action}: preflight check"
  if [ "$action" = "run" ]; then
    source "$KVD/../common/preflight.sh"
    preflight_check "$KVD/run_pd.sh" "$C/elastic.json" "$C/elastic_decode.json" \
                    "$W/prompts_s0.json" "$W/prompts_s1.json" "$W/prompts_s2.json"
    log "preflight passed"
  fi
}

if [ "$DRY_RUN" = "1" ]; then
  step2 "check"
  log "DRY_RUN: would retry BENCH_FAILED lc60-*-r1-s* pairs from Phase 2"
  for _seed in 0 1 2 3; do
    for _arm in prismfix ours; do
      _d="$PHASE2_OUT/lc60-${_arm}-r1-s${_seed}"
      [ -f "$_d/status.txt" ] && {
        _st=$(cat "$_d/status.txt")
        case "$_st" in BENCH_FAILED*) log "DRY_RUN: would retry lc60-${_arm}-r1-s${_seed} ($_st)" ;; esac
      }
    done
  done
  log "DRY_RUN: would launch Phase 3b queue"
  log "DRY_RUN: done — exiting without changes"
  exit 0
fi

step2 "run"

# ---- Step 2.5: Retry failed Phase 2 1x pairs ----
# The first 1x runs hit a model_8 tail hang with the old 6-hour benchmark
# timeout. The fix (600 s per-request timeout) is now in benchmark.py.
# Re-run any lc60-*-r1-s* pair whose status is BENCH_FAILED.
log "checking for Phase 2 1x retries..."
_RETRY_COUNT=0
_REF="$KVD/../ref"
_C="$_REF/configs"
_W="${WL_DIR:-$KVD/workloads_60}"
_P2="$PHASE2_OUT"

# Source the Phase 2 env vars and run_paired function
_PRISMFIX_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
_OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"
export RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096

_cleanup_between() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  sleep 5
}

_retry_paired() {
  local seed=$1
  local slo_base="$_P2/base_long.json"
  local name_pf="lc60-prismfix-r1-s${seed}"
  local name_ours="lc60-ours-r1-s${seed}"
  local prompts="$_W/prompts_s${seed}.json"
  _cleanup_between
  log "RETRY $name_pf || $name_ours"
  local gpus_a gpus_b
  if [ $((seed % 2)) -eq 0 ]; then gpus_a=0,1; gpus_b=2,3; else gpus_a=2,3; gpus_b=0,1; fi
  mkdir -p "$_P2/$name_pf" "$_P2/$name_ours"
  env $_PRISMFIX_ENV PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$_P2" \
    bash "$_REF/run_ref.sh" prism "$name_pf" "$gpus_a" "$_C/prism.json" 1 \
    > "$_P2/$name_pf/run_output.log" 2>&1 &
  local pid_pf=$!
  env $_OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$_P2/$name_ours" PRISM_STEP_LOG_RUN="$name_ours" \
    PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$_P2" \
    bash "$_REF/run_ref.sh" prism "$name_ours" "$gpus_b" "$_C/prism.json" 1 \
    > "$_P2/$name_ours/run_output.log" 2>&1 &
  local pid_ours=$!
  wait $pid_pf 2>/dev/null || true
  wait $pid_ours 2>/dev/null || true
  log "RETRY DONE $name_pf status=$(cat "$_P2/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "RETRY DONE $name_ours status=$(cat "$_P2/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN)"
}

for _seed in 0 1 2 3; do
  _any_failed=0
  for _arm in prismfix ours; do
    _d="$_P2/lc60-${_arm}-r1-s${_seed}"
    if [ -f "$_d/status.txt" ]; then
      _st=$(cat "$_d/status.txt")
      case "$_st" in
        BENCH_FAILED*)
          log "clearing $_d status ($_st) for retry"
          rm -f "$_d/status.txt"
          _any_failed=1
          ;;
      esac
    fi
  done
  if [ "$_any_failed" = "1" ]; then
    _retry_paired "$_seed"
    _RETRY_COUNT=$((_RETRY_COUNT + 1))
  fi
done
log "Phase 2 1x retries done ($_RETRY_COUNT pairs retried)"
_cleanup_between

# ---- Step 3: Launch Phase 3b ----
log "launching Phase 3b queue"

# Run queue_dylan_phase3b.sh directly (the chain IS the supervisor — systemd
# restarts are off, and the queue has its own retry-on-STARTUP_FAILED logic).
export OUT
bash "$KVD/queue_dylan_phase3b.sh" "$KVD" >> "$LOGFILE" 2>&1
RC=$?
log "queue exited with rc=$RC"
if grep -q 'ALL_DONE' "$OUT/queue.log" 2>/dev/null; then
  log "Phase 3b completed successfully"
else
  log "Phase 3b did NOT complete (no ALL_DONE)"
fi
exit $RC
