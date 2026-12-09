#!/usr/bin/env bash
# Night 3 chain: wait for phase2-extras, rsync, re-patch, run 4 blocks.
#
# Start as a systemd unit:
#   sudo systemd-run --unit=chain-night3 --uid=ubuntu -p OOMScoreAdjust=-1000 \
#     -p Restart=no bash /home/ubuntu/prism_repro/kvstore/chain_night3.sh
#
# Env:
#   P2X_UNIT        systemd unit to wait for (default: phase2-extras)
#   P2X_OUT         phase2-extras output dir (default: ~/phase2_extras)
#   OUT             output dir (default: ~/night3_results)
#   DRY_RUN=1       print what would happen
#   LOCAL_REPO      local repo path for rsync (default: not set, skip rsync)
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
KVD=${1:-$HERE}
P2X_UNIT=${P2X_UNIT:-phase2-extras}
P2X_OUT=${P2X_OUT:-$HOME/phase2_extras}
export OUT=${OUT:-$HOME/night3_results}
DRY_RUN=${DRY_RUN:-0}
POLL_INTERVAL=60
LOCAL_REPO=${LOCAL_REPO:-}

LOGFILE="$HOME/chain_night3.log"
mkdir -p "$OUT"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] CHAIN: $*" | tee -a "$LOGFILE"; }
abort() { log "ABORT: $*"; exit 1; }

log "started (pid=$$, p2x_unit=$P2X_UNIT, p2x_out=$P2X_OUT, out=$OUT, dry_run=$DRY_RUN)"

# ---- Step 0: Wait for phase2-extras ----
log "waiting for $P2X_UNIT to become inactive..."
while true; do
  unit_state=$(systemctl is-active "$P2X_UNIT" 2>/dev/null) || unit_state="inactive"
  if [ "$unit_state" = "inactive" ] || [ "$unit_state" = "failed" ]; then
    break
  fi
  if [ "$DRY_RUN" = "1" ]; then
    log "DRY_RUN: would wait for $P2X_UNIT (currently $unit_state)"
    break
  fi
  sleep "$POLL_INTERVAL"
done
log "$P2X_UNIT state: $unit_state"

p2x_ok=1
if ! grep -q 'ALL_DONE' "$P2X_OUT/queue.log" 2>/dev/null; then
  log "WARNING: $P2X_UNIT did not reach ALL_DONE — skipping to block c"
  p2x_ok=0
fi

# ---- Step 1: Prepare ----
PRISM_DIR="$HOME/prism-exp/prism-research"
SETUP_MODEL_INFO="$HOME/prism-exp/setup/model_info.json"
MODEL_INFO_DEST="$PRISM_DIR/python/sglang/multi_model/scheduling/model_info.json"
REF="$KVD/../ref"
C="$REF/configs"
R="$REF/run_ref.sh"
W=${WL_DIR:-$KVD/workloads_60}

prepare() {
  local action=$1

  # 1a. rsync code from local
  if [ -n "$LOCAL_REPO" ]; then
    log "${action}: rsync from $LOCAL_REPO"
    if [ "$action" = "run" ]; then
      rsync -a --exclude '.git/' --exclude '__pycache__/' --exclude 'workloads*/' \
        --exclude 'configs/' --exclude '*.jsonl' --exclude 'results/' \
        "$LOCAL_REPO/" "$HOME/prism_repro/" 2>&1 | tail -3
    fi
  fi

  # 1b. Re-patch fork
  log "${action}: patch_kvstore.py"
  if [ "$action" = "run" ]; then
    python3 "$KVD/patch_kvstore.py" "$PRISM_DIR"
  fi

  # 1c. model_info.json
  log "${action}: verify model_info.json"
  if [ "$action" = "run" ]; then
    [ -f "$SETUP_MODEL_INFO" ] || abort "setup model_info.json not found"
    if [ ! -f "$MODEL_INFO_DEST" ] || ! diff -q "$SETUP_MODEL_INFO" "$MODEL_INFO_DEST" >/dev/null 2>&1; then
      cp "$SETUP_MODEL_INFO" "$MODEL_INFO_DEST"
      log "model_info.json restored from setup copy"
    fi
    diff -q "$SETUP_MODEL_INFO" "$MODEL_INFO_DEST" >/dev/null 2>&1 || abort "model_info.json still bad"
    log "model_info.json OK"
  fi

  # 1d. GPUs idle
  log "${action}: check GPUs"
  if [ "$action" = "run" ]; then
    for _try in 1 2 3 4; do
      local busy
      busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
      [ "$busy" -eq 0 ] && break
      log "WARNING: $busy GPU processes, waiting 30s..."
      sleep 30
    done
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    [ "$busy" -gt 0 ] && abort "$busy GPU processes still running"
    log "GPUs idle"
  fi

  # 1e. /dev/shm
  log "${action}: clean /dev/shm"
  if [ "$action" = "run" ]; then
    find /dev/shm -maxdepth 1 \( -name 'cuda.shm.*' -o -name 'sem.mp-*' \
      -o -name 'prism_valve*' -o -name 'prism_actlock*' \) -user "$(id -un)" -delete 2>/dev/null || true
    log "/dev/shm cleaned"
  fi

  # 1f. Preflight
  log "${action}: preflight"
  if [ "$action" = "run" ]; then
    source "$KVD/../common/preflight.sh"
    preflight_check "$KVD/run_pd.sh" "$R" "$C/elastic.json" "$C/elastic_decode_10g.json" \
      "$C/prism.json" "$W/prompts_s0.json" "$W/prompts_s1.json" "$W/prompts_s2.json" "$W/prompts_s3.json"
    log "preflight passed"
  fi
}

rm -f "$HOME/STOP_QUEUE"
export RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
export PRISM_STEP_LOG=1

OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"
KVCV_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode_10g.json PRISM_VALVE=1 PRISM_VALVE_ON_STARVE=1 PRISM_VALVE_FACTOR=4 PRISM_VALVE_HEADROOM_GB=1.5"
KVCACHED_REQUEUE_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode_10g.json PRISM_REQUEUE=1"
export PD_SEG_GB=${PD_SEG_GB:-2}

cleanup_all() {
  pkill -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  pkill -f 'redis-server.*--port' 2>/dev/null || true
  pkill -f 'pd_proxy.py' 2>/dev/null || true
  sleep 3
  pkill -9 -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -9 -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  local _ancestors=" " _p=$$
  while [ "$_p" -gt 1 ]; do
    _ancestors+="$_p "
    _p=$(awk '{print $4}' /proc/$_p/stat 2>/dev/null || echo 1)
  done
  for p in 29500 29502 30000 31000 31200; do
    local pids
    pids=$(lsof -ti "tcp:$p" -sTCP:LISTEN 2>/dev/null) || true
    for pid in $pids; do
      [[ "$_ancestors" == *" $pid "* ]] && continue
      kill -KILL "$pid" 2>/dev/null || true
    done
  done
  find /dev/shm -maxdepth 1 -name 'cuda.shm.*' -user "$(id -un)" -delete 2>/dev/null || true
  find /dev/shm -maxdepth 1 -name 'sem.mp-*' -user "$(id -un)" -delete 2>/dev/null || true
  for i in $(seq 1 12); do
    local busy
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    [ "$busy" -eq 0 ] && break
    sleep 5
  done
}

# PD run (kvcached arms): run_pd.sh with retry
run_pd_one() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name"; return; }
  cleanup_all
  sleep 20
  local t_start=$(date +%s)
  log "START $name"
  mkdir -p "$OUT/$name"
  export PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3
  local attempt
  for attempt in 1 2 3; do
    env $sharing_env \
        PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
        PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
        OUT="$OUT" RUN_WATCHDOG=3000 \
        bash "$KVD/run_pd.sh" "$name" "$rep" > "$OUT/$name/run_output.log" 2>&1
    local st; st=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$attempt" -lt 3 ]; then
      log "RETRY $name (STARTUP_FAILED attempt $attempt)"
      rm -f "$OUT/$name/status.txt"
      cleanup_all
      sleep 20
      continue
    fi
    break
  done
  local elapsed=$(( $(date +%s) - t_start ))
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

# Prism-mode solo run (ours arm)
run_solo() {
  local label=$1 extra_env=$2 rep=$3 seed=$4
  local name="${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name"; return; }
  cleanup_all
  sleep 10
  local t_start=$(date +%s)
  log "START $name"
  mkdir -p "$OUT/$name"

  local gpus
  if [ $((seed % 2)) -eq 0 ]; then gpus=0,1; else gpus=2,3; fi

  local slo_base
  for src in "$OUT/base_long.json" ~/phase2_extras/base_long.json ~/phase2_results/base_long.json ~/pd_phase3/base_long.json; do
    [ -s "$src" ] && { slo_base="$src"; break; }
  done
  [ -z "${slo_base:-}" ] && { log "SKIP $name (no base_long.json)"; return; }

  local attempt
  for attempt in 1 2 3; do
    env $OURS_ENV $extra_env \
      PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
      PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name" "$gpus" "$C/prism.json" "$rep" \
      > "$OUT/$name/run_output.log" 2>&1
    local st; st=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$attempt" -lt 3 ]; then
      log "RETRY $name (STARTUP_FAILED attempt $attempt)"
      rm -f "$OUT/$name/status.txt"
      cleanup_all
      sleep 20
      continue
    fi
    break
  done
  local elapsed=$(( $(date +%s) - t_start ))
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

# ---- DRY RUN ----
if [ "$DRY_RUN" = "1" ]; then
  prepare "check"
  log "DRY_RUN: p2x_ok=$p2x_ok"
  log "DRY_RUN: block a — ours-solo lc60 2x seeds 0-1 (2 runs)"
  log "DRY_RUN: block b — ours re-runs pd-ours-r2-s0, pd-ours-r4-s2 (2 runs)"
  log "DRY_RUN: block c — kvcached+requeue 2x/4x seeds 0-2 (6 runs)"
  log "DRY_RUN: block d — headroom smoke 2x s3 + 4x s3, then kvcv+hr 2x seeds 0-2 (2+3 runs)"
  log "DRY_RUN: done"
  exit 0
fi

# ---- REAL RUN ----
prepare "run"

# Copy base_long.json
for src in ~/phase2_extras/base_long.json ~/phase2_results/base_long.json ~/pd_phase3/base_long.json ~/pd_kvcv_eval/base_long.json; do
  [ -s "$src" ] && { cp "$src" "$OUT/base_long.json"; log "copied base_long.json from $src"; break; }
done
[ -s "$OUT/base_long.json" ] || abort "NO_BASE_LONG"
export PRISM_SLO_BASE=$OUT/base_long.json

log "night3 queue start"

# ==== Block a: ours-solo ablation reference ====
log "BLOCK_A: ours-solo lc60 2x seeds 0-1"
for seed in 0 1; do
  run_solo ours-solo "" 2 "$seed"
done
log "BLOCK_A_DONE"

# ==== Block b: ours PD re-runs with 600s timeout ====
# Phase 3 ours PD: kvcached sharing + PRISM_VALVE (no STARVE, no HEADROOM).
OURS_PD_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode_10g.json PRISM_VALVE=1 PRISM_VALVE_FACTOR=2"

log "BLOCK_B: pd-ours re-runs (600s timeout)"
run_pd_one ours-timeout "$OURS_PD_ENV" 2 0
run_pd_one ours-timeout "$OURS_PD_ENV" 4 2
log "BLOCK_B_DONE"

# ==== Block c: kvcached + PRISM_REQUEUE ====
log "BLOCK_C: kvcached+requeue 2x/4x seeds 0-2"
for rep in 2 4; do
  for seed in 0 1 2; do
    run_pd_one kvcached-rq "$KVCACHED_REQUEUE_ENV" "$rep" "$seed"
  done
done
log "BLOCK_C_DONE"

# ==== Block d: headroom smokes + eval ====
log "BLOCK_D: headroom smokes"

# Smoke 1: 2x seed 3 — starvation fix must still work (>= 90% completed)
run_pd_one kvcv-hr "$KVCV_ENV" 2 3
smoke1_st=$(cat "$OUT/pd-kvcv-hr-r2-s3/status.txt" 2>/dev/null || echo UNKNOWN)
smoke1_fin=$(wc -l < "$OUT/pd-kvcv-hr-r2-s3/pd_requests.jsonl" 2>/dev/null || echo 0)
log "SMOKE_2x result: status=$smoke1_st finished=$smoke1_fin/1508"
smoke1_pass=0
if [ "$smoke1_st" = "OK" ] || [ "$smoke1_st" = "DEGRADED" ]; then
  # 90% of 1508 = 1357
  [ "$smoke1_fin" -ge 1357 ] && smoke1_pass=1
fi

# Smoke 2: 4x seed 3 — no torch OOM
run_pd_one kvcv-hr "$KVCV_ENV" 4 3
smoke2_oom=$(grep -c "OutOfMemoryError" "$OUT/pd-kvcv-hr-r4-s3/decode/server_internal.log" 2>/dev/null || echo 0)
smoke2_st=$(cat "$OUT/pd-kvcv-hr-r4-s3/status.txt" 2>/dev/null || echo UNKNOWN)
log "SMOKE_4x result: status=$smoke2_st torch_oom=$smoke2_oom"
smoke2_pass=0
[ "$smoke2_oom" -eq 0 ] && [ "$smoke2_st" != "STARTUP_FAILED" ] && [ "$smoke2_st" != "UNKNOWN" ] && smoke2_pass=1

if [ "$smoke1_pass" = "1" ] && [ "$smoke2_pass" = "1" ]; then
  log "BOTH_SMOKES_PASSED. Proceeding to kvcv+hr eval seeds 0-2 at 2x."
  for seed in 0 1 2; do
    run_pd_one kvcv-hr "$KVCV_ENV" 2 "$seed"
  done
else
  log "SMOKE_FAILED (2x_pass=$smoke1_pass 4x_pass=$smoke2_pass). Skipping kvcv eval."
fi
log "BLOCK_D_DONE"

log "ALL_DONE"
