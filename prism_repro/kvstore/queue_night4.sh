#!/usr/bin/env bash
# Night 4 queue. Waits for phase3-extra-seeds to finish, then runs:
#   a. PD+kvcached (original Phase 3 config, no requeue), 2x/4x, seeds 3-5
#   b. Phase 2 paired prismfix || ours, sa + lc60, 2x/3x, seeds 4-5
#   c. Phase 3 at 6x: PD+ours and PD+S-Partition, seeds 0-2 (skip if >Fri 10:00 UTC)
#
# Robust: set -u not set -e, failed runs logged and skipped.
#   queue_night4.sh KVD_DIR
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=${WL_DIR:-$KVD/workloads_60}
W_SHORT=${WL_SHORT_DIR:-$KVD/workloads_short}

WAIT_UNIT=${WAIT_UNIT:-phase3-extra-seeds}
export OUT=${OUT:-$HOME/night4_results}
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }

for _sig in HUP INT QUIT TERM USR1 USR2 PIPE ALRM; do
  trap "log 'SIGNAL: received SIG$_sig (pid=$$)'; exit 128" "$_sig"
done
trap "log 'EXIT: queue exiting (pid=$$, code=\$?)'" EXIT

log "night4 queue start (waiting for $WAIT_UNIT)"

# Wait for prior queue
while true; do
  _st=$(systemctl is-active "$WAIT_UNIT" 2>/dev/null) || _st="inactive"
  [ "$_st" = "inactive" ] || [ "$_st" = "failed" ] && break
  sleep 60
done
log "$WAIT_UNIT state: $_st"

# Patch and prepare
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research" || { log "FATAL: patch failed"; exit 1; }
# model_info.json
_mi_src="$HOME/prism-exp/setup/model_info.json"
_mi_dst="$HOME/prism-exp/prism-research/python/sglang/multi_model/scheduling/model_info.json"
[ -f "$_mi_src" ] && { diff -q "$_mi_src" "$_mi_dst" >/dev/null 2>&1 || cp "$_mi_src" "$_mi_dst"; }

export RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 PRISM_STEP_LOG=1
export PD_SEG_GB=${PD_SEG_GB:-2}

cleanup_all() {
  pkill -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  pkill -f 'redis-server.*--port' 2>/dev/null || true
  pkill -f 'pd_proxy.py' 2>/dev/null || true
  sleep 3
  pkill -9 -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -9 -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  find /dev/shm -maxdepth 1 \( -name 'cuda.shm.*' -o -name 'sem.mp-*' \) -user "$(id -un)" -delete 2>/dev/null || true
  for i in $(seq 1 12); do
    local busy
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    [ "$busy" -eq 0 ] && break
    sleep 5
  done
}

# Baselines
for src in ~/pd_phase3/base_long.json ~/phase2_results/base_long.json; do
  [ -s "$src" ] && { cp "$src" "$OUT/base_long.json"; break; }
done
for src in ~/phase2_results/base_short.json ~/phase2_extras/base_short.json; do
  [ -s "$src" ] && { cp "$src" "$OUT/base_short.json"; break; }
done
[ -s "$OUT/base_long.json" ] || { log "FATAL: NO_BASE_LONG"; exit 1; }
[ -s "$OUT/base_short.json" ] || { log "FATAL: NO_BASE_SHORT"; exit 1; }

# PD run with 3-attempt retry
run_pd() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name"; return; }
  cleanup_all; sleep 20
  log "START $name"
  mkdir -p "$OUT/$name"
  export PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3
  local attempt
  for attempt in 1 2 3; do
    env $sharing_env \
      PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
      PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
      OUT="$OUT" RUN_WATCHDOG=3000 PRISM_SLO_BASE="$OUT/base_long.json" \
      bash "$KVD/run_pd.sh" "$name" "$rep" > "$OUT/$name/run_output.log" 2>&1 || true
    local st; st=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$attempt" -lt 3 ]; then
      log "RETRY $name (STARTUP_FAILED attempt $attempt)"
      rm -f "$OUT/$name/status.txt"; cleanup_all; sleep 20; continue
    fi
    break
  done
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN) wall=$(($(date +%s) - SECONDS))s"
}

# Paired Phase 2 run with 3-attempt retry
run_paired() {
  local wl=$1 slo_base=$2 wl_dir=$3 rep=$4 seed=$5
  local name_pf="${wl}-prismfix-r${rep}-s${seed}"
  local name_ours="${wl}-ours-r${rep}-s${seed}"
  local prompts="$wl_dir/prompts_s${seed}.json"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name_pf + $name_ours"; return; }
  cleanup_all; sleep 10
  log "START $name_pf || $name_ours"
  local gpus_a gpus_b
  if [ $((seed % 2)) -eq 0 ]; then gpus_a=0,1; gpus_b=2,3; else gpus_a=2,3; gpus_b=0,1; fi
  mkdir -p "$OUT/$name_pf" "$OUT/$name_ours"

  local PRISMFIX_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
  local OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"

  local _attempt
  for _attempt in 1 2 3; do
    env $PRISMFIX_ENV PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_pf" "$gpus_a" "$C/prism.json" "$rep" \
      > "$OUT/$name_pf/run_output.log" 2>&1 &
    local pid_pf=$!
    env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$name_ours" PRISM_STEP_LOG_RUN="$name_ours" \
      PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_ours" "$gpus_b" "$C/prism.json" "$rep" \
      > "$OUT/$name_ours/run_output.log" 2>&1 &
    local pid_ours=$!
    wait $pid_pf 2>/dev/null || true
    wait $pid_ours 2>/dev/null || true
    local st_pf; st_pf=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)
    local st_ours; st_ours=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN)
    if { [ "$st_pf" = "STARTUP_FAILED" ] || [ "$st_ours" = "STARTUP_FAILED" ]; } && [ "$_attempt" -lt 3 ]; then
      log "RETRY pair (pf=$st_pf ours=$st_ours, attempt $_attempt)"
      [ "$st_pf" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_pf/status.txt"
      [ "$st_ours" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_ours/status.txt"
      cleanup_all; sleep 20; continue
    fi
    break
  done
  log "END $name_pf status=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "END $name_ours status=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN)"
}

# Arm env vars (from Phase 3 run.txt)
KVCACHED_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode.json"
OURS_PD_ENV="PD_SHARING=prism PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1"
SPART_PD_ENV="PD_SHARING=spart PD_CFG_DECODE=$C/static_decode.json"

# ==== Block a: PD+kvcached, 2x/4x, seeds 3-5 ====
log "BLOCK_A: PD+kvcached (original) 2x/4x seeds 3-5"
for rep in 4 2; do
  for seed in 3 4 5; do
    run_pd kvcached "$KVCACHED_ENV" "$rep" "$seed"
  done
done
log "BLOCK_A_DONE"

# ==== Block b: Phase 2 paired, sa + lc60, 2x/3x, seeds 4-5 ====
log "BLOCK_B: Phase 2 paired sa + lc60, 2x/3x, seeds 4-5"
for rep in 2 3; do
  for seed in 4 5; do
    run_paired sa "$OUT/base_short.json" "$W_SHORT" "$rep" "$seed"
    run_paired lc60 "$OUT/base_long.json" "$W" "$rep" "$seed"
  done
done
log "BLOCK_B_DONE"

# ==== Block c: Phase 3 at 6x, ours + spart, seeds 0-2 ====
# Skip any run that can't finish by Fri 10:00 UTC (each ~26 min)
DEADLINE=1797386400  # Fri Dec 11 10:00:00 UTC 2026
log "BLOCK_C: Phase 3 6x ours + spart seeds 0-2 (deadline Fri 10:00 UTC)"
for seed in 0 1 2; do
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP 6x s$seed (deadline)"; continue; }
  run_pd ours  "$OURS_PD_ENV"  6 "$seed"
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP 6x spart s$seed (deadline)"; continue; }
  run_pd spart "$SPART_PD_ENV" 6 "$seed"
done
log "BLOCK_C_DONE"

log "ALL_DONE"
