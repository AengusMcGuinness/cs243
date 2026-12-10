#!/usr/bin/env bash
# Phase 3 extra seeds: ours + spart at 2x/4x for seeds 3-5, then kvcached if time.
# Settings match Phase 3 exactly (from pd-ours-r2-s0 and pd-spart-r2-s0 run.txt).
# Order: 4x first (weakest CI), ours and spart interleaved by seed.
#
#   queue_phase3_extra_seeds.sh KVD_DIR
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
W=${WL_DIR:-$KVD/workloads_60}

source "$KVD/../common/preflight.sh"
preflight_check "$KVD/run_pd.sh" "$C/prism.json" "$C/static.json" "$C/static_decode.json" \
                "$C/elastic.json" "$C/elastic_decode.json" \
                "$W/prompts_s3.json" "$W/prompts_s4.json" "$W/prompts_s5.json"

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/pd_phase3_extra} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
export PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3
export PRISM_STEP_LOG=1
export PD_SEG_GB=${PD_SEG_GB:-2}
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }

for _sig in HUP INT QUIT TERM USR1 USR2 PIPE ALRM; do
  trap "log 'SIGNAL: received SIG$_sig (pid=$$)'; exit 128" "$_sig"
done
trap "log 'EXIT: queue exiting (pid=$$, code=\$?)'" EXIT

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

log "Phase 3 extra seeds queue start"

# Baselines (reuse Phase 3)
for src in ~/pd_phase3/base_long.json "$KVD/base_long.json" ~/phase2_results/base_long.json; do
  [ -s "$src" ] && { cp "$src" "$OUT/base_long.json"; log "copied base_long.json from $src"; break; }
done
[ -s "$OUT/base_long.json" ] || { log "FATAL: NO_BASE_LONG"; exit 1; }
export PRISM_SLO_BASE=$OUT/base_long.json

# Arm env vars (from Phase 3 run.txt)
OURS_ENV="PD_SHARING=prism PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1"
SPART_ENV="PD_SHARING=spart PD_CFG_DECODE=$C/static_decode.json"
KVCACHED_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode.json"

run_one() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name (queue stopped)"; return; }
  cleanup_all
  sleep 20
  local t_start=$(date +%s)
  log "START $name"
  mkdir -p "$OUT/$name"
  local attempt
  for attempt in 1 2 3; do
    env $sharing_env \
        PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
        PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
        OUT="$OUT" RUN_WATCHDOG=3000 \
        bash "$KVD/run_pd.sh" "$name" "$rep" > "$OUT/$name/run_output.log" 2>&1 || true
    local st; st=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$attempt" -lt 3 ]; then
      log "RETRY $name (STARTUP_FAILED attempt $attempt, waiting 20s)"
      rm -f "$OUT/$name/status.txt"
      cleanup_all
      sleep 20
      continue
    fi
    break
  done
  local elapsed=$(( $(date +%s) - t_start ))
  tail -1 "$OUT/$name/run_output.log" >> "$OUT/queue.log" 2>/dev/null
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

# ==== 4x first (weakest CI), interleaved ====
log "BLOCK_4X: ours + spart at 4x, seeds 3-5"
for seed in 3 4 5; do
  run_one ours  "$OURS_ENV"  4 "$seed"
  run_one spart "$SPART_ENV" 4 "$seed"
done
log "BLOCK_4X_DONE"

# ==== 2x ====
log "BLOCK_2X: ours + spart at 2x, seeds 3-5"
for seed in 3 4 5; do
  run_one ours  "$OURS_ENV"  2 "$seed"
  run_one spart "$SPART_ENV" 2 "$seed"
done
log "BLOCK_2X_DONE"

# ==== kvcached (original, no requeue) if time ====
log "BLOCK_KVCACHED: kvcached at 2x/4x, seeds 3-5 (if time)"
for rep in 4 2; do
  for seed in 3 4 5; do
    run_one kvcached "$KVCACHED_ENV" "$rep" "$seed"
  done
done
log "BLOCK_KVCACHED_DONE"

log "ALL_DONE"
