#!/usr/bin/env bash
# Follow-on: kvcv+headroom eval + lc60 3x s5 re-run.
# Waits for night4-queue, then runs:
#   1. kvcv + headroom 0.5 GB, 2x, seeds 0-2
#   2. lc60 3x s5 paired re-run (prismfix server crash)
# Deadline: Fri 10:00 UTC. Skip anything that can't finish.
set -u
KVD=$(readlink -f "${1:-$HOME/cs243/prism_repro/kvstore}")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=${WL_DIR:-$KVD/workloads_60}

WAIT_UNIT=${WAIT_UNIT:-night4-queue}
export OUT=${OUT:-$HOME/followon_results}
mkdir -p "$OUT"
DEADLINE=1797386400  # Fri Dec 11 10:00:00 UTC

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
trap "log 'EXIT: pid=$$ code=\$?'" EXIT

log "followon start (waiting for $WAIT_UNIT)"
while true; do
  _st=$(systemctl is-active "$WAIT_UNIT" 2>/dev/null) || _st="inactive"
  [ "$_st" = "inactive" ] || [ "$_st" = "failed" ] && break
  sleep 60
done
log "$WAIT_UNIT state: $_st"

python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research" || { log "FATAL: patch"; exit 1; }
_mi="$HOME/prism-exp/setup/model_info.json"
_md="$HOME/prism-exp/prism-research/python/sglang/multi_model/scheduling/model_info.json"
[ -f "$_mi" ] && { diff -q "$_mi" "$_md" >/dev/null 2>&1 || cp "$_mi" "$_md"; }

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
    [ "$busy" -eq 0 ] && break; sleep 5
  done
}

# Baselines
for src in ~/night4_results/base_long.json ~/phase2_results/base_long.json ~/pd_phase3/base_long.json; do
  [ -s "$src" ] && { cp "$src" "$OUT/base_long.json"; break; }
done
[ -s "$OUT/base_long.json" ] || { log "FATAL: NO_BASE_LONG"; exit 1; }

# PD run with 3-attempt retry
run_pd() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP $name (deadline)"; return; }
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
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)"
}

# ==== 1. kvcv + headroom 0.5, 2x, seeds 0-2 ====
KVCV_HR_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode_10g.json PRISM_VALVE=1 PRISM_VALVE_ON_STARVE=1 PRISM_VALVE_FACTOR=4 PRISM_VALVE_HEADROOM_GB=0.5"

log "BLOCK_KVCV: kvcv+hr05 2x seeds 0-2"
for seed in 0 1 2; do
  run_pd kvcv-hr05 "$KVCV_HR_ENV" 2 "$seed"
done
log "BLOCK_KVCV_DONE"

# ==== 2. lc60 3x s5 paired re-run ====
log "BLOCK_RERUN: lc60 3x s5 pair"
if [ "$(date +%s)" -lt "$((DEADLINE - 2400))" ]; then
  cleanup_all; sleep 10
  PRISMFIX_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
  OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"
  _slo="$OUT/base_long.json"
  _prompts="$W/prompts_s5.json"
  # seed 5 = odd -> gpus_a=2,3 gpus_b=0,1
  mkdir -p "$OUT/lc60-prismfix-r3-s5" "$OUT/lc60-ours-r3-s5"
  log "START lc60-prismfix-r3-s5 || lc60-ours-r3-s5"
  for _attempt in 1 2 3; do
    env $PRISMFIX_ENV PRISM_SLO_BASE="$_slo" PRISM_PROMPTS="$_prompts" SEED=5 OUT="$OUT" \
      bash "$R" prism lc60-prismfix-r3-s5 2,3 "$C/prism.json" 3 \
      > "$OUT/lc60-prismfix-r3-s5/run_output.log" 2>&1 &
    _pid_pf=$!
    env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/lc60-ours-r3-s5" PRISM_STEP_LOG_RUN=lc60-ours-r3-s5 \
      PRISM_SLO_BASE="$_slo" PRISM_PROMPTS="$_prompts" SEED=5 OUT="$OUT" \
      bash "$R" prism lc60-ours-r3-s5 0,1 "$C/prism.json" 3 \
      > "$OUT/lc60-ours-r3-s5/run_output.log" 2>&1 &
    _pid_ours=$!
    wait $_pid_pf 2>/dev/null || true
    wait $_pid_ours 2>/dev/null || true
    _st_pf=$(cat "$OUT/lc60-prismfix-r3-s5/status.txt" 2>/dev/null || echo UNKNOWN)
    _st_ours=$(cat "$OUT/lc60-ours-r3-s5/status.txt" 2>/dev/null || echo UNKNOWN)
    if { [ "$_st_pf" = "STARTUP_FAILED" ] || [ "$_st_ours" = "STARTUP_FAILED" ]; } && [ "$_attempt" -lt 3 ]; then
      log "RETRY pair (pf=$_st_pf ours=$_st_ours, attempt $_attempt)"
      [ "$_st_pf" = "STARTUP_FAILED" ] && rm -f "$OUT/lc60-prismfix-r3-s5/status.txt"
      [ "$_st_ours" = "STARTUP_FAILED" ] && rm -f "$OUT/lc60-ours-r3-s5/status.txt"
      cleanup_all; sleep 20; continue
    fi
    break
  done
  log "END lc60-prismfix-r3-s5 status=$(cat "$OUT/lc60-prismfix-r3-s5/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "END lc60-ours-r3-s5 status=$(cat "$OUT/lc60-ours-r3-s5/status.txt" 2>/dev/null || echo UNKNOWN)"
else
  log "SKIP lc60 3x s5 (deadline)"
fi
log "BLOCK_RERUN_DONE"

log "ALL_DONE"
