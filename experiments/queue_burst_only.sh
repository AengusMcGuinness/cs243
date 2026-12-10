#!/usr/bin/env bash
# Burst/return block only (extracted from queue_phase2_extras.sh after earlier failure).
# prismfix vs ours paired, 1x (default rate), seeds 0-3.
# Uses PRISM_ARRIVALS (list format) instead of PRISM_PROMPTS.
#   queue_burst_only.sh KVD_DIR
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W_BURST=${WL_BURST_DIR:-$KVD/workloads_burst}

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/phase2_extras} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }

cleanup_between() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  sleep 5
  pkill -9 -f sglang 2>/dev/null || true
  sleep 10
}

PRISMFIX_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"

[ -s "$OUT/base_burst.json" ] || { log "FATAL: NO_BASE_BURST"; exit 1; }

log "BLOCK_BURST: prismfix || ours, burst/return, 1x, seeds 0-3"

for seed in 0 1 2 3; do
  local_name_pf="br-prismfix-r1-s${seed}"
  local_name_ours="br-ours-r1-s${seed}"
  prompts="$W_BURST/prompts_s${seed}.json"

  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP (queue stopped)"; continue; }
  cleanup_between
  sleep 20

  t_start=$(date +%s)
  log "START $local_name_pf || $local_name_ours (seed=$seed)"

  if [ $((seed % 2)) -eq 0 ]; then gpus_a=0,1; gpus_b=2,3; else gpus_a=2,3; gpus_b=0,1; fi
  mkdir -p "$OUT/$local_name_pf" "$OUT/$local_name_ours"

  for _attempt in 1 2 3; do
    env $PRISMFIX_ENV PRISM_SLO_BASE="$OUT/base_burst.json" PRISM_ARRIVALS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$local_name_pf" "$gpus_a" "$C/prism.json" 1 \
      > "$OUT/$local_name_pf/run_output.log" 2>&1 &
    pid_pf=$!
    env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$local_name_ours" PRISM_STEP_LOG_RUN="$local_name_ours" \
      PRISM_SLO_BASE="$OUT/base_burst.json" PRISM_ARRIVALS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$local_name_ours" "$gpus_b" "$C/prism.json" 1 \
      > "$OUT/$local_name_ours/run_output.log" 2>&1 &
    pid_ours=$!
    wait $pid_pf 2>/dev/null || true
    wait $pid_ours 2>/dev/null || true

    st_pf=$(cat "$OUT/$local_name_pf/status.txt" 2>/dev/null || echo UNKNOWN)
    st_ours=$(cat "$OUT/$local_name_ours/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st_pf" != "STARTUP_FAILED" ] && [ "$st_ours" != "STARTUP_FAILED" ]; then break; fi
    if [ "$_attempt" -lt 3 ]; then
      log "RETRY pair (pf=$st_pf ours=$st_ours, attempt $_attempt, waiting 20s)"
      [ "$st_pf" = "STARTUP_FAILED" ] && rm -f "$OUT/$local_name_pf/status.txt"
      [ "$st_ours" = "STARTUP_FAILED" ] && rm -f "$OUT/$local_name_ours/status.txt"
      cleanup_between
      sleep 20
    fi
  done

  elapsed=$(( $(date +%s) - t_start ))
  log "END $local_name_pf status=$(cat "$OUT/$local_name_pf/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "END $local_name_ours status=$(cat "$OUT/$local_name_ours/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
done

log "BLOCK_BURST_DONE"
log "ALL_DONE"
