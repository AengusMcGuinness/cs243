#!/usr/bin/env bash
# Night 0 fix: rerun with correct long-context workload (--docs 60 --zipf 0.6).
# The first queue used default workloads (12 docs, Zipf 1.0) which fit in GPU
# cache and produce ~0.99 attainment for all systems. This script reruns with
# the fair comparison's 60-doc workload that creates real cache pressure.
#
# Uses workloads_60/ generated with: longctx_box.sh . workloads_60 --docs 60 --zipf 0.6
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=$KVD/workloads_60   # corrected workload directory

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/n0_results} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=1500
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }

cleanup_all() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  sleep 5
}

SEG=${PRISM_KV_MC_SEGMENT_GB:-4}
FIXED="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
OURS="PRISM_KV_MC_SEGMENT_GB=$SEG PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_CONDUCTOR=1"

# Verify workloads_60 exists
[ -f "$W/prompts_s0.json" ] || { log "FATAL: $W/prompts_s0.json missing"; exit 1; }

export PRISM_SLO_BASE=$OUT/base_long.json
[ -s "$PRISM_SLO_BASE" ] || { log "FATAL: no base_long.json"; exit 1; }

log "night0 FIX queue start (workloads_60: --docs 60 --zipf 0.6)"

# ---- (a-fix) Rerun Phase 1 pairs: prismfix || ours, 2x 3x, seeds 0 1 ----
# Results go to lc60-* to avoid overwriting the 12-doc runs (for comparison).
log "BLOCK_A_FIX: Phase 1 pairs with 60-doc workload"
A=(); B=(); i=0
for seed in 0 1; do
  for rep in 2 3; do
    p="lc60-prismfix-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
    o="lc60-ours-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS"
    if [ $((i % 2)) = 0 ]; then A+=("$p"); B+=("$o"); else A+=("$o"); B+=("$p"); fi
    i=$((i + 1))
  done
done

cleanup_all
(
  export MASTER_PORT=29500
  for s in "${A[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 0,1"
    log "$(env "${@:3}" bash "$R" prism "$1" 0,1 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PA=$!
sleep 60
(
  export MASTER_PORT=29502
  for s in "${B[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 2,3"
    log "$(env "${@:3}" bash "$R" prism "$1" 2,3 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PB=$!
wait $PA $PB
log "BLOCK_A_FIX_DONE"

# ---- (b) Burst/return SLO baselines if missing ----
log "BLOCK_B: burst/return baselines"
BURST_WL=${BURST_WL_DIR:-$KVD/workloads}
if [ ! -s "$OUT/base_burst.json" ]; then
  if [ -f "$BURST_WL/burst_prompts_s0.json" ]; then
    cleanup_all
    log "measuring burst/return baselines"
    for g in 0 1 2 3; do
      ( for k in $((g + 1)) $((g + 5)); do
          env PRISM_PROMPTS="$BURST_WL/burst_prompts_s0.json" bash "$R" static "solo-burst-model_$k" "$g" "$C/solo_model_$k.json" 1
        done ) &
      sleep 20
    done
    wait
    source "$HOME/prism-exp/prism-venv/bin/activate"
    python3 "$REF/attain.py" base "$OUT"/solo-burst-model_[0-9] --out "$OUT/base_burst.json" | tee -a "$OUT/queue.log"
    log "burst baselines done"
  else
    log "SKIP burst baselines: no burst_prompts_s0.json (generate with workload_box.sh)"
  fi
fi

# ---- (c) PD smoke with correct workload ----
log "BLOCK_C: PD smoke test (60-doc workload)"
cleanup_all
env PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3 \
    PRISM_PROMPTS="$W/prompts_s0.json" \
    PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 \
    OUT="$OUT" \
    bash "$KVD/run_pd.sh" "pd60-smoke-2x-s0" 2 "$C/prism.json" 2>&1 | tee -a "$OUT/queue.log"
log "BLOCK_C_DONE status=$(cat "$OUT/pd60-smoke-2x-s0/status.txt" 2>/dev/null || echo UNKNOWN)"

# ---- (d) Optional: 1x and 4x with correct workload ----
log "BLOCK_D: optional 1x and 4x pairs (60-doc workload)"
A=(); B=(); i=0
for seed in 0 1; do
  for rep in 1 4; do
    p="lc60-prismfix-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
    o="lc60-ours-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS"
    if [ $((i % 2)) = 0 ]; then A+=("$p"); B+=("$o"); else A+=("$o"); B+=("$p"); fi
    i=$((i + 1))
  done
done

cleanup_all
(
  export MASTER_PORT=29500
  for s in "${A[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 0,1"
    log "$(env "${@:3}" bash "$R" prism "$1" 0,1 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PA=$!
sleep 60
(
  export MASTER_PORT=29502
  for s in "${B[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 2,3"
    log "$(env "${@:3}" bash "$R" prism "$1" 2,3 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PB=$!
wait $PA $PB
log "BLOCK_D_DONE"

# ---- Shutdown ----
log "FIX_QUEUE_DONE — shutting down"
sudo shutdown -h now
