#!/usr/bin/env bash
# Second round, after queue_kv.sh: the synchronous save on eviction cost the busy
# models' scheduler threads ~11 ms per eviction (~20 s per 10-min run each), so here the
# put to Mooncake runs on a background thread (PRISM_KV_ASYNC=1) and the scheduler only
# copies GPU -> pinned CPU. Also an ablation that saves only on deactivation, and a
# third no-store run at 8x for run-to-run spread.
#   bash queue_kv2.sh KVSTORE_DIR      (re-installs kv_store.py first; results in ~/kv_results)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"   # copies the current kv_store.py
export OUT=${OUT:-$HOME/kv_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1 MAX_MEM=16
export PRISM_SLO_BASE=${PRISM_SLO_BASE:-$REF/results/multiturn/base.json}
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {  # run KV NAME GPUS REP ASYNC SAVE_EVICT IDLE
  local out
  # env: an assignment produced by an expansion isn't an assignment in bash
  out=$(env KVSTORE=$1 PRISM_KV_ASYNC=$5 PRISM_KV_SAVE_EVICT=$6 ${7:+PRISM_IDLE_S=$7} \
        bash "$R" prism "$2" "$3" "$C/prism.json" "$4")
  log "$out"
}
# prism-none-r4 (queue 1) lost 88 model_3 requests to Prism's activation wait (1.12 GB free
# < 1.54 GB reserve, never satisfied; authors' code, no store loaded), so it is re-run here.
A=( "mooncake prism-mcasync-r8 8 1 1"    "mooncake prism-mcasync-r8-b 8 1 1"  "mooncake prism-mcdeact-r8 8 1 0"
    "none prism-none-r4-b 4 0 1"         "mooncake prism-mooncake-idle20-r8 8 0 1 20" )
# The 20 s idle runs of queue 1 never started (same expansion bug there), so they run here.
B=( "mooncake prism-mcasync-r4 4 1 1"    "none prism-none-r8-c 8 0 1"         "mooncake prism-mcasync-idle20-r8 8 1 1 20"
    "none prism-none-idle20-r8 8 0 1 20"  "local prism-local-idle20-r8 8 0 1 20" )
log "queue2 start"
( for s in "${A[@]}"; do set -- $s; run "$1" "$2" 0,1 "$3" "$4" "$5" "${6:-}"; done ) &
PA=$!
sleep 120
( for s in "${B[@]}"; do set -- $s; run "$1" "$2" 2,3 "$3" "$4" "$5" "${6:-}"; done ) &
PB=$!
wait $PA $PB
log "KV_QUEUE2_DONE"
