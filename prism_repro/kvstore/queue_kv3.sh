#!/usr/bin/env bash
# Third round: one more repeat of each variant that had fewer than two valid runs, then
# the restore/recompute sweep. Runs that hit Prism's activation failure (DEGRADED) are
# reported as such, not re-run again.
#   bash queue_kv3.sh KVSTORE_DIR      (results in ~/kv_results)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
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
A=( "mooncake prism-mcasync-r8-c 8 1 1"  "local prism-local-r8-c 8 0 1"   "mooncake prism-mcdeact-r8-b 8 1 0" )
B=( "none prism-none-r4-c 4 0 1"          "mooncake prism-mcasync-r4-b 4 1 1"  "local prism-local-r4-b 4 0 1" )
log "queue3 start"
( for s in "${A[@]}"; do set -- $s; run "$1" "$2" 0,1 "$3" "$4" "$5" "${6:-}"; done ) &
PA=$!
sleep 120
( for s in "${B[@]}"; do set -- $s; run "$1" "$2" 2,3 "$3" "$4" "$5" "${6:-}"; done ) &
PB=$!
wait $PA $PB
log "sweep start"
bash "$KVD/restore_sweep.sh" mooncake 0 > "$OUT/sweep_mooncake.log" 2>&1; log "sweep exit $?"
log "KV_QUEUE3_DONE"
