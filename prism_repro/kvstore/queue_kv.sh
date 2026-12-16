#!/usr/bin/env bash
# Evaluate Mooncake-backed KV retention in Prism on the multi-turn workload.
#   bash queue_kv.sh KVSTORE_DIR          (results in ~/kv_results)
# Every run: full Prism, prefix caching on, MAX_MEM=16, the multi-turn prompts and the
# solo baselines measured for them (../ref/results/multiturn/base.json).
#   main:  KVSTORE none | local | mooncake  x  load 4x, 8x
#   noise: a second run of each at 8x
#   idle:  Prism's idle eviction at 20 s instead of 50 s (more deactivations), 8x
# Two runs at a time: GPUs 0,1 and GPUs 2,3.
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
export OUT=${OUT:-$HOME/kv_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1 MAX_MEM=16
export PRISM_SLO_BASE=${PRISM_SLO_BASE:-$REF/results/multiturn/base.json}
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {  # run KV NAME GPUS REP [IDLE]
  local kv=$1 name=$2 gpus=$3 rep=$4 idle=${5:-}
  local out
  out=$(env KVSTORE=$kv ${idle:+PRISM_IDLE_S=$idle} bash "$R" prism "$name" "$gpus" "$C/prism.json" "$rep")
  log "$out"
}
A=(  "none prism-none-r8 8"        "mooncake prism-mooncake-r8 8"  "local prism-local-r4 4"
     "none prism-none-r8-b 8"      "local prism-local-r8-b 8"      "none prism-none-idle20-r8 8 20" )
B=(  "mooncake prism-mooncake-r4 4" "local prism-local-r8 8"       "none prism-none-r4 4"
     "mooncake prism-mooncake-r8-b 8" "mooncake prism-mooncake-idle20-r8 8 20" "local prism-local-idle20-r8 8 20" )
log "queue start (prompts=$PRISM_PROMPTS base=$PRISM_SLO_BASE)"
( for spec in "${A[@]}"; do set -- $spec; run "$1" "$2" 0,1 "$3" "${4:-}"; done ) &
PA=$!
sleep 120
( for spec in "${B[@]}"; do set -- $spec; run "$1" "$2" 2,3 "$3" "${4:-}"; done ) &
PB=$!
wait $PA $PB
log "KV_QUEUE_DONE"
