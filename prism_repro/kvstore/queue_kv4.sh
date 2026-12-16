#!/usr/bin/env bash
# Round 4: make room for activations, and prefetch restores.
#   fixonly  PRISM_ACT_MEM_FIX=1: activations wait for weights + reserve (Prism's worker
#            pool counts the weights as 0)
#   drop     + PRISM_VALVE=1: while an activation waits, resident models evict cached
#            prefixes (no store: they are lost)
#   offload  + Mooncake, async save: the evicted prefixes are saved first
#   offpf    + PRISM_KV_PREFETCH=1: restores read from Mooncake in the background
# Load 8x (and two at 4x); and at 8x with Prism's idle eviction at 20 s, where every
# earlier run (any store) failed in activation. No-store baselines are queues 1-3.
#   bash queue_kv4.sh KVSTORE_DIR      (re-installs the patches; results in ~/kv_results)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/kv_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1 MAX_MEM=16
export PRISM_SLO_BASE=${PRISM_SLO_BASE:-$REF/results/multiturn/base.json}
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
FIX="PRISM_ACT_MEM_FIX=1"
DROP="$FIX PRISM_VALVE=1 KVSTORE=none"
OFF="$FIX PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1"
OFFPF="$OFF PRISM_KV_PREFETCH=1"
run() {  # run NAME GPUS REP ENV...
  local name=$1 gpus=$2 rep=$3; shift 3
  log "$(env "$@" bash "$R" prism "$name" "$gpus" "$C/prism.json" "$rep")"
}
A=( "prism-offload-r8 8 $OFF"     "prism-drop-r8 8 $DROP"      "prism-offpf-r8 8 $OFFPF"
    "prism-fixonly-r8 8 $FIX KVSTORE=none"  "prism-offload-idle20-r8 8 $OFF PRISM_IDLE_S=20"
    "prism-offpf-r4 4 $OFFPF" )
B=( "prism-offpf-r8-b 8 $OFFPF"   "prism-offload-r8-b 8 $OFF"  "prism-drop-r8-b 8 $DROP"
    "prism-drop-idle20-r8 8 $DROP PRISM_IDLE_S=20"  "prism-offpf-idle20-r8 8 $OFFPF PRISM_IDLE_S=20"
    "prism-drop-r4 4 $DROP" )
log "queue4 start"
( for s in "${A[@]}"; do set -- $s; run "$1" 0,1 "$2" "${@:3}"; done ) &
PA=$!
sleep 120
( for s in "${B[@]}"; do set -- $s; run "$1" 2,3 "$2" "${@:3}"; done ) &
PB=$!
wait $PA $PB
log "KV_QUEUE4_DONE"
