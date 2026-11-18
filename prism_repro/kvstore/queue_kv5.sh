#!/usr/bin/env bash
# Round 5 (replaces round 4, stopped after 4 runs): as round 4, plus PRISM_DIRECT_LOAD=1
# in every variant. Round 4's drop-r8 hit an OOM on GPU 1 while loading a model onto
# GPU 0: Prism stages weight slices on a "broker" GPU, which no memory check covers.
#   fixd     PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1: activations wait for weights + reserve (Prism's worker
#            pool counts the weights as 0)
#   drop     + PRISM_VALVE=1: while an activation waits, resident models evict cached
#            prefixes (no store: they are lost)
#   offload  + Mooncake, async save: the evicted prefixes are saved first
#   offpf    + PRISM_KV_PREFETCH=1: restores read from Mooncake in the background
#            (PRISM_KV_PF_BLOCK default 64: wait for every admitted request's read)
# Load 8x (and two at 4x); and at 8x with Prism's idle eviction at 20 s, where every
# earlier run (any store) failed in activation. No-store baselines are queues 1-3.
#   bash queue_kv5.sh KVSTORE_DIR      (re-installs the patches; results in ~/kv_results)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/kv_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1 MAX_MEM=16
export PRISM_SLO_BASE=${PRISM_SLO_BASE:-$REF/results/multiturn/base.json}
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
FIX="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1"
DROP="$FIX PRISM_VALVE=1 KVSTORE=none"
OFF="$FIX PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1"
OFFPF="$OFF PRISM_KV_PREFETCH=1"
run() {  # run NAME GPUS REP ENV...
  local name=$1 gpus=$2 rep=$3; shift 3
  log "$(env "$@" bash "$R" prism "$name" "$gpus" "$C/prism.json" "$rep")"
}
A=( "prism-offload-r8-d 8 $OFF"     "prism-drop-r8-d 8 $DROP"      "prism-offpf-r8-d 8 $OFFPF"
    "prism-fixd-r8 8 $FIX KVSTORE=none"  "prism-offload-idle20-r8-d 8 $OFF PRISM_IDLE_S=20"
    "prism-offload-r4-d 4 $OFF" )
B=( "prism-offpf-r8-d2 8 $OFFPF"   "prism-offload-r8-d2 8 $OFF"  "prism-drop-r8-d2 8 $DROP"
    "prism-drop-idle20-r8-d 8 $DROP PRISM_IDLE_S=20"  "prism-drop-r4-d 4 $DROP" )
log "queue5 start"
( for s in "${A[@]}"; do set -- $s; run "$1" 0,1 "$2" "${@:3}"; done ) &
PA=$!
sleep 120
( for s in "${B[@]}"; do set -- $s; run "$1" 2,3 "$2" "${@:3}"; done ) &
PB=$!
wait $PA $PB
log "KV_QUEUE5_DONE"
