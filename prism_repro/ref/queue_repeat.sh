#!/usr/bin/env bash
# Repeat the 8x-load comparison with other seeds to measure run-to-run spread.
#   bash queue_repeat.sh REF_DIR BASE_JSON
# Seed 1 on GPUs 0,1 and seed 2 on GPUs 2,3, in parallel. The kvcached shared-memory
# names carry a per-server suffix (patch_prism.py), so the two tracks don't collide.
set -u
REF=$(readlink -f "$1")
C=$REF/configs
R=$REF/run_ref.sh
export OUT=${OUT:-$HOME/ref_results}
export MAX_MEM=${MAX_MEM:-18.5}  # Prism budget used for the reported (no prefix cache) runs
export PRISM_SLO_BASE=$(readlink -f "$2")
mkdir -p "$OUT"; cp "$PRISM_SLO_BASE" "$OUT/base.json"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {
  local out; out=$(bash "$R" "$@")
  case $out in *" OK "*|*"already done"*) log "$out"; return ;; esac
  log "$out (retrying)"
  mv "$OUT/$2" "$OUT/$2.failed.$(date +%s)"; sleep 20
  log "$(bash "$R" "$@")"
}
track() {  # SEED GPUS
  export SEED=$1
  for mode in prism elastic static; do
    run $mode $mode-r8-seed$1 $2 $C/$mode.json 8
  done
}
log "repeat start"
track 1 0,1 & A=$!
sleep 90
track 2 2,3 & B=$!
wait $A $B
log "REF_QUEUE_DONE"
