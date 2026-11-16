#!/usr/bin/env bash
# Finish queue_mt.sh after a Spot reclaim: the solos, the static sweep and elastic
# r1-r8 were done; this runs the rest on both GPU pairs at once.
#   bash queue_mt_rest.sh REF_DIR BASE_JSON
set -u
REF=$(readlink -f "$1")
C=$REF/configs
R=$REF/run_ref.sh
export OUT=${OUT:-$HOME/mt_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1
mkdir -p "$OUT"; cp "$2" "$OUT/base.json"
export PRISM_SLO_BASE=$OUT/base.json
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {
  local out; out=$(bash "$R" "$@")
  case $out in *" OK "*|*"already done"*) log "$out"; return ;; esac
  log "$out (retrying)"
  mv "$OUT/$2" "$OUT/$2.failed.$(date +%s)"; sleep 20
  log "$(bash "$R" "$@")"
}
trackA() {
  for rep in 12 16; do run elastic elastic-r$rep 0,1 $C/elastic.json $rep; done
  for rep in 4 8 12; do RADIX=0 run prism prism-nocache-r$rep 0,1 $C/prism.json $rep; done
}
trackB() {
  for rep in 1 4 8 12 16; do run prism prism-r$rep 2,3 $C/prism.json $rep; done
}
log "resume start"
trackB & B=$!
sleep 90
trackA & A=$!
wait $A $B
log "REF_QUEUE_DONE"
