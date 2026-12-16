#!/usr/bin/env bash
# Prism sweep on the multi-turn workload with a 16 GiB per-GPU budget (18.5 GiB ran
# GPU 0 out of memory during a model migration once prefix caching kept KV pools full).
#   bash queue_mt_prism16.sh REF_DIR
set -u
REF=$(readlink -f "$1"); C=$REF/configs; R=$REF/run_ref.sh
export OUT=${OUT:-$HOME/mt_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1 MAX_MEM=16
export PRISM_SLO_BASE=$OUT/base.json
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {
  local out; out=$(bash "$R" "$@")
  case $out in *" OK "*|*"already done"*) log "$out"; return ;; esac
  log "$out (retrying)"
  mv "$OUT/$2" "$OUT/$2.failed.$(date +%s)"; sleep 20
  log "$(bash "$R" "$@")"
}
log "prism16 start"
for rep in 1 4 8 12 16; do run prism prism-m16-r$rep 2,3 $C/prism.json $rep; done
log "PRISM16_DONE"
