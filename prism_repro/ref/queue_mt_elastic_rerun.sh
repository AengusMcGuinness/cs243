#!/usr/bin/env bash
# Re-run the elastic runs that timed out (r12, 60-min limit) or whose server died (r16),
# on GPUs 2,3 after the Prism 16 GiB sweep.   bash queue_mt_elastic_rerun.sh REF_DIR
set -u
REF=$(readlink -f "$1"); C=$REF/configs; R=$REF/run_ref.sh
export OUT=${OUT:-$HOME/mt_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
while ! grep -q PRISM16_DONE "$OUT/queue.log"; do sleep 60; done
log "elastic rerun start"
for rep in 12 16; do log "$(bash "$R" elastic elastic-r$rep 2,3 $C/elastic.json $rep)"; done
log "ELASTIC_RERUN_DONE"
