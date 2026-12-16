#!/usr/bin/env bash
# The Fig. 5 comparison on the multi-turn workload (make_workload.py), prefix caching on.
#   bash queue_mt.sh REF_DIR
# Track B (GPUs 2,3): solo baselines on this workload, then the static rate sweep.
# Track A (GPUs 0,1): elastic sweep, then Prism sweep, then Prism with caching off
#   (same prompts) to measure what the cache is worth.
set -u
REF=$(readlink -f "$1")
C=$REF/configs
R=$REF/run_ref.sh
export OUT=${OUT:-$HOME/mt_results} PRISM_PROMPTS=$REF/prompts.json RADIX=1
REPS=${REPS:-"1 4 8 12 16"}
NOCACHE_REPS=${NOCACHE_REPS:-"4 8 12"}
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {
  local out; out=$(bash "$R" "$@")
  case $out in *" OK "*|*"already done"*) log "$out"; return ;; esac
  log "$out (retrying)"
  mv "$OUT/$2" "$OUT/$2.failed.$(date +%s)"; sleep 20
  log "$(bash "$R" "$@")"
}
trackB() {
  for g in 2 3; do
    ( [ $g = 3 ] && sleep 45
      for k in $( [ $g = 2 ] && echo 1 2 3 4 || echo 5 6 7 8 ); do
        run static solo-model_$k $g $C/solo_model_$k.json 1
      done ) &
  done
  wait
  source "$HOME/prism-exp/prism-venv/bin/activate"
  python3 "$REF/attain.py" base "$OUT"/solo-model_[0-9] --out "$OUT/base.json" | tee -a "$OUT/queue.log"
  for rep in $REPS; do run static static-r$rep 2,3 $C/static.json $rep; done
}
trackA() {
  for rep in $REPS; do run elastic elastic-r$rep 0,1 $C/elastic.json $rep; done
  while [ ! -s "$OUT/base.json" ]; do sleep 30; done
  export PRISM_SLO_BASE=$OUT/base.json
  for rep in $REPS; do run prism prism-r$rep 0,1 $C/prism.json $rep; done
  for rep in $NOCACHE_REPS; do RADIX=0 run prism prism-nocache-r$rep 0,1 $C/prism.json $rep; done
}
log "queue start: REPS=$REPS NOCACHE_REPS=$NOCACHE_REPS prompts=$PRISM_PROMPTS"
trackB & B=$!
sleep 90
trackA & A=$!
wait $A $B
log "REF_QUEUE_DONE"
