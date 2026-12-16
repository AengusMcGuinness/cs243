#!/usr/bin/env bash
# Prism Fig. 5 (8 models, 2 GPUs, Arena trace) on a 4x L4 box with the authors' code.
#   bash queue_ref.sh REF_DIR
# Track A (GPUs 0,1): elastic rate sweep, then Prism rate sweep + SLO-scale sweep.
# Track B (GPUs 2,3): solo SLO baselines (one GPU each), then the static rate sweep.
# kvcached names its shared memory by logical GPU index, so elastic/prism runs must not
# overlap; static mode doesn't use kvcached and can share the box.
# Load = trace replication (Prism Sec. 7.1: "multiplying the number of requests by N").
set -u
REF=$(readlink -f "$1")
C=$REF/configs
R=$REF/run_ref.sh
export OUT=${OUT:-$HOME/ref_results}
export MAX_MEM=${MAX_MEM:-18.5}  # Prism budget used for the reported (no prefix cache) runs
REPS=${REPS:-"1 4 8 12 16"}
SLO_REP=${SLO_REP:-8}
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {  # run_ref.sh args...; retry once after cleaning up a failed attempt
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
  for rep in $REPS; do
    run static static-r$rep 2,3 $C/static.json $rep
  done
}

trackA() {
  for rep in $REPS; do
    run elastic elastic-r$rep 0,1 $C/elastic.json $rep
  done
  while [ ! -s "$OUT/base.json" ]; do sleep 30; done
  export PRISM_SLO_BASE=$OUT/base.json
  for rep in $REPS; do
    run prism prism-r$rep 0,1 $C/prism.json $rep
  done
  for s in 1 2 3 8 10; do
    run prism prism-r$SLO_REP-slo$s 0,1 $C/prism.json $SLO_REP $s
  done
}

log "queue start: REPS=$REPS SLO_REP=$SLO_REP"
trackB & B=$!
sleep 90  # stagger server startups
trackA & A=$!
wait $A $B
log "REF_QUEUE_DONE"
