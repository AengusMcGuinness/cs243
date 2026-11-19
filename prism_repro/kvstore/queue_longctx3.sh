#!/usr/bin/env bash
# Follow-up (queue_longctx3.sh): ours with the valve's requeue on prefill KV-allocation
# failure, at loads 2 and 3 on seeds 0-3 (where ours lost runs to "Prefill out of
# memory"). Same settings and baselines as the grid it follows (reuses OUT/base.json).
#
# Long-context comparison: the authors' Prism vs. Prism + our KV stack, with the Prism
# paper's metrics (TTFT / TPOT SLO attainment at 5x / 2x solo P95, vs. load).
#   bash queue_longctx.sh KVSTORE_DIR      (results in ~/lc_results)
# Needs KVSTORE_DIR/workloads/prompts_s{0..3}.json (longctx_box.sh).
#
#   1. Solo baselines: each model alone on one GPU (static), seed 0 prompts -> base.json.
#   2. Grid: {prism, ours} x load {1, 2, 3} x workload seed {0..3} (prompts average ~7k
#      tokens, so loads above 3x would ask far more prefill than two L4s give). The two systems of a
#      (seed, load) cell run at the same time on the two GPU pairs; which system gets
#      which pair alternates, so pairs are compared under the same box conditions.
#   3. Ablations at load 2, seeds 0-2: ours without the conductor, ours without a store.
# Every run: prefix caching on, MAX_MEM=16, prefill chunks of 4096 tokens, and a 25 min
# benchmark timeout (a hung run is ended and recorded as failed).
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=${WL_DIR:-$KVD/workloads}  # longctx_box.sh output; WL_DIR selects another workload set
rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/lc_results} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=1500
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
run() {  # run MODE NAME GPUS CFG REP ENV...
  local mode=$1 name=$2 gpus=$3 cfg=$4 rep=$5; shift 5
  log "$(env "$@" bash "$R" "$mode" "$name" "$gpus" "$cfg" "$rep")"
}
SEG=${PRISM_KV_MC_SEGMENT_GB:-4}  # CPU memory each worker gives the Mooncake pool
OURS="PRISM_KV_MC_SEGMENT_GB=$SEG PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_CONDUCTOR=1"
NOCOND="PRISM_KV_MC_SEGMENT_GB=$SEG PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1"
NOSTORE="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=none"

log "longctx follow-up (requeue) start"
# 1. solo baselines
if [ ! -s "$OUT/base.json" ]; then
  for g in 0 1 2 3; do
    ( for k in $((g + 1)) $((g + 5)); do
        run static "solo-model_$k" "$g" "$C/solo_model_$k.json" 1 PRISM_PROMPTS="$W/prompts_s0.json"
      done ) &
    sleep 20
  done
  wait
  source "$HOME/prism-exp/prism-venv/bin/activate"
  python3 "$REF/attain.py" base "$OUT"/solo-model_[0-9] --out "$OUT/base.json" | tee -a "$OUT/queue.log"
fi
[ -s "$OUT/base.json" ] || { log "NO_BASE"; exit 1; }
export PRISM_SLO_BASE=$OUT/base.json

A=(); B=()
for seed in 0 1 2 3; do
  A+=("lc-oursq-r2-s$seed 2 PRISM_PROMPTS=$W/prompts_s$seed.json $OURS")
  B+=("lc-oursq-r3-s$seed 3 PRISM_PROMPTS=$W/prompts_s$seed.json $OURS")
done
( for s in "${A[@]}"; do set -- $s; run prism "$1" 0,1 "$C/prism.json" "$2" "${@:3}"; done ) &
PA=$!
sleep 60
( for s in "${B[@]}"; do set -- $s; run prism "$1" 2,3 "$C/prism.json" "$2" "${@:3}"; done ) &
PB=$!
wait $PA $PB
log "LC_QUEUE_DONE"
