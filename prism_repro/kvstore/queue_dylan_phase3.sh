#!/usr/bin/env bash
# Phase 3 grid (professor's PD experiment): three memory-sharing strategies
# inside disaggregated prefill/decode pools, all with Mooncake KV handoff.
#
# Arms: PD+S-Partition, PD+kvcached-only, PD+ours+cap
# Loads: 2x, 4x (optional 6x)
# Seeds: 0, 1, 2
# All runs sequential (PD uses all 4 GPUs).
#
# After all runs: sync results to local machine, then shutdown.
#
#   queue_dylan_phase3.sh KVD_DIR
#     KVD_DIR: path to prism_repro/kvstore (e.g. .)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
W=${WL_DIR:-$KVD/workloads_60}

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/pd_phase3} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=1500
export PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
die() { log "FATAL: $*"; exit 1; }

cleanup_all() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  sleep 5
}

# Verify workloads
[ -f "$W/prompts_s0.json" ] || die "$W/prompts_s0.json missing"
[ -f "$W/prompts_s1.json" ] || die "$W/prompts_s1.json missing"
[ -f "$W/prompts_s2.json" ] || die "$W/prompts_s2.json missing"

log "Phase 3 queue start"

# ---- Baselines ----
if [ ! -s "$OUT/base_long.json" ]; then
  if [ -s "$KVD/base_long.json" ]; then
    cp "$KVD/base_long.json" "$OUT/base_long.json"
    log "copied base_long.json from repo"
  else
    log "measuring long-context baselines"
    cleanup_all
    for g in 0 1 2 3; do
      ( for k in $((g + 1)) $((g + 5)); do
          env PRISM_PROMPTS="$W/prompts_s0.json" bash "$REF/run_ref.sh" static "solo-long-model_$k" "$g" "$C/solo_model_$k.json" 1
        done ) &
      sleep 20
    done
    wait
    python3 "$REF/attain.py" base "$OUT"/solo-long-model_[0-9] --out "$OUT/base_long.json" | tee -a "$OUT/queue.log"
  fi
fi
[ -s "$OUT/base_long.json" ] || die "NO_BASE_LONG"
export PRISM_SLO_BASE=$OUT/base_long.json

# ---- Per-arm env var sets ----
# S-Partition: static KV, no Prism flags. Config: static.json (4/5 GiB).
SPART_ENV="PD_SHARING=spart"

# kvcached-only: elastic, no controller. Config: elastic.json (10 GiB cap).
KVCACHED_ENV="PD_SHARING=kvcached"

# Ours+cap: full Prism + store + TPOT cap. Config: prism.json.
SEG=${PRISM_KV_MC_SEGMENT_GB:-4}
PRISM_ENV="PD_SHARING=prism PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 PRISM_VALVE=1 PRISM_KV_MC_SEGMENT_GB=$SEG PRISM_TPOT_CAP=1"

# run_one ARM_LABEL PD_SHARING_ENV REP SEED
run_one() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name (queue stopped)"; return; }
  cleanup_all
  log "START $name"
  env $sharing_env \
      PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
      OUT="$OUT" \
      bash "$KVD/run_pd.sh" "$name" "$rep" 2>&1 | tee -a "$OUT/queue.log"
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)"
}

# ---- Core grid: 2x and 4x, seeds 0-2 ----
log "BLOCK_CORE: 3 arms × {2x, 4x} × 3 seeds = 18 runs"

for rep in 2 4; do
  for seed in 0 1 2; do
    run_one spart   "$SPART_ENV"   "$rep" "$seed"
    run_one kvcached "$KVCACHED_ENV" "$rep" "$seed"
    run_one prism   "$PRISM_ENV"   "$rep" "$seed"
  done
done
log "BLOCK_CORE_DONE"

# ---- Optional: 6x ----
log "BLOCK_6X: optional 6x (3 arms × 3 seeds = 9 runs)"
for seed in 0 1 2; do
  run_one spart   "$SPART_ENV"   6 "$seed"
  run_one kvcached "$KVCACHED_ENV" 6 "$seed"
  run_one prism   "$PRISM_ENV"   6 "$seed"
done
log "BLOCK_6X_DONE"

# ---- Summary ----
log "Phase 3 grid complete. Generating stats."
python3 "$KVD/pd_stats.py" "$OUT" "$PRISM_SLO_BASE" 2>&1 | tee "$OUT/stats_table.md" | tee -a "$OUT/queue.log"

# ---- Sync and shutdown ----
log "ALL_DONE — shutting down"
sudo shutdown -h now
