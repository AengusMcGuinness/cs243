#!/usr/bin/env bash
# Night 0 (Dec 6-7): cap-independent work. prismfix || ours concurrently on
# GPU pairs 0,1 / 2,3, long-context. Then baselines for workloads missing
# baseline files, one PD smoke test, and optional extra loads.
#
# After all blocks: `sudo shutdown -h now` (box STOPs, disk survives for sync).
#
# Runs:
#   (a) Phase 1 pairs: prismfix || ours, 2x and 3x, seeds 0,1
#   (b) SLO baselines for burst/return workload (if no base file exists)
#   (c) PD smoke: run_pd.sh with existing prism path, long-context 2x seed 0
#   (d) Optional: prismfix || ours at 1x and 4x, seeds 0,1
#   (e) shutdown -h now (stops the instance)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=${WL_DIR:-$KVD/workloads_60}  # 60 docs, Zipf 0.6 — matches fair comparison

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/n0_results} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=1500
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
die() { log "FATAL: $*"; exit 1; }

# Kill ALL stale server/store processes — safe between sequential blocks, NOT
# inside concurrent forks (would kill the partner). run_ref.sh EXIT traps
# clean up each run's own processes.
cleanup_all() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  sleep 5
}

SEG=${PRISM_KV_MC_SEGMENT_GB:-4}
FIXED="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
OURS="PRISM_KV_MC_SEGMENT_GB=$SEG PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_CONDUCTOR=1"

log "night0 queue start"

# ---- Baselines (long-context) ----
if [ ! -s "$OUT/base_long.json" ]; then
  if [ -s "$KVD/base_long.json" ]; then
    cp "$KVD/base_long.json" "$OUT/base_long.json"
    log "copied base_long.json from repo"
  else
    log "measuring long-context baselines"
    cleanup_all
    for g in 0 1 2 3; do
      ( for k in $((g + 1)) $((g + 5)); do
          env PRISM_PROMPTS="$W/prompts_s0.json" bash "$R" static "solo-long-model_$k" "$g" "$C/solo_model_$k.json" 1
        done ) &
      sleep 20
    done
    wait
    source "$HOME/prism-exp/prism-venv/bin/activate"
    python3 "$REF/attain.py" base "$OUT"/solo-long-model_[0-9] --out "$OUT/base_long.json" | tee -a "$OUT/queue.log"
  fi
fi
[ -s "$OUT/base_long.json" ] || die "NO_BASE_LONG"
export PRISM_SLO_BASE=$OUT/base_long.json

# ---- (a) Phase 1 pairs: prismfix || ours, 2x 3x, seeds 0 1 ----
# prismfix (KVSTORE=none) on one GPU pair, ours (mooncake) on the other.
# Only one mooncake stack at a time (ours runs grab the mooncake lock in
# run_ref.sh). Alternating pair assignment for fairness.
log "BLOCK_A: Phase 1 pairs (prismfix || ours, 2x 3x, seeds 0 1)"
A=(); B=(); i=0
for seed in 0 1; do
  for rep in 2 3; do
    p="lc-prismfix-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
    o="lc-ours-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS"
    if [ $((i % 2)) = 0 ]; then A+=("$p"); B+=("$o"); else A+=("$o"); B+=("$p"); fi
    i=$((i + 1))
  done
done

cleanup_all
# Each fork needs its own MASTER_PORT so torch.distributed TCPStores don't collide.
(
  export MASTER_PORT=29500
  for s in "${A[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 0,1"
    log "$(env "${@:3}" bash "$R" prism "$1" 0,1 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PA=$!
sleep 60  # stagger startup so the two servers don't fight over model loading
(
  export MASTER_PORT=29502
  for s in "${B[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 2,3"
    log "$(env "${@:3}" bash "$R" prism "$1" 2,3 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PB=$!
wait $PA $PB
log "BLOCK_A_DONE"

# ---- (b) SLO baselines for burst/return if missing ----
log "BLOCK_B: burst/return baselines"
BURST_WL=${BURST_WL_DIR:-$KVD/workloads}
if [ ! -s "$OUT/base_burst.json" ]; then
  if [ -f "$BURST_WL/burst_prompts_s0.json" ]; then
    cleanup_all
    log "measuring burst/return baselines"
    for g in 0 1 2 3; do
      ( for k in $((g + 1)) $((g + 5)); do
          env PRISM_PROMPTS="$BURST_WL/burst_prompts_s0.json" bash "$R" static "solo-burst-model_$k" "$g" "$C/solo_model_$k.json" 1
        done ) &
      sleep 20
    done
    wait
    source "$HOME/prism-exp/prism-venv/bin/activate"
    python3 "$REF/attain.py" base "$OUT"/solo-burst-model_[0-9] --out "$OUT/base_burst.json" | tee -a "$OUT/queue.log"
    log "burst baselines done"
  else
    log "SKIP burst baselines: no burst_prompts_s0.json (generate with workload_box.sh)"
  fi
fi

# ---- (c) PD smoke: existing prism path, long-context 2x seed 0 ----
log "BLOCK_C: PD smoke test"
cleanup_all
env PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3 \
    PRISM_PROMPTS="$W/prompts_s0.json" \
    PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 \
    OUT="$OUT" \
    bash "$KVD/run_pd.sh" "pd-smoke-2x-s0" 2 "$C/prism.json" 2>&1 | tee -a "$OUT/queue.log"
log "BLOCK_C_DONE status=$(cat "$OUT/pd-smoke-2x-s0/status.txt" 2>/dev/null || echo UNKNOWN)"

# ---- (d) Optional: prismfix || ours at 1x and 4x, seeds 0 1 ----
log "BLOCK_D: optional 1x and 4x pairs"
A=(); B=(); i=0
for seed in 0 1; do
  for rep in 1 4; do
    p="lc-prismfix-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
    o="lc-ours-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS"
    if [ $((i % 2)) = 0 ]; then A+=("$p"); B+=("$o"); else A+=("$o"); B+=("$p"); fi
    i=$((i + 1))
  done
done

cleanup_all
(
  export MASTER_PORT=29500
  for s in "${A[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 0,1"
    log "$(env "${@:3}" bash "$R" prism "$1" 0,1 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PA=$!
sleep 60
(
  export MASTER_PORT=29502
  for s in "${B[@]}"; do
    [ -f "$HOME/STOP_QUEUE" ] && break
    set -- $s
    log "START $1 on 2,3"
    log "$(env "${@:3}" bash "$R" prism "$1" 2,3 "$C/prism.json" "$2")"
    log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
  done
) &
PB=$!
wait $PA $PB
log "BLOCK_D_DONE"

# ---- (e) Shutdown ----
log "ALL_BLOCKS_DONE — shutting down"
sudo shutdown -h now
