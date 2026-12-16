#!/usr/bin/env bash
# Phase 1 continuation: pick up after block B was stopped.
# Runs: C (static cap), A2 (backfill), D (2x steplog), E (AIMD v2).
#
# Expects A1 and first AIMD pair already done in $OUT.
# KV_CAP from A1 step logs = 4307 (hardcoded from prior extraction).
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=$KVD/workloads_60

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/phase1_results} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }

cleanup_all() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  sleep 5
}

SEG=${PRISM_KV_MC_SEGMENT_GB:-4}
FIXED="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
OURS="PRISM_KV_MC_SEGMENT_GB=$SEG PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1"

[ -f "$W/prompts_s0.json" ] || { log "FATAL: $W/prompts_s0.json missing"; exit 1; }

export PRISM_SLO_BASE=$OUT/base_long.json
[ -s "$PRISM_SLO_BASE" ] || { log "FATAL: no base_long.json"; exit 1; }

export PRISM_STEP_LOG=1

# ---- Preflight ----
source "$KVD/../common/preflight.sh"
preflight_check "$R" "$C/prism.json" "$W/prompts_s0.json" "$W/prompts_s1.json" "$PRISM_SLO_BASE"

log "Phase 1 continuation queue start (C, A2, D, E)"

# ---- Helper: run a paired block ----
run_paired() {
  local block_name="$1"; shift
  local -n _A=$1; shift
  local -n _B=$1; shift

  cleanup_all
  log "BLOCK $block_name: ${#_A[@]} runs per side"
  (
    export MASTER_PORT=29500
    for s in "${_A[@]}"; do
      [ -f "$HOME/STOP_QUEUE" ] && break
      set -- $s
      export PRISM_STEP_LOG_DIR="$OUT/$1" PRISM_STEP_LOG_RUN="$1"
      mkdir -p "$OUT/$1"
      log "START $1 on 0,1"
      env "${@:3}" bash "$R" prism "$1" 0,1 "$C/prism.json" "$2" </dev/null >"$OUT/$1/run_ref.out" 2>&1
      log "$(tail -1 "$OUT/$1/run_ref.out" 2>/dev/null)"
      log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
    done
  ) &
  PA=$!
  sleep 60
  (
    export MASTER_PORT=29502
    for s in "${_B[@]}"; do
      [ -f "$HOME/STOP_QUEUE" ] && break
      set -- $s
      export PRISM_STEP_LOG_DIR="$OUT/$1" PRISM_STEP_LOG_RUN="$1"
      mkdir -p "$OUT/$1"
      log "START $1 on 2,3"
      env "${@:3}" bash "$R" prism "$1" 2,3 "$C/prism.json" "$2" </dev/null >"$OUT/$1/run_ref.out" 2>&1
      log "$(tail -1 "$OUT/$1/run_ref.out" 2>/dev/null)"
      log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
    done
  ) &
  PB=$!
  wait $PA $PB
  log "BLOCK ${block_name}_DONE"
}

KV_CAP=4307

# ---- C: ours+static (KV_TOKEN_CAP=4307) || prismfix, 2x and 3x, seeds 0 and 1 ----
A_c=(); B_c=(); i=0
for seed in 0 1; do
  for rep in 2 3; do
    p="lc60-prismfix-static-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
    o="lc60-static-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS PRISM_KV_TOKEN_CAP=$KV_CAP"
    if [ $((i % 2)) = 0 ]; then A_c+=("$p"); B_c+=("$o"); else A_c+=("$o"); B_c+=("$p"); fi
    i=$((i + 1))
  done
done
run_paired "C_STATIC" A_c B_c

# ---- A2: backfill remaining Night 0 missing runs (2x s1, 3x s1) ----
A_a2=(); B_a2=(); i=0
for spec in "2 1" "3 1"; do
  rep=${spec% *}; seed=${spec#* }
  p="lc60-prismfix-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
  o="lc60-ours-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS"
  if [ $((i % 2)) = 0 ]; then A_a2+=("$p"); B_a2+=("$o"); else A_a2+=("$o"); B_a2+=("$p"); fi
  i=$((i + 1))
done
run_paired "A2_backfill" A_a2 B_a2

# ---- D: ours || prismfix 2x s0 with step logging ----
A_d=(); B_d=()
p="lc60-prismfix-r2-s0-log 2 PRISM_PROMPTS=$W/prompts_s0.json $FIXED"
o="lc60-ours-r2-s0-log 2 PRISM_PROMPTS=$W/prompts_s0.json $OURS"
A_d+=("$p"); B_d+=("$o")
run_paired "D_2x_steplog" A_d B_d

# ---- E: AIMD v2 || prismfix, 2x s0 then 3x s0 ----
# PRISM_CAP_V2=1 activates v2 defaults (MD=0.9, AI_WAIT=1.0)
# PRISM_CAP_TTFT_FRAC=0.5 enables TTFT escape hatch
# PRISM_CAP_FLOOR_GUARD=1 enables floor release
A_e=(); B_e=(); i=0
for rep in 2 3; do
  p="lc60-prismfix-aimdv2-r$rep-s0 $rep PRISM_PROMPTS=$W/prompts_s0.json $FIXED"
  o="lc60-aimdv2-r$rep-s0 $rep PRISM_PROMPTS=$W/prompts_s0.json $OURS PRISM_TPOT_CAP=1 PRISM_CAP_V2=1 PRISM_CAP_TTFT_FRAC=0.5 PRISM_CAP_FLOOR_GUARD=1"
  if [ $((i % 2)) = 0 ]; then A_e+=("$p"); B_e+=("$o"); else A_e+=("$o"); B_e+=("$p"); fi
  i=$((i + 1))
done
run_paired "E_AIMDv2" A_e B_e

log "Phase 1 continuation DONE — no shutdown (attended session)"
