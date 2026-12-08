#!/usr/bin/env bash
# Phase 2 grid: prismfix vs ours (uncapped) paired on GPU pairs 0,1 / 2,3.
# Alternating pair assignment by seed for fairness.
#
# Block 1: Long-context (workloads_60, base_long.json) at 1x-4x, seeds 0-3
# Block 2: Short-answer (base_short.json, generated if missing) at 1x-4x, seeds 0-3
#
# PRISM_STEP_LOG=1 on ours runs only.
# Per-run output files (no tee, no $()).  No shutdown at end.
#
#   queue_dylan_phase2.sh KVD_DIR
#     KVD_DIR: path to prism_repro/kvstore (e.g. ~/cs243/prism_repro/kvstore)
#
# Runtime estimate (from Phase 1 measured slot durations — HANDOFF.md):
#   Per-slot times (paired run = max of two concurrent runs + cleanup):
#     1x: ~13 min   2x: ~13 min   3x: ~20 min   4x: ~33 min
#   Long-context (16 paired slots):
#     4×13 + 4×13 + 4×20 + 4×33 = 316 min (~5.3 hr)
#   Short-answer (16 paired slots, decode-light so faster at high load):
#     Short outputs (16-64 tokens) mean decode never dominates; all loads ~13 min.
#     16×13 = 208 min (~3.5 hr)
#   Short-answer baselines: ~22 min
#   Total: ~546 min (~9.1 hr)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh

# ---- Signal trap: log signals for diagnosis ----
_log_signal() { echo "[$(date -u +%H:%M:%S)] SIGNAL $1 received by queue PID $$" >> "$OUT/queue.log"; }
for sig in HUP INT TERM USR1 USR2; do
  trap "_log_signal $sig" $sig
done

# ---- Preflight ----
source "$KVD/../common/preflight.sh"

W_LONG=${WL_LONG_DIR:-$KVD/workloads_60}
W_SHORT=${WL_SHORT_DIR:-$KVD/workloads_short}

preflight_check "$R" "$C/prism.json" \
                "$W_LONG/prompts_s0.json" "$W_LONG/prompts_s1.json" \
                "$W_LONG/prompts_s2.json" "$W_LONG/prompts_s3.json"

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"

export OUT=${OUT:-$HOME/phase2_results} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
die() { log "FATAL: $*"; exit 1; }

cleanup_between() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  for mp in 29500 29502; do fuser -k "$mp/tcp" 2>/dev/null || true; done
  sleep 5
}

# ---- System env var sets (from PLAN.md §1) ----
PRISMFIX_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"

# run_paired WORKLOAD_NAME SLO_BASE WL_DIR REP SEED
#   Runs prismfix || ours concurrently, alternating GPU pairs by seed.
run_paired() {
  local wl=$1 slo_base=$2 wl_dir=$3 rep=$4 seed=$5
  local name_pf="${wl}-prismfix-r${rep}-s${seed}"
  local name_ours="${wl}-ours-r${rep}-s${seed}"
  local prompts="$wl_dir/prompts_s${seed}.json"

  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name_pf + $name_ours (queue stopped)"; return; }
  cleanup_between

  local t_start=$(date +%s)
  log "START $name_pf || $name_ours (rep=$rep seed=$seed)"

  # Alternate pair assignment: even seeds -> prismfix on 0,1; odd -> prismfix on 2,3
  local gpus_a gpus_b
  if [ $((seed % 2)) -eq 0 ]; then
    gpus_a=0,1; gpus_b=2,3
  else
    gpus_a=2,3; gpus_b=0,1
  fi

  mkdir -p "$OUT/$name_pf" "$OUT/$name_ours"

  # prismfix on pair A
  env $PRISMFIX_ENV \
      PRISM_SLO_BASE="$slo_base" \
      PRISM_PROMPTS="$prompts" SEED=$seed \
      OUT="$OUT" \
      bash "$R" prism "$name_pf" "$gpus_a" "$C/prism.json" "$rep" \
      > "$OUT/$name_pf/run_output.log" 2>&1 &
  local pid_pf=$!

  # ours on pair B (with step logging)
  env $OURS_ENV \
      PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$name_ours" PRISM_STEP_LOG_RUN="$name_ours" \
      PRISM_SLO_BASE="$slo_base" \
      PRISM_PROMPTS="$prompts" SEED=$seed \
      OUT="$OUT" \
      bash "$R" prism "$name_ours" "$gpus_b" "$C/prism.json" "$rep" \
      > "$OUT/$name_ours/run_output.log" 2>&1 &
  local pid_ours=$!

  wait $pid_pf 2>/dev/null || true
  wait $pid_ours 2>/dev/null || true

  local t_end=$(date +%s)
  local elapsed=$(( t_end - t_start ))
  log "END $name_pf status=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "END $name_ours status=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

log "Phase 2 queue start"

# ==== Baselines ====
# Long-context baselines
if [ ! -s "$OUT/base_long.json" ]; then
  if [ -s "$KVD/base_long.json" ]; then
    cp "$KVD/base_long.json" "$OUT/base_long.json"
    log "copied base_long.json from repo"
  elif [ -s ~/phase1_results/base_long.json ]; then
    cp ~/phase1_results/base_long.json "$OUT/base_long.json"
    log "copied base_long.json from phase1_results"
  elif [ -s ~/pd_phase3/base_long.json ]; then
    cp ~/pd_phase3/base_long.json "$OUT/base_long.json"
    log "copied base_long.json from pd_phase3"
  else
    log "measuring long-context baselines"
    cleanup_between
    for g in 0 1 2 3; do
      ( for k in $((g + 1)) $((g + 5)); do
          env PRISM_PROMPTS="$W_LONG/prompts_s0.json" \
            bash "$R" static "solo-long-model_$k" "$g" "$C/solo_model_$k.json" 1
        done ) &
      sleep 20
    done
    wait
    python3 "$REF/attain.py" base "$OUT"/solo-long-model_[0-9] --out "$OUT/base_long.json" >> "$OUT/queue.log" 2>&1
  fi
fi
[ -s "$OUT/base_long.json" ] || die "NO_BASE_LONG"

# ==== Block 1: Long-context ====
log "BLOCK_LONG: prismfix || ours, long-context (workloads_60), 1x-4x, seeds 0-3"

for rep in 1 2 3 4; do
  for seed in 0 1 2 3; do
    run_paired lc60 "$OUT/base_long.json" "$W_LONG" "$rep" "$seed"
  done
done
log "BLOCK_LONG_DONE"

# ==== Short-answer workload generation ====
if [ ! -s "$W_SHORT/prompts_s0.json" ]; then
  log "generating short-answer workloads (--docs 60 --zipf 0.6 --out-min 16 --out-max 64)"
  bash "$KVD/longctx_box.sh" "$KVD" "workloads_short" --docs 60 --zipf 0.6 --out-min 16 --out-max 64 \
    >> "$OUT/queue.log" 2>&1 || die "workload generation failed"
  log "short-answer workloads generated"
fi
for s in 0 1 2 3; do
  [ -s "$W_SHORT/prompts_s${s}.json" ] || die "MISSING $W_SHORT/prompts_s${s}.json"
done

# Short-answer baselines
if [ ! -s "$OUT/base_short.json" ]; then
  log "measuring short-answer baselines"
  cleanup_between
  for g in 0 1 2 3; do
    ( for k in $((g + 1)) $((g + 5)); do
        env PRISM_PROMPTS="$W_SHORT/prompts_s0.json" OUT="$OUT" \
          bash "$R" static "solo-short-model_$k" "$g" "$C/solo_model_$k.json" 1
      done ) &
    sleep 20
  done
  wait
  python3 "$REF/attain.py" base "$OUT"/solo-short-model_[0-9] --out "$OUT/base_short.json" >> "$OUT/queue.log" 2>&1
fi
[ -s "$OUT/base_short.json" ] || die "NO_BASE_SHORT"

# ==== Block 2: Short-answer ====
log "BLOCK_SHORT: prismfix || ours, short-answer, 1x-4x, seeds 0-3"

for rep in 1 2 3 4; do
  for seed in 0 1 2 3; do
    run_paired sa "$OUT/base_short.json" "$W_SHORT" "$rep" "$seed"
  done
done
log "BLOCK_SHORT_DONE"

# ==== Block 3: Retry 1x pairs that hit the model_8 tail hang ====
# The benchmark's 6-hour per-request timeout let 2 model_8 requests hang
# indefinitely. Fixed by reducing AIOHTTP_TIMEOUT to 600 s. Timed-out
# requests count as SLO misses. Retry all 1x seeds that failed.
log "BLOCK_RETRY: re-run 1x pairs with 600 s per-request timeout"
for _seed in 0 1 2 3; do
  for _d in "$OUT/lc60-prismfix-r1-s${_seed}" "$OUT/lc60-ours-r1-s${_seed}"; do
    [ -f "$_d/status.txt" ] && {
      _st=$(cat "$_d/status.txt")
      case "$_st" in BENCH_FAILED*) rm -f "$_d/status.txt"; log "cleared $_d status ($_st)" ;; esac
    }
  done
  run_paired lc60 "$OUT/base_long.json" "$W_LONG" 1 "$_seed"
done
log "BLOCK_RETRY_DONE"

# ---- Summary ----
log "Phase 2 grid complete."
log "ALL_DONE"
