#!/usr/bin/env bash
# Phase 2 extras: ablations, multi-turn, burst/return.
# prismfix vs ours (uncapped) paired on GPU pairs 0,1 / 2,3.
# Same settings as Phase 2 main (600 s per-request timeout in benchmark.py).
#
# Order: (1) ablations, (2) multi-turn, (3) burst/return baselines, (4) burst/return.
#
#   queue_phase2_extras.sh KVD_DIR
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh

for sig in HUP INT TERM USR1 USR2; do
  trap "echo '[$(date -u +%H:%M:%S)] SIGNAL $sig' >> \"\$OUT/queue.log\"" $sig
done

source "$KVD/../common/preflight.sh"

W_LONG=${WL_LONG_DIR:-$KVD/workloads_60}
W_MULTI=${WL_MULTI_DIR:-$KVD/workloads_multi}
W_BURST=${WL_BURST_DIR:-$KVD/workloads_burst}

preflight_check "$R" "$C/prism.json" \
  "$W_LONG/prompts_s0.json" "$W_LONG/prompts_s1.json" \
  "$W_MULTI/prompts_s0.json" "$W_MULTI/prompts_s1.json" \
  "$W_BURST/prompts_s0.json" "$W_BURST/prompts_s1.json"

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/phase2_extras} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
die() { log "FATAL: $*"; exit 1; }

cleanup_between() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  sleep 5
  pkill -9 -f sglang 2>/dev/null || true
  sleep 10
}

PRISMFIX_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"

# run_paired WORKLOAD_NAME SLO_BASE WL_DIR REP SEED
run_paired() {
  local wl=$1 slo_base=$2 wl_dir=$3 rep=$4 seed=$5
  local name_pf="${wl}-prismfix-r${rep}-s${seed}"
  local name_ours="${wl}-ours-r${rep}-s${seed}"
  local prompts="$wl_dir/prompts_s${seed}.json"

  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name_pf + $name_ours (queue stopped)"; return; }
  cleanup_between

  local t_start=$(date +%s)
  log "START $name_pf || $name_ours (rep=$rep seed=$seed)"

  local gpus_a gpus_b
  if [ $((seed % 2)) -eq 0 ]; then gpus_a=0,1; gpus_b=2,3; else gpus_a=2,3; gpus_b=0,1; fi
  mkdir -p "$OUT/$name_pf" "$OUT/$name_ours"

  # 3-attempt startup retry per arm
  local _attempt _ok_pf=0 _ok_ours=0
  for _attempt in 1 2 3; do
    env $PRISMFIX_ENV PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_pf" "$gpus_a" "$C/prism.json" "$rep" \
      > "$OUT/$name_pf/run_output.log" 2>&1 &
    local pid_pf=$!
    env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$name_ours" PRISM_STEP_LOG_RUN="$name_ours" \
      PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_ours" "$gpus_b" "$C/prism.json" "$rep" \
      > "$OUT/$name_ours/run_output.log" 2>&1 &
    local pid_ours=$!
    wait $pid_pf 2>/dev/null || true
    wait $pid_ours 2>/dev/null || true

    local st_pf; st_pf=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)
    local st_ours; st_ours=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN)
    [ "$st_pf" != "STARTUP_FAILED" ] && _ok_pf=1
    [ "$st_ours" != "STARTUP_FAILED" ] && _ok_ours=1
    if [ "$_ok_pf" = 1 ] && [ "$_ok_ours" = 1 ]; then break; fi
    if [ "$_attempt" -lt 3 ]; then
      log "RETRY pair (pf=$st_pf ours=$st_ours, attempt $_attempt, waiting 20s)"
      [ "$st_pf" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_pf/status.txt"
      [ "$st_ours" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_ours/status.txt"
      cleanup_between
      sleep 20
    fi
  done

  local t_end=$(date +%s) elapsed=$(( $(date +%s) - t_start ))
  log "END $name_pf status=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "END $name_ours status=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

# run_ablation NAME EXTRA_ENV REP SEED
run_ablation() {
  local name=$1 extra_env=$2 rep=$3 seed=$4
  local full_name="abl-${name}-r${rep}-s${seed}"
  local prompts="$W_LONG/prompts_s${seed}.json"

  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $full_name (queue stopped)"; return; }
  cleanup_between

  local t_start=$(date +%s)
  log "START $full_name"
  mkdir -p "$OUT/$full_name"

  local gpus_a
  if [ $((seed % 2)) -eq 0 ]; then gpus_a=0,1; else gpus_a=2,3; fi

  local _attempt
  for _attempt in 1 2 3; do
    env $OURS_ENV $extra_env \
      PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$full_name" PRISM_STEP_LOG_RUN="$full_name" \
      PRISM_SLO_BASE="$OUT/base_long.json" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$full_name" "$gpus_a" "$C/prism.json" "$rep" \
      > "$OUT/$full_name/run_output.log" 2>&1
    local st; st=$(cat "$OUT/$full_name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$_attempt" -lt 3 ]; then
      log "RETRY $full_name (STARTUP_FAILED, attempt $_attempt)"
      rm -f "$OUT/$full_name/status.txt"
      cleanup_between
      sleep 20
      continue
    fi
    break
  done
  local elapsed=$(( $(date +%s) - t_start ))
  log "END $full_name status=$(cat "$OUT/$full_name/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

log "Phase 2 extras queue start"

# ==== Baselines ====
# Reuse Phase 2 baselines
for base in base_long.json base_short.json; do
  if [ ! -s "$OUT/$base" ]; then
    [ -s ~/phase2_results/$base ] && cp ~/phase2_results/$base "$OUT/$base" && log "copied $base"
  fi
done

# ==== Block 1: Ablations (long-context, 2x, seeds 0-1) ====
log "BLOCK_ABLATIONS: long-context 2x, seeds 0-1, ours base"
[ -s "$OUT/base_long.json" ] || die "NO_BASE_LONG"

# store off (KVSTORE=none, valve still on)
for s in 0 1; do run_ablation store-off "KVSTORE=none" 2 $s; done
# sync save (PRISM_KV_ASYNC=0)
for s in 0 1; do run_ablation sync-save "PRISM_KV_ASYNC=0" 2 $s; done
# prefetch off (PRISM_KV_PREFETCH=0)
for s in 0 1; do run_ablation prefetch-off "PRISM_KV_PREFETCH=0" 2 $s; done
# cap off (same as "ours" baseline — already in Phase 2 lc60-ours-r2-s{0,1}, skip)
log "BLOCK_ABLATIONS_DONE"

# ==== Block 2: Multi-turn (base.json baselines, then grid) ====
log "BLOCK_MULTI_TURN"

# Multi-turn baselines
if [ ! -s "$OUT/base_multi.json" ]; then
  log "measuring multi-turn baselines"
  cleanup_between
  for g in 0 1 2 3; do
    ( for k in $((g + 1)) $((g + 5)); do
        env PRISM_PROMPTS="$W_MULTI/prompts_s0.json" OUT="$OUT" \
          bash "$R" static "solo-multi-model_$k" "$g" "$C/solo_model_$k.json" 1
      done ) &
    sleep 20
  done
  wait
  python3 "$REF/attain.py" base "$OUT"/solo-multi-model_[0-9] --out "$OUT/base_multi.json" >> "$OUT/queue.log" 2>&1
  log "multi-turn baselines done"
fi
[ -s "$OUT/base_multi.json" ] || die "NO_BASE_MULTI"

for rep in 1 2 3 4; do
  for seed in 0 1 2 3; do
    run_paired mt "$OUT/base_multi.json" "$W_MULTI" "$rep" "$seed"
  done
done
log "BLOCK_MULTI_TURN_DONE"

# ==== Block 3: Burst/return ====
log "BLOCK_BURST_RETURN"

# Burst/return baselines: reuse short-answer baselines (same output length
# range 16-64 tokens, same models, same hardware). Burst prompts use
# PRISM_ARRIVALS (list format), incompatible with solo baseline measurement.
if [ ! -s "$OUT/base_burst.json" ]; then
  if [ -s "$OUT/base_short.json" ]; then
    cp "$OUT/base_short.json" "$OUT/base_burst.json"
    log "burst baselines: reusing base_short.json"
  else
    die "NO_BASE_BURST (and no base_short.json to reuse)"
  fi
fi

# Burst/return uses PRISM_ARRIVALS (make_burst_workload.py output is a list,
# not the trace-keyed dict). Override run_paired to set PRISM_ARRIVALS.
run_paired_burst() {
  local wl=$1 slo_base=$2 wl_dir=$3 rep=$4 seed=$5
  local name_pf="${wl}-prismfix-r${rep}-s${seed}"
  local name_ours="${wl}-ours-r${rep}-s${seed}"
  local prompts="$wl_dir/prompts_s${seed}.json"

  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name_pf + $name_ours (queue stopped)"; return; }
  cleanup_between

  local t_start=$(date +%s)
  log "START $name_pf || $name_ours (rep=$rep seed=$seed)"

  local gpus_a gpus_b
  if [ $((seed % 2)) -eq 0 ]; then gpus_a=0,1; gpus_b=2,3; else gpus_a=2,3; gpus_b=0,1; fi
  mkdir -p "$OUT/$name_pf" "$OUT/$name_ours"

  local _attempt _ok_pf=0 _ok_ours=0
  for _attempt in 1 2 3; do
    env $PRISMFIX_ENV PRISM_SLO_BASE="$slo_base" PRISM_ARRIVALS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_pf" "$gpus_a" "$C/prism.json" "$rep" \
      > "$OUT/$name_pf/run_output.log" 2>&1 &
    local pid_pf=$!
    env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$name_ours" PRISM_STEP_LOG_RUN="$name_ours" \
      PRISM_SLO_BASE="$slo_base" PRISM_ARRIVALS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_ours" "$gpus_b" "$C/prism.json" "$rep" \
      > "$OUT/$name_ours/run_output.log" 2>&1 &
    local pid_ours=$!
    wait $pid_pf 2>/dev/null || true
    wait $pid_ours 2>/dev/null || true

    local st_pf; st_pf=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)
    local st_ours; st_ours=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN)
    [ "$st_pf" != "STARTUP_FAILED" ] && _ok_pf=1
    [ "$st_ours" != "STARTUP_FAILED" ] && _ok_ours=1
    if [ "$_ok_pf" = 1 ] && [ "$_ok_ours" = 1 ]; then break; fi
    if [ "$_attempt" -lt 3 ]; then
      log "RETRY pair (pf=$st_pf ours=$st_ours, attempt $_attempt, waiting 20s)"
      [ "$st_pf" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_pf/status.txt"
      [ "$st_ours" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_ours/status.txt"
      cleanup_between
      sleep 20
    fi
  done

  local elapsed=$(( $(date +%s) - t_start ))
  log "END $name_pf status=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "END $name_ours status=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

# Burst uses PRISM_ARRIVALS which bypasses --replication. The workload already
# has arrivals at the default rate (~4.7 req/s over 600s). Run at 1x (rep=1)
# with all 4 seeds. Load scaling would need arrival-time division, deferred.
for seed in 0 1 2 3; do
  run_paired_burst br "$OUT/base_burst.json" "$W_BURST" 1 "$seed"
done
log "BLOCK_BURST_RETURN_DONE"

log "Phase 2 extras complete."
log "ALL_DONE"
