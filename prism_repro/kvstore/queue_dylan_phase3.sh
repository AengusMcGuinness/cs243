#!/usr/bin/env bash
# Phase 3 grid (professor's PD experiment): three memory-sharing strategies
# inside disaggregated prefill/decode pools, all with Mooncake KV handoff.
#
# Core arms: PD+S-Partition, PD+kvcached-only, PD+ours (uncapped)
# Loads: 2x, 4x (optional 6x)
# Seeds: 0, 1, 2
# Cap ablation: PD+ours (uncapped) vs PD+ours+cap (AIMD v2) at 4x, seeds 0-1
# All runs sequential (PD uses all 4 GPUs).
#
# No shutdown at the end — the caller decides when to stop the box.
#
#   queue_dylan_phase3.sh KVD_DIR
#     KVD_DIR: path to prism_repro/kvstore (e.g. .)
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
W=${WL_DIR:-$KVD/workloads_60}

# ---- Preflight ----
source "$KVD/../common/preflight.sh"
preflight_check "$KVD/run_pd.sh" "$C/prism.json" "$C/static.json" "$C/elastic.json" \
                "$W/prompts_s0.json" "$W/prompts_s1.json" "$W/prompts_s2.json"
# Verify decode-pool configs exist (or will be generated below); also check pickle
for extra in "$C/static_decode.json" "$C/elastic_decode.json"; do
  [ -s "$extra" ] || echo "NOTE: $extra missing, will generate below"
done

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
# run_pd.sh's watchdog (RUN_WATCHDOG, default 3000 s) is the authoritative timeout.
export OUT=${OUT:-$HOME/pd_phase3} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
export PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3
# Step log on every Prism run (ours / ours+cap arms)
export PRISM_STEP_LOG=1
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
die() { log "FATAL: $*"; exit 1; }

cleanup_all() {
  pkill -f mooncake_master 2>/dev/null || true
  pkill -f sglang 2>/dev/null || true
  pkill -f 'redis-server' 2>/dev/null || true
  # Free torch.distributed MASTER_PORT (survives sglang kills)
  for mp in 29500 29502; do fuser -k "$mp/tcp" 2>/dev/null || true; done
  sleep 5
}

log "Phase 3 queue start"

# ---- Baselines ----
if [ ! -s "$OUT/base_long.json" ]; then
  if [ -s "$KVD/base_long.json" ]; then
    cp "$KVD/base_long.json" "$OUT/base_long.json"
    log "copied base_long.json from repo"
  elif [ -s ~/phase1_results/base_long.json ]; then
    cp ~/phase1_results/base_long.json "$OUT/base_long.json"
    log "copied base_long.json from phase1_results"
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
    python3 "$REF/attain.py" base "$OUT"/solo-long-model_[0-9] --out "$OUT/base_long.json" >> "$OUT/queue.log" 2>&1
  fi
fi
[ -s "$OUT/base_long.json" ] || die "NO_BASE_LONG"
export PRISM_SLO_BASE=$OUT/base_long.json

# ---- Generate decode-specific configs ----
# Decode pool doesn't run long prefills, so it can use larger KV budgets.
# Values determined in smoke (Session 6); back off on OOM.
DECODE_STATIC_KV=${PD_DECODE_STATIC_KV:-8,9}
DECODE_ELASTIC_CAP=${PD_DECODE_ELASTIC_CAP:-14}
if [ ! -s "$C/static_decode.json" ] || [ ! -s "$C/elastic_decode.json" ]; then
  log "generating decode-pool configs (static_kv=$DECODE_STATIC_KV, elastic_cap=$DECODE_ELASTIC_CAP)"
  python3 "$REF/make_configs.py" "$REF/prism_trace.json" "$C" \
    --static-kv-gb "$DECODE_STATIC_KV" --elastic-cap-gb "$DECODE_ELASTIC_CAP" >> "$OUT/queue.log" 2>&1
  mv "$C/static.json" "$C/static_decode.json"
  mv "$C/elastic.json" "$C/elastic_decode.json"
  rm -f "$C/prism.json"
  python3 "$REF/make_configs.py" "$REF/prism_trace.json" "$C" >> "$OUT/queue.log" 2>&1
fi

# ---- Store/handoff settings (identical for every PD arm) ----
# Every arm uses the same Mooncake store settings for the prefill-to-decode handoff.
# PD_SEG_GB sets PRISM_KV_MC_SEGMENT_GB inside run_pd.sh. Only memory sharing differs.
export PD_SEG_GB=4

# ---- Per-arm env var sets (from PLAN.md §1) ----
# S-Partition: prefill static.json (4/5 GiB), decode static_decode.json.
SPART_ENV="PD_SHARING=spart PD_CFG_DECODE=$C/static_decode.json"

# kvcached-only: prefill elastic.json (10 GiB cap), decode elastic_decode.json.
KVCACHED_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode.json"

# Ours (uncapped): full Prism + store, no TPOT cap. Prism-specific flags only.
OURS_ENV="PD_SHARING=prism PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1"

# Ours+cap (AIMD v2): same as ours + cap flags. Ablation only.
CAP_ENV="$OURS_ENV PRISM_TPOT_CAP=1 PRISM_CAP_V2=1 PRISM_CAP_TTFT_FRAC=0.5 PRISM_CAP_FLOOR_GUARD=1"

# run_one ARM_LABEL SHARING_ENV REP SEED
run_one() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name (queue stopped)"; return; }
  cleanup_all
  local t_start=$(date +%s)
  log "START $name"
  mkdir -p "$OUT/$name"
  env $sharing_env \
      PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
      PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
      OUT="$OUT" \
      bash "$KVD/run_pd.sh" "$name" "$rep" > "$OUT/$name/run_output.log" 2>&1
  local t_end=$(date +%s)
  local elapsed=$(( t_end - t_start ))
  tail -1 "$OUT/$name/run_output.log" >> "$OUT/queue.log" 2>/dev/null
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

# ---- Core grid: 3 arms × {2x, 4x} × 3 seeds = 18 runs ----
log "BLOCK_CORE: spart / kvcached / ours (uncapped), 2x and 4x, seeds 0-2"

for rep in 2 4; do
  for seed in 0 1 2; do
    run_one spart    "$SPART_ENV"    "$rep" "$seed"
    run_one kvcached "$KVCACHED_ENV" "$rep" "$seed"
    run_one ours     "$OURS_ENV"     "$rep" "$seed"
  done
done
log "BLOCK_CORE_DONE"

# ---- Cap ablation: PD+ours vs PD+ours+cap at 4x, seeds 0-1 (4 runs) ----
log "BLOCK_CAP_ABLATION: ours vs ours+cap (AIMD v2) at 4x, seeds 0-1"
for seed in 0 1; do
  # Uncapped ours at 4x may already exist from core grid; run_pd.sh skips if OK
  run_one ours     "$OURS_ENV" 4 "$seed"
  run_one ours-cap "$CAP_ENV"  4 "$seed"
done
log "BLOCK_CAP_ABLATION_DONE"

# ---- Optional: 6x (skip with SKIP_6X=1) ----
if [ "${SKIP_6X:-0}" = 0 ]; then
  log "BLOCK_6X: optional 6x (3 arms × 3 seeds = 9 runs)"
  for seed in 0 1 2; do
    run_one spart    "$SPART_ENV"    6 "$seed"
    run_one kvcached "$KVCACHED_ENV" 6 "$seed"
    run_one ours     "$OURS_ENV"     6 "$seed"
  done
  log "BLOCK_6X_DONE"
else
  log "BLOCK_6X: skipped (SKIP_6X=1)"
fi

# ---- Summary ----
log "Phase 3 grid complete. Generating stats."
python3 "$KVD/pd_stats.py" "$OUT" "$PRISM_SLO_BASE" > "$OUT/stats_table.md" 2>&1
cat "$OUT/stats_table.md" >> "$OUT/queue.log"

log "ALL_DONE"
