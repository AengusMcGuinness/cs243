#!/usr/bin/env bash
# Phase 1: cap calibration runs with step logging on every run.
#
# (a) ours || prismfix, 3x seed 0 — step log gives per-model experienced TPOT
#     and decode KV tokens needed to calibrate static cap.
#     Also backfill Night 0 missing runs: ours 3x s0, all seed 1 at 2x/3x.
# (b) ours+AIMD (PRISM_TPOT_CAP=1) || prismfix, 2x and 3x, seeds 0 and 1.
# (c) ours+static (PRISM_KV_TOKEN_CAP=<p50>) || prismfix, 2x and 3x, seeds 0 and 1.
#
# PRISM_STEP_LOG=1 on every run. Step logs write to $OUT/<name>/.
# No shutdown at end (attended session).
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=$KVD/workloads_60

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/Prism/sglang_prism"
export OUT=${OUT:-$HOME/phase1_results} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=1500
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
# Copy base_long.json from Night 0 results if not present
if [ ! -s "$PRISM_SLO_BASE" ]; then
  if [ -s "$HOME/n0_results/base_long.json" ]; then
    cp "$HOME/n0_results/base_long.json" "$PRISM_SLO_BASE"
    log "copied base_long.json from n0_results"
  else
    log "FATAL: no base_long.json anywhere"; exit 1
  fi
fi

# Step logging on every run
export PRISM_STEP_LOG=1

log "Phase 1 queue start"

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
      log "$(env "${@:3}" bash "$R" prism "$1" 0,1 "$C/prism.json" "$2")"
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
      log "$(env "${@:3}" bash "$R" prism "$1" 2,3 "$C/prism.json" "$2")"
      log "END $1 status=$(cat "$OUT/$1/status.txt" 2>/dev/null || echo UNKNOWN)"
    done
  ) &
  PB=$!
  wait $PA $PB
  log "BLOCK ${block_name}_DONE"
}

# ---- (a) ours || prismfix: 3x seed 0 (Night 0 missing), plus backfill 2x/3x seed 1 ----
# Night 0 completed: prismfix 2x s0, ours 2x s0, prismfix 3x s0.
# Missing: ours 3x s0, prismfix 2x s1, ours 2x s1, prismfix 3x s1, ours 3x s1.
A_a=(); B_a=(); i=0
for spec in "3 0" "2 1" "3 1"; do
  rep=${spec% *}; seed=${spec#* }
  p="lc60-prismfix-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
  o="lc60-ours-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS"
  if [ $((i % 2)) = 0 ]; then A_a+=("$p"); B_a+=("$o"); else A_a+=("$o"); B_a+=("$p"); fi
  i=$((i + 1))
done
run_paired "A_backfill" A_a B_a

# ---- Extract per-model p50 decode KV tokens from ours runs for static cap ----
log "Extracting per-model p50 decode KV tokens from ours runs"
source "$HOME/prism-exp/prism-venv/bin/activate" 2>/dev/null || true
KV_CAP=$(python3 - "$OUT" <<'PYEOF'
import glob, json, os, sys, numpy as np
results_dir = sys.argv[1]
# Collect per-model decode KV tokens from ours 3x runs ONLY (calibrate from 3x)
model_kv = {}
for f in sorted(glob.glob(os.path.join(results_dir, "lc60-ours-r3-*", "*steplog*.jsonl"))):
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                continue
            if s.get("step") in ("decode", "mixed"):
                m = s["model"]
                model_kv.setdefault(m, []).append(s["kv_tokens"])

if not model_kv:
    print("0", file=sys.stderr)
    print("0")
    sys.exit(0)

# Per-model p50
p50s = {}
for m in sorted(model_kv):
    arr = np.array(model_kv[m])
    p50 = int(np.percentile(arr, 50))
    p50s[m] = p50
    print(f"  {m}: p50={p50} (n={len(arr)})", file=sys.stderr)

# Use overall p50 as a single cap value (per-model caps need model-specific env vars)
all_kv = []
for v in model_kv.values():
    all_kv.extend(v)
overall_p50 = int(np.percentile(all_kv, 50))
print(f"  Overall p50: {overall_p50}", file=sys.stderr)
print(overall_p50)
PYEOF
)
log "Per-model p50 decode KV tokens (static cap): $KV_CAP"

# ---- (b) ours+AIMD || prismfix: 2x and 3x, seeds 0 and 1 ----
A_b=(); B_b=(); i=0
for seed in 0 1; do
  for rep in 2 3; do
    p="lc60-prismfix-aimd-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $FIXED"
    o="lc60-aimd-r$rep-s$seed $rep PRISM_PROMPTS=$W/prompts_s$seed.json $OURS PRISM_TPOT_CAP=1"
    if [ $((i % 2)) = 0 ]; then A_b+=("$p"); B_b+=("$o"); else A_b+=("$o"); B_b+=("$p"); fi
    i=$((i + 1))
  done
done
run_paired "B_AIMD" A_b B_b

# ---- (c) ours+static || prismfix: 2x and 3x, seeds 0 and 1 ----
if [ "$KV_CAP" -gt 0 ] 2>/dev/null; then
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
else
  log "SKIP block C: no KV cap value from step logs"
fi

# ---- (d) ours || prismfix 2x seed 0 with step logging (Night 0 had none) ----
A_d=(); B_d=()
p="lc60-prismfix-r2-s0-log 2 PRISM_PROMPTS=$W/prompts_s0.json $FIXED"
o="lc60-ours-r2-s0-log 2 PRISM_PROMPTS=$W/prompts_s0.json $OURS"
A_d+=("$p"); B_d+=("$o")
run_paired "D_2x_steplog" A_d B_d

log "Phase 1 queue DONE — no shutdown (attended session)"
