#!/usr/bin/env bash
# Phase 1: cap calibration runs with step logging on every run.
#
# Block order (decision-relevant first):
#   A1) ours || prismfix, 3x seed 0 — step log for static cap calibration
#   B)  ours+AIMD || prismfix, 2x and 3x, seeds 0 and 1
#   C)  ours+static || prismfix, 2x and 3x, seeds 0 and 1
#   A2) backfill: ours || prismfix, 2x seed 1 and 3x seed 1
#   D)  ours || prismfix, 2x seed 0 with step logging (Night 0 had none)
#
# Timing estimate (13 min/2x slot, 20 min/3x slot, 40 min/hung):
#   A1: 1 slot at 3x  = 20 min
#   B:  2 at 2x + 2 at 3x = 66 min
#   C:  2 at 2x + 2 at 3x = 66 min
#   A2: 1 at 2x + 1 at 3x = 33 min
#   D:  1 at 2x  = 13 min
#   Total: ~198 min = 3.3 hr
#
# PRISM_STEP_LOG=1 on every run. No shutdown at end (attended session).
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
if [ ! -s "$PRISM_SLO_BASE" ]; then
  if [ -s "$HOME/n0_results/base_long.json" ]; then
    cp "$HOME/n0_results/base_long.json" "$PRISM_SLO_BASE"
    log "copied base_long.json from n0_results"
  else
    log "FATAL: no base_long.json anywhere"; exit 1
  fi
fi

export PRISM_STEP_LOG=1

# ---- Preflight: abort early if anything is missing ----
source "$KVD/../common/preflight.sh"
preflight_check "$R" "$C/prism.json" "$W/prompts_s0.json" "$W/prompts_s1.json" "$PRISM_SLO_BASE"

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

# ---- A1: ours || prismfix 3x seed 0 (for static cap calibration) ----
A_a1=(); B_a1=()
p="lc60-prismfix-r3-s0 3 PRISM_PROMPTS=$W/prompts_s0.json $FIXED"
o="lc60-ours-r3-s0 3 PRISM_PROMPTS=$W/prompts_s0.json $OURS"
A_a1+=("$p"); B_a1+=("$o")
run_paired "A1_3x_s0" A_a1 B_a1

# ---- Extract per-model p50 decode KV tokens from 3x ours step logs ----
log "Extracting per-model p50 decode KV tokens from ours 3x step logs"
source "$HOME/prism-exp/prism-venv/bin/activate" 2>/dev/null || true
KV_CAP=$(python3 - "$OUT" <<'PYEOF'
import glob, json, os, sys, numpy as np
results_dir = sys.argv[1]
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

p50s = {}
for m in sorted(model_kv):
    arr = np.array(model_kv[m])
    p50 = int(np.percentile(arr, 50))
    p50s[m] = p50
    print(f"  {m}: p50={p50} (n={len(arr)})", file=sys.stderr)

all_kv = []
for v in model_kv.values():
    all_kv.extend(v)
overall_p50 = int(np.percentile(all_kv, 50))
print(f"  Overall p50: {overall_p50}", file=sys.stderr)
print(overall_p50)
PYEOF
)
log "Per-model p50 decode KV tokens (static cap): $KV_CAP"

# ---- B: ours+AIMD || prismfix, 2x and 3x, seeds 0 and 1 ----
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

# ---- C: ours+static || prismfix, 2x and 3x, seeds 0 and 1 ----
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

# ---- D: ours || prismfix 2x s0 with step logging (Night 0 had none) ----
A_d=(); B_d=()
p="lc60-prismfix-r2-s0-log 2 PRISM_PROMPTS=$W/prompts_s0.json $FIXED"
o="lc60-ours-r2-s0-log 2 PRISM_PROMPTS=$W/prompts_s0.json $OURS"
A_d+=("$p"); B_d+=("$o")
run_paired "D_2x_steplog" A_d B_d

log "Phase 1 queue DONE — no shutdown (attended session)"
