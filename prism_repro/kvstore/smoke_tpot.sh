#!/usr/bin/env bash
# Smoke test for PRISM_STEP_LOG and PRISM_TPOT_CAP on a single GPU.
# Two models on GPU 0, long-context workload at 2x, ~5 min each.
# Run 1: cap off (baseline). Run 2: cap on.
#   bash smoke_tpot.sh KVSTORE_DIR
# Results in $OUT (default ~/tpot_smoke).
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
W=${WL_DIR:-$KVD/workloads}
[ -f "$W/prompts_s0.json" ] || { echo "ERROR: no workload at $W/prompts_s0.json"; exit 1; }

python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"

export OUT=${OUT:-$HOME/tpot_smoke}
export RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=300
export PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1
export PRISM_KV_MC_SEGMENT_GB=4
mkdir -p "$OUT"

# 2-model config on GPU 0
python3 -c "
import json; c=json.load(open('$REF/configs/prism.json'))
c=[m for m in c if m['model_name'] in ('model_1','model_2')]
for m in c: m['init_placements'][0]['gpu_ids']=[0]
json.dump(c, open('$OUT/cfg_smoke.json','w'), indent=1)"

# Solo baselines (quick, ~2 min)
if [ ! -s "$OUT/base.json" ]; then
  echo "[$(date -u +%H:%M:%S)] solo baselines"
  for k in 1 2; do
    env KVSTORE=none PRISM_PROMPTS="$W/prompts_s0.json" \
      bash "$REF/run_ref.sh" static "solo-model_$k" 0 "$OUT/cfg_smoke.json" 1
  done
  source "$HOME/prism-exp/prism-venv/bin/activate"
  python3 "$REF/attain.py" base "$OUT"/solo-model_[0-9] --out "$OUT/base.json"
fi
[ -s "$OUT/base.json" ] || { echo "NO_BASE"; exit 1; }
export PRISM_SLO_BASE=$OUT/base.json

OURS_ENV="KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1"

# --- Run 1: ours, cap OFF ---
echo "[$(date -u +%H:%M:%S)] === RUN 1: cap OFF ==="
env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/nocap" PRISM_STEP_LOG_RUN=nocap \
  PRISM_TPOT_CAP=0 PRISM_PROMPTS="$W/prompts_s0.json" \
  bash "$REF/run_ref.sh" prism "nocap" 0 "$OUT/cfg_smoke.json" 2

# --- Run 2: ours, cap ON ---
echo "[$(date -u +%H:%M:%S)] === RUN 2: cap ON ==="
env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/cap" PRISM_STEP_LOG_RUN=cap \
  PRISM_TPOT_CAP=1 PRISM_PROMPTS="$W/prompts_s0.json" \
  bash "$REF/run_ref.sh" prism "cap" 0 "$OUT/cfg_smoke.json" 2

# --- Analysis ---
echo "[$(date -u +%H:%M:%S)] === ANALYSIS ==="
source "$HOME/prism-exp/prism-venv/bin/activate"

# Step stats
for d in nocap cap; do
  echo "--- $d ---"
  python3 "$KVD/step_stats.py" "$OUT/$d" --run "$d" 2>&1 | tee "$OUT/${d}_step_stats.txt"
  n=$(wc -l < "$OUT/$d/${d}_steplog_g0.jsonl" 2>/dev/null || echo 0)
  echo "step log lines: $n"
done

# Check gating
if grep -rq "GATING" "$OUT/cap/" 2>/dev/null; then
  echo "GATING: engaged"
  grep -rh "GATING\|RESUME" "$OUT/cap/" 2>/dev/null | head -10
else
  echo "GATING: not triggered (expected at 2x with 2 models on 1 GPU)"
fi

echo "[$(date -u +%H:%M:%S)] SMOKE_DONE"
