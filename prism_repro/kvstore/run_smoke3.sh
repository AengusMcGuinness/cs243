#!/bin/bash
# Smoke test for AIMD TPOT cap (Session 4b).
# 3 runs: cap off, cap on (AIMD), static KV token cap.
# 2 models on 1 L4, 3x load, ~300s truncated trace.
set -eux
source ~/prism-exp/exp/scripts/env.sh
KVD=~/cs243/prism_repro/kvstore
REF=~/cs243/prism_repro/ref
W=$KVD/workloads
export OUT=~/tpot_smoke3
export RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=600
export PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1
export PRISM_SLO_BASE=$OUT/base_long.json
export TIME_SCALE=0.5

rm -f /dev/shm/prism_*
mkdir -p "$OUT"

# Copy base_long.json if not already there
[ -f "$OUT/base_long.json" ] || cp "$KVD/base_long.json" "$OUT/base_long.json"

# 2-model config
python3 -c "
import json; c=json.load(open('$REF/configs/prism.json'))
c=[m for m in c if m['model_name'] in ('model_1','model_2')]
for m in c: m['init_placements'][0]['gpu_ids']=[0]; m['init_placements'][0]['max_memory_pool_size']=5
json.dump(c, open('$OUT/cfg_smoke.json','w'), indent=1)"

cleanup() {
  ps aux | grep -E 'sglang|mooncake' | grep -v grep | awk '{print $2}' | xargs kill -9 2>/dev/null || true
  sleep 5; rm -f /dev/shm/prism_*
}

COMMON="KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4 PRISM_VALVE=1 PRISM_STEP_LOG=1"

# Run 1: cap OFF
echo "=== RUN 1: cap OFF, 3x ==="
mkdir -p "$OUT/nocap"
env $COMMON PRISM_STEP_LOG_DIR="$OUT/nocap" PRISM_STEP_LOG_RUN=nocap \
  PRISM_TPOT_CAP=0 PRISM_PROMPTS="$W/prompts_s0.json" \
  bash "$REF/run_ref.sh" prism "nocap" 0 "$OUT/cfg_smoke.json" 3
cleanup

# Determine static cap from nocap p50 KV tokens per model
source ~/prism-exp/prism-venv/bin/activate
STATIC_CAP=$(python3 -c "
import json, numpy as np
steps = [json.loads(l) for l in open('$OUT/nocap/nocap_steplog_g0.jsonl')]
kv = [s['kv_tokens'] for s in steps if s['step'] in ('decode','mixed') and s['kv_tokens'] > 0]
print(int(np.percentile(kv, 50))) if kv else print(3000)
")
echo "Static cap from nocap p50: $STATIC_CAP"
echo "$STATIC_CAP" > "$OUT/static_cap_value.txt"

# Run 2: cap ON (AIMD)
echo "=== RUN 2: AIMD cap ON, 3x ==="
mkdir -p "$OUT/aimd"
env $COMMON PRISM_STEP_LOG_DIR="$OUT/aimd" PRISM_STEP_LOG_RUN=aimd \
  PRISM_TPOT_CAP=1 PRISM_PROMPTS="$W/prompts_s0.json" \
  bash "$REF/run_ref.sh" prism "aimd" 0 "$OUT/cfg_smoke.json" 3
cleanup

# Run 3: static KV token cap
echo "=== RUN 3: static cap=$STATIC_CAP, 3x ==="
mkdir -p "$OUT/static"
env $COMMON PRISM_STEP_LOG_DIR="$OUT/static" PRISM_STEP_LOG_RUN=static \
  PRISM_TPOT_CAP=0 PRISM_KV_TOKEN_CAP=$STATIC_CAP PRISM_PROMPTS="$W/prompts_s0.json" \
  bash "$REF/run_ref.sh" prism "static_cap" 0 "$OUT/cfg_smoke.json" 3
cleanup

# Analysis
echo "=== ANALYSIS ==="
source ~/prism-exp/prism-venv/bin/activate
for d in nocap aimd static; do
  logdir="$OUT/$d"
  [ -d "$logdir" ] || continue
  echo ""
  echo "============================================"
  echo "--- $d ---"
  echo "============================================"
  python3 "$KVD/step_stats.py" "$logdir" --run "$d" 2>&1 | tee "$OUT/${d}_step_stats.txt"
  logf=$(ls "$logdir"/*steplog*.jsonl 2>/dev/null | head -1)
  if [ -n "$logf" ]; then
    n=$(wc -l < "$logf")
    echo "step log total lines: $n"
    echo "rows per model:"
    python3 -c "
import json, collections
c = collections.Counter()
for line in open('$logf'):
    r = json.loads(line)
    c[r['model']] += 1
for m, n in sorted(c.items()):
    print(f'  {m}: {n}')
"
  fi
  # Status
  for sd in "$logdir" "$OUT/${d}_cap" "$OUT/static_cap"; do
    [ -f "$sd/status.txt" ] && echo "status: $(cat "$sd/status.txt")"
  done
  # AIMD events
  if grep -rq "tpot_cap.*MD " "$logdir/" 2>/dev/null; then
    echo "AIMD MD events:"
    grep -rh "tpot_cap.*MD " "$logdir/" 2>/dev/null | head -5
  fi
done

echo ""
echo "=== SMOKE3_DONE ==="
