#!/bin/bash
set -eux
source ~/prism-exp/exp/scripts/env.sh
KVD=~/cs243/prism_repro/kvstore
REF=~/cs243/prism_repro/ref
W=$KVD/workloads
export OUT=~/tpot_smoke
export RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 BENCH_TIMEOUT=600
export PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1
export PRISM_SLO_BASE=$OUT/base_long.json
export TIME_SCALE=0.5  # truncate 600s trace to ~300s

rm -f /dev/shm/prism_*

cleanup() {
  ps aux | grep -E 'sglang|mooncake' | grep -v grep | awk '{print $2}' | xargs kill -9 2>/dev/null || true
  sleep 5; rm -f /dev/shm/prism_*
}

# Run 1: cap OFF, rep=3 (3x load)
echo "=== RUN 1: cap OFF, 3x ==="
mkdir -p "$OUT/nocap"
env KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4 \
  PRISM_VALVE=1 PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/nocap" PRISM_STEP_LOG_RUN=nocap \
  PRISM_TPOT_CAP=0 PRISM_PROMPTS="$W/prompts_s0.json" \
  bash "$REF/run_ref.sh" prism "nocap" 0 "$OUT/cfg_smoke.json" 3
cleanup

# Run 2: cap ON, rep=3
echo "=== RUN 2: cap ON, 3x ==="
mkdir -p "$OUT/cap"
env KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4 \
  PRISM_VALVE=1 PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/cap" PRISM_STEP_LOG_RUN=cap \
  PRISM_TPOT_CAP=1 PRISM_PROMPTS="$W/prompts_s0.json" \
  bash "$REF/run_ref.sh" prism "cap" 0 "$OUT/cfg_smoke.json" 3
cleanup

# Run 3: if gating didn't engage, rerun with tight margin
if ! grep -rq "GATING" "$OUT/cap/server_internal.log" 2>/dev/null; then
  echo "=== RUN 3: cap ON with tight margin (0.3), 3x ==="
  mkdir -p "$OUT/cap_tight"
  env KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4 \
    PRISM_VALVE=1 PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/cap_tight" PRISM_STEP_LOG_RUN=cap_tight \
    PRISM_TPOT_CAP=1 PRISM_TPOT_MARGIN=0.3 PRISM_PROMPTS="$W/prompts_s0.json" \
    bash "$REF/run_ref.sh" prism "cap_tight" 0 "$OUT/cfg_smoke.json" 3
  cleanup
fi

# Analysis
echo "=== ANALYSIS ==="
source ~/prism-exp/prism-venv/bin/activate
for d in nocap cap cap_tight; do
  [ -d "$OUT/$d" ] || continue
  echo "--- $d step stats ---"
  python3 "$KVD/step_stats.py" "$OUT/$d" --run "$d" 2>&1 | tee "$OUT/${d}_step_stats.txt"
  logf="$OUT/$d/${d}_steplog_g0.jsonl"
  if [ -f "$logf" ]; then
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
  if grep -rq "tpot_cap.*GATING" "$OUT/$d/server_internal.log" 2>/dev/null; then
    echo "GATING: engaged"
    grep -rh "tpot_cap" "$OUT/$d/server_internal.log" 2>/dev/null | head -10
  elif grep -rq "tpot_cap" "$OUT/$d/server_internal.log" 2>/dev/null; then
    echo "tpot_cap initialized, no gating"
    grep -rh "tpot_cap" "$OUT/$d/server_internal.log" 2>/dev/null | head -3
  fi
done

echo "=== SMOKE_DONE ==="
