#!/usr/bin/env bash
set -uo pipefail

# Cost of getting a cached prefix back, by prompt length, on one Llama engine.
# For each length: send unique prompts one at a time (prefill from scratch),
# send them again (GPU prefix hit), shrink the engine with kvctl so kvcached
# evicts every cached prefix, restore the limit, and send them a third time.
# With BENCH_CPU_OFFLOAD=1 the third pass restores from CPU; without it, the
# third pass recomputes.
# Usage: BENCH_CPU_OFFLOAD=0|1 bash run_restore_sweep.sh
venv=/home/ubuntu/cs243-venv
model=/home/ubuntu/weights/Llama-3.2-1B-Instruct
lengths=(${BENCH_LENGTHS:-256 512 1024 2048 3584})
requests=${BENCH_REQUESTS:-16}
out=${BENCH_OUT_ROOT:-/home/ubuntu/results/sweep}/offload${BENCH_CPU_OFFLOAD:-0}
rm -rf "$out"
mkdir -p "$out"
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -- -"$pid" 2>/dev/null || true; done
  sleep 6
}
trap cleanup EXIT INT TERM

env_args=(PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_GPU_UTILIZATION=0.85
  KVCACHED_IPC_NAME=kvcached_llama KVCACHED_MAX_CACHED_TOKENS=200000
  KVCACHED_CPU_OFFLOAD=${BENCH_CPU_OFFLOAD:-0})
setsid env "${env_args[@]}" "$venv/bin/vllm" serve "$model" --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --dtype bfloat16 > "$out/server.log" 2>&1 < /dev/null &
pids+=($!)
for ((i=0; i<600; i++)); do
  curl --silent --fail --max-time 2 http://127.0.0.1:8000/health > /dev/null && break
  sleep 1
done

client() {
  local tag=$1 n=$2 name=$3
  timeout 900 "$venv/bin/python" /home/ubuntu/serve_compare.py --model "$model" --port 8000 \
    --phase unique --tag "$tag" --requests "$requests" --concurrency 1 \
    --input-tokens "$n" --output-tokens 1 --output "$out/${name}.json" > "$out/${name}.log" 2>&1
}

limit=$("$venv/bin/kvctl" list --json | "$venv/bin/python" -c 'import json,sys
print(next(p["limit_bytes"] for p in json.load(sys.stdin) if p["ipc"] == "kvcached_llama"))')
client warmup 512 warmup  # compile and cache-graph warmup, not reported
status=0
for n in "${lengths[@]}"; do
  client "len$n " "$n" "recompute-$n" || status=1
  client "len$n " "$n" "gpu-hit-$n" || status=1
  "$venv/bin/kvctl" limit kvcached_llama 64M >> "$out/kvctl.log" 2>&1
  sleep 3
  "$venv/bin/kvctl" limit kvcached_llama "$limit" >> "$out/kvctl.log" 2>&1
  sleep 1
  client "len$n " "$n" "after-shrink-$n" || status=1
done
if [[ $status == 0 ]]; then echo OK > "$out/status.txt"; else echo BENCHMARK_FAILED > "$out/status.txt"; fi
cat "$out/status.txt"
exit "$status"
