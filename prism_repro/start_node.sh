#!/usr/bin/env bash
# Start one GPU's engines for the Prism setup: every model this GPU may host gets a vLLM
# engine with kvcached and sleep mode. Engines start one at a time and are put to sleep
# (level 1: weights to host RAM) right after startup, so the next one has room to load.
# The controller then wakes whichever models it wants active.
# Usage: bash prism_repro/start_node.sh OUT_DIR key=model_dir:port ...
# Engines run in their own process groups; their PIDs are written to OUT_DIR/engines.pids.
set -uo pipefail
out=${1:?out dir}; shift
venv=${PR_VENV:-/home/ubuntu/prism-venv}
mkdir -p "$out"
: > "$out/engines.pids"
for spec in "$@"; do
  key=${spec%%=*}; rest=${spec#*=}; model=${rest%:*}; port=${rest##*:}
  setsid env PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1 VLLM_SERVER_DEV_MODE=1 \
    ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_IPC_NAME="$key" \
    KVCACHED_GPU_UTILIZATION="${PR_KVCACHED_UTIL:-0.95}" \
    "$venv/bin/vllm" serve "$model" --port "$port" --served-model-name "$key" \
    --max-model-len "${PR_MAX_MODEL_LEN:-4096}" --no-enable-prefix-caching \
    --enable-sleep-mode > "$out/server-$key.log" 2>&1 < /dev/null &
  pid=$!
  echo "$pid $key $port" >> "$out/engines.pids"
  until curl -sf -m 2 "localhost:$port/health" > /dev/null; do
    kill -0 $pid 2>/dev/null || { echo "STARTUP_FAILED $key"; tail -20 "$out/server-$key.log"; exit 1; }
    sleep 2
  done
  curl -sf -X POST "localhost:$port/sleep?level=1" > /dev/null || { echo "SLEEP_FAILED $key"; exit 1; }
  echo "ready (asleep): $key :$port  gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
done
echo NODE_READY
