#!/usr/bin/env bash
# Measure vLLM sleep/wake with kvcached on this GPU: what a sleeping engine still holds
# (GPU and host memory), how long sleep and wake take, and that it serves after waking.
# Usage: bash prism_repro/probe_sleep.sh MODEL_DIR [LEVEL]
set -uo pipefail
model=${1:?model dir}
level=${2:-1}
venv=${PR_VENV:-/home/ubuntu/prism-venv}
port=8300
log=/tmp/probe_sleep.log
setsid env PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1 VLLM_SERVER_DEV_MODE=1 \
  ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_IPC_NAME=probe KVCACHED_GPU_UTILIZATION=0.9 \
  "$venv/bin/vllm" serve "$model" --port $port --served-model-name probe \
  --max-model-len 4096 --no-enable-prefix-caching --enable-sleep-mode > $log 2>&1 < /dev/null &
pid=$!
trap 'kill -- -$pid 2>/dev/null; sleep 3; kill -9 -- -$pid 2>/dev/null' EXIT
until curl -sf -m 2 localhost:$port/health > /dev/null; do
  kill -0 $pid 2>/dev/null || { echo ENGINE_DIED; tail -20 $log; exit 1; }; sleep 2
done
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
rss() { ps -o rss= -g $pid | awk '{s+=$1} END {printf "%.1f", s/1048576}'; }
ask() { curl -s -m 60 localhost:$port/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"probe","prompt":"The capital of France is","max_tokens":8,"temperature":0}' |
  python3 -c 'import json,sys; print(repr(json.load(sys.stdin)["choices"][0]["text"]))'; }
ms() { python3 -c "import time; print(int(time.time()*1000))"; }
echo "awake:  gpu ${GPU:-$(gpu)} MiB, host rss $(rss) GiB, answer $(ask)"
t=$(ms); curl -sf -X POST "localhost:$port/sleep?level=$level" > /dev/null; s=$(( $(ms) - t ))
sleep 2
echo "asleep (level $level): sleep took ${s} ms, gpu $(gpu) MiB, host rss $(rss) GiB"
for i in 1 2 3; do
  t=$(ms); curl -sf -X POST localhost:$port/wake_up > /dev/null; w=$(( $(ms) - t ))
  t=$(ms); a=$(ask); f=$(( $(ms) - t ))
  echo "wake $i: ${w} ms, first request ${f} ms, gpu $(gpu) MiB, answer $a"
  curl -sf -X POST "localhost:$port/sleep?level=$level" > /dev/null; sleep 2
done
echo PROBE_DONE
