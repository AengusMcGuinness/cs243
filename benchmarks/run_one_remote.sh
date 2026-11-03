#!/usr/bin/env bash
set -uo pipefail

# Run on the temporary GPU host after installing vLLM, kvcached and Mooncake.
# Usage: bash run_one_remote.sh baseline|kvcached|mooncake|hybrid llama|qwen [default|pressure]
#   hybrid:   kvcached's elastic GPU pool plus Mooncake Store as the offload tier.
#   default:  0.85 GPU memory, unique-prefix and shared-prefix phases.
#   pressure: 1 GiB KV budget, long distinct prompts sent twice, so the second
#             round only avoids prefill if KV survived eviction (or was offloaded).
mode=${1:?mode required}
model_key=${2:?model key required}
scenario=${3:-default}
case "$mode" in baseline|kvcached|mooncake|hybrid) ;; *) exit 2 ;; esac
case "$scenario" in default|pressure) ;; *) exit 2 ;; esac
case "$model_key" in
  llama) model=/home/ubuntu/weights/Llama-3.2-1B-Instruct ;;
  qwen) model=/home/ubuntu/weights/Qwen3.5-0.8B ;;
  *) exit 2 ;;
esac

venv=/home/ubuntu/cs243-venv
out=${BENCH_OUT_ROOT:-/home/ubuntu/results}/${scenario}/${mode}-${model_key}
rm -rf "$out"
mkdir -p "$out"
server_pid=''
master_pid=''
monitor_pid=''

cleanup() {
  if [[ -n $monitor_pid ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
  if [[ -n $server_pid ]]; then kill -- -"$server_pid" 2>/dev/null || true; fi
  if [[ -n $master_pid ]]; then kill -- -"$master_pid" 2>/dev/null || true; fi
  sleep 5
}
trap cleanup EXIT INT TERM

env_args=(PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
vllm_args=(
  serve "$model" --host 127.0.0.1 --port 8000 --max-model-len 4096
  --dtype bfloat16
)
if [[ $scenario == pressure ]]; then
  vllm_args+=(--kv-cache-memory-bytes 1G)
  # Qwen3.5 has Mamba cache blocks alongside attention KV. With a 1 GiB KV
  # cap, baseline reports 160 Mamba blocks while kvcached reports 85; vLLM's
  # default 256 max sequences aborts. Use 64 in every mode, above concurrency 4.
  if [[ $model_key == qwen ]]; then
    vllm_args+=(--max-num-seqs 64)
  fi
fi
if [[ $mode == kvcached || $mode == hybrid ]]; then
  env_args+=(ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_GPU_UTILIZATION=0.85)
  if [[ $model_key == qwen ]]; then
    env_args+=(KVCACHED_CONTIGUOUS_LAYOUT=false)
  fi
elif [[ $scenario == default ]]; then
  vllm_args+=(--gpu-memory-utilization 0.85)
fi
if [[ $mode == mooncake || $mode == hybrid ]]; then
  env_args+=(MOONCAKE_CONFIG_PATH=/home/ubuntu/mooncake-local.json)
  vllm_args+=(--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}')
  setsid "$venv/bin/mooncake_master" --port 50063 > "$out/master.log" 2>&1 < /dev/null &
  master_pid=$!
  sleep 3
fi

printf '%q ' env "${env_args[@]}" "$venv/bin/vllm" "${vllm_args[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
launched=$(date +%s.%N)
setsid env "${env_args[@]}" "$venv/bin/vllm" "${vllm_args[@]}" > "$out/server.log" 2>&1 < /dev/null &
server_pid=$!

ready=0
for ((i=0; i<600; i++)); do
  if curl --silent --fail --max-time 2 http://127.0.0.1:8000/health > /dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
  sleep 1
done
if [[ $ready != 1 ]]; then
  echo 'STARTUP_FAILED' > "$out/status.txt"
  tail -40 "$out/server.log"
  exit 1
fi
echo "$(date +%s.%N) - $launched" | bc > "$out/startup_s.txt"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/idle_gpu_mib.txt"

(while kill -0 "$server_pid" 2>/dev/null; do
  printf '%s,' "$(date +%s)"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 1
done) > "$out/gpu_memory_mib.csv" &
monitor_pid=$!

if [[ $scenario == pressure ]]; then
  phases=(reuse)
  client_args=(--requests 64 --concurrency 4 --input-tokens 1536 --output-tokens 16)
else
  phases=(unique shared)
  client_args=(--requests 96 --concurrency 8 --input-tokens 512 --output-tokens 64)
fi

status=0
curl --silent --fail --max-time 5 http://127.0.0.1:8000/metrics \
  > "$out/vllm_metrics_before.prom" || true
if [[ $mode == mooncake || $mode == hybrid ]]; then
  curl --silent --fail --max-time 5 http://127.0.0.1:9003/metrics \
    > "$out/master_metrics_before.prom" || true
fi
for phase in "${phases[@]}"; do
  timeout 900 "$venv/bin/python" /home/ubuntu/serve_compare.py \
    --model "$model" --port 8000 --phase "$phase" "${client_args[@]}" \
    --output "$out/${phase}.json" > "$out/${phase}.log" 2>&1 || status=1
done
if [[ $scenario == default && $model_key == qwen ]]; then
  # vLLM uses a 544-token hybrid cache block for this snapshot; the 512-token
  # shared phase above cannot reuse a whole block. This phase crosses it.
  timeout 900 "$venv/bin/python" /home/ubuntu/serve_compare.py \
    --model "$model" --port 8000 --phase shared \
    --requests 96 --concurrency 8 --input-tokens 1024 --output-tokens 64 \
    --output "$out/shared_long.json" > "$out/shared_long.log" 2>&1 || status=1
fi
curl --silent --fail --max-time 5 http://127.0.0.1:8000/metrics \
  > "$out/vllm_metrics_after.prom" || true
if [[ $mode == mooncake || $mode == hybrid ]]; then
  curl --silent --fail --max-time 5 http://127.0.0.1:9003/metrics \
    > "$out/master_metrics_after.prom" || true
fi
if [[ $status == 0 ]]; then
  echo 'OK' > "$out/status.txt"
else
  echo 'BENCHMARK_FAILED' > "$out/status.txt"
fi
cat "$out/status.txt"
exit "$status"
