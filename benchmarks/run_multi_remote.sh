#!/usr/bin/env bash
set -uo pipefail

# Two models co-located on one GPU: Llama on :8000, Qwen on :8001.
# Usage: bash run_multi_remote.sh baseline|kvcached|mooncake|hybrid
#   baseline/mooncake split the GPU statically (0.42 each); kvcached/hybrid let
#   both engines draw on one elastic 0.85 pool. Mooncake modes share one master.
# Phases:
#   both:   both models serve the same moderate load at once.
#   skewed: Llama gets a long-context burst while Qwen sits idle, so elastic
#           sharing can lend Qwen's unused KV memory to Llama.
#   warm-qwen/return-qwen: identical long Qwen prompts immediately before and
#           after the Llama burst, exposing whether its cached prefixes survive
#           cross-model GPU reclaim or restore from a lower tier.
# kvcached never lowers one engine's limit for another by itself. Set
# BENCH_RECLAIM_LIMIT (e.g. 256M) to act as the control plane: kvctl lowers
# each pool of the idle model to that limit BENCH_RECLAIM_DELAY_S seconds into
# the burst and restores the original limits before the return phase.
# BENCH_RECLAIM_QWEN_LIMIT is the older name for the same setting.
# BENCH_IDLE_MODEL=llama swaps the roles (Llama warms and returns, Qwen
# bursts). BENCH_CPU_OFFLOAD=1 enables kvcached's CPU retention of
# shrink-evicted prefixes in the idle model's engine.
mode=${1:?mode required}
case "$mode" in baseline|kvcached|mooncake|hybrid) ;; *) exit 2 ;; esac

llama_model=/home/ubuntu/weights/Llama-3.2-1B-Instruct
qwen_model=/home/ubuntu/weights/Qwen3.5-0.8B
idle=${BENCH_IDLE_MODEL:-qwen}
case "$idle" in
  qwen) busy=llama; idle_model=$qwen_model; idle_port=8001; busy_model=$llama_model; busy_port=8000 ;;
  llama) busy=qwen; idle_model=$llama_model; idle_port=8000; busy_model=$qwen_model; busy_port=8001 ;;
  *) exit 2 ;;
esac
reclaim_limit=${BENCH_RECLAIM_LIMIT:-${BENCH_RECLAIM_QWEN_LIMIT:-}}

venv=/home/ubuntu/cs243-venv
out=${BENCH_OUT_ROOT:-/home/ubuntu/results}/multi/${mode}
rm -rf "$out"
mkdir -p "$out"
printf 'BENCH_GPU_UTILIZATION=%s\nBENCH_STATIC_GPU_FRACTION=%s\nBENCH_MAX_CACHED_TOKENS=%s\nBENCH_SKIP_SKEWED=%s\nBENCH_IDLE_WAIT_S=%s\nBENCH_RECLAIM_LIMIT=%s\nBENCH_RECLAIM_DELAY_S=%s\nBENCH_IDLE_MODEL=%s\nBENCH_CPU_OFFLOAD=%s\n' \
  "${BENCH_GPU_UTILIZATION:-0.85}" "${BENCH_STATIC_GPU_FRACTION:-0.42}" \
  "${BENCH_MAX_CACHED_TOKENS:-default}" "${BENCH_SKIP_SKEWED:-0}" \
  "${BENCH_IDLE_WAIT_S:-0}" "${reclaim_limit:-none}" \
  "${BENCH_RECLAIM_DELAY_S:-2}" "$idle" "${BENCH_CPU_OFFLOAD:-0}" \
  > "$out/experiment.txt"
pids=()
monitor_pid=''

cleanup() {
  if [[ -n $monitor_pid ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
  for pid in "${pids[@]}"; do kill -- -"$pid" 2>/dev/null || true; done
  sleep 6
}
trap cleanup EXIT INT TERM

if [[ $mode == mooncake || $mode == hybrid ]]; then
  setsid "$venv/bin/mooncake_master" --port 50063 > "$out/master.log" 2>&1 < /dev/null &
  pids+=($!)
  sleep 3
fi

start_server() {
  local key=$1 model=$2 port=$3
  local env_args=(PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
  local vllm_args=(serve "$model" --host 127.0.0.1 --port "$port" --max-model-len 4096 --dtype bfloat16)
  # Qwen3.5 needs one Mamba block per decode sequence. Keep this above the
  # Qwen client concurrency and identical across all multi-model modes.
  if [[ $key == qwen ]]; then vllm_args+=(--max-num-seqs 64); fi
  if [[ $mode == kvcached || $mode == hybrid ]]; then
    # A fixed IPC name lets kvctl find this engine's pools (kvcached_<key>*).
    env_args+=(ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1
      KVCACHED_GPU_UTILIZATION=${BENCH_GPU_UTILIZATION:-0.85}
      KVCACHED_IPC_NAME=kvcached_${key})
    if [[ -n ${BENCH_MAX_CACHED_TOKENS:-} ]]; then
      env_args+=(KVCACHED_MAX_CACHED_TOKENS=$BENCH_MAX_CACHED_TOKENS)
    fi
    if [[ $key == qwen ]]; then env_args+=(KVCACHED_CONTIGUOUS_LAYOUT=false); fi
    if [[ ${BENCH_CPU_OFFLOAD:-0} == 1 && $key == "$idle" ]]; then
      env_args+=(KVCACHED_CPU_OFFLOAD=1)
    fi
  else
    vllm_args+=(--gpu-memory-utilization "${BENCH_STATIC_GPU_FRACTION:-0.42}")
  fi
  if [[ $mode == mooncake || $mode == hybrid ]]; then
    env_args+=(MOONCAKE_CONFIG_PATH=/home/ubuntu/mooncake-multi.json)
    vllm_args+=(--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}')
  fi
  printf '%q ' env "${env_args[@]}" "$venv/bin/vllm" "${vllm_args[@]}" >> "$out/command.txt"
  printf '\n' >> "$out/command.txt"
  setsid env "${env_args[@]}" "$venv/bin/vllm" "${vllm_args[@]}" > "$out/server-${key}.log" 2>&1 < /dev/null &
  pids+=($!)
  local pid=$!
  for ((i=0; i<600; i++)); do
    if curl --silent --fail --max-time 2 "http://127.0.0.1:${port}/health" > /dev/null; then return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 1
  done
  echo "STARTUP_FAILED $key" > "$out/status.txt"
  tail -40 "$out/server-${key}.log"
  return 1
}

# Start one at a time: vLLM's static profiler measures free memory at startup.
start_server llama "$llama_model" 8000 || exit 1
start_server qwen "$qwen_model" 8001 || exit 1
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/idle_gpu_mib.txt"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$out/idle_apps.txt"

(while true; do
  printf '%s,' "$(date +%s)"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 1
done) > "$out/gpu_memory_mib.csv" &
monitor_pid=$!

client() {
  local model=$1 port=$2 phase=$3 tag=$4; shift 4
  timeout 1200 "$venv/bin/python" /home/ubuntu/serve_compare.py \
    --model "$model" --port "$port" --phase "$phase" "$@" \
    --output "$out/${tag}.json" > "$out/${tag}.log" 2>&1
}

status=0
moderate=(--requests 96 --concurrency 8 --input-tokens 512 --output-tokens 64)
capture_master_metrics() {
  if [[ $mode == mooncake || $mode == hybrid ]]; then
    curl --silent --fail --max-time 5 http://127.0.0.1:9003/metrics \
      > "$out/master_metrics_${1}.prom" || true
  fi
}
capture_idle_metrics() {
  curl --silent --fail --max-time 5 "http://127.0.0.1:${idle_port}/metrics" \
    > "$out/${idle}_metrics_${1}.prom" || true
}
capture_master_metrics before
client /home/ubuntu/weights/Llama-3.2-1B-Instruct 8000 unique both-llama "${moderate[@]}" &
a=$!
client /home/ubuntu/weights/Qwen3.5-0.8B 8001 unique both-qwen "${moderate[@]}" &
b=$!
wait $a || status=1
wait $b || status=1

return_probe=(--requests 64 --concurrency 4 --input-tokens 1536 --output-tokens 16)
burst=(--requests 192 --concurrency 96 --input-tokens 3500 --output-tokens 64)
capture_idle_metrics before_warm
client "$idle_model" "$idle_port" unique "warm-${idle}" "${return_probe[@]}" || status=1
capture_master_metrics after_warm
capture_idle_metrics after_warm

if [[ ${BENCH_SKIP_SKEWED:-0} == 1 ]]; then
  echo SKIPPED > "$out/skewed-${busy}.log"
  if [[ ${BENCH_IDLE_WAIT_S:-0} != 0 ]]; then
    sleep "$BENCH_IDLE_WAIT_S"
  fi
elif [[ -n $reclaim_limit ]]; then
  kvctl() { "$venv/bin/kvctl" "$@"; }
  client "$busy_model" "$busy_port" unique "skewed-${busy}" "${burst[@]}" &
  a=$!
  sleep "${BENCH_RECLAIM_DELAY_S:-2}"
  kvctl list --json > "$out/kvctl_before_reclaim.json"
  # Each KV cache group has its own pool: kvcached_<idle>, kvcached_<idle>_g1, ...
  mapfile -t idle_pools < <("$venv/bin/python" -c 'import json,sys
for p in json.load(open(sys.argv[1])):
    if p["ipc"].startswith("kvcached_" + sys.argv[2]): print(p["ipc"], p["limit_bytes"])' \
    "$out/kvctl_before_reclaim.json" "$idle")
  for pool in "${idle_pools[@]}"; do
    kvctl limit "${pool%% *}" "$reclaim_limit" >> "$out/kvctl.log" 2>&1
  done
  date +%s > "$out/reclaim_at.txt"
  sleep 5
  kvctl list --json > "$out/kvctl_after_reclaim.json"
  wait $a || status=1
  for pool in "${idle_pools[@]}"; do
    kvctl limit "${pool%% *}" "${pool##* }" >> "$out/kvctl.log" 2>&1
  done
  date +%s > "$out/restore_at.txt"
  kvctl list --json > "$out/kvctl_after_restore.json"
else
  client "$busy_model" "$busy_port" unique "skewed-${busy}" "${burst[@]}" || status=1
fi
capture_master_metrics after_skewed
capture_idle_metrics after_skewed

client "$idle_model" "$idle_port" unique "return-${idle}" "${return_probe[@]}" || status=1
capture_master_metrics after_return
capture_idle_metrics after_return

if [[ $status == 0 ]]; then echo OK > "$out/status.txt"; else echo BENCHMARK_FAILED > "$out/status.txt"; fi
cat "$out/status.txt"
exit "$status"
