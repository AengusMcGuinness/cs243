#!/usr/bin/env bash
set -uo pipefail

# Run on the temporary GPU host after installing vLLM, kvcached and Mooncake.
# Usage: bash run_one_remote.sh baseline|kvcached|mooncake|hybrid llama|qwen [default|pressure|sweep]
#   hybrid:   kvcached's elastic GPU pool plus Mooncake Store as the offload tier.
#   default:  0.85 GPU memory, unique-prefix and shared-prefix phases.
#   pressure: 1 GiB KV budget, long distinct prompts sent twice, so the second
#             round only avoids prefill if KV survived eviction (or was offloaded).
mode=${1:?mode required}
model_key=${2:?model key required}
scenario=${3:-default}
case "$mode" in baseline|kvcached|mooncake|hybrid|composition|independent|joint) ;; *) exit 2 ;; esac
case "$scenario" in default|pressure|sweep) ;; *) exit 2 ;; esac
case "$model_key" in
  llama) model=/home/ubuntu/weights/Llama-3.2-1B-Instruct ;;
  qwen) model=/home/ubuntu/weights/Qwen3.5-0.8B ;;
  *) exit 2 ;;
esac

venv=/home/ubuntu/cs243-venv
out=${BENCH_OUT_ROOT:-/home/ubuntu/results}/${scenario}/${mode}-${model_key}
[[ ! -e $out ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"
source "$(dirname -- "${BASH_SOURCE[0]}")/run_config.sh"
if [[ $model_key == llama ]]; then model=$llama_model; else model=$qwen_model; fi
bench_engines=1
bench_prepare 1 "$model" || exit 1
server_pid=''
master_pid=''
monitor_pid=''
resource_monitor_pid=''

cleanup() {
  if [[ -n $monitor_pid ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
  if [[ -n $resource_monitor_pid ]]; then kill "$resource_monitor_pid" 2>/dev/null || true; fi
  if [[ -n $server_pid ]]; then kill -- -"$server_pid" 2>/dev/null || true; fi
  if [[ -n $master_pid ]]; then kill -- -"$master_pid" 2>/dev/null || true; fi
  sleep 5
  for pid in "$server_pid" "$master_pid"; do
    if [[ -n $pid ]]; then
      kill -KILL -- -"$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

env_args=(PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0)
if [[ $scenario == sweep ]]; then env_args+=(VLLM_SERVER_DEV_MODE=1); fi
vllm_args=(
  serve "$model" --host 127.0.0.1 --port 8000 --max-model-len "$max_model_len"
  --dtype bfloat16 --prefix-caching-hash-algo sha256
)
if [[ $scenario == pressure || $scenario == sweep ]]; then
  if [[ -z ${BENCH_GPU_KV_BYTES:-} ]]; then vllm_args+=(--kv-cache-memory-bytes 1G); fi
  # Qwen3.5 has Mamba cache blocks alongside attention KV. With a 1 GiB KV
  # cap, baseline reports 160 Mamba blocks while kvcached reports 85; vLLM's
  # default 256 max sequences aborts. Use 64 in every mode, above concurrency 4.
  if [[ $model_key == qwen || -n ${BENCH_MAX_NUM_SEQS:-} ]]; then
    vllm_args+=(--max-num-seqs "${BENCH_MAX_NUM_SEQS:-64}")
  fi
fi
if [[ $mode == kvcached || $mode == hybrid || $mode == composition || $mode == independent || $mode == joint ]]; then
  env_args+=(ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_GPU_UTILIZATION=${BENCH_GPU_UTILIZATION:-0.85})
  if [[ -n ${BENCH_MAX_CACHED_TOKENS:-} ]]; then env_args+=(KVCACHED_MAX_CACHED_TOKENS="$BENCH_MAX_CACHED_TOKENS"); fi
  if [[ $model_key == qwen ]]; then
    env_args+=(KVCACHED_CONTIGUOUS_LAYOUT=false)
  else
    env_args+=(KVCACHED_CONTIGUOUS_LAYOUT=${BENCH_LLAMA_CONTIGUOUS_LAYOUT:-true})
  fi
elif [[ $scenario == default ]]; then
  vllm_args+=(--gpu-memory-utilization 0.85)
fi
if [[ -n ${BENCH_GPU_KV_BYTES:-} ]]; then vllm_args+=(--kv-cache-memory-bytes "$BENCH_GPU_KV_BYTES"); fi
if [[ ${BENCH_MATCH_BLOCKS:-0} == 1 ]]; then
  if [[ $model_key == qwen ]]; then vllm_args+=(--block-size "${BENCH_QWEN_BLOCK_SIZE:-1024}"); else vllm_args+=(--block-size 16); fi
fi
bench_connector_args "$model" || exit 1
if [[ $mode == mooncake || $mode == hybrid || $mode == composition || $mode == independent || $mode == joint ]]; then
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
bench_capture_geometry 8000 "$model_key" || exit 1
echo "$(date +%s.%N) - $launched" | bc > "$out/startup_s.txt"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/idle_gpu_mib.txt"

(while kill -0 "$server_pid" 2>/dev/null; do
  printf '%s,' "$(date +%s)"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 1
done) > "$out/gpu_memory_mib.csv" &
monitor_pid=$!
resource_roots=("$server_pid")
if [[ -n $master_pid ]]; then resource_roots+=("$master_pid"); fi
"$venv/bin/python" "$tools_dir/resource_monitor.py" --roots "${resource_roots[@]}" \
  --output "$out/resources.jsonl" > "$out/resource_monitor.log" 2>&1 &
resource_monitor_pid=$!

if [[ $scenario == sweep ]]; then
  phases=()
elif [[ $scenario == pressure ]]; then
  phases=(reuse)
  client_args=(--requests "${BENCH_REQUESTS:-64}" --concurrency "${BENCH_CONCURRENCY:-4}"
    --input-tokens "${BENCH_INPUT_TOKENS:-1536}" --output-tokens "${BENCH_OUTPUT_TOKENS:-16}")
  if [[ -n ${BENCH_INJECT_FAILURE_MODE:-} ]]; then
    [[ $mode == independent || $mode == joint ]] || { echo 'Failure injection requires an adapter' >&2; exit 2; }
    client_args+=(--hybrid-failure "$BENCH_INJECT_FAILURE_MODE")
  fi
else
  phases=(unique shared)
  client_args=(--requests 96 --concurrency 8 --input-tokens 512 --output-tokens 64)
fi

status=0
if [[ $scenario == sweep ]]; then
  sweep_args=()
  if [[ -f $out/hybrid.sqlite ]]; then sweep_args+=(--catalog "$out/hybrid.sqlite"); fi
  read -r -a lengths <<< "${BENCH_SWEEP_LENGTHS:-512 1024 2048 4096 8192 16384}"
  timeout 2400 "$venv/bin/python" "$tools_dir/restore_sweep.py" \
    --model "$model" --lengths "${lengths[@]}" --trials "${BENCH_SWEEP_TRIALS:-3}" \
    "${sweep_args[@]}" --output "$out/sweep.json" > "$out/sweep.log" 2>&1 || status=1
fi
curl --silent --fail --max-time 5 http://127.0.0.1:8000/metrics \
  > "$out/vllm_metrics_before.prom" || true
bench_capture_adapter before || status=1
if [[ $mode == mooncake || $mode == hybrid || $mode == composition || $mode == independent || $mode == joint ]]; then
  curl --silent --fail --max-time 5 http://127.0.0.1:9003/metrics \
    > "$out/master_metrics_before.prom" || true
fi
for phase in "${phases[@]}"; do
  timeout 900 "$venv/bin/python" "$tools_dir/serve_compare.py" \
    --model "$model" --port 8000 --phase "$phase" "${client_args[@]}" \
    --output "$out/${phase}.json" > "$out/${phase}.log" 2>&1 || status=1
done
if [[ $scenario == default && $model_key == qwen ]]; then
  # vLLM uses a 544-token hybrid cache block for this snapshot; the 512-token
  # shared phase above cannot reuse a whole block. This phase crosses it.
  timeout 900 "$venv/bin/python" "$tools_dir/serve_compare.py" \
    --model "$model" --port 8000 --phase shared \
    --requests 96 --concurrency 8 --input-tokens 1024 --output-tokens 64 \
    --output "$out/shared_long.json" > "$out/shared_long.log" 2>&1 || status=1
fi
curl --silent --fail --max-time 5 http://127.0.0.1:8000/metrics \
  > "$out/vllm_metrics_after.prom" || true
bench_capture_adapter after || status=1
if [[ $mode == mooncake || $mode == hybrid || $mode == composition || $mode == independent || $mode == joint ]]; then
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
