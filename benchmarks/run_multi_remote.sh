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
mode=${1:?mode required}
case "$mode" in baseline|kvcached|mooncake|hybrid|composition|independent|joint) ;; *) exit 2 ;; esac

venv=/home/ubuntu/cs243-venv
out=${BENCH_OUT_ROOT:-/home/ubuntu/results}/multi/${mode}
[[ ! -e $out ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"
source "$(dirname -- "${BASH_SOURCE[0]}")/run_config.sh"
bench_engines=2
bench_prepare 2 "$llama_model" "$qwen_model" || exit 1
printf 'BENCH_GPU_UTILIZATION=%s\nBENCH_STATIC_GPU_FRACTION=%s\nBENCH_MAX_CACHED_TOKENS=%s\nBENCH_SKIP_SKEWED=%s\nBENCH_IDLE_WAIT_S=%s\n' \
  "${BENCH_GPU_UTILIZATION:-0.85}" "${BENCH_STATIC_GPU_FRACTION:-0.42}" \
  "${BENCH_MAX_CACHED_TOKENS:-default}" "${BENCH_SKIP_SKEWED:-0}" \
  "${BENCH_IDLE_WAIT_S:-0}" \
  > "$out/experiment.txt"
pids=()
monitor_pid=''
resource_monitor_pid=''

cleanup() {
  if [[ -n $monitor_pid ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
  if [[ -n $resource_monitor_pid ]]; then kill "$resource_monitor_pid" 2>/dev/null || true; fi
  for pid in "${pids[@]}"; do kill -- -"$pid" 2>/dev/null || true; done
  sleep 6
  for pid in "${pids[@]}"; do
    kill -KILL -- -"$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ $mode == mooncake || $mode == hybrid || $mode == composition || $mode == independent || $mode == joint ]]; then
  setsid "$venv/bin/mooncake_master" --port 50063 > "$out/master.log" 2>&1 < /dev/null &
  pids+=($!)
  sleep 3
fi

start_server() {
  local key=$1 model=$2 port=$3
  local env_args=(PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0)
  local vllm_args=(serve "$model" --host 127.0.0.1 --port "$port" --max-model-len "$max_model_len" --dtype bfloat16 --prefix-caching-hash-algo sha256)
  # Qwen3.5 needs one Mamba block per decode sequence. Keep this above the
  # Qwen client concurrency and identical across all multi-model modes.
  if [[ $key == qwen || -n ${BENCH_MAX_NUM_SEQS:-} ]]; then vllm_args+=(--max-num-seqs "${BENCH_MAX_NUM_SEQS:-64}"); fi
  if [[ $mode == kvcached || $mode == hybrid || $mode == composition || $mode == independent || $mode == joint ]]; then
    env_args+=(ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1
      KVCACHED_GPU_UTILIZATION=${BENCH_GPU_UTILIZATION:-0.85})
    if [[ -n ${BENCH_MAX_CACHED_TOKENS:-} ]]; then
      env_args+=(KVCACHED_MAX_CACHED_TOKENS=$BENCH_MAX_CACHED_TOKENS)
    fi
    if [[ $key == qwen ]]; then
      env_args+=(KVCACHED_CONTIGUOUS_LAYOUT=false)
    else
      env_args+=(KVCACHED_CONTIGUOUS_LAYOUT=${BENCH_LLAMA_CONTIGUOUS_LAYOUT:-true})
    fi
  else
    vllm_args+=(--gpu-memory-utilization "${BENCH_STATIC_GPU_FRACTION:-0.42}")
  fi
  if [[ -n ${BENCH_GPU_KV_BYTES:-} ]]; then
    local capacity=$BENCH_GPU_KV_BYTES
    if [[ $mode == baseline || $mode == mooncake ]]; then
      # Fixed split. BENCH_STATIC_LLAMA_FRACTION (default 0.5) gives Llama that
      # share of the total and Qwen the rest.
      local llama_bytes
      llama_bytes=$(python3 -c "import sys; print(int(int(sys.argv[1]) * float(sys.argv[2])))" \
        "$capacity" "${BENCH_STATIC_LLAMA_FRACTION:-0.5}")
      if [[ $key == llama ]]; then capacity=$llama_bytes; else capacity=$((capacity - llama_bytes)); fi
    fi
    vllm_args+=(--kv-cache-memory-bytes "$capacity")
  fi
  if [[ ${BENCH_MATCH_BLOCKS:-0} == 1 ]]; then
    if [[ $key == qwen ]]; then vllm_args+=(--block-size "${BENCH_QWEN_BLOCK_SIZE:-1024}"); else vllm_args+=(--block-size 16); fi
  fi
  bench_connector_args "$model" || return 1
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
bench_capture_geometry 8000 llama || exit 1
bench_capture_geometry 8001 qwen || exit 1
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > "$out/idle_gpu_mib.txt"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$out/idle_apps.txt"

(while true; do
  printf '%s,' "$(date +%s)"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
  sleep 1
done) > "$out/gpu_memory_mib.csv" &
monitor_pid=$!
"$venv/bin/python" "$tools_dir/resource_monitor.py" --roots "${pids[@]}" \
  --output "$out/resources.jsonl" > "$out/resource_monitor.log" 2>&1 &
resource_monitor_pid=$!

client() {
  local model=$1 port=$2 phase=$3 tag=$4; shift 4
  timeout 1200 "$venv/bin/python" "$tools_dir/serve_compare.py" \
    --model "$model" --port "$port" --phase "$phase" "$@" \
    --output "$out/${tag}.json" > "$out/${tag}.log" 2>&1
}

status=0
moderate=(--requests "${BENCH_MODERATE_REQUESTS:-96}" --concurrency "${BENCH_MODERATE_CONCURRENCY:-8}"
  --input-tokens "${BENCH_MODERATE_INPUT_TOKENS:-512}" --output-tokens "${BENCH_MODERATE_OUTPUT_TOKENS:-64}")
capture_master_metrics() {
  bench_capture_adapter "$1" || status=1
  if [[ $mode == mooncake || $mode == hybrid || $mode == composition || $mode == independent || $mode == joint ]]; then
    curl --silent --fail --max-time 5 http://127.0.0.1:9003/metrics \
      > "$out/master_metrics_${1}.prom" || true
  fi
}
capture_qwen_metrics() {
  curl --silent --fail --max-time 5 http://127.0.0.1:8001/metrics \
    > "$out/qwen_metrics_${1}.prom" || true
}
# Alternating workload: the two models take turns being busy. In each half of a
# cycle one model gets a long-prompt burst while the other serves a light trickle
# of short requests that lasts exactly as long as the burst. Both bursts need more
# than half of the pool, so no fixed split covers both peaks.
if [[ ${BENCH_WORKLOAD:-skewed} == alternating ]]; then
  burst_with_trickle() {  # tag busy_model busy_port busy_key light_model light_port light_key burst_input
    local tag=$1 bm=$2 bp=$3 bk=$4 lm=$5 lp=$6 lk=$7 input=$8
    local stop=$out/stop-$tag
    client "$lm" "$lp" unique "$tag-$lk-light" --tag "$tag-light" --stop-file "$stop" \
      --concurrency "${BENCH_LIGHT_CONCURRENCY:-1}" --gap-s "${BENCH_LIGHT_GAP_S:-0.5}" \
      --input-tokens "${BENCH_LIGHT_INPUT_TOKENS:-1024}" --output-tokens "${BENCH_LIGHT_OUTPUT_TOKENS:-32}" &
    local light=$!
    local started=$EPOCHREALTIME
    client "$bm" "$bp" unique "$tag-$bk-burst" --tag "$tag-burst" \
      --requests "${BENCH_BURST_REQUESTS:-16}" --concurrency "${BENCH_BURST_CONCURRENCY:-6}" \
      --input-tokens "$input" --output-tokens "${BENCH_BURST_OUTPUT_TOKENS:-128}" || status=1
    "$venv/bin/python" -c 'import sys; print(float(sys.argv[2])-float(sys.argv[1]))' \
      "$started" "$EPOCHREALTIME" > "$out/$tag-$bk-burst_duration_s.txt"
    touch "$stop"
    wait $light || status=1
    capture_master_metrics "after_$tag"
  }
  capture_master_metrics before
  for ((c=1; c<=${BENCH_CYCLES:-2}; c++)); do
    burst_with_trickle "c${c}a" "$llama_model" 8000 llama "$qwen_model" 8001 qwen "${BENCH_LLAMA_BURST_INPUT_TOKENS:-8192}"
    burst_with_trickle "c${c}b" "$qwen_model" 8001 qwen "$llama_model" 8000 llama "${BENCH_QWEN_BURST_INPUT_TOKENS:-16000}"
  done
  if [[ $status == 0 ]]; then echo OK > "$out/status.txt"; else echo BENCHMARK_FAILED > "$out/status.txt"; fi
  cat "$out/status.txt"
  exit "$status"
fi

capture_master_metrics before
client "$llama_model" 8000 unique both-llama "${moderate[@]}" &
a=$!
client "$qwen_model" 8001 unique both-qwen "${moderate[@]}" &
b=$!
wait $a || status=1
wait $b || status=1

return_probe=(--requests "${BENCH_WARM_REQUESTS:-16}" --concurrency "${BENCH_WARM_CONCURRENCY:-4}"
  --input-tokens "${BENCH_WARM_INPUT_TOKENS:-1536}" --output-tokens "${BENCH_WARM_OUTPUT_TOKENS:-16}")
capture_qwen_metrics before_warm
client "$qwen_model" 8001 unique warm-qwen \
  "${return_probe[@]}" || status=1
capture_master_metrics after_warm
capture_qwen_metrics after_warm

if [[ ${BENCH_SKIP_SKEWED:-0} == 1 ]]; then
  echo SKIPPED > "$out/skewed-llama.log"
  if [[ ${BENCH_IDLE_WAIT_S:-0} != 0 ]]; then
    sleep "$BENCH_IDLE_WAIT_S"
  fi
else
  burst_started=$EPOCHREALTIME
  client "$llama_model" 8000 unique skewed-llama \
    --requests "${BENCH_BURST_REQUESTS:-192}" --concurrency "${BENCH_BURST_CONCURRENCY:-96}" \
    --input-tokens "${BENCH_BURST_INPUT_TOKENS:-3500}" --output-tokens "${BENCH_BURST_OUTPUT_TOKENS:-64}" || status=1
  "$venv/bin/python" -c 'import sys; print(float(sys.argv[2])-float(sys.argv[1]))' \
    "$burst_started" "$EPOCHREALTIME" > "$out/skewed_duration_s.txt"
fi
capture_master_metrics after_skewed
capture_qwen_metrics after_skewed

client "$qwen_model" 8001 unique return-qwen \
  "${return_probe[@]}" || status=1
capture_master_metrics after_return
capture_qwen_metrics after_return

if [[ $status == 0 ]]; then echo OK > "$out/status.txt"; else echo BENCHMARK_FAILED > "$out/status.txt"; fi
cat "$out/status.txt"
exit "$status"
