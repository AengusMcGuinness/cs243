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
record_clock() {
  "$venv/bin/python" - "$out" "$1" <<'PY'
import json, sys, time
from pathlib import Path
out = Path(sys.argv[1])
event = {"event": sys.argv[2], "wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
with (out / "runner_clock.jsonl").open("a") as f:
    f.write(json.dumps(event) + "\n")
events = [json.loads(line) for line in (out / "runner_clock.jsonl").read_text().splitlines()]
first, last = events[0], events[-1]
summary = {"events": events, "runner_elapsed_s": (last["monotonic_ns"]-first["monotonic_ns"])/1e9}
for model in ["llama", "qwen"]:
    a = next((e for e in events if e["event"] == f"server_{model}_launch"), None)
    b = next((e for e in events if e["event"] == f"server_{model}_healthy"), None)
    if a and b:
        summary[f"{model}_startup_s"] = (b["monotonic_ns"]-a["monotonic_ns"])/1e9
(out / "runner_timings.json").write_text(json.dumps(summary, indent=2)+"\n")
PY
}
record_clock runner_start || exit 1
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
  record_clock cleanup_start || true
  if [[ -n $monitor_pid ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
  if [[ -n $resource_monitor_pid ]]; then kill "$resource_monitor_pid" 2>/dev/null || true; fi
  for pid in "${pids[@]}"; do kill -- -"$pid" 2>/dev/null || true; done
  sleep 6
  for pid in "${pids[@]}"; do
    kill -KILL -- -"$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  record_clock cleanup_complete || true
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
    if [[ $mode == baseline || $mode == mooncake ]]; then capacity=$((capacity / 2)); fi
    vllm_args+=(--kv-cache-memory-bytes "$capacity")
  fi
  if [[ ${BENCH_MATCH_BLOCKS:-0} == 1 ]]; then
    if [[ $key == qwen ]]; then vllm_args+=(--block-size "${BENCH_QWEN_BLOCK_SIZE:-1024}"); else vllm_args+=(--block-size 16); fi
  fi
  bench_connector_args "$model" || return 1
  printf '%q ' env "${env_args[@]}" "$venv/bin/vllm" "${vllm_args[@]}" >> "$out/command.txt"
  printf '\n' >> "$out/command.txt"
  record_clock "server_${key}_launch" || return 1
  setsid env "${env_args[@]}" "$venv/bin/vllm" "${vllm_args[@]}" > "$out/server-${key}.log" 2>&1 < /dev/null &
  pids+=($!)
  local pid=$!
  for ((i=0; i<600; i++)); do
    if curl --silent --fail --max-time 2 "http://127.0.0.1:${port}/health" > /dev/null; then
      record_clock "server_${key}_healthy" || return 1
      return 0
    fi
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
if [[ -n ${BENCH_TRACE_PLAN:-} ]]; then
  # This optional path retains real arrivals/prefix identities from a sealed
  # plan; it does not execute the synthetic warm/burst/return phases below.
  [[ -f $BENCH_TRACE_PLAN ]] || { echo "Trace plan missing: $BENCH_TRACE_PLAN" >&2; exit 1; }
  "$venv/bin/python" - "$BENCH_TRACE_PLAN" "$out" "$llama_model" "$qwen_model" <<'PY'
import json, shutil, sys
from pathlib import Path
plan, out = Path(sys.argv[1]), Path(sys.argv[2])
shutil.copyfile(plan, out / "trace-plan.json")
endpoints = {name: {"base_url": f"http://127.0.0.1:{port}", "model": model, "tokenizer": model}
             for name, model, port in [("llama", sys.argv[3], 8000), ("qwen", sys.argv[4], 8001)]}
(out / "trace-endpoints.json").write_text(json.dumps(endpoints, indent=2)+"\n")
PY
  [[ $? == 0 ]] || exit 1
  capture_master_metrics before_trace
  capture_qwen_metrics before_trace
  curl --silent --fail --max-time 5 http://127.0.0.1:8000/metrics \
    > "$out/llama_metrics_before_trace.prom" || status=1
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    > "$out/trace_gpu_before_mib.txt" || status=1
  record_clock trace_client_launch || exit 1
  timeout --signal=TERM --kill-after=30 "${BENCH_TRACE_TIMEOUT_S:-600}" \
    "$venv/bin/python" "$tools_dir/trace_replay.py" \
    --plan "$out/trace-plan.json" --endpoints "$out/trace-endpoints.json" \
    --output "$out/trace-replay" --label "${BENCH_TRACE_LABEL:-$mode}" \
    --workers "${BENCH_TRACE_WORKERS:-16}" --max-pending "${BENCH_TRACE_MAX_PENDING:-64}" \
    --request-deadline-s "${BENCH_TRACE_DEADLINE_S:-120}" \
    --ttft-slo-s 5 --tpot-slo-s .1 > "$out/trace-replay.log" 2>&1
  trace_exit=$?
  record_clock trace_client_exit || status=1
  [[ $trace_exit == 0 ]] || status=1
  # Neither tag invokes bench_capture_adapter's optional write drain. Pending
  # async work remains visible; no untimed wait changes the trace workload.
  capture_master_metrics after_trace
  capture_qwen_metrics after_trace
  curl --silent --fail --max-time 5 http://127.0.0.1:8000/metrics \
    > "$out/llama_metrics_after_trace.prom" || status=1
  curl --silent --fail --max-time 5 http://127.0.0.1:8000/health \
    > "$out/trace-health-llama.txt" || status=1
  curl --silent --fail --max-time 5 http://127.0.0.1:8001/health \
    > "$out/trace-health-qwen.txt" || status=1
  bench_capture_geometry 8000 llama-after_trace || status=1
  bench_capture_geometry 8001 qwen-after_trace || status=1
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    > "$out/trace_gpu_after_mib.txt" || status=1
  "$venv/bin/python" - "$out" "$trace_exit" "$status" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
result = out / "trace-replay/result.json"
summary = json.loads(result.read_text())["summary"] if result.exists() else None
(out / "trace-completion.json").write_text(json.dumps({
    "client_process_exit_code": int(sys.argv[2]), "instrumentation_status": int(sys.argv[3]),
    "summary": summary, "note": "Runner completion does not imply all offered requests met SLOs or succeeded."
}, indent=2)+"\n")
PY
  [[ $? == 0 ]] || status=1
  if [[ $status == 0 ]]; then echo OK > "$out/status.txt"; else echo TRACE_RUNNER_FAILED > "$out/status.txt"; fi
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
