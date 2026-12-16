#!/usr/bin/env bash
# Two models on one GPU, Prism-style: static partition vs kvcached elastic memory.
# Usage: bash prism_repro/run_pair.sh static|kvcached NAME
# Environment (all optional):
#   PR_MODEL_A / PR_MODEL_B   model directories (default: two copies of Llama-3.2-3B,
#                             as in Prism's overhead test)
#   PR_SCHEDULE_A / _B        loadgen schedules, start:end:rate,... (req/s)
#   PR_INPUT_LEN / PR_OUTPUT_LEN, PR_SEED
#   PR_STATIC_KV_BYTES        per-model KV cache size for static (3 GiB). Set explicitly:
#                             with --gpu-memory-utilization 0.45 each, vLLM 0.30 gave the
#                             first engine 1.83 GiB and the second 3.16 GiB (unequal split).
#                             0.45 is still passed: vLLM checks it against free memory at startup.
#   PR_KVCACHED_UTIL          total GPU fraction kvcached may use (0.9, = 2 x 0.45)
#   PR_MAX_MODEL_LEN          (4096)
# vLLM runs with its defaults (async scheduling, CUDA graphs, chunked prefill).
# Prefix caching is off, as in kvcached's overhead benchmark: prompts never repeat.
set -uo pipefail
mode=${1:?static|kvcached}
name=${2:?run name}
case $mode in static|kvcached) ;; *) echo "bad mode" >&2; exit 2 ;; esac

venv=${PR_VENV:-/home/ubuntu/prism-venv}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out=${PR_OUT_ROOT:-/home/ubuntu/results/prism}/$name
[[ ! -e $out ]] || { echo "refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"
model_a=${PR_MODEL_A:-/home/ubuntu/weights/Llama-3.2-3B-Instruct}
model_b=${PR_MODEL_B:-$model_a}
env | grep -E '^PR_' | sort > "$out/environment.txt"
echo "$mode" > "$out/mode.txt"

pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -- -"$pid" 2>/dev/null || true; done
  sleep 5
  for pid in "${pids[@]}"; do kill -KILL -- -"$pid" 2>/dev/null || true; done
  wait 2>/dev/null
}
trap cleanup EXIT

start_engine() {  # key model port
  local key=$1 model=$2 port=$3
  local env_args=(PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1)
  local args=(serve "$model" --port "$port" --served-model-name "$key"
    --max-model-len "${PR_MAX_MODEL_LEN:-4096}" --no-enable-prefix-caching)
  if [[ $mode == kvcached ]]; then
    env_args+=(ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_IPC_NAME="$key"
      KVCACHED_GPU_UTILIZATION="${PR_KVCACHED_UTIL:-0.9}")
  else
    args+=(--gpu-memory-utilization 0.45 --kv-cache-memory-bytes "${PR_STATIC_KV_BYTES:-3221225472}")
  fi
  printf '%q ' env "${env_args[@]}" "$venv/bin/vllm" "${args[@]}" >> "$out/command.txt"; echo >> "$out/command.txt"
  setsid env "${env_args[@]}" "$venv/bin/vllm" "${args[@]}" > "$out/server-$key.log" 2>&1 < /dev/null &
  pids+=($!)
  for ((i = 0; i < 600; i++)); do
    curl -sf -m 2 "http://127.0.0.1:$port/health" > /dev/null && return 0
    kill -0 "${pids[-1]}" 2>/dev/null || break
    sleep 1
  done
  echo "STARTUP_FAILED $key" | tee "$out/status.txt"; tail -30 "$out/server-$key.log"; return 1
}

# One at a time: vLLM measures free memory when it starts.
start_engine m1 "$model_a" 8000 || exit 1
start_engine m2 "$model_b" 8001 || exit 1
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$out/idle_apps.txt"

setsid "$venv/bin/python" "$here/kvmon.py" --names m1,m2 --out "$out/memory.jsonl" > "$out/kvmon.log" 2>&1 &
pids+=($!)

"$venv/bin/python" "$here/loadgen.py" --target m1=8000 --target m2=8001 \
  --schedule "m1=${PR_SCHEDULE_A:-0:120:1.0}" --schedule "m2=${PR_SCHEDULE_B:-0:120:1.0}" \
  --input-len "${PR_INPUT_LEN:-1913}" --output-len "${PR_OUTPUT_LEN:-162}" \
  --seed "${PR_SEED:-0}" --out "$out/requests.jsonl" > "$out/loadgen.log" 2>&1
status=$?
[[ $status == 0 ]] && echo OK > "$out/status.txt" || echo LOADGEN_FAILED > "$out/status.txt"
cat "$out/status.txt"
exit $status
