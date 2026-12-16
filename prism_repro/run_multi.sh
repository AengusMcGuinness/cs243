#!/usr/bin/env bash
# N models on one GPU: static partition vs kvcached elastic memory (Prism Sec. 7.2,
# scaled to one L4). Usage: bash prism_repro/run_multi.sh static|kvcached NAME
# Environment:
#   PR_MODELS      required: "key=dir key=dir ..." (ports 8000, 8001, ... in that order)
#   PR_RATES       required: "key=rate key=rate ..." (req/s, constant over PR_DURATION)
#   PR_DURATION    seconds of arrivals (180)
#   PR_CV          inter-arrival CV (1 = Poisson)
#   PR_INPUT_LEN / PR_OUTPUT_LEN / PR_SEED / PR_MAX_MODEL_LEN
#   PR_STATIC_KV_BYTES   per-model KV for static (equal split of what is left after
#                        weights and runtime on an L4 with the four models below: 1.3 GiB)
#   PR_STATIC_UTIL       per-model --gpu-memory-utilization, only for vLLM's startup check
set -uo pipefail
mode=${1:?static|kvcached}
name=${2:?run name}
case $mode in static|kvcached) ;; *) echo "bad mode" >&2; exit 2 ;; esac
: "${PR_MODELS:?}" "${PR_RATES:?}"
venv=${PR_VENV:-/home/ubuntu/prism-venv}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out=${PR_OUT_ROOT:-/home/ubuntu/results/prism}/$name
[[ ! -e $out ]] || { echo "refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"
env | grep -E '^PR_' | sort > "$out/environment.txt"
echo "$mode" > "$out/mode.txt"
dur=${PR_DURATION:-180}

pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -- -"$pid" 2>/dev/null || true; done
  sleep 5
  for pid in "${pids[@]}"; do kill -KILL -- -"$pid" 2>/dev/null || true; done
  wait 2>/dev/null
  sleep 5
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
    args+=(--gpu-memory-utilization "${PR_STATIC_UTIL:-0.1}"
      --kv-cache-memory-bytes "${PR_STATIC_KV_BYTES:-1395864371}")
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

targets=(); keys=(); port=8000
for kv in $PR_MODELS; do
  key=${kv%%=*}
  start_engine "$key" "${kv#*=}" $port || exit 1
  targets+=(--target "$key=$port"); keys+=("$key"); port=$((port + 1))
done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$out/idle_apps.txt"
schedules=()
for kr in $PR_RATES; do schedules+=(--schedule "${kr%%=*}=0:$dur:${kr#*=}"); done

setsid "$venv/bin/python" "$here/kvmon.py" --names "$(IFS=,; echo "${keys[*]}")" --out "$out/memory.jsonl" > "$out/kvmon.log" 2>&1 &
pids+=($!)
"$venv/bin/python" "$here/loadgen.py" "${targets[@]}" "${schedules[@]}" --cv "${PR_CV:-1}" \
  --input-len "${PR_INPUT_LEN:-1024}" --output-len "${PR_OUTPUT_LEN:-128}" \
  --seed "${PR_SEED:-0}" --out "$out/requests.jsonl" > "$out/loadgen.log" 2>&1
status=$?
[[ $status == 0 ]] && echo OK > "$out/status.txt" || echo LOADGEN_FAILED > "$out/status.txt"
cat "$out/status.txt"
exit $status
