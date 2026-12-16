#!/usr/bin/env bash
# Replay a trace against one GPU's models in one serving setup (Prism Sec. 7.2, scaled to
# an L4). Usage: bash prism_repro/run_trace.sh MODE NAME TRACE
#   MODE  static    fixed KV per model, sized by its share of the trace (Prism App. A.3)
#         kvcached  one elastic KV pool, requests go straight to each engine
#                   (kvcached without Prism's scheduling, ~ Prism's MuxServe++ baseline)
#         prism     kvcached + sleep mode + prism_controller.py: per-GPU deadline-ordered
#                   admission (Moore-Hodgson) and time sharing (idle models sleep)
#         prism-arb prism without time sharing (arbitration only; ablation)
# Environment:
#   PR_MODELS   required: "key=model_dir ..." (ports 8000, 8001, ... in that order)
#   PR_SLO      required for prism*: JSON {key: {"ttft_slo_s":..., "tpot_slo_s":...}}
#   PR_STATIC_KV_TOTAL  bytes of KV split across models in static mode (1.5 GiB)
#   PR_IDLE_EVICT       seconds (45, as in Prism)
# Engine settings are the same in every mode: vLLM defaults (async scheduling, CUDA
# graphs, chunked prefill) with a 2048-token context, 512 batched tokens and 64
# sequences, so three 3B models fit on one L4 (startup profiling computes fp32 logits
# for a full batch, ~0.5 GB for Llama at 1024 tokens; with more batched
# tokens left too little room for the third engine). kvcached pre-reserves 1-2 pages per
# layer instead of 5-10 (~0.5 GB per engine), for the same reason. Prefix caching is off (prompts are random).
set -uo pipefail
mode=${1:?static|kvcached|prism|prism-arb}
name=${2:?run name}
trace=${3:?trace jsonl}
: "${PR_MODELS:?}"
venv=${PR_VENV:-/home/ubuntu/prism-venv}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out=${PR_OUT_ROOT:-/home/ubuntu/results/prism}/$name
[[ ! -e $out ]] || { echo "refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"
cp "$trace" "$out/trace.jsonl"
env | grep -E '^PR_' | sort > "$out/environment.txt"
echo "$mode" > "$out/mode.txt"
engine_flags=(--max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 64
  --no-enable-prefix-caching)

pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -- -"$pid" 2>/dev/null || true; done
  sleep 5
  for pid in "${pids[@]}"; do kill -KILL -- -"$pid" 2>/dev/null || true; done
  wait 2>/dev/null; sleep 5
}
trap cleanup EXIT

keys=(); dirs=()
for kv in $PR_MODELS; do keys+=("${kv%%=*}"); dirs+=("${kv#*=}"); done

# Static: KV per model proportional to its request share (floor: one full-length request).
declare -A kvbytes
if [[ $mode == static ]]; then
  eval "$(python3 - "$trace" "${PR_STATIC_KV_TOTAL:-1610612736}" "${keys[@]}" <<'EOF'
import json, sys
trace, total, keys = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
count = {k: 0 for k in keys}
for line in open(trace):
    m = json.loads(line)["model"]
    if m in count: count[m] += 1
n = sum(count.values()) or 1
floor = int(2048 * 114688 * 1.1)  # one 2048-token Llama request, plus block rounding
share = {k: max(floor, int(total * count[k] / n)) for k in keys}
scale = total / sum(share.values())
for k in keys: print(f"kvbytes[{k}]={max(floor, int(share[k] * scale))}")
EOF
)"
  for k in "${keys[@]}"; do echo "$k ${kvbytes[$k]}" >> "$out/static_kv_bytes.txt"; done
fi

start_engine() {  # index
  local i=$1 key=${keys[$1]} model=${dirs[$1]} port=$((8000 + $1))
  local env_args=(PATH="$venv/bin:$PATH" HF_HUB_OFFLINE=1)
  local args=(serve "$model" --port "$port" --served-model-name "$key" "${engine_flags[@]}")
  if [[ $mode == static ]]; then
    args+=(--gpu-memory-utilization 0.05 --kv-cache-memory-bytes "${kvbytes[$key]}")
  else
    env_args+=(ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_IPC_NAME="$key"
      KVCACHED_GPU_UTILIZATION=0.95 KVCACHED_MIN_RESERVED_PAGES=1 KVCACHED_MAX_RESERVED_PAGES=2)
    [[ $mode == prism* ]] && { env_args+=(VLLM_SERVER_DEV_MODE=1); args+=(--enable-sleep-mode); }
  fi
  printf '%q ' env "${env_args[@]}" "$venv/bin/vllm" "${args[@]}" >> "$out/command.txt"; echo >> "$out/command.txt"
  setsid env "${env_args[@]}" "$venv/bin/vllm" "${args[@]}" > "$out/server-$key.log" 2>&1 < /dev/null &
  pids+=($!)
  for ((t = 0; t < 600; t++)); do
    curl -sf -m 2 "http://127.0.0.1:$port/health" > /dev/null && return 0
    kill -0 "${pids[-1]}" 2>/dev/null || break
    sleep 1
  done
  echo "STARTUP_FAILED $key" | tee "$out/status.txt"; tail -30 "$out/server-$key.log"; return 1
}
for i in "${!keys[@]}"; do start_engine "$i" || exit 1; done
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > "$out/idle_apps.txt"

targets=()
if [[ $mode == prism* ]]; then
  : "${PR_SLO:?prism modes need PR_SLO}"
  python3 - "$out/cluster.json" "$PR_SLO" "${keys[@]}" -- "${dirs[@]}" <<'EOF'
import json, sys
path, slo = sys.argv[1], json.loads(sys.argv[2])
rest = sys.argv[3:]; cut = rest.index("--"); keys, dirs = rest[:cut], rest[cut + 1:]
models = {}
for i, (k, d) in enumerate(zip(keys, dirs)):
    llama = "Llama" in d
    models[k] = {"weights_bytes": 6.43e9 if llama else 6.17e9,
                 "kv_bytes_per_token": 114688 if llama else 36864,
                 "prefill_tok_per_s": 7000 if llama else 7000,
                 "ttft_slo_s": slo[k]["ttft_slo_s"], "tpot_slo_s": slo[k]["tpot_slo_s"],
                 "ports": {"g0": 8000 + i}, "home": "g0"}
# gpu_bytes: memory for weights + KV after the engines' runtime overhead (~1 GB each).
# All three fit awake (~2 GB of KV left); sleeping one frees ~6 GB for the others' KV.
cfg = {"nodes": {"g0": {"host": "127.0.0.1", "gpu_bytes": 21.0e9, "max_active_bytes": 19.5e9}},
       "models": models}
json.dump(cfg, open(path, "w"), indent=1)
EOF
  ctl_args=(--port 9000 --config "$out/cluster.json" --no-placement
    --idle-evict "${PR_IDLE_EVICT:-45}")
  [[ $mode == prism-arb ]] && ctl_args+=(--no-time-sharing)
  setsid "$venv/bin/python" "$here/prism_controller.py" "${ctl_args[@]}" > "$out/controller.log" 2>&1 &
  pids+=($!)
  until curl -sf -m 2 localhost:9000/status > /dev/null; do sleep 1; done
  for k in "${keys[@]}"; do targets+=(--target "$k=9000"); done
else
  for i in "${!keys[@]}"; do targets+=(--target "${keys[$i]}=$((8000 + i))"); done
fi

setsid "$venv/bin/python" "$here/kvmon.py" --names "$(IFS=,; echo "${keys[*]}")" --out "$out/memory.jsonl" > "$out/kvmon.log" 2>&1 &
pids+=($!)
"$venv/bin/python" "$here/loadgen.py" "${targets[@]}" --trace "$trace" \
  --seed "${PR_SEED:-0}" --out "$out/requests.jsonl" > "$out/loadgen.log" 2>&1
status=$?
[[ $mode == prism* ]] && curl -s localhost:9000/status > "$out/controller_status.json"
[[ $status == 0 ]] && echo OK > "$out/status.txt" || echo LOADGEN_FAILED > "$out/status.txt"
cat "$out/status.txt"
exit $status
