#!/usr/bin/env bash
# Run the authors' Prism server + benchmark client for one experiment.
#
#   run_ref.sh MODE NAME GPUS CFG REPLICATION [TTFT_SCALE] [TPOT_SCALE]
#
#   MODE   static | elastic | prism   (S-Partition / kvcached-only / full Prism)
#   GPUS   CUDA_VISIBLE_DEVICES, e.g. "0,1" (8-model runs) or "2" (solo baselines)
#   CFG    model config json (make_configs.py); its model names select the trace slots
#
# Env: PORT (default 31000+first GPU), REDIS_PORT (default 6379+first GPU),
#      TIME_SCALE (1 = the trace's 600 s), MAX_MEM (Prism per-GPU budget, GiB),
#      PRISM_SLO_BASE (L4 baselines; Prism's scheduler orders by these deadlines),
#      OUT (results root, default ~/ref_results), SEED (benchmark seed, default 42),
#      RADIX (1 = prefix caching on; the paper's runs and the default keep it off),
#      PRISM_PROMPTS (make_workload.py output; default: the trace's "Hello ..." prompts),
#      KVSTORE (none | local | mooncake: KV retention, ../kvstore/kv_store.py; needs RADIX=1),
#      PRISM_KV_* (kv_store.py knobs, passed through).
# Writes OUT/NAME/{server.log,bench.log,*.json,status.txt}.
set -u
[ -f "$HOME/STOP_QUEUE" ] && { echo "$2 SKIPPED (queue stopped)"; exit 0; }  # stop a queue cleanly between runs
# One Mooncake-backed server at a time: two at once exhausted the box RAM (Mooncake
# segments + pinned buffers), and paired queue tracks drift so they can overlap.
if [ "${KVSTORE:-none}" = mooncake ] && [ -z "${MC_LOCKED:-}" ]; then
  exec env MC_LOCKED=1 flock "$HOME/mooncake.lock" bash "$0" "$@"
fi
MODE=$1 NAME=$2 GPUS=$3 CFG=$(readlink -f "$4") REP=$5 TTFT=${6:-5} TPOT=${7:-2}
G0=${GPUS%%,*}
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
PORT=${PORT:-$((31000 + 100 * G0))}   # servers also open internal ports just above PORT
REDIS_PORT=${REDIS_PORT:-$((6379 + G0))}
TS=${TIME_SCALE:-1}
MAX_MEM=${MAX_MEM:-16}  # 18.5 OOMed on model activation with prefix caching on (L4, 2026-11-15)
RADIX=${RADIX:-0}
KVSTORE=${KVSTORE:-none}
OUT=${OUT:-$HOME/ref_results}/$NAME
source "$HOME/prism-exp/exp/scripts/env.sh"
export PRISM_IPC_SUFFIX=_g$G0   # unique kvcached shm names per server (patch_prism.py #3)
REPO=$PRISM_REPO
mkdir -p "$OUT"
if [ -f "$OUT/status.txt" ] && grep -q '^OK' "$OUT/status.txt"; then echo "$NAME already done"; exit 0; fi

redis-cli -p "$REDIS_PORT" ping >/dev/null 2>&1 || redis-server --port "$REDIS_PORT" --daemonize yes --save "" >/dev/null
MODELS=$(python3 -c "import json;print(' '.join(m['model_name'] for m in json.load(open('$CFG'))))")
NMODELS=$(echo $MODELS | wc -w)
# workers per GPU must cover the busiest GPU's on:true models (+1 for an activation)
WORKERS=$(python3 -c "
import json,collections
c=collections.Counter(p['gpu_ids'][0] for m in json.load(open('$CFG')) for p in m['init_placements'] if p['on'])
print(max(c.values())+1)")

args=(--model-config-file "$CFG" --host 127.0.0.1 --port "$PORT" --redis-port "$REDIS_PORT"
      --disable-cuda-graph --log-file "$OUT/server_internal.log")
[ "$RADIX" = 1 ] || args+=(--disable-radix-cache)
[ -n "${CHUNKED_PREFILL:-}" ] && args+=(--chunked-prefill-size "$CHUNKED_PREFILL")  # same for every system in a comparison
case $MODE in
  static) ;;
  elastic) args+=(--enable-elastic-memory --use-kvcached-v0) ;;
  prism) args+=(--enable-elastic-memory --use-kvcached-v0 --enable-cpu-share-memory
                --max-mem-usage "$MAX_MEM" --enable-gpu-scheduler --enable-controller
                --policy simple-global --enable-model-service --enable-worker-pool
                --workers-per-gpu "$WORKERS" --num-model-service-workers 2 --num-gpus "$NGPU") ;;
  *) echo "bad mode $MODE"; exit 1 ;;
esac
{ echo "mode=$MODE gpus=$GPUS cfg=$CFG rep=$REP ts=$TS ttft_scale=$TTFT tpot_scale=$TPOT"
  echo "max_mem=$MAX_MEM slo_base=${PRISM_SLO_BASE:-authors-H100} vmem=$PRISM_VMEM_GB"
  echo "radix=$RADIX prompts=${PRISM_PROMPTS:-trace} seed=${SEED:-42} kvstore=$KVSTORE chunked_prefill=${CHUNKED_PREFILL:-default}"
  env | grep -E "^PRISM_(KV_|IDLE_S|ACT_MEM_FIX|VALVE|DIRECT_LOAD|CONDUCTOR|COND_)" | sort
  cp "$CFG" "$OUT/config.json"; } > "$OUT/run.txt"

MC_PID=
if [ "$KVSTORE" != none ]; then
  export PRISM_KV_STORE=$KVSTORE PRISM_KV_NS=$NAME PRISM_KV_STATS_DIR=$OUT
  rm -f "$OUT"/kvstats_*.jsonl
  if [ "$KVSTORE" = mooncake ]; then
    MCP=$((50063 + G0))
    export PRISM_KV_MC_MASTER=127.0.0.1:$MCP
    # loopback TCP: allow deep per-peer queues and long batched reads (see benchmarks/run_store_contention.sh)
    export MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER=65535 MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER=65535 MC_TCP_ADMISSION_TIMEOUT_MS=30000
    setsid "$(dirname "$(command -v python3)")/mooncake_master" --rpc_port "$MCP" --metrics_port $((9003 + G0)) \
      --default_kv_lease_ttl=60000 > "$OUT/master.log" 2>&1 < /dev/null &
    MC_PID=$!
    sleep 3
    kill -0 "$MC_PID" 2>/dev/null || { echo "MOONCAKE_FAILED" > "$OUT/status.txt"; echo "$NAME MOONCAKE_FAILED"; exit 1; }
  fi
fi

# Prism's ZMQ IPC sockets are relative paths named by logical GPU id (e.g.
# gpu_scheduler_0_to_worker_0), so servers started from one directory take over each
# other's sockets. Start each server in its own run directory.
cd "$OUT"
CUDA_VISIBLE_DEVICES=$GPUS setsid python3 -m sglang.launch_multi_model_server "${args[@]}" \
  > "$OUT/server.log" 2>&1 &
SPID=$!
cd "$REPO/benchmark/multi-model"
stop() { kill -TERM -- -"$SPID" 2>/dev/null; sleep 5; kill -KILL -- -"$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
        [ -n "$MC_PID" ] && { kill -TERM -- -"$MC_PID" 2>/dev/null; sleep 1; kill -KILL -- -"$MC_PID" 2>/dev/null; }; }
trap stop EXIT
for i in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/get_model_names" >/dev/null 2>&1 && break
  kill -0 "$SPID" 2>/dev/null || { echo "STARTUP_FAILED" > "$OUT/status.txt"; echo "$NAME STARTUP_FAILED"; exit 1; }
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/get_model_names" >/dev/null || { echo "STARTUP_TIMEOUT" > "$OUT/status.txt"; exit 1; }
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_after_start.txt"

timeout "${BENCH_TIMEOUT:-10800}" python3 benchmark.py --base-url "http://127.0.0.1:$PORT" \
  --num-models "$NMODELS" --model-paths $MODELS --e2e-benchmark --real-trace ./real_trace.pkl \
  --time-scale "$TS" --replication "$REP" --num-gpus "$NGPU" \
  --ttft-slo-scale "$TTFT" --tpot-slo-scale "$TPOT" --seed "${SEED:-42}" \
  --exp-name "$NAME" --results-path "$OUT" --request-path "$OUT" > "$OUT/bench.log" 2>&1
rc=$?
grep -h "ACTION" "$OUT"/server_internal.log* 2>/dev/null > "$OUT/actions.txt"
if [ $rc -eq 0 ] && compgen -G "$OUT/*output_requests*.json" >/dev/null; then
  # benchmark.py exits 0 even if the server died mid-run; require >= 99% successes
  python3 - "$OUT" > "$OUT/status.txt" <<'PY'
import glob, json, os, sys
f = sorted(glob.glob(os.path.join(sys.argv[1], "*output_requests*.json")), key=os.path.getmtime)[-1]
rs = json.load(open(f)); ok = sum(r["success"] for r in rs)
print("OK" if ok >= 0.99 * len(rs) else f"DEGRADED {ok}/{len(rs)} succeeded")
PY
else
  echo "BENCH_FAILED rc=$rc" > "$OUT/status.txt"
fi
echo "$NAME $(cat "$OUT/status.txt") | $(grep -c . "$OUT/actions.txt") controller actions"
