#!/bin/bash
# One benchmark run of Prism behind the Conductor proxy (pd_proxy.py), in one of three modes:
#   PD_MODE=pd   (default) prefill/decode disaggregation: a prefill-pool server on
#                PF_GPUS, a decode-pool server on DEC_GPUS, and one Mooncake master
#                whose store carries the KV from one pool to the other;
#   PD_MODE=colo one server on PF_GPUS doing both phases (Mooncake only if
#                KVSTORE=mooncake), so the conductor can be compared without disaggregation.
# PD_SHARING controls the memory-sharing strategy inside each pool (PD_MODE=pd only):
#   prism    (default) full Prism + our store + TPOT cap.
#   spart    S-Partition: static per-model KV budgets (configs/static.json, 4/5 GiB).
#   kvcached kvcached-only: elastic memory, no Prism controller (configs/elastic.json).
# In all PD arms the Mooncake store is on for the prefill-to-decode handoff.
# CONDUCTOR=1 turns on the proxy's admission control. Same benchmark and metrics as
# ../ref/run_ref.sh; requests the conductor rejects count as SLO misses, and the run is
# OK if at least 99% of requests either succeeded or were rejected.
#
#   run_pd.sh NAME REP [CFG] [TTFT_SCALE] [TPOT_SCALE]
#     CFG: each server's model config (default depends on PD_SHARING; for colo: prism4.json)
#   env: PF_GPUS (pd 0,1; colo 0,1,2,3)  DEC_GPUS (2,3)  OUT (~/pd_results)  PD_SEG_GB (2,
#        Mooncake CPU memory per worker)  PD_PF_MB (2048, decode-side prefetch buffer per
#        worker)  PRISM_SLO_BASE (required: SLOs for the conductor and the proxy log)
#        PRISM_PROMPTS / SEED / MAX_MEM / CHUNKED_PREFILL / BENCH_TIMEOUT as in run_ref.sh;
#        PRISM_* fix flags (ACT_MEM_FIX, DIRECT_LOAD, REQUEUE, VALVE, ...) go to both servers
#        (only meaningful for PD_SHARING=prism).
set -u
[ -f "$HOME/STOP_QUEUE" ] && { echo "$1 SKIPPED (queue stopped)"; exit 0; }
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${PD_MODE:-pd}
SHARING=${PD_SHARING:-prism}
if [ "$MODE" = colo ]; then
  DEFCFG=prism4.json DEFPF=0,1,2,3 KVSTORE=${KVSTORE:-none}
else
  KVSTORE=mooncake
  case $SHARING in
    spart)    DEFCFG=static.json ;;
    kvcached) DEFCFG=elastic.json ;;
    prism)    DEFCFG=prism.json ;;
    *) echo "bad PD_SHARING=$SHARING (spart|kvcached|prism)"; exit 1 ;;
  esac
  DEFPF=0,1
fi
NAME=$1 REP=$2 CFG=$(readlink -f "${3:-$HERE/../ref/configs/$DEFCFG}") TTFT=${4:-5} TPOT=${5:-2}
PF=${PF_GPUS:-$DEFPF} DG=${DEC_GPUS:-2,3}
: "${PRISM_SLO_BASE:?run_pd.sh needs PRISM_SLO_BASE}"
OUT=${OUT:-$HOME/pd_results}/$NAME
MAX_MEM=${MAX_MEM:-16}
source "$HOME/prism-exp/exp/scripts/env.sh"
REPO=$PRISM_REPO
mkdir -p "$OUT"
if [ -f "$OUT/status.txt" ] && grep -q '^OK' "$OUT/status.txt"; then echo "$NAME already done"; exit 0; fi
exec 9>"$HOME/mooncake.lock"; flock 9  # one run at a time (GPUs, CPU memory)
# Every process started below closes fd 9 (9>&-): one that inherits it holds the lock
# after this run ends (a redis-server started here once blocked the next run for 45 min).

MODELS=$(python3 -c "import json;print(' '.join(m['model_name'] for m in json.load(open('$CFG'))))")
NMODELS=$(echo $MODELS | wc -w)
WORKERS=$(python3 -c "
import json,collections
c=collections.Counter(p['gpu_ids'][0] for m in json.load(open('$CFG')) for p in m['init_placements'] if p['on'])
print(max(c.values())+1)")
{ echo "mode=$MODE sharing=$SHARING conductor=${CONDUCTOR:-0} proxy_args=${PD_PROXY_ARGS:-} kvstore=$KVSTORE prefill_gpus=$PF decode_gpus=$DG cfg=$CFG rep=$REP ttft_scale=$TTFT tpot_scale=$TPOT"
  echo "max_mem=$MAX_MEM vmem=$PRISM_VMEM_GB prompts=${PRISM_PROMPTS:-trace} seed=${SEED:-42} chunked_prefill=${CHUNKED_PREFILL:-default}"
  echo "pd_seg_gb=${PD_SEG_GB:-2} pd_pf_mb=${PD_PF_MB:-2048} pd_wait_s=${PRISM_PD_WAIT_S:-2.0}"
  env | grep -E "^PRISM_(KV_|IDLE_S|ACT_MEM_FIX|VALVE|DIRECT_LOAD|CONDUCTOR|COND_|REQUEUE)" | sort
  cp "$CFG" "$OUT/config.json"; } > "$OUT/run.txt"

# A leftover server or proxy from an earlier run would answer on these ports and take
# this run's requests; refuse to start instead.
for port in 30000 31000 31200; do
  if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/get_model_names"; then
    echo "PORT_BUSY $port" > "$OUT/status.txt"; echo "$NAME PORT_BUSY $port"; exit 1
  fi
done

PIDS=()
stop() {
  for p in "${PIDS[@]}"; do kill -TERM -- -"$p" 2>/dev/null; done; sleep 5
  for p in "${PIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
}
trap stop EXIT

if [ "$KVSTORE" = mooncake ]; then
  MCP=50063
  export PRISM_KV_STORE=mooncake PRISM_KV_NS=$NAME PRISM_KV_MC_MASTER=127.0.0.1:$MCP PRISM_KV_ASYNC=1
  export PRISM_KV_MC_SEGMENT_GB=${PD_SEG_GB:-2}
  export MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER=65535 MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER=65535 MC_TCP_ADMISSION_TIMEOUT_MS=30000
  setsid "$(dirname "$(command -v python3)")/mooncake_master" --rpc_port "$MCP" --metrics_port 9003 \
    --default_kv_lease_ttl=60000 > "$OUT/master.log" 2>&1 < /dev/null 9>&- &
  PIDS+=($!)
  sleep 3
  kill -0 "${PIDS[0]}" 2>/dev/null || { echo "MOONCAKE_FAILED" > "$OUT/status.txt"; echo "$NAME MOONCAKE_FAILED"; exit 1; }
else
  export PRISM_KV_STORE=none
fi

# start_server ROLE GPUS -> sets SPORT; each server in its own directory (Prism's IPC
# sockets are relative paths named by logical GPU id) with its own redis and shm names.
start_server() {
  local role=$1 gpus=$2 g0=${2%%,*} d=$OUT/$1
  local port=$((31000 + 100 * g0)) redis=$((6379 + g0)) ngpu
  ngpu=$(echo "$gpus" | tr ',' '\n' | wc -l)
  mkdir -p "$d"; rm -f "$d"/kvstats_*.jsonl
  redis-cli -p "$redis" ping >/dev/null 2>&1 || redis-server --port "$redis" --daemonize yes --save "" >/dev/null 9>&-
  local args=(--model-config-file "$CFG" --host 127.0.0.1 --port "$port" --redis-port "$redis"
      --disable-cuda-graph --log-file "$d/server_internal.log")
  case $SHARING in
    spart)
      # S-Partition: fixed KV pools from static.json, no elastic memory, no controller.
      ;;
    kvcached)
      # kvcached-only: elastic memory via kvcached, no Prism controller.
      args+=(--enable-elastic-memory --use-kvcached-v0)
      ;;
    prism)
      # Full Prism: elastic memory, controller, scheduler, worker pool.
      args+=(--enable-elastic-memory --use-kvcached-v0 --enable-cpu-share-memory
             --max-mem-usage "$MAX_MEM" --enable-gpu-scheduler --enable-controller
             --policy simple-global --enable-model-service --enable-worker-pool
             --workers-per-gpu "$WORKERS" --num-model-service-workers 2 --num-gpus "$ngpu")
      ;;
  esac
  [ -n "${CHUNKED_PREFILL:-}" ] && args+=(--chunked-prefill-size "$CHUNKED_PREFILL")
  local renv=(PRISM_IPC_SUFFIX=_g$g0 PRISM_KV_STATS_DIR=$d)
  case $role in
    prefill) renv+=(PRISM_PD_ROLE=prefill PRISM_KV_WRITE_THROUGH=1 PRISM_KV_PREFETCH=${PRISM_KV_PREFETCH:-1}) ;;
    decode) renv+=(PRISM_PD_ROLE=decode PRISM_KV_WRITE_THROUGH=0 PRISM_KV_PREFETCH=1 PRISM_KV_PF_MB=${PD_PF_MB:-2048}) ;;
    colo) renv+=(PRISM_PD_ROLE=) ;;
  esac
  # Started from this shell (not a subshell), so $! is the server itself and setsid makes
  # it a process-group leader that stop() can kill with its children. (A subshell here
  # left $! pointing at the subshell: the servers outlived the run and held the caller's
  # pipe open.)
  cd "$d"
  CUDA_VISIBLE_DEVICES=$gpus env "${renv[@]}" setsid python3 -m sglang.launch_multi_model_server "${args[@]}" \
      > "$d/server.log" 2>&1 < /dev/null 9>&- &
  PIDS+=($!)
  echo $! > "$d/pid"
  cd "$OUT"
  SPORT=$port
}
if [ "$MODE" = colo ]; then
  start_server colo "$PF"; PPORT=$SPORT; DPORT=; PORTS=$PPORT
else
  start_server prefill "$PF"; PPORT=$SPORT
  start_server decode "$DG"; DPORT=$SPORT; PORTS="$PPORT $DPORT"
fi
for port in $PORTS; do
  for i in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$port/get_model_names" >/dev/null 2>&1 && break
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { echo "STARTUP_FAILED" > "$OUT/status.txt"; echo "$NAME STARTUP_FAILED"; exit 1; }; done
    sleep 2
  done
  curl -sf "http://127.0.0.1:$port/get_model_names" >/dev/null || { echo "STARTUP_TIMEOUT" > "$OUT/status.txt"; exit 1; }
done
XPORT=30000
PARGS=(--port $XPORT --prefill "http://127.0.0.1:$PPORT" --slo-base "$PRISM_SLO_BASE"
       --ttft-scale "$TTFT" --tpot-scale "$TPOT" --log "$OUT/pd_requests.jsonl")
[ -n "$DPORT" ] && PARGS+=(--decode "http://127.0.0.1:$DPORT")
[ "${CONDUCTOR:-0}" = 1 ] && PARGS+=(--conductor)
[ -n "${PD_PROXY_ARGS:-}" ] && PARGS+=($PD_PROXY_ARGS)  # e.g. conductor v2: --cap-window 20
setsid python3 "$HERE/pd_proxy.py" "${PARGS[@]}" > "$OUT/proxy.log" 2>&1 < /dev/null 9>&- &
XPID=$!
PIDS+=($XPID)
for i in $(seq 1 30); do curl -sf "http://127.0.0.1:$XPORT/get_model_names" >/dev/null 2>&1 && break; sleep 1; done
kill -0 "$XPID" 2>/dev/null || { echo "PROXY_FAILED" > "$OUT/status.txt"; echo "$NAME PROXY_FAILED"; exit 1; }
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_after_start.txt"

cd "$REPO/benchmark/multi-model"
timeout "${BENCH_TIMEOUT:-10800}" python3 benchmark.py --base-url "http://127.0.0.1:$XPORT" \
  --num-models "$NMODELS" --model-paths $MODELS --e2e-benchmark --real-trace ./real_trace.pkl \
  --time-scale "${TIME_SCALE:-1}" --replication "$REP" --num-gpus 4 \
  --ttft-slo-scale "$TTFT" --tpot-slo-scale "$TPOT" --seed "${SEED:-42}" \
  --exp-name "$NAME" --results-path "$OUT" --request-path "$OUT" > "$OUT/bench.log" 2>&1
rc=$?
curl -sf "http://127.0.0.1:$XPORT/conductor_stats" > "$OUT/conductor_stats.json" 2>/dev/null
grep -h "ACTION" "$OUT"/*/server_internal.log* 2>/dev/null > "$OUT/actions.txt"
if [ $rc -eq 0 ] && compgen -G "$OUT/*output_requests*.json" >/dev/null; then
  python3 - "$OUT" > "$OUT/status.txt" <<'PY'
import glob, json, os, sys
f = sorted(glob.glob(os.path.join(sys.argv[1], "*output_requests*.json")), key=os.path.getmtime)[-1]
rs = json.load(open(f)); ok = sum(r["success"] for r in rs)
p = os.path.join(sys.argv[1], "pd_requests.jsonl")
rej = sum('"rejected"' in l for l in open(p)) if os.path.exists(p) else 0
tag = f" ({rej} rejected by the conductor)" if rej else ""
print(("OK" if ok + rej >= 0.99 * len(rs) else f"DEGRADED {ok}/{len(rs)} succeeded") + tag)
PY
else
  echo "BENCH_FAILED rc=$rc" > "$OUT/status.txt"
fi
echo "$NAME $(cat "$OUT/status.txt") | $(grep -c . "$OUT/actions.txt") controller actions"
