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
#        worker)  PD_CFG_DECODE (optional: config file for decode pool, overrides CFG)
#        PRISM_SLO_BASE (required: SLOs for the conductor and the proxy log)
#        PRISM_PROMPTS / SEED / MAX_MEM / CHUNKED_PREFILL / RUN_WATCHDOG as in run_ref.sh;
#        RUN_WATCHDOG (default 3000 s)  LOCK_TIMEOUT (default 300 s)
#        PRISM_* fix flags (ACT_MEM_FIX, DIRECT_LOAD, REQUEUE, VALVE, ...) go to both servers
#        (only meaningful for PD_SHARING=prism).
#
# Safety: the run is guarded by a watchdog timer (RUN_WATCHDOG, default 3000 s) that
# kills all children and writes HUNG status with attainment bounds from the proxy log.
# The queue script does not need BENCH_TIMEOUT; run_pd.sh is self-contained.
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
# Per-role config: decode pool can use a different config (larger KV budgets, since
# decode-pool requests don't run long prefills and need less activation headroom).
# PD_CFG_DECODE overrides CFG for the decode pool only. Unset = both pools use CFG.
CFG_DEC=${PD_CFG_DECODE:+$(readlink -f "$PD_CFG_DECODE")}
CFG_DEC=${CFG_DEC:-$CFG}
PF=${PF_GPUS:-$DEFPF} DG=${DEC_GPUS:-2,3}
: "${PRISM_SLO_BASE:?run_pd.sh needs PRISM_SLO_BASE}"
OUT=${OUT:-$HOME/pd_results}/$NAME
MAX_MEM=${MAX_MEM:-16}
source "$HOME/prism-exp/exp/scripts/env.sh"
REPO=$PRISM_REPO
mkdir -p "$OUT"
if [ -f "$OUT/status.txt" ] && grep -q '^OK' "$OUT/status.txt"; then echo "$NAME already done"; exit 0; fi

# ---- Lock ----
# One PD run at a time (GPUs + CPU memory). Wait up to LOCK_TIMEOUT for the lock;
# if another run holds it beyond that, exit with LOCK_TIMEOUT instead of blocking
# the queue indefinitely.
LOCK_TIMEOUT=${LOCK_TIMEOUT:-300}
exec 9>"$HOME/mooncake.lock"
flock -w "$LOCK_TIMEOUT" 9 || { echo "LOCK_TIMEOUT" > "$OUT/status.txt"; echo "$NAME LOCK_TIMEOUT"; exit 1; }
# Every process started below closes fd 9 (9>&-): one that inherits it holds the lock
# after this run ends (a redis-server started here once blocked the next run for 45 min).

# ---- Pre-run cleanup ----
# Kill leftover processes from crashed prior runs and remove stale shm segments.
pkill -f "mooncake_master.*--rpc_port 5006" 2>/dev/null || true
for suffix in _g0 _g1 _g2 _g3; do
  rm -f /dev/shm/kvcached"$suffix"* 2>/dev/null
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_before_start.txt" 2>/dev/null

# A leftover server or proxy from an earlier run would answer on these ports and take
# this run's requests; refuse to start instead.
for port in 30000 31000 31200; do
  if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/get_model_names"; then
    echo "PORT_BUSY $port" > "$OUT/status.txt"; echo "$NAME PORT_BUSY $port"; exit 1
  fi
done

# ---- PID tracking ----
# PIDs are recorded in $OUT/pids.txt so the watchdog subshell (which can't see
# the main shell's PIDS array) can read them. BPID (benchmark) is in bpid.txt.
# Every setsid'd child is a process-group leader, so kill -TERM -- -$p works.
WATCHDOG=${RUN_WATCHDOG:-3000}
PER_REP=754  # requests per replication in the trace
: > "$OUT/pids.txt"
: > "$OUT/bpid.txt"

# kill_all: kill every tracked PID by process group, then the benchmark.
# Used by both the normal EXIT trap and the watchdog.
kill_all() {
  local sig=$1
  while read -r p; do
    [ -n "$p" ] && kill "$sig" -- -"$p" 2>/dev/null
  done < "$OUT/pids.txt"
  local bp; bp=$(cat "$OUT/bpid.txt" 2>/dev/null)
  [ -n "$bp" ] && kill "$sig" "$bp" 2>/dev/null
}

# verify_clean: after killing, check ports are free and no compute processes
# remain. Kill stragglers by port if found.
verify_clean() {
  for port in 30000 31000 31200; do
    local pid
    pid=$(lsof -ti "tcp:$port" 2>/dev/null) || true
    if [ -n "$pid" ]; then
      echo "watchdog: straggler on port $port pid=$pid, killing" >> "$OUT/cleanup.log"
      kill -KILL $pid 2>/dev/null || true
    fi
  done
  # nvidia-smi compute processes (only on GPU box; ignore if nvidia-smi absent)
  local gpu_pids
  gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u) || true
  if [ -n "$gpu_pids" ]; then
    echo "watchdog: GPU compute processes after cleanup: $gpu_pids" >> "$OUT/cleanup.log"
    for gp in $gpu_pids; do
      # Only kill if it's one of ours (listed in pids.txt or bpid.txt)
      if grep -qw "$gp" "$OUT/pids.txt" "$OUT/bpid.txt" 2>/dev/null; then
        kill -KILL "$gp" 2>/dev/null || true
      fi
    done
  fi
}

# ---- Watchdog ----
# Fires after RUN_WATCHDOG seconds. Writes HUNG status with attainment bounds,
# then explicitly kills every tracked process by process group.
# Because run_pd.sh is invoked as `bash run_pd.sh | tee` (not a process-group
# leader), kill -- -$$ would be a no-op. Instead we kill each child explicitly.
(
  sleep "$WATCHDOG"
  # Compute attainment bounds from whatever the proxy logged so far.
  bounds=$(python3 -c "
import json, os
p = '$OUT/pd_requests.jsonl'
base = json.load(open('$PRISM_SLO_BASE'))
expected = $PER_REP * $REP
both = finished = 0
if os.path.exists(p):
    for line in open(p):
        r = json.loads(line)
        b = base.get(r.get('model'))
        if r.get('finish') is not None or r.get('rejected'):
            finished += 1
        if not b or r.get('finish') is None or r.get('prefill_first_token') is None:
            continue
        ttft = r['prefill_first_token'] - r['arrival']
        tpot = r.get('tpot')
        tpot_ok = (r.get('out_len') or 0) <= 1 or (tpot is not None and tpot * 1000 < 2 * b['tpot_ms'])
        both += ttft < 5 * b['ttft_s'] and tpot_ok
lo = both / expected if expected else 0
hi = (both + expected - finished) / expected if expected else 0
print(f'{lo:.3f}-{hi:.3f} ({finished}/{expected} finished)')
" 2>/dev/null || echo "bounds unavailable")
  echo "HUNG watchdog=${WATCHDOG}s both_slo=$bounds" > "$OUT/status.txt"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_hung.txt" 2>/dev/null
  # TERM every tracked process group, wait, KILL survivors.
  kill_all -TERM
  sleep 10
  kill_all -KILL
  verify_clean
  # Finally kill the main shell so the queue moves on.
  kill -TERM "$$" 2>/dev/null
) &
WDPID=$!

MODELS=$(python3 -c "import json;print(' '.join(m['model_name'] for m in json.load(open('$CFG'))))")
NMODELS=$(echo $MODELS | wc -w)
WORKERS=$(python3 -c "
import json,collections
c=collections.Counter(p['gpu_ids'][0] for m in json.load(open('$CFG')) for p in m['init_placements'] if p['on'])
print(max(c.values())+1)")
{ echo "mode=$MODE sharing=$SHARING conductor=${CONDUCTOR:-0} proxy_args=${PD_PROXY_ARGS:-} kvstore=$KVSTORE prefill_gpus=$PF decode_gpus=$DG cfg_prefill=$CFG cfg_decode=$CFG_DEC rep=$REP ttft_scale=$TTFT tpot_scale=$TPOT"
  echo "max_mem=$MAX_MEM vmem=$PRISM_VMEM_GB prompts=${PRISM_PROMPTS:-trace} seed=${SEED:-42} chunked_prefill=${CHUNKED_PREFILL:-default} watchdog=$WATCHDOG"
  echo "pd_seg_gb=${PD_SEG_GB:-2} pd_pf_mb=${PD_PF_MB:-2048} pd_wait_s=${PRISM_PD_WAIT_S:-2.0}"
  env | grep -E "^PRISM_(KV_|IDLE_S|ACT_MEM_FIX|VALVE|DIRECT_LOAD|CONDUCTOR|COND_|REQUEUE|TPOT_)" | sort
  cp "$CFG" "$OUT/config_prefill.json"
  cp "$CFG_DEC" "$OUT/config_decode.json"; } > "$OUT/run.txt"

PIDS=()
# record_pid: append to both the shell array and the PID file.
record_pid() { PIDS+=("$1"); echo "$1" >> "$OUT/pids.txt"; }

stop() {
  kill "$WDPID" 2>/dev/null  # cancel watchdog on normal exit
  kill_all -TERM; sleep 5; kill_all -KILL
  verify_clean
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_after_stop.txt" 2>/dev/null
}
trap stop EXIT

if [ "$KVSTORE" = mooncake ]; then
  MCP=50063
  export PRISM_KV_STORE=mooncake PRISM_KV_NS=$NAME PRISM_KV_MC_MASTER=127.0.0.1:$MCP PRISM_KV_ASYNC=1
  export PRISM_KV_MC_SEGMENT_GB=${PD_SEG_GB:-2}
  export MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER=65535 MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER=65535 MC_TCP_ADMISSION_TIMEOUT_MS=30000
  setsid "$(dirname "$(command -v python3)")/mooncake_master" --rpc_port "$MCP" --metrics_port 9003 \
    --default_kv_lease_ttl=60000 > "$OUT/master.log" 2>&1 < /dev/null 9>&- &
  record_pid $!
  sleep 3
  kill -0 "${PIDS[0]}" 2>/dev/null || { echo "MOONCAKE_FAILED" > "$OUT/status.txt"; echo "$NAME MOONCAKE_FAILED"; exit 1; }
else
  export PRISM_KV_STORE=none
fi

# start_server ROLE GPUS CFG_FILE -> sets SPORT; each server in its own directory
# (Prism's IPC sockets are relative paths named by logical GPU id) with its own
# redis and shm names.
start_server() {
  local role=$1 gpus=$2 cfg=$3 g0=${2%%,*} d=$OUT/$1
  local port=$((31000 + 100 * g0)) redis=$((6379 + g0)) ngpu
  ngpu=$(echo "$gpus" | tr ',' '\n' | wc -l)
  mkdir -p "$d"; rm -f "$d"/kvstats_*.jsonl
  cp "$cfg" "$d/config.json"
  redis-cli -p "$redis" ping >/dev/null 2>&1 || redis-server --port "$redis" --daemonize yes --save "" >/dev/null 9>&-
  local args=(--model-config-file "$cfg" --host 127.0.0.1 --port "$port" --redis-port "$redis"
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
  record_pid $!
  echo $! > "$d/pid"
  cd "$OUT"
  SPORT=$port
}
if [ "$MODE" = colo ]; then
  start_server colo "$PF" "$CFG"; PPORT=$SPORT; DPORT=; PORTS=$PPORT
else
  start_server prefill "$PF" "$CFG"; PPORT=$SPORT
  start_server decode "$DG" "$CFG_DEC"; DPORT=$SPORT; PORTS="$PPORT $DPORT"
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
record_pid $XPID
for i in $(seq 1 30); do curl -sf "http://127.0.0.1:$XPORT/get_model_names" >/dev/null 2>&1 && break; sleep 1; done
kill -0 "$XPID" 2>/dev/null || { echo "PROXY_FAILED" > "$OUT/status.txt"; echo "$NAME PROXY_FAILED"; exit 1; }
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_after_start.txt"

cd "$REPO/benchmark/multi-model"
# The watchdog (RUN_WATCHDOG) is the authoritative timeout for the whole run.
# BENCH_TIMEOUT is a soft inner limit on the benchmark alone — set it to watchdog minus
# startup margin so the benchmark exits cleanly before the watchdog kills everything.
BENCH_TIMEOUT=${BENCH_TIMEOUT:-$((WATCHDOG - 600))}
[ "$BENCH_TIMEOUT" -lt 60 ] && BENCH_TIMEOUT=60
# Run benchmark in the BACKGROUND and wait for it. This lets bash deliver signals
# (SIGTERM from the watchdog) immediately instead of deferring them until a foreground
# child finishes. Without this, `timeout benchmark.py` in the foreground blocks signal
# delivery for its entire duration, and the watchdog can't kill a hung run.
timeout "$BENCH_TIMEOUT" python3 benchmark.py --base-url "http://127.0.0.1:$XPORT" \
  --num-models "$NMODELS" --model-paths $MODELS --e2e-benchmark --real-trace ./real_trace.pkl \
  --time-scale "${TIME_SCALE:-1}" --replication "$REP" --num-gpus 4 \
  --ttft-slo-scale "$TTFT" --tpot-slo-scale "$TPOT" --seed "${SEED:-42}" \
  --exp-name "$NAME" --results-path "$OUT" --request-path "$OUT" > "$OUT/bench.log" 2>&1 &
BPID=$!
echo "$BPID" > "$OUT/bpid.txt"
wait "$BPID" 2>/dev/null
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
elif ! grep -q '^HUNG' "$OUT/status.txt" 2>/dev/null; then
  # Only write BENCH_FAILED if the watchdog hasn't already written HUNG.
  echo "BENCH_FAILED rc=$rc" > "$OUT/status.txt"
fi
echo "$NAME $(cat "$OUT/status.txt") | $(grep -c . "$OUT/actions.txt") controller actions"
