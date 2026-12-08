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
#      PRISM_KV_* (kv_store.py knobs, passed through),
#      RUN_WATCHDOG (wall-clock timeout in seconds for the entire run, default 3000 = 50 min),
#      STALL_CHECK_S (stall detector interval, default 0 = disabled; uses server.log HTTP 200s),
#      MEM_SAMPLE_S (memory sampler interval, default 30).
# Writes OUT/NAME/{server.log,bench.log,*.json,status.txt,mem_samples.csv}.
#
# Hardening:
#   - Attempt archival: if a prior attempt exists, moves its outputs to attempt_<ts>/.
#   - Skip rule: skips OK, DEGRADED, HUNG, STALLED, OOM, BENCH_FAILED rc=124.
#     Retries only STARTUP_FAILED, STARTUP_TIMEOUT, PORT_BUSY, LOCK_TIMEOUT, MOONCAKE_FAILED.
#   - Stall detector: if no new completed requests for STALL_CHECK_S, writes STALLED.
#   - Memory sampler: nvidia-smi every MEM_SAMPLE_S to mem_samples.csv.
#   - /dev/shm cleanup: lsof-based in-use check only (safe for paired stacks).
#
# Execution layers (outermost first):
#   1. flock -o -E 75 -w 2700 on mooncake.lock (if KVSTORE=mooncake) — serializes
#      mooncake runs.  Exit 75 = lock timeout.  Exit 1 = inner run's own failure.
#   2. Guard watchdog (guard.sh) — starts AFTER the lock is acquired, so lock-wait
#      time never counts.  On timeout it kills every tracked PID by process group
#      and writes HUNG status.
#   3. Inner run — server startup, benchmark (background + wait), teardown.
set -u
[ -f "$HOME/STOP_QUEUE" ] && { echo "$2 SKIPPED (queue stopped)"; exit 0; }

# ==== Layer 1: Mooncake flock (outermost) ====
# flock -o: only the flock process holds the lock; children don't inherit the fd.
# -E 75: exit code 75 on lock timeout (distinguishes from inner exit 1).
# -w 2700: bounded 45 min wait.
if [ "${KVSTORE:-none}" = mooncake ] && [ -z "${MC_LOCKED:-}" ]; then
  FLOCK_WAIT=${FLOCK_WAIT:-2700}
  env MC_LOCKED=1 flock -o -E 75 -w "$FLOCK_WAIT" "$HOME/mooncake.lock" bash "$0" "$@"
  FLOCK_RC=$?
  if [ $FLOCK_RC -eq 75 ]; then
    RUN_OUT="${OUT:-$HOME/ref_results}/$2"
    mkdir -p "$RUN_OUT"
    echo "LOCK_TIMEOUT 0/0 flock wait exceeded ${FLOCK_WAIT}s" > "$RUN_OUT/status.txt"
    echo "$2 LOCK_TIMEOUT (flock wait exceeded ${FLOCK_WAIT}s)"
  fi
  exit $FLOCK_RC
fi

# ==== Layers 2+3: Guard watchdog + inner run ====
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=$1 NAME=$2 GPUS=$3 CFG=$(readlink -f "$4") REP=$5 TTFT=${6:-5} TPOT=${7:-2}
G0=${GPUS%%,*}
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
PORT=${PORT:-$((31000 + 100 * G0))}
REDIS_PORT=${REDIS_PORT:-$((6379 + G0))}
TS=${TIME_SCALE:-1}
MAX_MEM=${MAX_MEM:-16}
RADIX=${RADIX:-0}
KVSTORE=${KVSTORE:-none}
OUT=${OUT:-$HOME/ref_results}/$NAME
source "$HOME/prism-exp/exp/scripts/env.sh"
export PRISM_IPC_SUFFIX=_g$G0
REPO=$PRISM_REPO
mkdir -p "$OUT"

# ==== Skip rule ====
# Skip terminal statuses; retry only startup/port/lock failures.
if [ -f "$OUT/status.txt" ]; then
  _status=$(head -1 "$OUT/status.txt")
  case "$_status" in
    OK*|DEGRADED*|HUNG*|STALLED*|OOM*)
      echo "$NAME already done ($_status)"; exit 0 ;;
    BENCH_FAILED\ rc=124*)
      echo "$NAME already done ($_status, timeout)"; exit 0 ;;
    STARTUP_FAILED*|STARTUP_TIMEOUT*|PORT_BUSY*|LOCK_TIMEOUT*|MOONCAKE_FAILED*)
      # Retryable — archive and retry below
      ;;
    *)
      # Unknown status — archive and retry
      ;;
  esac
fi

# ==== Attempt archival ====
# Move prior attempt outputs into attempt_<timestamp>/ so the retry starts clean.
if [ -f "$OUT/status.txt" ] || compgen -G "$OUT/server.log" >/dev/null 2>&1; then
  _ts=$(date +%Y%m%d_%H%M%S)
  _arch="$OUT/attempt_${_ts}"
  mkdir -p "$_arch"
  for _f in "$OUT"/*; do
    [ -f "$_f" ] && mv "$_f" "$_arch/" 2>/dev/null || true
  done
  echo "$NAME archived prior attempt to attempt_${_ts}"
fi

# ---- /dev/shm cleanup: lsof-based in-use check ----
# Two stacks may run at once on different GPU pairs; a blind delete would hit
# the paired stack's segments.  Only remove segments not held open by any process.
_shm_cleanup() {
  for f in /dev/shm/kvcached*; do
    [ -e "$f" ] || continue
    if ! lsof "$f" >/dev/null 2>&1; then
      rm -f "$f" 2>/dev/null
    fi
  done
}
_shm_cleanup

# ---- Guard: shared watchdog and process tracking ----
source "$HERE/../common/guard.sh"
guard_init "$OUT"
WATCHDOG=${RUN_WATCHDOG:-3000}
GUARD_PORTS="$PORT"

# Count completed requests from the server's HTTP 200 response lines.
# The benchmark writes output_requests.json only at the END of a run, so it
# cannot be used for mid-run progress.  The SGLang server logs one uvicorn
# access line per completed request:
#   (APIServer pid=NNN) INFO: 127.0.0.1:PORT - "POST /v1/... HTTP/1.1" 200 OK
_count_server_completions() {
  grep -c '" 200' "$OUT/server.log" 2>/dev/null || echo 0
}

# Watchdog hook: HUNG status with output-file bounds.
guard_watchdog_hook() {
  local wd_s=$1
  local bound
  bound=$(python3 -c "
import glob, json, os
d = '$OUT'
fs = sorted(glob.glob(os.path.join(d, '*output_requests*.json')), key=os.path.getmtime)
if fs:
    rs = json.load(open(fs[-1])); ok = sum(r['success'] for r in rs)
    print(f'HUNG {ok}/{len(rs)} completed before watchdog')
else:
    print('HUNG 0/0 no output before watchdog')
" 2>/dev/null || echo "HUNG (could not read output)")
  echo "$bound" > "$GUARD_OUT/status.txt"
}

guard_start_watchdog "$WATCHDOG"
trap guard_stop EXIT

# ---- Memory sampler (background) ----
MEM_SAMPLE_S=${MEM_SAMPLE_S:-30}
(
  exec </dev/null >"$OUT/mem_samples.csv" 2>/dev/null
  echo "timestamp,gpu,mem_used_mib"
  while true; do
    sleep "$MEM_SAMPLE_S" &
    _MSLEEP=$!
    trap 'kill $_MSLEEP 2>/dev/null; exit 0' TERM
    wait $_MSLEEP 2>/dev/null || exit 0
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | \
      while IFS=', ' read -r idx mem; do
        echo "$(date +%s),$idx,$mem"
      done
  done
) &
_MEM_PID=$!

redis-cli -p "$REDIS_PORT" ping >/dev/null 2>&1 || redis-server --port "$REDIS_PORT" --daemonize yes --save "" >/dev/null
MODELS=$(python3 -c "import json;print(' '.join(m['model_name'] for m in json.load(open('$CFG'))))")
NMODELS=$(echo $MODELS | wc -w)
WORKERS=$(python3 -c "
import json,collections
c=collections.Counter(p['gpu_ids'][0] for m in json.load(open('$CFG')) for p in m['init_placements'] if p['on'])
print(max(c.values())+1)")

args=(--model-config-file "$CFG" --host 127.0.0.1 --port "$PORT" --redis-port "$REDIS_PORT"
      --disable-cuda-graph --log-file "$OUT/server_internal.log")
[ "$RADIX" = 1 ] || args+=(--disable-radix-cache)
[ -n "${CHUNKED_PREFILL:-}" ] && args+=(--chunked-prefill-size "$CHUNKED_PREFILL")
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
  echo "radix=$RADIX prompts=${PRISM_PROMPTS:-trace} seed=${SEED:-42} kvstore=$KVSTORE chunked_prefill=${CHUNKED_PREFILL:-default} watchdog=$WATCHDOG"
  env | grep -E "^PRISM_(KV_|IDLE_S|ACT_MEM_FIX|VALVE|DIRECT_LOAD|CONDUCTOR|COND_|TPOT_|STEP_)" | sort
  cp "$CFG" "$OUT/config.json"; } > "$OUT/run.txt"

if [ "$KVSTORE" != none ]; then
  export PRISM_KV_STORE=$KVSTORE PRISM_KV_NS=$NAME PRISM_KV_STATS_DIR=$OUT
  rm -f "$OUT"/kvstats_*.jsonl
  if [ "$KVSTORE" = mooncake ]; then
    MCP=$((50063 + G0))
    export PRISM_KV_MC_MASTER=127.0.0.1:$MCP
    export MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER=65535 MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER=65535 MC_TCP_ADMISSION_TIMEOUT_MS=30000
    setsid "$(dirname "$(command -v python3)")/mooncake_master" --rpc_port "$MCP" --metrics_port $((9003 + G0)) \
      --default_kv_lease_ttl=60000 > "$OUT/master.log" 2>&1 < /dev/null &
    record_pid $!
    sleep 3
    kill -0 "$(tail -1 "$GUARD_OUT/pids.txt")" 2>/dev/null || { echo "MOONCAKE_FAILED" > "$OUT/status.txt"; echo "$NAME MOONCAKE_FAILED"; exit 1; }
  fi
fi

# Pick a fresh MASTER_PORT to avoid EADDRINUSE from TIME_WAIT sockets.
MASTER_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")
export MASTER_PORT
echo "master_port=$MASTER_PORT" >> "$OUT/run.txt"

cd "$OUT"
CUDA_VISIBLE_DEVICES=$GPUS setsid python3 -m sglang.launch_multi_model_server "${args[@]}" \
  > "$OUT/server.log" 2>&1 &
SPID=$!
record_pid $SPID
cd "$REPO/benchmark/multi-model"

for i in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/get_model_names" >/dev/null 2>&1 && break
  kill -0 "$SPID" 2>/dev/null || { echo "STARTUP_FAILED" > "$OUT/status.txt"; echo "$NAME STARTUP_FAILED"; exit 1; }
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/get_model_names" >/dev/null || { echo "STARTUP_TIMEOUT" > "$OUT/status.txt"; exit 1; }
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_after_start.txt" 2>/dev/null

# Run benchmark in background + wait so signals fire immediately.
BENCH_TIMEOUT=${BENCH_TIMEOUT:-$((WATCHDOG - 600))}
[ "$BENCH_TIMEOUT" -lt 60 ] && BENCH_TIMEOUT=60
timeout "$BENCH_TIMEOUT" python3 benchmark.py --base-url "http://127.0.0.1:$PORT" \
  --num-models "$NMODELS" --model-paths $MODELS --e2e-benchmark --real-trace ./real_trace.pkl \
  --time-scale "$TS" --replication "$REP" --num-gpus "$NGPU" \
  --ttft-slo-scale "$TTFT" --tpot-slo-scale "$TPOT" --seed "${SEED:-42}" \
  --exp-name "$NAME" --results-path "$OUT" --request-path "$OUT" > "$OUT/bench.log" 2>&1 &
BPID=$!
record_bpid $BPID

# ---- Stall detector (background, disabled by default) ----
# Monitors server.log for HTTP 200 completion lines.  If no new completions
# for STALL_CHECK_S after at least one request has completed, writes STALLED.
# Default 0 = disabled.  The 50-min watchdog covers total hangs; this catches
# a live server that stops making progress.
STALL_CHECK_S=${STALL_CHECK_S:-0}
_STALL_PID=
if [ "$STALL_CHECK_S" -gt 0 ]; then
  (
    exec </dev/null >/dev/null 2>&1
    prev=-1  # -1 = no check yet; never stall before the first completion
    while true; do
      sleep "$STALL_CHECK_S" &
      _SSLEEP=$!
      trap 'kill $_SSLEEP 2>/dev/null; exit 0' TERM
      wait $_SSLEEP 2>/dev/null || exit 0
      kill -0 "$BPID" 2>/dev/null || exit 0
      cur=$(_count_server_completions)
      if [ "$prev" -ge 0 ] && [ "$cur" -gt 0 ] && [ "$cur" = "$prev" ]; then
        echo "STALLED $cur completions, no progress for ${STALL_CHECK_S}s" > "$OUT/status.txt"
        kill "$BPID" 2>/dev/null
        exit 0
      fi
      # Only start tracking after the first completion arrives
      [ "$cur" -gt 0 ] && prev=$cur
    done
  ) &
  _STALL_PID=$!
fi

wait "$BPID" 2>/dev/null
rc=$?

# Kill background helpers
kill "$_MEM_PID" 2>/dev/null; wait "$_MEM_PID" 2>/dev/null
[ -n "$_STALL_PID" ] && { kill "$_STALL_PID" 2>/dev/null; wait "$_STALL_PID" 2>/dev/null; }

grep -h "ACTION" "$OUT"/server_internal.log* 2>/dev/null > "$OUT/actions.txt"
if grep -q '^STALLED' "$OUT/status.txt" 2>/dev/null; then
  : # stall detector already wrote status
elif [ $rc -eq 0 ] && compgen -G "$OUT/*output_requests*.json" >/dev/null; then
  python3 - "$OUT" > "$OUT/status.txt" <<'PY'
import glob, json, os, sys
f = sorted(glob.glob(os.path.join(sys.argv[1], "*output_requests*.json")), key=os.path.getmtime)[-1]
rs = json.load(open(f)); ok = sum(r["success"] for r in rs)
print("OK" if ok >= 0.99 * len(rs) else f"DEGRADED {ok}/{len(rs)} succeeded")
PY
elif ! grep -q '^HUNG' "$OUT/status.txt" 2>/dev/null; then
  echo "BENCH_FAILED rc=$rc" > "$OUT/status.txt"
fi
echo "$NAME $(cat "$OUT/status.txt") | $(grep -c . "$OUT/actions.txt") controller actions"
