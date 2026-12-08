#!/usr/bin/env bash
# Phase 3b: kvcached with restore retry and valve-on-restore.
#
# Two smoke tests at 2x, TIME_SCALE=0.5 (pass = 1100/1508 with no stall):
#   1. kvcached + PRISM_RESTORE_RETRY=1
#   2. kvcached + PRISM_RESTORE_RETRY=1 + PRISM_VALVE_ON_RESTORE=1
# Then 12 timed runs:
#   kvcached+retry and kvcached+retry+valve at 2x/4x, seeds 0-2.
# Same settings as Phase 3 (PD_SEG_GB=2, same caps, supervisor, per-run scopes).
#
#   queue_dylan_phase3b.sh KVD_DIR
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
W=${WL_DIR:-$KVD/workloads_60}

# ---- Preflight ----
source "$KVD/../common/preflight.sh"
preflight_check "$KVD/run_pd.sh" "$C/elastic.json" "$C/elastic_decode.json" \
                "$W/prompts_s0.json" "$W/prompts_s1.json" "$W/prompts_s2.json"

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/pd_phase3b} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
export PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3
export PRISM_STEP_LOG=1
export PD_SEG_GB=${PD_SEG_GB:-2}
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }
die() { log "FATAL: $*"; exit 1; }

for _sig in HUP INT QUIT TERM USR1 USR2 PIPE ALRM; do
  trap "log 'SIGNAL: received SIG$_sig (pid=$$)'; exit 128" "$_sig"
done
trap "log 'EXIT: queue exiting (pid=$$, code=\$?)'" EXIT

cleanup_all() {
  pkill -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  pkill -f 'redis-server.*--port' 2>/dev/null || true
  pkill -f 'pd_proxy.py' 2>/dev/null || true
  sleep 3
  pkill -9 -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -9 -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  local _ancestors=" " _p=$$
  while [ "$_p" -gt 1 ]; do
    _ancestors+="$_p "
    _p=$(awk '{print $4}' /proc/$_p/stat 2>/dev/null || echo 1)
  done
  for p in 29500 29502 30000 31000 31200; do
    local pids
    pids=$(lsof -ti "tcp:$p" -sTCP:LISTEN 2>/dev/null) || true
    for pid in $pids; do
      [[ "$_ancestors" == *" $pid "* ]] && continue
      kill -KILL "$pid" 2>/dev/null || true
    done
  done
  find /dev/shm -maxdepth 1 -name 'cuda.shm.*' -user "$(id -un)" -delete 2>/dev/null || true
  find /dev/shm -maxdepth 1 -name 'sem.mp-*' -user "$(id -un)" -delete 2>/dev/null || true
  for i in $(seq 1 12); do
    local busy
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    [ "$busy" -eq 0 ] && break
    sleep 5
  done
}

log "Phase 3b queue start"

# ---- Baselines ----
# Reuse Phase 3's base_long.json
PHASE3_OUT=${PHASE3_OUT:-$HOME/pd_phase3}
if [ ! -s "$OUT/base_long.json" ]; then
  if [ -s "$PHASE3_OUT/base_long.json" ]; then
    cp "$PHASE3_OUT/base_long.json" "$OUT/base_long.json"
    log "copied base_long.json from Phase 3"
  elif [ -s "$KVD/base_long.json" ]; then
    cp "$KVD/base_long.json" "$OUT/base_long.json"
    log "copied base_long.json from repo"
  elif [ -s ~/phase1_results/base_long.json ]; then
    cp ~/phase1_results/base_long.json "$OUT/base_long.json"
    log "copied base_long.json from phase1_results"
  else
    die "NO_BASE_LONG: no base_long.json source found"
  fi
fi
[ -s "$OUT/base_long.json" ] || die "NO_BASE_LONG"
export PRISM_SLO_BASE=$OUT/base_long.json

# ---- Decode configs ----
# Reuse Phase 3's decode configs (already generated).
[ -s "$C/static_decode.json" ] || die "static_decode.json missing"
[ -s "$C/elastic_decode.json" ] || die "elastic_decode.json missing"

# ---- Arm env var sets ----
# kvcached + restore retry (no valve on restore)
KVCACHED_RETRY_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode.json PRISM_RESTORE_RETRY=1"
# kvcached + restore retry + valve on restore
KVCACHED_RETRY_VALVE_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode.json PRISM_RESTORE_RETRY=1 PRISM_VALVE_ON_RESTORE=1"

# run_one ARM_LABEL SHARING_ENV REP SEED
run_one() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name (queue stopped)"; return; }
  cleanup_all
  local t_start=$(date +%s)
  log "START $name"
  mkdir -p "$OUT/$name"
  local attempt
  for attempt in 1 2; do
    env $sharing_env \
        PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
        PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
        OUT="$OUT" \
        bash "$KVD/run_pd.sh" "$name" "$rep" > "$OUT/$name/run_output.log" 2>&1
    local st; st=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$attempt" = 1 ]; then
      log "RETRY $name (STARTUP_FAILED on attempt 1)"
      rm -f "$OUT/$name/status.txt"
      cleanup_all
      continue
    fi
    break
  done
  local t_end=$(date +%s)
  local elapsed=$(( t_end - t_start ))
  tail -1 "$OUT/$name/run_output.log" >> "$OUT/queue.log" 2>/dev/null
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN) wall=${elapsed}s"
}

# ---- Smoke tests: 2x, TIME_SCALE=0.5, pass = 1100/1508 with no stall ----
SMOKE_PASS=1100
log "BLOCK_SMOKE: kvcached+retry and kvcached+retry+valve at 2x TIME_SCALE=0.5"

smoke_diag() {
  # Log per-model completions, last request times, and KV store retry stats.
  local name=$1 d="$OUT/$1"
  log "SMOKE_DIAG: $name"

  # Per-server completions and last-request time
  for role in prefill decode; do
    local slog="$d/$role/server.log"
    if [ -f "$slog" ]; then
      log "  $role completions by model:"
      python3 -c "
import json, sys
reqs = {}; last_t = 0
for line in open('$slog'):
    try:
        r = json.loads(line)
    except: continue
    m = r.get('model', '?')
    reqs[m] = reqs.get(m, 0) + 1
    t = r.get('t', 0)
    if t > last_t: last_t = t
for m in sorted(reqs): print(f'    {m}: {reqs[m]}')
import datetime
if last_t > 0:
    print(f'  last request: {datetime.datetime.utcfromtimestamp(last_t).strftime(\"%H:%M:%S\")} UTC')
else:
    print('  last request: (no timestamps)')
" 2>/dev/null | tee -a "$OUT/queue.log" || true
    else
      log "  $role: no server.log"
    fi
  done

  # KV store stats (restore_nomem, retry, valve)
  log "  kv_store retry stats (summed over all workers):"
  python3 -c "
import glob, json, os
keys = ['restore_nomem', 'restore_retry_requeued', 'restore_retry_gave_up', 'restore_valve_requests']
tot = {k: 0 for k in keys}
for f in glob.glob(os.path.join('$d', '**', 'kvstats_*.jsonl'), recursive=True):
    lines = [json.loads(l) for l in open(f) if l.strip()]
    if not lines: continue
    last = lines[-1]
    for k in keys:
        tot[k] += last.get(k, 0)
parts = [f'{k}={tot[k]}' for k in keys]
print('    ' + ', '.join(parts))
" 2>/dev/null | tee -a "$OUT/queue.log" || true
}

smoke_check() {
  local name=$1
  local status
  status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)

  # Always log diagnostics, pass or fail
  smoke_diag "$name"

  if [ "$status" = "STALLED" ] || [ "$status" = "HUNG" ]; then
    log "SMOKE FAIL: $name stalled ($status)"
    return 1
  fi
  # Check attainment from proxy log
  local completed=0
  if [ -f "$OUT/$name/proxy.log" ]; then
    completed=$(grep -c '"status":"ok"' "$OUT/$name/proxy.log" 2>/dev/null || echo 0)
  fi
  if [ "$completed" -lt "$SMOKE_PASS" ]; then
    log "SMOKE FAIL: $name completed only $completed/$SMOKE_PASS"
    return 1
  fi
  log "SMOKE PASS: $name completed $completed (>= $SMOKE_PASS)"
  return 0
}

# Smoke 1: kvcached + retry
env TIME_SCALE=0.5 run_one kvcached-retry-smoke "$KVCACHED_RETRY_ENV" 2 0
if ! smoke_check pd-kvcached-retry-smoke-r2-s0; then
  log "SMOKE 1 FAILED — aborting"
  exit 1
fi

# Smoke 2: kvcached + retry + valve
env TIME_SCALE=0.5 run_one kvcached-retry-valve-smoke "$KVCACHED_RETRY_VALVE_ENV" 2 0
if ! smoke_check pd-kvcached-retry-valve-smoke-r2-s0; then
  log "SMOKE 2 FAILED — aborting"
  exit 1
fi

log "BLOCK_SMOKE_DONE: both smokes passed"

# ---- Timed runs: 2 arms x {2x, 4x} x 3 seeds = 12 runs ----
log "BLOCK_TIMED: kvcached+retry and kvcached+retry+valve, 2x and 4x, seeds 0-2"

for rep in 2 4; do
  for seed in 0 1 2; do
    run_one kvcached-retry       "$KVCACHED_RETRY_ENV"       "$rep" "$seed"
    run_one kvcached-retry-valve "$KVCACHED_RETRY_VALVE_ENV" "$rep" "$seed"
  done
done
log "BLOCK_TIMED_DONE"

# ---- Summary ----
log "Phase 3b grid complete. Generating stats."
python3 "$KVD/pd_stats.py" "$OUT" "$PRISM_SLO_BASE" > "$OUT/stats_table.md" 2>&1
cat "$OUT/stats_table.md" >> "$OUT/queue.log"

log "ALL_DONE"
