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
  for attempt in 1 2 3; do
    env $sharing_env \
        PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
        PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
        OUT="$OUT" \
        bash "$KVD/run_pd.sh" "$name" "$rep" > "$OUT/$name/run_output.log" 2>&1
    local st; st=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$attempt" -lt 3 ]; then
      log "RETRY $name (STARTUP_FAILED on attempt $attempt, waiting 20s)"
      rm -f "$OUT/$name/status.txt"
      cleanup_all
      sleep 20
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
  # Log per-model completions (prefill/decode), last completion times,
  # and KV store retry stats from pd_requests.jsonl and kvstats_*.jsonl.
  local name=$1 d="$OUT/$1"
  log "SMOKE_DIAG: $name"
  python3 -c "
import json, os, glob, datetime

d = '$d'
pdr = os.path.join(d, 'pd_requests.jsonl')

# --- Per-model completions and last timestamps from pd_requests.jsonl ---
if os.path.isfile(pdr):
    reqs = [json.loads(l) for l in open(pdr) if l.strip()]
    total = len(reqs)
    # Per-model counts
    by_model = {}
    for r in reqs:
        m = r.get('model', '?')
        by_model[m] = by_model.get(m, 0) + 1
    print(f'  completed: {total}')
    for m in sorted(by_model):
        print(f'    {m}: {by_model[m]}')
    # Last prefill and decode times
    pf_times = [r['prefill_returned'] for r in reqs if r.get('prefill_returned')]
    dec_times = [r['finish'] for r in reqs if r.get('finish')]
    def fmt(t):
        return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime('%H:%M:%S') + ' UTC'
    if pf_times:
        print(f'  last prefill completion: {fmt(max(pf_times))}')
    if dec_times:
        print(f'  last decode completion:  {fmt(max(dec_times))}')
else:
    print('  pd_requests.jsonl: not found')

# --- KV store stats (summed over all workers, prefill + decode) ---
keys = ['restore_nomem', 'restore_retry_requeued', 'restore_retry_gave_up', 'restore_valve_requests']
for role in ['prefill', 'decode']:
    tot = {k: 0 for k in keys}
    found = 0
    for f in sorted(glob.glob(os.path.join(d, role, 'kvstats_*.jsonl'))):
        lines = [json.loads(l) for l in open(f) if l.strip()]
        if not lines: continue
        found += 1
        last = lines[-1]
        for k in keys:
            tot[k] += last.get(k, 0)
    parts = ', '.join(f'{k}={tot[k]}' for k in keys)
    print(f'  {role} kv_stats ({found} workers): {parts}')
" 2>/dev/null | tee -a "$OUT/queue.log" || true
}

smoke_check() {
  local name=$1 d="$OUT/$1"
  local status
  status=$(cat "$d/status.txt" 2>/dev/null || echo UNKNOWN)

  # Always log diagnostics, pass or fail
  smoke_diag "$name"

  # Pass rule: ≥ SMOKE_PASS completed requests in pd_requests.jsonl, no stall
  local completed=0
  if [ -f "$d/pd_requests.jsonl" ]; then
    completed=$(wc -l < "$d/pd_requests.jsonl")
  fi
  if [ "$status" = "STALLED" ] || [ "$status" = "HUNG" ]; then
    log "SMOKE FAIL: $name stalled ($status, $completed completed)"
    return 1
  fi
  if [ "$completed" -lt "$SMOKE_PASS" ]; then
    log "SMOKE FAIL: $name completed only $completed/$SMOKE_PASS"
    return 1
  fi
  log "SMOKE PASS: $name completed $completed (>= $SMOKE_PASS)"
  return 0
}

# Smoke 1: kvcached + retry
RETRY_SMOKE_OK=0
export TIME_SCALE=0.5
run_one kvcached-retry-smoke "$KVCACHED_RETRY_ENV" 2 0
unset TIME_SCALE
if smoke_check pd-kvcached-retry-smoke-r2-s0; then
  RETRY_SMOKE_OK=1
else
  log "SMOKE 1 FAILED: kvcached+retry arm will be skipped"
fi

# Smoke 2: kvcached + retry + valve
VALVE_SMOKE_OK=0
export TIME_SCALE=0.5
run_one kvcached-retry-valve-smoke "$KVCACHED_RETRY_VALVE_ENV" 2 0
unset TIME_SCALE
if smoke_check pd-kvcached-retry-valve-smoke-r2-s0; then
  VALVE_SMOKE_OK=1
else
  log "SMOKE 2 FAILED: kvcached+retry+valve arm will be skipped"
fi

if [ "$RETRY_SMOKE_OK" = 0 ] && [ "$VALVE_SMOKE_OK" = 0 ]; then
  log "BLOCK_SMOKE_DONE: BOTH smokes failed — no timed runs to do"
  log "ALL_DONE"
  exit 0
fi
log "BLOCK_SMOKE_DONE: retry=$RETRY_SMOKE_OK valve=$VALVE_SMOKE_OK"

# ---- Timed runs: per-arm gated by smoke results ----
TIMED_ARMS=""
[ "$RETRY_SMOKE_OK" = 1 ] && TIMED_ARMS="retry"
[ "$VALVE_SMOKE_OK" = 1 ] && TIMED_ARMS="$TIMED_ARMS valve"
log "BLOCK_TIMED: arms=[$TIMED_ARMS], 2x and 4x, seeds 0-2"

for rep in 2 4; do
  for seed in 0 1 2; do
    if [ "$RETRY_SMOKE_OK" = 1 ]; then
      run_one kvcached-retry       "$KVCACHED_RETRY_ENV"       "$rep" "$seed"
    fi
    if [ "$VALVE_SMOKE_OK" = 1 ]; then
      run_one kvcached-retry-valve "$KVCACHED_RETRY_VALVE_ENV" "$rep" "$seed"
    fi
  done
done
log "BLOCK_TIMED_DONE"

# ---- Summary ----
log "Phase 3b grid complete. Generating stats."
python3 "$KVD/pd_stats.py" "$OUT" "$PRISM_SLO_BASE" > "$OUT/stats_table.md" 2>&1
cat "$OUT/stats_table.md" >> "$OUT/queue.log"

log "ALL_DONE"
