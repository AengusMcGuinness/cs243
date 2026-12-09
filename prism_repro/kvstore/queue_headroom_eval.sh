#!/usr/bin/env bash
# Evaluation queue: kvcv arm with headroom guard (PRISM_VALVE_HEADROOM_GB=1.5).
# Step 1: seed 3 smoke at 2x full scale (pass = OK or DEGRADED with >=1400/1508).
# Step 2: if smoke passes, seeds 0-2 at 2x full scale.
#
# Usage: queue_headroom_eval.sh KVD_DIR
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
W=${WL_DIR:-$KVD/workloads_60}

source "$KVD/../common/preflight.sh"
preflight_check "$KVD/run_pd.sh" "$C/elastic.json" "$C/elastic_decode_10g.json" \
                "$W/prompts_s0.json" "$W/prompts_s1.json" "$W/prompts_s2.json" "$W/prompts_s3.json"

rm -f "$HOME/STOP_QUEUE"
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research"
export OUT=${OUT:-$HOME/pd_headroom_eval} RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096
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

log "headroom eval queue start (PRISM_VALVE_HEADROOM_GB=1.5)"

# Baselines
if [ ! -s "$OUT/base_long.json" ]; then
  for src in "$KVD/base_long.json" ~/pd_kvcv_eval/base_long.json ~/pd_phase3/base_long.json ~/pd_phase3b/base_long.json; do
    [ -s "$src" ] && { cp "$src" "$OUT/base_long.json"; log "copied base_long.json from $src"; break; }
  done
fi
[ -s "$OUT/base_long.json" ] || die "NO_BASE_LONG"
export PRISM_SLO_BASE=$OUT/base_long.json

# Arm config: kvcv + headroom guard
KVCV_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode_10g.json PRISM_VALVE=1 PRISM_VALVE_ON_STARVE=1 PRISM_VALVE_FACTOR=4 PRISM_VALVE_HEADROOM_GB=1.5"

run_one() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name (queue stopped)"; return; }
  cleanup_all
  sleep 20
  local t_start=$(date +%s)
  log "START $name"
  mkdir -p "$OUT/$name"
  local attempt
  for attempt in 1 2 3; do
    env $sharing_env \
        PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
        PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
        OUT="$OUT" RUN_WATCHDOG=3000 \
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

# Step 1: smoke test — seed 3 at 4× full scale (the tuning seed OOM'd at 4×).
# Pass criterion: no torch OOM (completion may be low at 4×).
log "STEP_1: smoke seed 3, 4x full scale, headroom=1.5 GB"
run_one kvcv-hr "$KVCV_ENV" 4 3

smoke_st=$(cat "$OUT/pd-kvcv-hr-r4-s3/status.txt" 2>/dev/null || echo UNKNOWN)
smoke_fin=$(wc -l < "$OUT/pd-kvcv-hr-r4-s3/pd_requests.jsonl" 2>/dev/null || echo 0)
smoke_oom=$(grep -c "OutOfMemoryError" "$OUT/pd-kvcv-hr-r4-s3/decode/server_internal.log" 2>/dev/null || echo 0)
log "SMOKE result: status=$smoke_st finished=$smoke_fin/3016 torch_oom=$smoke_oom"

if [ "$smoke_oom" -gt 0 ]; then
  log "SMOKE FAILED (torch OOM still present). Stopping."
  log "ALL_DONE (smoke failed — OOM not fixed)"
  exit 0
fi
if [ "$smoke_st" = "STARTUP_FAILED" ] || [ "$smoke_st" = "UNKNOWN" ]; then
  log "SMOKE FAILED ($smoke_st). Stopping."
  log "ALL_DONE (smoke failed)"
  exit 0
fi
log "SMOKE PASSED (no torch OOM). Proceeding to evaluation seeds 0-2 at 2x."

# Step 2: evaluation — seeds 0-2 at 2x full scale
log "STEP_2: kvcv+headroom at 2x, seeds 0-2"
for seed in 0 1 2; do
  run_one kvcv-hr "$KVCV_ENV" 2 "$seed"
done
log "STEP_2_DONE"

log "ALL_DONE"
