#!/usr/bin/env bash
# Night 4 queue. Waits for phase3-extra-seeds to finish, then runs:
#   a. PD+kvcached (original Phase 3 config, no requeue), 2x/4x, seeds 3-5
#   b. Phase 2 paired prismfix || ours, sa + lc60, 2x/3x, seeds 4-5
#   c. Phase 3 at 6x: PD+ours and PD+S-Partition, seeds 0-2 (skip if >Fri 10:00 UTC)
#
# Robust: set -u not set -e, failed runs logged and skipped.
#   queue_night4.sh KVD_DIR
set -u
KVD=$(readlink -f "$1")
REF=$KVD/../ref
C=$REF/configs
R=$REF/run_ref.sh
W=${WL_DIR:-$KVD/workloads_60}
W_SHORT=${WL_SHORT_DIR:-$KVD/workloads_short}

WAIT_UNIT=${WAIT_UNIT:-phase3-extra-seeds}
export OUT=${OUT:-$HOME/night4_results}
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/queue.log"; }

for _sig in HUP INT QUIT TERM USR1 USR2 PIPE ALRM; do
  trap "log 'SIGNAL: received SIG$_sig (pid=$$)'; exit 128" "$_sig"
done
trap "log 'EXIT: queue exiting (pid=$$, code=\$?)'" EXIT

log "night4 queue start (waiting for $WAIT_UNIT)"

# Wait for prior queue
while true; do
  _st=$(systemctl is-active "$WAIT_UNIT" 2>/dev/null) || _st="inactive"
  [ "$_st" = "inactive" ] || [ "$_st" = "failed" ] && break
  sleep 60
done
log "$WAIT_UNIT state: $_st"

# Patch and prepare
python3 "$KVD/patch_kvstore.py" "$HOME/prism-exp/prism-research" || { log "FATAL: patch failed"; exit 1; }
# model_info.json
_mi_src="$HOME/prism-exp/setup/model_info.json"
_mi_dst="$HOME/prism-exp/prism-research/python/sglang/multi_model/scheduling/model_info.json"
[ -f "$_mi_src" ] && { diff -q "$_mi_src" "$_mi_dst" >/dev/null 2>&1 || cp "$_mi_src" "$_mi_dst"; }

export RADIX=1 MAX_MEM=16 CHUNKED_PREFILL=4096 PRISM_STEP_LOG=1
export PD_SEG_GB=${PD_SEG_GB:-2}

cleanup_all() {
  pkill -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  pkill -f 'redis-server.*--port' 2>/dev/null || true
  pkill -f 'pd_proxy.py' 2>/dev/null || true
  sleep 3
  pkill -9 -f 'sglang.launch_multi_model_server' 2>/dev/null || true
  pkill -9 -f 'mooncake_master.*--rpc_port' 2>/dev/null || true
  find /dev/shm -maxdepth 1 \( -name 'cuda.shm.*' -o -name 'sem.mp-*' \) -user "$(id -un)" -delete 2>/dev/null || true
  for i in $(seq 1 12); do
    local busy
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    [ "$busy" -eq 0 ] && break
    sleep 5
  done
}

# Baselines
for src in ~/pd_phase3/base_long.json ~/phase2_results/base_long.json; do
  [ -s "$src" ] && { cp "$src" "$OUT/base_long.json"; break; }
done
for src in ~/phase2_results/base_short.json ~/phase2_extras/base_short.json; do
  [ -s "$src" ] && { cp "$src" "$OUT/base_short.json"; break; }
done
[ -s "$OUT/base_long.json" ] || { log "FATAL: NO_BASE_LONG"; exit 1; }
[ -s "$OUT/base_short.json" ] || { log "FATAL: NO_BASE_SHORT"; exit 1; }

# PD run with 3-attempt retry
run_pd() {
  local label=$1 sharing_env=$2 rep=$3 seed=$4
  local name="pd-${label}-r${rep}-s${seed}"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name"; return; }
  cleanup_all; sleep 20
  log "START $name"
  mkdir -p "$OUT/$name"
  export PD_MODE=pd PF_GPUS=0,1 DEC_GPUS=2,3
  local attempt
  for attempt in 1 2 3; do
    env $sharing_env \
      PRISM_STEP_LOG_DIR="$OUT/$name" PRISM_STEP_LOG_RUN="$name" \
      PRISM_PROMPTS="$W/prompts_s${seed}.json" SEED=$seed \
      OUT="$OUT" RUN_WATCHDOG=3000 PRISM_SLO_BASE="$OUT/base_long.json" \
      bash "$KVD/run_pd.sh" "$name" "$rep" > "$OUT/$name/run_output.log" 2>&1 || true
    local st; st=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN)
    if [ "$st" = "STARTUP_FAILED" ] && [ "$attempt" -lt 3 ]; then
      log "RETRY $name (STARTUP_FAILED attempt $attempt)"
      rm -f "$OUT/$name/status.txt"; cleanup_all; sleep 20; continue
    fi
    break
  done
  log "END $name status=$(cat "$OUT/$name/status.txt" 2>/dev/null || echo UNKNOWN) wall=$(($(date +%s) - SECONDS))s"
}

# Paired Phase 2 run with 3-attempt retry
run_paired() {
  local wl=$1 slo_base=$2 wl_dir=$3 rep=$4 seed=$5
  local name_pf="${wl}-prismfix-r${rep}-s${seed}"
  local name_ours="${wl}-ours-r${rep}-s${seed}"
  local prompts="$wl_dir/prompts_s${seed}.json"
  [ -f "$HOME/STOP_QUEUE" ] && { log "SKIP $name_pf + $name_ours"; return; }
  cleanup_all; sleep 10
  log "START $name_pf || $name_ours"
  local gpus_a gpus_b
  if [ $((seed % 2)) -eq 0 ]; then gpus_a=0,1; gpus_b=2,3; else gpus_a=2,3; gpus_b=0,1; fi
  mkdir -p "$OUT/$name_pf" "$OUT/$name_ours"

  local PRISMFIX_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_REQUEUE=1 KVSTORE=none"
  local OURS_ENV="PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1 KVSTORE=mooncake PRISM_KV_ASYNC=1 PRISM_KV_PREFETCH=1 PRISM_KV_WRITE_THROUGH=1 PRISM_KV_MC_SEGMENT_GB=4"

  local _attempt
  for _attempt in 1 2 3; do
    env $PRISMFIX_ENV PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_pf" "$gpus_a" "$C/prism.json" "$rep" \
      > "$OUT/$name_pf/run_output.log" 2>&1 &
    local pid_pf=$!
    env $OURS_ENV PRISM_STEP_LOG=1 PRISM_STEP_LOG_DIR="$OUT/$name_ours" PRISM_STEP_LOG_RUN="$name_ours" \
      PRISM_SLO_BASE="$slo_base" PRISM_PROMPTS="$prompts" SEED=$seed OUT="$OUT" \
      bash "$R" prism "$name_ours" "$gpus_b" "$C/prism.json" "$rep" \
      > "$OUT/$name_ours/run_output.log" 2>&1 &
    local pid_ours=$!
    wait $pid_pf 2>/dev/null || true
    wait $pid_ours 2>/dev/null || true
    local st_pf; st_pf=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)
    local st_ours; st_ours=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN)
    if { [ "$st_pf" = "STARTUP_FAILED" ] || [ "$st_ours" = "STARTUP_FAILED" ]; } && [ "$_attempt" -lt 3 ]; then
      log "RETRY pair (pf=$st_pf ours=$st_ours, attempt $_attempt)"
      [ "$st_pf" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_pf/status.txt"
      [ "$st_ours" = "STARTUP_FAILED" ] && rm -f "$OUT/$name_ours/status.txt"
      cleanup_all; sleep 20; continue
    fi
    break
  done
  log "END $name_pf status=$(cat "$OUT/$name_pf/status.txt" 2>/dev/null || echo UNKNOWN)"
  log "END $name_ours status=$(cat "$OUT/$name_ours/status.txt" 2>/dev/null || echo UNKNOWN)"
}

# Arm env vars (from Phase 3 run.txt)
KVCACHED_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode.json"
OURS_PD_ENV="PD_SHARING=prism PRISM_ACT_MEM_FIX=1 PRISM_DIRECT_LOAD=1 PRISM_VALVE=1"
SPART_PD_ENV="PD_SHARING=spart PD_CFG_DECODE=$C/static_decode.json"

# Block a removed: kvcached seeds 3-5 already in phase3-extra-seeds queue.

# ==== Block b: Phase 2 paired, sa + lc60, 2x/3x, seeds 4-5 ====
log "BLOCK_B: Phase 2 paired sa + lc60, 2x/3x, seeds 4-5"
for rep in 2 3; do
  for seed in 4 5; do
    run_paired sa "$OUT/base_short.json" "$W_SHORT" "$rep" "$seed"
    run_paired lc60 "$OUT/base_long.json" "$W" "$rep" "$seed"
  done
done
log "BLOCK_B_DONE"

# ==== Block c: Phase 3 at 6x, ours + spart, seeds 0-2 ====
# Skip any run that can't finish by Fri 10:00 UTC (each ~26 min)
DEADLINE=1797386400  # Fri Dec 11 10:00:00 UTC 2026
log "BLOCK_C: Phase 3 6x ours + spart seeds 0-2 (deadline Fri 10:00 UTC)"
for seed in 0 1 2; do
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP 6x s$seed (deadline)"; continue; }
  run_pd ours  "$OURS_PD_ENV"  6 "$seed"
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP 6x spart s$seed (deadline)"; continue; }
  run_pd spart "$SPART_PD_ENV" 6 "$seed"
done
log "BLOCK_C_DONE"

# ==== Block d: Retries for failed runs ====
log "BLOCK_D: retries for STARTUP_FAILED / HUNG / OOM / BENCH_FAILED (not rc=124)"

retry_if_failed() {
  local dir=$1 name=$2
  local st_file="$dir/$name/status.txt"
  [ -f "$st_file" ] || return 0
  local st; st=$(cat "$st_file")
  case "$st" in
    STARTUP_FAILED*|HUNG*|OOM*)
      log "RETRY_D: $dir/$name ($st)"
      rm -f "$st_file"
      return 1 ;;
    BENCH_FAILED*)
      # Only retry non-rc=124 (rc=124 = benchmark timeout, expected)
      case "$st" in *rc=124*) return 0 ;; esac
      log "RETRY_D: $dir/$name ($st)"
      rm -f "$st_file"
      return 1 ;;
  esac
  return 0
}

# Scan pd_phase3_extra
for d in ~/pd_phase3_extra/pd-*; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP retry $name (deadline)"; continue; }
  retry_if_failed ~/pd_phase3_extra "$name" || {
    # Parse arm/rep/seed from name: pd-{arm}-r{rep}-s{seed}
    _arm=$(echo "$name" | sed 's/^pd-//;s/-r[0-9]*-s[0-9]*$//')
    _rep=$(echo "$name" | grep -o 'r[0-9]*' | tr -d r)
    _seed=$(echo "$name" | grep -o 's[0-9]*$' | tr -d s)
    case "$_arm" in
      ours)     env_str="$OURS_PD_ENV" ;;
      spart)    env_str="$SPART_PD_ENV" ;;
      kvcached) env_str="$KVCACHED_ENV" ;;
      *) log "SKIP retry $name (unknown arm $_arm)"; continue ;;
    esac
    export OUT=~/pd_phase3_extra
    run_pd "$_arm" "$env_str" "$_rep" "$_seed"
    export OUT=~/night4_results
  }
done

# Scan night4_results
for d in ~/night4_results/pd-*; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP retry $name (deadline)"; continue; }
  retry_if_failed ~/night4_results "$name" || {
    _arm=$(echo "$name" | sed 's/^pd-//;s/-r[0-9]*-s[0-9]*$//')
    _rep=$(echo "$name" | grep -o 'r[0-9]*' | tr -d r)
    _seed=$(echo "$name" | grep -o 's[0-9]*$' | tr -d s)
    case "$_arm" in
      ours)     env_str="$OURS_PD_ENV" ;;
      spart)    env_str="$SPART_PD_ENV" ;;
      kvcached) env_str="$KVCACHED_ENV" ;;
      *) log "SKIP retry $name (unknown arm $_arm)"; continue ;;
    esac
    run_pd "$_arm" "$env_str" "$_rep" "$_seed"
  }
done
# Scan night4_results for failed Phase 2 pairs (sa-*, lc60-*)
for d in ~/night4_results/sa-* ~/night4_results/lc60-*; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP retry $name (deadline)"; continue; }
  retry_if_failed ~/night4_results "$name" || {
    # Parse: {wl}-{arm}-r{rep}-s{seed}
    _wl=$(echo "$name" | cut -d- -f1)       # sa or lc60
    _arm=$(echo "$name" | cut -d- -f2)      # prismfix or ours
    _rep=$(echo "$name" | grep -o 'r[0-9]*' | tr -d r)
    _seed=$(echo "$name" | grep -o 's[0-9]*$' | tr -d s)
    if [ "$_arm" = "prismfix" ] || [ "$_arm" = "ours" ]; then
      # Re-run the pair (both arms), not just the failed one
      _slo="$OUT/base_long.json"
      _wl_dir="$W"
      [ "$_wl" = "sa" ] && { _slo="$OUT/base_short.json"; _wl_dir="$W_SHORT"; }
      # Only re-run if the partner also needs retry or hasn't run
      _partner_arm="ours"; [ "$_arm" = "ours" ] && _partner_arm="prismfix"
      _partner="$_wl-${_partner_arm}-r${_rep}-s${_seed}"
      _partner_st=$(cat "$OUT/$_partner/status.txt" 2>/dev/null || echo UNKNOWN)
      case "$_partner_st" in STARTUP_FAILED*|HUNG*|OOM*|BENCH_FAILED*)
        case "$_partner_st" in *rc=124*) ;; *) rm -f "$OUT/$_partner/status.txt" ;; esac
      ;; esac
      log "RETRY_D pair: $_wl r$_rep s$_seed"
      run_paired "$_wl" "$_slo" "$_wl_dir" "$_rep" "$_seed"
    else
      log "SKIP retry $name (not prismfix/ours)"
    fi
  }
done
log "BLOCK_D_DONE"

# ==== Block e: kvcv + headroom 0.5 GB ====
KVCV_HR_ENV="PD_SHARING=kvcached PD_CFG_DECODE=$C/elastic_decode_10g.json PRISM_VALVE=1 PRISM_VALVE_ON_STARVE=1 PRISM_VALVE_FACTOR=4 PRISM_VALVE_HEADROOM_GB=0.5"

log "BLOCK_E: kvcv + headroom 0.5 GB"

# Smoke 1: 2x seed 3, full scale
if [ "$(date +%s)" -lt "$((DEADLINE - 2400))" ]; then
  run_pd kvcv-hr05 "$KVCV_HR_ENV" 2 3
  _sm1_st=$(cat "$OUT/pd-kvcv-hr05-r2-s3/status.txt" 2>/dev/null || echo UNKNOWN)
  _sm1_fin=$(wc -l < "$OUT/pd-kvcv-hr05-r2-s3/pd_requests.jsonl" 2>/dev/null || echo 0)
  _sm1_oom=$(grep -c "OutOfMemoryError" "$OUT/pd-kvcv-hr05-r2-s3/decode/server_internal.log" 2>/dev/null || echo 0)
  log "SMOKE_E_2x: status=$_sm1_st fin=$_sm1_fin/1508 oom=$_sm1_oom"
  _sm1_pass=0
  [ "$_sm1_fin" -ge 1357 ] && [ "$_sm1_oom" -eq 0 ] && _sm1_pass=1
else
  log "SKIP smoke 2x (deadline)"
  _sm1_pass=0
fi

# Smoke 2: 4x seed 3 (informational)
if [ "$(date +%s)" -lt "$((DEADLINE - 2400))" ]; then
  run_pd kvcv-hr05 "$KVCV_HR_ENV" 4 3
  _sm2_st=$(cat "$OUT/pd-kvcv-hr05-r4-s3/status.txt" 2>/dev/null || echo UNKNOWN)
  _sm2_fin=$(wc -l < "$OUT/pd-kvcv-hr05-r4-s3/pd_requests.jsonl" 2>/dev/null || echo 0)
  _sm2_oom=$(grep -c "OutOfMemoryError" "$OUT/pd-kvcv-hr05-r4-s3/decode/server_internal.log" 2>/dev/null || echo 0)
  log "SMOKE_E_4x: status=$_sm2_st fin=$_sm2_fin/3016 oom=$_sm2_oom"
else
  log "SKIP smoke 4x (deadline)"
fi

# Eval: 2x seeds 0-2 (only if smoke 1 passed)
if [ "$_sm1_pass" = "1" ]; then
  log "SMOKE_E_PASSED. kvcv+hr05 eval 2x seeds 0-2"
  for seed in 0 1 2; do
    [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP kvcv-hr05 2x s$seed (deadline)"; continue; }
    run_pd kvcv-hr05 "$KVCV_HR_ENV" 2 "$seed"
  done
else
  log "SMOKE_E_FAILED. Skipping kvcv eval."
fi
log "BLOCK_E_DONE"

# ==== Block f: optional extra seeds 6-7 ====
log "BLOCK_F: optional seeds 6-7 (ours + spart 4x)"

# Generate workloads if missing
for seed in 6 7; do
  if [ ! -s "$W/prompts_s${seed}.json" ] && [ "$(date +%s)" -lt "$((DEADLINE - 3600))" ]; then
    log "generating lc60 seed $seed"
    source ~/prism-exp/exp/scripts/env.sh 2>/dev/null || true
    source ~/prism-exp/prism-venv/bin/activate 2>/dev/null || true
    _sg=~/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json
    _tok=$(python3 -c 'from huggingface_hub import snapshot_download as s; print(s("Qwen/Qwen2.5-1.5B-Instruct", allow_patterns=["*.json","*.txt"]))' 2>/dev/null)
    python3 "$KVD/make_longctx_workload.py" "$REF/prism_trace.json" "$_sg" "$_tok" \
      "$W/prompts_s${seed}.json" --seed "$seed" --docs 60 --zipf 0.6 >> "$OUT/queue.log" 2>&1 || true
  fi
done

for seed in 6 7; do
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP 4x s$seed (deadline)"; continue; }
  [ -s "$W/prompts_s${seed}.json" ] || { log "SKIP 4x s$seed (no workload)"; continue; }
  run_pd ours  "$OURS_PD_ENV"  4 "$seed"
  [ "$(date +%s)" -gt "$((DEADLINE - 2400))" ] && { log "SKIP spart 4x s$seed (deadline)"; continue; }
  run_pd spart "$SPART_PD_ENV" 4 "$seed"
done
log "BLOCK_F_DONE"

log "ALL_DONE"
