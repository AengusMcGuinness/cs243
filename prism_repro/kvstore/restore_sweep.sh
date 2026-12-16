#!/usr/bin/env bash
# Start a 2-model Prism server on one GPU with a KV store, run restore_sweep.py, stop it.
#   restore_sweep.sh KVSTORE GPU     (async put on; results in OUT/sweep-KVSTORE-gGPU)
set -u
KV=$1 GPU=$2
HERE=$(cd "$(dirname "$0")" && pwd)
REF=$HERE/../ref
OUT=${OUT:-$HOME/kv_results}/sweep-$KV-g$GPU
mkdir -p "$OUT"; rm -f "$OUT"/*
python3 -c "
import json; c=json.load(open('$REF/configs/prism.json'))
c=[m for m in c if m['model_name'] in ('model_1','model_2')]
for m in c: m['init_placements'][0]['gpu_ids']=[0]
json.dump(c, open('$OUT/cfg.json','w'), indent=1)"
source "$HOME/prism-exp/exp/scripts/env.sh"
export PRISM_IPC_SUFFIX=_g$GPU
PORT=$((31000 + 100 * GPU)) RP=$((6379 + GPU))
redis-cli -p $RP ping >/dev/null 2>&1 || redis-server --port $RP --daemonize yes --save "" >/dev/null
MC=
if [ "$KV" != none ]; then
  export PRISM_KV_STORE=$KV PRISM_KV_NS=sweep$GPU PRISM_KV_STATS_DIR=$OUT PRISM_KV_ASYNC=1
  if [ "$KV" = mooncake ]; then
    export PRISM_KV_MC_MASTER=127.0.0.1:$((50063 + GPU))
    export MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER=65535 MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER=65535 MC_TCP_ADMISSION_TIMEOUT_MS=30000
    setsid mooncake_master --rpc_port $((50063 + GPU)) --metrics_port $((9003 + GPU)) --default_kv_lease_ttl=60000 \
      > "$OUT/master.log" 2>&1 < /dev/null &
    MC=$!; sleep 3
  fi
fi
cd "$OUT"  # own directory: Prism's relative IPC socket names would collide across servers
CUDA_VISIBLE_DEVICES=$GPU setsid python3 -m sglang.launch_multi_model_server --model-config-file "$OUT/cfg.json" \
  --host 127.0.0.1 --port $PORT --redis-port $RP --disable-cuda-graph --log-file "$OUT/server_internal.log" \
  --enable-elastic-memory --use-kvcached-v0 --enable-cpu-share-memory --max-mem-usage 16 \
  --enable-gpu-scheduler --enable-controller --policy simple-global --enable-model-service \
  --enable-worker-pool --workers-per-gpu 3 --num-model-service-workers 2 --num-gpus 1 > "$OUT/server.log" 2>&1 &
SPID=$!
trap 'kill -TERM -- -$SPID 2>/dev/null; sleep 5; kill -KILL -- -$SPID 2>/dev/null; [ -n "$MC" ] && kill -- -$MC 2>/dev/null' EXIT
for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:$PORT/get_model_names >/dev/null 2>&1 && break
  kill -0 $SPID 2>/dev/null || { echo SMOKE_STARTUP_FAILED; tail -30 "$OUT/server.log"; exit 1; }
  sleep 2
done
curl -sf http://127.0.0.1:$PORT/get_model_names >/dev/null || { echo SMOKE_STARTUP_TIMEOUT; exit 1; }
timeout 1800 python3 "$HERE/restore_sweep.py" http://127.0.0.1:$PORT model_1 "$OUT/sweep.json" 2>&1 | tee "$OUT/sweep.txt"
rc=${PIPESTATUS[0]}
grep -h "kv_store" "$OUT"/server_internal.log* 2>/dev/null | tail -20
exit $rc
