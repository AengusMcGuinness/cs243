# Shared settings for the prepared-host benchmark runners. Source after `out`.
bench_home=${BENCH_HOME:-/home/ubuntu}
venv=${BENCH_VENV:-$bench_home/cs243-venv}
tools_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=${BENCH_REPO_ROOT:-$(dirname -- "$tools_dir")}
weights=${BENCH_WEIGHTS:-$bench_home/weights}
llama_model=${BENCH_LLAMA_MODEL:-$weights/Llama-3.2-1B-Instruct}
qwen_model=${BENCH_QWEN_MODEL:-$weights/Qwen3.5-0.8B}
max_model_len=${BENCH_MAX_MODEL_LEN:-4096}

bench_prepare() {
  local engines=$1; shift
  if [[ $mode == independent || $mode == joint ]]; then
    : "${BENCH_GPU_KV_BYTES:?set the aggregate GPU KV byte budget for adapter runs}"
    [[ -f $repo_root/hybrid_cache/connector.py ]] || { echo 'hybrid_cache package missing' >&2; return 1; }
  fi
  if [[ -n ${BENCH_GPU_KV_BYTES:-} ]]; then
    local policy=independent
    [[ $mode == joint ]] && policy=joint
    local args=(--out "$out" --engines "$engines" --gpu-kv-bytes "$BENCH_GPU_KV_BYTES"
      --store-bytes "${BENCH_STORE_BYTES:-6442450944}" --policy "$policy"
      --restore-mode "${BENCH_RESTORE_MODE:-packed}"
      --store-admission-mode "${BENCH_STORE_ADMISSION_MODE:-reclaimable}"
      --return-horizon-s "${BENCH_RETURN_HORIZON_S:-60}"
      --get-timeout-s "${BENCH_GET_TIMEOUT_S:-5}"
      --staging-bytes "${BENCH_STAGING_BYTES:-268435456}"
      --model-floor-bytes "${BENCH_MODEL_FLOOR_BYTES:-0}"
      --retain-own-evictions "${BENCH_RETAIN_OWN_EVICTIONS:-1}")
    if [[ -n ${BENCH_MODEL_STORE_FLOOR_BYTES:-} ]]; then
      args+=(--model-store-floor-bytes "$BENCH_MODEL_STORE_FLOOR_BYTES")
    fi
    if [[ -n ${BENCH_COSTS:-} ]]; then args+=(--costs "$BENCH_COSTS"); fi
    if [[ ${BENCH_GLOBAL_FIRST:-0} == 1 ]]; then args+=(--global-first); fi
    if [[ -n ${BENCH_LEND_GAIN_FACTOR:-} ]]; then args+=(--lend-gain-factor "$BENCH_LEND_GAIN_FACTOR"); fi
    if [[ ${BENCH_HARD_GPU_BUDGET:-0} == 1 ]]; then args+=(--hard-gpu-budget); fi
    if [[ ${BENCH_AUDIT_PREFIXES:-0} == 1 ]]; then args+=(--audit-prefixes); fi
    for model in "$@"; do args+=(--model "$model"); done
    "$venv/bin/python" "$tools_dir/prepare_hybrid.py" "${args[@]}" || return 1
  fi
}

bench_connector_args() {
  local model=$1
  local layout=${BENCH_QWEN_LAYOUT:-}
  [[ $model != "$llama_model" ]] || layout=${BENCH_LLAMA_LAYOUT:-}
  if [[ -n $layout ]]; then env_args+=(VLLM_KV_CACHE_LAYOUT="$layout"); fi
  if [[ ${BENCH_HARD_GPU_BUDGET:-0} == 1 ]]; then
    env_args+=(KVCACHED_PAGE_PREALLOC_ENABLED=false KVCACHED_MIN_RESERVED_PAGES=0 KVCACHED_MAX_RESERVED_PAGES=0)
  fi
  if [[ ${BENCH_INSPECT:-0} == 1 ]]; then
    env_args+=(VLLM_SERVER_DEV_MODE=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}")
    vllm_args+=(--worker-extension-cls hybrid_cache.inspection.CacheInspectionExtension)
  fi
  if [[ ${BENCH_PROFILE:-0} == 1 ]]; then
    env_args+=(HYBRID_PROFILE_DIR="$out/profile")
  fi
  if [[ ${BENCH_SYNC_SCHEDULING:-0} == 1 || $mode == independent || $mode == joint ]]; then
    vllm_args+=(--no-async-scheduling)
  fi
  if [[ $mode == independent || $mode == joint ]]; then
    local fingerprint
    fingerprint=$("$venv/bin/python" -c 'import json,sys; from pathlib import Path; print(json.load(open(sys.argv[1]))[str(Path(sys.argv[2]).resolve())])' \
      "$out/model-fingerprints.json" "$model") || return 1
    env_args+=(PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
      HYBRID_CONFIG_PATH="$out/hybrid-config.json" HYBRID_MODEL_FINGERPRINT="$fingerprint")
    vllm_args+=(--kv-transfer-config '{"kv_connector":"HybridConnector","kv_connector_module_path":"hybrid_cache.connector","kv_role":"kv_both","kv_load_failure_policy":"recompute"}')
  elif [[ $mode == mooncake || $mode == hybrid || $mode == composition ]]; then
    local config=$bench_home/mooncake-local.json
    [[ ${bench_engines:-1} == 2 ]] && config=$bench_home/mooncake-multi.json
    [[ -f $out/mooncake.json ]] && config=$out/mooncake.json
    env_args+=(MOONCAKE_CONFIG_PATH="$config")
    vllm_args+=(--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute"}')
  fi
}

bench_capture_adapter() {
  if [[ -f $out/hybrid.sqlite ]]; then
    local args=()
    if [[ $1 == after || $1 == after_return || $1 == after_warm || $1 == after_skewed ]]; then args+=(--wait-idle 30); fi
    "$venv/bin/python" "$tools_dir/hybrid_metrics.py" "$out/hybrid.sqlite" "$out/hybrid_metrics_${1}.json" "${args[@]}" || return 1
    # Diagnosis: a consistent copy of the whole catalog, for per-block prefix maps.
    if [[ ${BENCH_CATALOG_SNAPSHOTS:-0} == 1 ]]; then
      "$venv/bin/python" -c 'import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close()' \
        "$out/hybrid.sqlite" "$out/catalog_${1}.sqlite" || return 1
    fi
  fi
}

bench_capture_geometry() {
  if [[ ${BENCH_INSPECT:-0} == 1 ]]; then
    curl --silent --show-error --fail --max-time 30 -X POST \
      -H 'Content-Type: application/json' -d '{"method":"hybrid_cache_geometry"}' \
      "http://127.0.0.1:$1/collective_rpc" > "$out/geometry-$2.json" || return 1
  fi
}
