#!/usr/bin/env bash
# One targeted burst case with the L4 retention campaign's settings
# (results/retention_20261105/l4-resume/run-campaign.sh, legacy variant).
# Usage: bash benchmarks/diagnose_case.sh MODE NAME [VAR=VALUE ...]
#   MODE: baseline | independent | joint
#   NAME: output directory under ~/results/diagnose
#   VAR=VALUE pairs override the environment (e.g. BENCH_RETURN_HORIZON_S=600).
set -euo pipefail
mode=${1:?mode required}
name=${2:?name required}
shift 2

export PATH=/home/ubuntu/cs243-venv/bin:$PATH
export PYTHONPATH=/home/ubuntu/cs243
cd /home/ubuntu/cs243

# Campaign settings.
export BENCH_LLAMA_MODEL=/home/ubuntu/weights/Llama-3.2-3B-Instruct
export BENCH_QWEN_MODEL=/home/ubuntu/weights/Qwen2.5-3B-Instruct
export BENCH_QWEN_BLOCK_SIZE=16 BENCH_MAX_MODEL_LEN=16416
export BENCH_STAGING_BYTES=2147483648 BENCH_MAX_NUM_SEQS=32
export BENCH_MODERATE_REQUESTS=32 BENCH_MODERATE_OUTPUT_TOKENS=16
export BENCH_WARM_REQUESTS=6 BENCH_WARM_CONCURRENCY=2 BENCH_WARM_INPUT_TOKENS=8192
export BENCH_BURST_REQUESTS=16 BENCH_BURST_CONCURRENCY=4 BENCH_BURST_INPUT_TOKENS=8192 BENCH_BURST_OUTPUT_TOKENS=16
export BENCH_INSPECT=1 BENCH_HARD_GPU_BUDGET=1 BENCH_RESTORE_MODE=packed BENCH_AUDIT_PREFIXES=1
export BENCH_LLAMA_LAYOUT=BLNHC BENCH_QWEN_LAYOUT=LBNHC
# Legacy variant of run_retention_experiments.py.
export BENCH_STORE_ADMISSION_MODE=free BENCH_RETURN_HORIZON_S=60
export BENCH_COSTS=/home/ubuntu/cs243/benchmarks/calibration/l4-3b-8k.json
# Per-case settings from evaluate_hybrid.py execute().
out=/home/ubuntu/results/diagnose/$name
[[ ! -e $out ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"
export BENCH_OUT_ROOT=$out BENCH_GPU_KV_BYTES=4294967296 BENCH_STORE_BYTES=6442450944
export BENCH_SYNC_SCHEDULING=1 BENCH_MATCH_BLOCKS=1 BENCH_GPU_UTILIZATION=.95
export BENCH_MAX_CACHED_TOKENS=200000 BENCH_SKIP_SKEWED=0 BENCH_IDLE_WAIT_S=0
export BENCH_CATALOG_SNAPSHOTS=1
for kv in "$@"; do export "${kv?}"; done

env | grep -E '^(BENCH_|HYBRID_)' | sort > "$out/environment.txt"
bash benchmarks/run_multi_remote.sh "$mode" > "$out/runner.log" 2>&1
status=$?
echo "exit=$status" >> "$out/runner.log"
exit $status
