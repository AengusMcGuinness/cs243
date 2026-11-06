#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/ubuntu/cs243-venv/bin:$PATH
export PYTHONPATH=/home/ubuntu/cs243
cd /home/ubuntu/cs243
export BENCH_LLAMA_MODEL=/home/ubuntu/weights/Llama-3.1-8B-Instruct
export BENCH_QWEN_MODEL=/home/ubuntu/weights/Qwen2.5-7B-Instruct
export BENCH_QWEN_BLOCK_SIZE=16 BENCH_MAX_MODEL_LEN=16416
export BENCH_STAGING_BYTES=2147483648 BENCH_MAX_NUM_SEQS=8
export BENCH_MODERATE_REQUESTS=32 BENCH_MODERATE_OUTPUT_TOKENS=16
export BENCH_WARM_REQUESTS=6 BENCH_WARM_CONCURRENCY=2 BENCH_WARM_INPUT_TOKENS=8192
export BENCH_BURST_REQUESTS=16 BENCH_BURST_CONCURRENCY=4 BENCH_BURST_INPUT_TOKENS=8192 BENCH_BURST_OUTPUT_TOKENS=16
export BENCH_INSPECT=1 BENCH_HARD_GPU_BUDGET=1 BENCH_RESTORE_MODE=packed BENCH_AUDIT_PREFIXES=1
export BENCH_LLAMA_LAYOUT=BLNHC BENCH_QWEN_LAYOUT=LBNHC
export BENCH_GPU_KV_BYTES=6442450944 BENCH_STORE_BYTES=12884901888 BENCH_GPU_UTILIZATION=.95
export BENCH_MATCH_BLOCKS=1 BENCH_SYNC_SCHEDULING=1 BENCH_MAX_CACHED_TOKENS=200000


check_context_budget() {
  python - "$1" <<'CS243_MEMORY_CHECK'
import json,math,os,sys
from pathlib import Path
engines=int(sys.argv[1]);budget=int(os.environ['BENCH_GPU_KV_BYTES'])//engines
length=int(os.environ['BENCH_MAX_MODEL_LEN']);block=int(os.environ['BENCH_QWEN_BLOCK_SIZE'])
for name in ['BENCH_LLAMA_MODEL','BENCH_QWEN_MODEL']:
    cfg=json.loads((Path(os.environ[name])/'config.json').read_text())
    head=cfg.get('head_dim',cfg['hidden_size']//cfg['num_attention_heads'])
    per_token=4*cfg['num_hidden_layers']*cfg['num_key_value_heads']*head
    needed=(math.ceil(length/block)+1)*block*per_token
    row=dict(model=os.environ[name],max_model_len=length,kv_budget=budget,required_including_null_block=needed)
    assert needed<=budget,row
    assert length<=cfg['max_position_embeddings'],row
    print('CONTEXT_CAPACITY_CHECK',json.dumps(row),flush=True)
CS243_MEMORY_CHECK
}

finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > /home/ubuntu/results/retention-l40s-exit-code.txt
  python - <<'PY'
import tarfile
from pathlib import Path
import boto3
from botocore.config import Config
archive=Path('/tmp/cs243-retention-l40s-final.tar.gz')
with tarfile.open(archive,'w:gz',compresslevel=1) as bundle:
    bundle.add('/home/ubuntu/results',arcname='results')
    bundle.add('/home/ubuntu/cs243',arcname='cs243',filter=lambda item:None if '__pycache__' in item.name else item)
s3=boto3.client('s3',region_name='us-east-1',config=Config(connect_timeout=10,read_timeout=120,retries={'mode':'standard','total_max_attempts':4}))
s3.upload_file(str(archive),'cs243-hybrid-060795944533-us-east-1','runs/retention-20261105/l40s-attempt03/final.tar.gz')
print('FINAL_ARCHIVE_ACKNOWLEDGED',archive.stat().st_size,flush=True)
PY
  if ((rc)); then
    # Retain a short, bounded window for active diagnosis on this prepared host.
    # If unattended, it still archives and terminates within five minutes.
    sudo systemd-run --unit=cs243-failure-expiry --on-active=5min /bin/systemctl start --no-block cs243-expiry.service
    echo FAILED_RUN_SAVED_FIVE_MINUTE_DIAGNOSTIC_WINDOW
  else
    sudo systemctl start --no-block cs243-expiry.service
  fi
  exit "$rc"
}
trap finish EXIT
for ((i=0;i<1800;i++)); do
  [[ ! -f /home/ubuntu/CS243_READY ]] || break
  sleep 1
done
test -f /home/ubuntu/CS243_READY
python /home/ubuntu/cs243-case-checkpoint /home/ubuntu/results/bootstrap-l40s

check_context_budget 2

# Verify that both BF16 models and the static 3-GiB shares fit before calibration.
BENCH_OUT_ROOT=/home/ubuntu/results/large-pair-preflight bash benchmarks/run_multi_remote.sh baseline
python - <<'PY'
import json
from pathlib import Path
from benchmarks.evaluate_hybrid import parity
run=Path('/home/ubuntu/results/large-pair-preflight/multi/baseline')
assert parity(json.loads((run/'warm-qwen.json').read_text()),json.loads((run/'return-qwen.json').read_text()))
samples=[json.loads(line) for line in (run/'resources.jsonl').read_text().splitlines()]
peak=max(g['used_mib'] for row in samples for g in row['gpus'])
assert peak<=45000,peak
print('PAIRED_PREFLIGHT_PEAK_MIB',peak,flush=True)
PY
python /home/ubuntu/cs243-case-checkpoint /home/ubuntu/results/large-pair-preflight

# One persistent serving process per model; resets/demotion are outside restore TTFT.
export BENCH_MAX_MODEL_LEN=32768
export BENCH_GPU_KV_BYTES=8589934592 BENCH_STAGING_BYTES=8589934592 BENCH_GET_TIMEOUT_S=30
export BENCH_SWEEP_LENGTHS='512 1024 2048 4096 8192 16384 32736' BENCH_SWEEP_TRIALS=3
check_context_budget 1
export BENCH_OUT_ROOT=/home/ubuntu/results/l40s-sweeps
bash benchmarks/run_one_remote.sh independent llama sweep
python benchmarks/validate_restore_sweep.py "$BENCH_OUT_ROOT/sweep/independent-llama/sweep.json"
bash benchmarks/run_one_remote.sh independent qwen sweep
python benchmarks/validate_restore_sweep.py "$BENCH_OUT_ROOT/sweep/independent-qwen/sweep.json"
python /home/ubuntu/cs243-case-checkpoint /home/ubuntu/results/l40s-sweeps
python benchmarks/calibrate_costs.py \
  --sweep "$BENCH_OUT_ROOT/sweep/independent-llama/sweep.json" \
  --sweep "$BENCH_OUT_ROOT/sweep/independent-qwen/sweep.json" \
  --input-tokens 8192 --output benchmarks/calibration/l40s-8b7b-8k.json
python benchmarks/calibrate_costs.py \
  --sweep "$BENCH_OUT_ROOT/sweep/independent-llama/sweep.json" \
  --sweep "$BENCH_OUT_ROOT/sweep/independent-qwen/sweep.json" \
  --input-tokens 32736 --output benchmarks/calibration/l40s-8b7b-32k.json
mkdir -p /home/ubuntu/results/l40s-sweeps/calibration
cp benchmarks/calibration/l40s-8b7b-8k.json benchmarks/calibration/l40s-8b7b-32k.json /home/ubuntu/results/l40s-sweeps/calibration/
python /home/ubuntu/cs243-case-checkpoint /home/ubuntu/results/l40s-sweeps

# Separate diagnostic traces; keep instrumentation out of the controlled curves.
export BENCH_OUT_ROOT=/home/ubuntu/results/l40s-profile
export BENCH_PROFILE=1 BENCH_SWEEP_LENGTHS='8192 32736' BENCH_SWEEP_TRIALS=1
bash benchmarks/run_one_remote.sh independent llama sweep
python benchmarks/validate_restore_sweep.py "$BENCH_OUT_ROOT/sweep/independent-llama/sweep.json"
bash benchmarks/run_one_remote.sh independent qwen sweep
python benchmarks/validate_restore_sweep.py "$BENCH_OUT_ROOT/sweep/independent-qwen/sweep.json"
python /home/ubuntu/cs243-case-checkpoint /home/ubuntu/results/l40s-profile
unset BENCH_PROFILE BENCH_SWEEP_LENGTHS BENCH_SWEEP_TRIALS
unset BENCH_OUT_ROOT

export BENCH_MAX_MODEL_LEN=16416
export BENCH_GPU_KV_BYTES=6442450944 BENCH_STAGING_BYTES=2147483648 BENCH_GET_TIMEOUT_S=5
export BENCH_CASE_CHECKPOINT='["/home/ubuntu/cs243-case-checkpoint"]'
check_context_budget 2
python benchmarks/run_retention_experiments.py run --output /home/ubuntu/results/retention-l40s \
  --costs benchmarks/calibration/l40s-8b7b-8k.json --return-horizon-s 600 \
  --gpu-kv-bytes 6442450944 --gpu-total-limit-mib 45000 --store-bytes 12884901888 \
  --hourly-cost 2.095734246575342

# A separate longer trace: two Qwen 32K prefixes fit the static 4.125-GiB share.
# The extra 256 MiB lets two Llama requests coexist with Qwen's minimum native page.
# Serialize Qwen returns to bound the temporary packed GPU staging allocation.
export BENCH_GPU_KV_BYTES=8858370048 BENCH_STAGING_BYTES=8589934592 BENCH_GET_TIMEOUT_S=30
export BENCH_MAX_MODEL_LEN=32768
export BENCH_WARM_REQUESTS=2 BENCH_WARM_CONCURRENCY=1 BENCH_WARM_INPUT_TOKENS=32736
export BENCH_BURST_REQUESTS=8 BENCH_BURST_CONCURRENCY=2 BENCH_BURST_INPUT_TOKENS=32736
export BENCH_STORE_ADMISSION_MODE=reclaimable BENCH_RETURN_HORIZON_S=600
export BENCH_COSTS=/home/ubuntu/cs243/benchmarks/calibration/l40s-8b7b-32k.json
check_context_budget 2
args=(--output /home/ubuntu/results/retention-l40s-32k --suite targeted --repetitions 3 \
  --modes baseline independent joint --gpu-kv-bytes 8858370048 --gpu-total-limit-mib 45000 \
  --store-bytes 12884901888 --gpu-utilization .95 --ttft-slo-ms 1000 --hourly-cost 2.095734246575342)
python benchmarks/evaluate_hybrid.py run "${args[@]}"
python benchmarks/validate_campaign.py /home/ubuntu/results/retention-l40s-32k
python benchmarks/evaluate_hybrid.py summarize "${args[@]}"
python - <<'PY'
import json
from pathlib import Path
assert json.loads(Path('/home/ubuntu/results/retention-l40s-32k/evaluation.json').read_text())['performance_claim_ready']
PY
