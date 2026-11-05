#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/ubuntu/cs243-venv/bin:$PATH
export PYTHONPATH=/home/ubuntu/cs243
cd /home/ubuntu/cs243
export BENCH_LLAMA_MODEL=/home/ubuntu/weights/Llama-3.2-3B-Instruct
export BENCH_QWEN_MODEL=/home/ubuntu/weights/Qwen2.5-3B-Instruct
export BENCH_QWEN_BLOCK_SIZE=16 BENCH_MAX_MODEL_LEN=16416
export BENCH_STAGING_BYTES=2147483648 BENCH_MAX_NUM_SEQS=32
export BENCH_MODERATE_REQUESTS=32 BENCH_MODERATE_OUTPUT_TOKENS=16
export BENCH_WARM_REQUESTS=6 BENCH_WARM_CONCURRENCY=2 BENCH_WARM_INPUT_TOKENS=8192
export BENCH_BURST_REQUESTS=16 BENCH_BURST_CONCURRENCY=4 BENCH_BURST_INPUT_TOKENS=8192 BENCH_BURST_OUTPUT_TOKENS=16
export BENCH_INSPECT=1 BENCH_HARD_GPU_BUDGET=1 BENCH_RESTORE_MODE=packed BENCH_AUDIT_PREFIXES=1
export BENCH_LLAMA_LAYOUT=BLNHC BENCH_QWEN_LAYOUT=LBNHC
export BENCH_CASE_CHECKPOINT='["/home/ubuntu/cs243-case-checkpoint"]'

finish() {
  rc=$?
  trap - EXIT
  printf '%s\n' "$rc" > /home/ubuntu/results/retention-l4-resume-exit-code.txt
  python - <<'PY'
import tarfile
from pathlib import Path
import boto3
from botocore.config import Config
archive=Path('/tmp/cs243-retention-l4-final.tar.gz')
with tarfile.open(archive,'w:gz',compresslevel=1) as bundle:
    bundle.add('/home/ubuntu/results',arcname='results')
    bundle.add('/home/ubuntu/cs243',arcname='cs243',filter=lambda item:None if '__pycache__' in item.name else item)
s3=boto3.client('s3',region_name='us-east-1',config=Config(connect_timeout=10,read_timeout=120,retries={'mode':'standard','total_max_attempts':4}))
s3.upload_file(str(archive),'cs243-hybrid-060795944533-us-east-1','runs/retention-20261105/l4-resume/final.tar.gz')
print('FINAL_ARCHIVE_ACKNOWLEDGED',archive.stat().st_size,flush=True)
PY
  sudo systemctl start --no-block cs243-expiry.service
  exit "$rc"
}
trap finish EXIT
for ((i=0;i<1800;i++)); do
  [[ ! -f /home/ubuntu/CS243_READY ]] || break
  sleep 1
done
test -f /home/ubuntu/CS243_READY
# Fresh static controls quantify variation on the replacement physical host.
# Keep these six cases separate from the sealed original 42-case matrix.
controls=(--output /home/ubuntu/results/l4-recovery-baseline --suite targeted --repetitions 3
 --modes baseline --gpu-kv-bytes 4294967296 --gpu-total-limit-mib 22000
 --store-bytes 6442450944 --gpu-utilization .95 --ttft-slo-ms 1000
 --hourly-cost 0.8137342465753425)
python benchmarks/evaluate_hybrid.py run "${controls[@]}"
python benchmarks/validate_campaign.py /home/ubuntu/results/l4-recovery-baseline
python benchmarks/evaluate_hybrid.py summarize "${controls[@]}"
python - <<'CS243_CONTROLS'
import json
from pathlib import Path
assert json.loads(Path('/home/ubuntu/results/l4-recovery-baseline/evaluation.json').read_text())['performance_claim_ready']
p=Path('/home/ubuntu/results/retention-l4/HOST_BOUNDARY.json')
metadata=json.loads(p.read_text());metadata['fresh_controls_validated']=True
p.write_text(json.dumps(metadata,indent=2)+'\n')
CS243_CONTROLS
python benchmarks/run_retention_experiments.py run --output /home/ubuntu/results/retention-l4 \
  --costs benchmarks/calibration/l4-3b-8k.json --return-horizon-s 600 \
  --gpu-kv-bytes 4294967296 --gpu-total-limit-mib 22000 --store-bytes 6442450944 \
  --hourly-cost 0.8137342465753425
