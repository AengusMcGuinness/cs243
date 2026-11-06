#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/ubuntu/cs243-venv/bin:$PATH
export PYTHONPATH=/home/ubuntu/cs243
cd /home/ubuntu/cs243
mkdir -p /home/ubuntu/results/bootstrap-optimization /home/ubuntu/weights
out=/home/ubuntu/results/bootstrap-optimization
trap 'rc=$?; if ((rc)); then echo "BOOTSTRAP_FAILED=$rc"; sudo systemctl start --no-block cs243-expiry.service; fi' EXIT
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
  'torch==2.13.0+cu130' 'vllm==0.30.0' 'mooncake-transfer-engine-cuda13==0.3.13.post1' \
  numpy posix_ipc wrapt pytest boto3
python benchmarks/patch_native_metrics.py kvcache
if [[ -d /usr/local/cuda-13.0 ]]; then export CUDA_HOME=/usr/local/cuda-13.0; fi
MAX_JOBS=4 python -m pip install --no-build-isolation --no-deps -e kvcache
python - <<'PY'
import concurrent.futures,tarfile
from pathlib import Path
import boto3
from botocore.config import Config
s3=boto3.client('s3',region_name='us-east-1',config=Config(retries={'mode':'standard','total_max_attempts':4}))
bucket='cs243-hybrid-060795944533-us-east-1'
root=Path('/home/ubuntu/weights')
config='/tmp/cs243-3b-configs.tar.gz'
s3.download_file(bucket,'artifacts/larger-models/configs.tar.gz',config)
with tarfile.open(config) as bundle:
    print('CONFIG_ARCHIVE_ROOTS',sorted({p.name.split('/')[0] for p in bundle.getmembers()}),flush=True)
    bundle.extractall(root,filter='data')
models=['Llama-3.2-3B-Instruct','Qwen2.5-3B-Instruct']
for model in models:
    (root/model).mkdir(parents=True,exist_ok=True)
jobs=[]
for model in models:
    for shard in [1,2]:
        filename=f'model-{shard:05d}-of-00002.safetensors'
        jobs.append((f'artifacts/larger-models/{model}/{filename}',root/model/filename))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(lambda pair:s3.download_file(bucket,pair[0],str(pair[1])),jobs):
        pass
PY
python - <<'PY' > "$out/model-validation.json"
import json
from pathlib import Path
from benchmarks.prepare_hybrid import validate_snapshot,fingerprint
expected={'Llama-3.2-3B-Instruct':'9501d8c3899af652fcc22ae445a27ec7f66b423e7432955ebef30a687975ae0f',
          'Qwen2.5-3B-Instruct':'0bd84e14749ca18fa1640bd1b03d05fb5eae04f5e3b986e37be58c1aeeb3bd26'}
rows=[]
for name,digest in expected.items():
    root=Path('/home/ubuntu/weights')/name
    row={'name':name,**validate_snapshot(root),'fingerprint':fingerprint(root)}
    assert row['fingerprint']==digest,row
    rows.append(row)
print(json.dumps(rows,indent=2))
PY
python -m pytest -q tests --basetemp=/dev/shm/cs243-pytest > "$out/pytest.txt"
python benchmarks/native_mapping_smoke.py > "$out/native-mapping.txt"
python benchmarks/adapter_cuda_smoke.py --out "$out/cuda-smoke" > "$out/cuda-smoke.txt"
python -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi -q > "$out/nvidia-smi.txt"
# Deploy the tested optimization checkpoint after the baseline environment gate.
python - <<'DEPLOY'
import boto3
from botocore.config import Config
s3=boto3.client('s3',region_name='us-east-1',config=Config(connect_timeout=10,read_timeout=120,retries={'mode':'standard','total_max_attempts':4}))
s3.download_file('cs243-hybrid-060795944533-us-east-1','artifacts/optimization-20261106/source-checkpoint01.tar.gz','/tmp/cs243-optimization-source.tar.gz')
DEPLOY
tar -xzf /tmp/cs243-optimization-source.tar.gz -C /home/ubuntu/cs243
out=/home/ubuntu/results/optimization-checks
mkdir -p "$out"
python -m pytest -q tests --basetemp=/dev/shm/cs243-optimization-tests > "$out/pytest.txt"
python benchmarks/native_mapping_smoke.py > "$out/native-mapping.txt"
python benchmarks/adapter_cuda_smoke.py --out "$out/cuda-smoke" > "$out/cuda-smoke.txt" 2>&1
python benchmarks/benchmark_staging_cuda.py --profiles llama3b qwen3b --mib 64 256 1024 --trials 9 --output "$out/staging-cuda.json" > "$out/staging-cuda.log" 2>&1
date -u > /home/ubuntu/CS243_READY
date -u > /home/ubuntu/CS243_OPT_READY
echo BOOTSTRAP_READY
