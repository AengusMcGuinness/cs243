#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/ubuntu/cs243-venv/bin:$PATH
export PYTHONPATH=/home/ubuntu/cs243
cd /home/ubuntu/cs243
mkdir -p /home/ubuntu/results/bootstrap-l40s /home/ubuntu/weights
out=/home/ubuntu/results/bootstrap-l40s
trap 'rc=$?; if ((rc)); then echo "BOOTSTRAP_FAILED=$rc"; sudo systemctl start --no-block cs243-expiry.service; fi' EXIT
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 \
  'torch==2.13.0+cu130' 'vllm==0.30.0' 'mooncake-transfer-engine-cuda13==0.3.13.post1' \
  numpy posix_ipc wrapt pytest boto3
python benchmarks/patch_native_metrics.py kvcache
if [[ -d /usr/local/cuda-13.0 ]]; then export CUDA_HOME=/usr/local/cuda-13.0; fi
MAX_JOBS=8 python -m pip install --no-build-isolation --no-deps -e kvcache
python - <<'PY'
import concurrent.futures,tarfile
from pathlib import Path
import boto3
from botocore.config import Config
s3=boto3.client('s3',region_name='us-east-1',config=Config(retries={'mode':'standard','total_max_attempts':4}))
bucket='cs243-hybrid-060795944533-us-east-1'
root=Path('/home/ubuntu/weights')
config='/tmp/cs243-3b-configs.tar.gz'
s3.download_file(bucket,'artifacts/retention/model-configs.tar.gz',config)
with tarfile.open(config) as bundle:
    print('CONFIG_ARCHIVE_ROOTS',sorted({p.name.split('/')[0] for p in bundle.getmembers()}),flush=True)
    bundle.extractall(root,filter='data')
models=['Llama-3.1-8B-Instruct','Qwen2.5-7B-Instruct']
for model in models:
    (root/model).mkdir(parents=True,exist_ok=True)
jobs=[]
for model in models:
    for shard in [1,2,3,4]:
        filename=f'model-{shard:05d}-of-00004.safetensors'
        jobs.append((f'artifacts/retention/models/{model}/{filename}',root/model/filename))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(lambda pair:s3.download_file(bucket,pair[0],str(pair[1])),jobs):
        pass
PY
python - <<'PY' > "$out/model-validation.json"
import json
from pathlib import Path
from benchmarks.prepare_hybrid import validate_snapshot,fingerprint
expected={'Llama-3.1-8B-Instruct':'ab8cd53b370c70874c8c75b3a5a0b12147a65a5810c82c969217d9096a548eff',
          'Qwen2.5-7B-Instruct':'8ede38c760e2b1d0b0fd5f5b1d18b2f845bbddbfe2dba03ceda2402abf6814b0'}
rows=[]
for name,digest in expected.items():
    root=Path('/home/ubuntu/weights')/name
    row={'name':name,**validate_snapshot(root),'fingerprint':fingerprint(root)}
    assert row['fingerprint']==digest,row
    rows.append(row)
print(json.dumps(rows,indent=2))
PY
python -m pytest -q tests > "$out/pytest.txt"
python benchmarks/native_mapping_smoke.py > "$out/native-mapping.txt"
python benchmarks/adapter_cuda_smoke.py --out "$out/cuda-smoke" > "$out/cuda-smoke.txt"
python -m pip freeze > "$out/pip-freeze.txt"
nvidia-smi -q > "$out/nvidia-smi.txt"
date -u > /home/ubuntu/CS243_READY
echo BOOTSTRAP_READY
