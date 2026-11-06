#!/usr/bin/env bash
set -euo pipefail
export PATH=/home/ubuntu/cs243-venv/bin:$PATH
export PYTHONPATH=/home/ubuntu/cs243
cd /home/ubuntu/cs243
mkdir -p /home/ubuntu/results/bootstrap-l4-resume /home/ubuntu/weights
out=/home/ubuntu/results/bootstrap-l4-resume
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
python - <<'CS243_HOST_PROVENANCE'
import json,urllib.request,os
from pathlib import Path
from benchmarks.evaluate_hybrid import Case
base='http://169.254.169.254/latest/'
request=urllib.request.Request(base+'api/token',data=b'',method='PUT',headers={'X-aws-ec2-metadata-token-ttl-seconds':'300'})
with urllib.request.urlopen(request,timeout=5) as response:token=response.read().decode()
request=urllib.request.Request(base+'dynamic/instance-identity/document',headers={'X-aws-ec2-metadata-token':token})
with urllib.request.urlopen(request,timeout=5) as response:document=json.load(response)
host={key:document[key] for key in ['instanceId','instanceType','imageId','availabilityZone','pendingTime','region']}
host['visible_vcpus']=os.cpu_count()
host['allowed_cpus']=len(os.sched_getaffinity(0))
host['host_mem_total_kib']=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemTotal:')))
Path('/home/ubuntu/results/bootstrap-l4-resume/execution-host.json').write_text(json.dumps(host,indent=2)+'\n')
root=Path('/home/ubuntu/results/retention-l4');preserved=[]
for variant in ['legacy','headroom']:
    plan=json.loads((root/variant/'plan.json').read_text())
    for raw in plan['cases']:
        case=Case(**raw);path=root/variant/case.name/'manifest.json'
        if path.exists() and json.loads(path.read_text()).get('exit_code')==0:
            preserved.append(dict(variant=variant,case=raw))
assert len(preserved)==30,len(preserved)
boundary=dict(original_instance='i-03f36da9eb2d1cb19',continuation_host=host,preserved_cases=preserved,
 fresh_controls_root='../l4-recovery-baseline',fresh_controls_planned=6,fresh_controls_validated=False,
 limitation='The physical-host change coincides with the horizon/combined variants. The replacement g6.4xlarge exposes eight vCPUs like the original g6.2xlarge, but has 64 rather than 32 GiB host RAM; GPU, Store and staging budgets are unchanged. Static controls quantify baseline variation but do not remove this confound.')
(root/'HOST_BOUNDARY.json').write_text(json.dumps(boundary,indent=2)+'\n')
print('HOST_PROVENANCE_RECORDED',host['instanceId'],flush=True)
CS243_HOST_PROVENANCE
date -u > /home/ubuntu/CS243_READY
echo BOOTSTRAP_READY
