#!/usr/bin/env bash
# EC2 user data. Launch with InstanceInitiatedShutdownBehavior=terminate.
set -euo pipefail
exec > >(tee -a /var/log/prism-bootstrap.log) 2>&1
/sbin/shutdown -h +240
# Independent boot-relative deadline survives later shutdown rescheduling.
systemd-run --unit=prism-hard-stop --on-boot=4h /sbin/poweroff
trap 'rc=$?; echo EARLY_BOOTSTRAP_EXIT=$rc; /sbin/shutdown -h +5; exit "$rc"' ERR
export DEBIAN_FRONTEND=noninteractive
export AWS_SDK_UA_APP_ID=AWSSkill-Prism
export OMP_NUM_THREADS=1
mkdir -p /opt/prism-bench/results /opt/prism-bench/models
apt-get update -q
apt-get install -y -q git python3-venv python3-pip
# The selected Deep Learning AMIs ship Docker CE and containerd.io. Ubuntu's
# docker.io depends on the conflicting containerd package. Reuse the AMI's
# engine, or restore the same CE packages from its configured Docker repository.
ensure_docker() {
    if ! command -v docker >/dev/null 2>&1; then
        apt-get install -y -q docker-ce docker-ce-cli containerd.io
    fi
    docker --version
}
ensure_docker
systemctl enable --now docker
if command -v nvidia-ctk >/dev/null; then
    nvidia-ctk runtime configure --runtime=docker
    systemctl restart docker
fi
docker info >/dev/null
# Ubuntu 22.04's Redis 6.0 lacks LPOP count, which the artifact requires.
systemctl stop redis-server 2>/dev/null || true
docker run -d --name prism-redis --network=host \
  redis@sha256:8cd70b529aec2af55a072917098c1ae6f1d9eb975ac1cf36928c7d5af7574f08 \
  redis-server --bind 127.0.0.1 --protected-mode yes --save '' --appendonly no
python3 -m venv /opt/prism-bench/host-env
/opt/prism-bench/host-env/bin/pip install 'boto3==1.40.70'
cat > /opt/prism-bench/archive.py <<'PY'
import datetime
import pathlib
import subprocess
import tarfile
import boto3
from botocore.config import Config

def main():
    root = pathlib.Path('/opt/prism-bench')
    subprocess.run(['cp', '/var/log/prism-bootstrap.log', str(root/'results/bootstrap.log')], check=False)
    with (root/'results/nvidia-smi.txt').open('w') as out:
        subprocess.run(['nvidia-smi', '-q'], stdout=out, check=False)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path = root/'checkpoint.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        archive.add(root/'results', arcname='results')
    client = boto3.client('s3', region_name='us-east-1', config=Config(
        connect_timeout=10, read_timeout=120,
        retries={'mode':'standard', 'total_max_attempts':4}))
    client.upload_file(str(path), 'cs243-hybrid-060795944533-us-east-1',
                       f'runs/prism-20261112/{stamp}.tar.gz')

if __name__ == '__main__':
    main()
PY
cat > /etc/systemd/system/prism-checkpoint.service <<'UNIT'
[Unit]
Description=Preserve Prism benchmark progress
[Service]
Type=oneshot
ExecStart=/opt/prism-bench/host-env/bin/python /opt/prism-bench/archive.py
TimeoutStartSec=180
UNIT
cat > /etc/systemd/system/prism-checkpoint.timer <<'UNIT'
[Unit]
Description=Preserve Prism every five minutes
[Timer]
OnBootSec=5min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now prism-checkpoint.timer
trap 'rc=$?; echo BOOTSTRAP_EXIT=$rc; systemctl start --no-block prism-checkpoint.service; if ((rc)); then /sbin/shutdown -h +5; fi' EXIT
/opt/prism-bench/host-env/bin/python - <<'PY'
import hashlib, json, os, pathlib, tarfile
import boto3
from botocore.config import Config
root = pathlib.Path('/opt/prism-bench')
archive = root/'harness.tar.gz'
client = boto3.client('s3', region_name='us-east-1', config=Config(
    connect_timeout=10, read_timeout=120, retries={'mode':'standard','total_max_attempts':4}))
client.download_file('cs243-hybrid-060795944533-us-east-1', os.environ['PRISM_BUNDLE_KEY'], str(archive))
if hashlib.sha256(archive.read_bytes()).hexdigest() != os.environ['PRISM_BUNDLE_SHA256']:
    raise ValueError('Harness checksum mismatch')
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        p = pathlib.Path(member.name)
        if p.is_absolute() or '..' in p.parts or not (member.isfile() or member.isdir()):
            raise ValueError('Unsafe harness archive')
    bundle.extractall(root)
for name, expected in json.loads((root/'harness-manifest.json').read_text()).items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
        raise ValueError('Harness file checksum mismatch: '+name)
PY
git clone https://github.com/Multi-LLM/prism-research.git /opt/prism-bench/prism
git -C /opt/prism-bench/prism checkout 595ec1f170e75a43897a7a2ad58ac5a9820aa2e8
git clone --branch prism/shm https://github.com/ovg-project/kvcached.git /opt/prism-bench/prism-kvcached
git -C /opt/prism-bench/prism-kvcached checkout d78649d0c2b7d2ff32eb48a423df7bf60054f4c9
/opt/prism-bench/host-env/bin/python - <<'PY'
import concurrent.futures
import pathlib
import tarfile
import boto3
from botocore.config import Config

def main():
    root = pathlib.Path('/opt/prism-bench/models')
    s3 = boto3.client('s3', region_name='us-east-1', config=Config(
        connect_timeout=10, read_timeout=120,
        retries={'mode':'standard','total_max_attempts':4}))
    bucket = 'cs243-hybrid-060795944533-us-east-1'
    for key, target in [('artifacts/llama-pinned.tar','/tmp/prism-1b.tar'),
                        ('artifacts/larger-models/configs.tar.gz','/tmp/prism-configs.tar.gz')]:
        s3.download_file(bucket, key, target)
        with tarfile.open(target) as bundle:
            # Python 3.10: reject links and paths escaping the models directory.
            for member in bundle.getmembers():
                p = pathlib.Path(member.name)
                if p.is_absolute() or '..' in p.parts or member.issym() or member.islnk():
                    raise ValueError('Unsafe model archive member')
            bundle.extractall(root)
    model = root/'Llama-3.2-3B-Instruct'
    model.mkdir(exist_ok=True)
    def download(shard):
        name = f'model-{shard:05d}-of-00002.safetensors'
        s3.download_file(bucket, f'artifacts/larger-models/Llama-3.2-3B-Instruct/{name}', str(model/name))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, [1, 2]))

if __name__ == '__main__':
    main()
PY
image='lmsysorg/sglang@sha256:703a5b23080fd92454dc2cc938005f3f52d08aea808715568769b90143602c21'
docker pull "$image"
docker image inspect "$image" > /opt/prism-bench/results/base-image.json
docker run -d --name prism-runtime --gpus all --ipc=host --network=host \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v /opt/prism-bench:/workspace -v /opt/prism-bench/models:/models \
  -w /workspace "$image" sleep infinity
docker exec prism-runtime bash -lc '
set -euo pipefail
python3 -m pip install "numpy==1.26.4" "transformers==4.46.3" "outlines==0.0.46" \
    "tensordict==0.5.0" "redis==5.2.1" "pulp==2.9.0" "scikit-learn==1.5.2" "nvitop==1.3.2" \
    "decord==0.6.0" "torchao==0.6.1" "modelscope==1.20.1" "pytest==8.3.4" "matplotlib==3.9.3"
python3 -m pip install --no-deps -e /workspace/prism/python
MAX_JOBS=8 python3 -m pip install --no-build-isolation --no-deps -e /workspace/prism-kvcached
python3 -m pip freeze > /workspace/results/pip-freeze.txt
python3 -c "import torch; print(torch.__version__, torch.cuda.device_count()); import kvcached.vmm_ops" > /workspace/results/import-smoke.txt
python3 -m sglang.launch_multi_model_server --help > /workspace/results/server-help.txt
'
date -u > /opt/prism-bench/READY
# Validate, replay, archive, and terminate without an interactive handoff.
set +e
docker exec prism-runtime bash /workspace/benchmarks/prism/job_pipeline.sh
pipeline_rc=$?
set -e
echo "$pipeline_rc" > /opt/prism-bench/results/pipeline-exit-code.txt
/opt/prism-bench/host-env/bin/python /opt/prism-bench/archive.py
/sbin/shutdown -h +1
exit "$pipeline_rc"
