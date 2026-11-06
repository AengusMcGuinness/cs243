#!/usr/bin/env bash
# Disposable L4 bootstrap. Model weights and the baseline runtime already live
# in the project's private bucket; current source is deployed separately.
set -euo pipefail
exec > >(tee -a /var/log/cs243-optimization-bootstrap.log) 2>&1
/sbin/shutdown -h +240
deadline=$(date -u -d '+3 hours 50 minutes' '+%Y-%m-%d %H:%M:%S UTC')
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q python3-venv python3-dev build-essential ninja-build git bc pkg-config
python3 -m venv /home/ubuntu/cs243-venv
/home/ubuntu/cs243-venv/bin/pip -q install boto3
/home/ubuntu/cs243-venv/bin/python - <<'PY'
import boto3
from botocore.config import Config

def main():
    s3 = boto3.client('s3', region_name='us-east-1', config=Config(
        connect_timeout=10, read_timeout=120,
        retries={'mode': 'standard', 'total_max_attempts': 4}))
    bucket = 'cs243-hybrid-060795944533-us-east-1'
    s3.download_file(bucket, 'artifacts/retention/runtime-bc7650f.tar.gz',
                     '/tmp/cs243-runtime.tar.gz')
    s3.download_file(bucket, 'artifacts/optimization-20261106/bootstrap.sh',
                     '/home/ubuntu/bootstrap_optimization.sh')

if __name__ == '__main__':
    main()
PY
tar -xzf /tmp/cs243-runtime.tar.gz -C /home/ubuntu
mkdir -p /home/ubuntu/results /home/ubuntu/.ssh
cat >> /home/ubuntu/.ssh/authorized_keys <<'KEY'
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJnpkNbmLbPhLuXB6ZcLVUTGp5rv5pv7XR+4hJCJAuVz legion
KEY
chmod 700 /home/ubuntu/.ssh
chmod 600 /home/ubuntu/.ssh/authorized_keys
chown -R ubuntu:ubuntu /home/ubuntu/cs243 /home/ubuntu/cs243-venv \
  /home/ubuntu/results /home/ubuntu/.ssh /home/ubuntu/bootstrap_optimization.sh
sed -i 's/^systemctl stop cs243-expiry.timer$/systemctl stop cs243-expiry.timer || true/' \
  /home/ubuntu/cs243/benchmarks/install_remote_safety.sh
bash /home/ubuntu/cs243/benchmarks/install_remote_safety.sh \
  cs243-hybrid-060795944533-us-east-1 "$deadline"
# Recognize the new active bootstrap/replay processes; the absolute expiry is
# independent of this idle guard and still archives/terminates the instance.
sed -i 's/bootstrap_retention/bootstrap_(retention|optimization)/; s/transfer_microbench/trace_replay\\.py|run_trace_campaign\\.sh|benchmark_staging_cuda\\.py|optimization_gpu_checks\\.sh|transfer_microbench/' \
  /usr/local/bin/cs243-idle-watch
systemd-run --unit=cs243-bootstrap --uid=ubuntu \
  --property=WorkingDirectory=/home/ubuntu/cs243 \
  --property=OnFailure=cs243-expiry.service \
  /bin/bash /home/ubuntu/bootstrap_optimization.sh
