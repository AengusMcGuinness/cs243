#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/cs243-retention-bootstrap.log) 2>&1
# A boot-time backstop exists even if network access or dependency setup fails.
/sbin/shutdown -h +240
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q python3-venv python3-dev build-essential ninja-build git bc pkg-config
python3 -m venv /home/ubuntu/cs243-venv
/home/ubuntu/cs243-venv/bin/pip -q install boto3
/home/ubuntu/cs243-venv/bin/python - <<'PY'
import boto3
s3=boto3.client('s3',region_name='us-east-1')
bucket='cs243-hybrid-060795944533-us-east-1'
s3.download_file(bucket,'artifacts/retention/runtime-a6ef296d2b61008180aad469d15aa857e3f2e44819b1753f100fb06c89820cdf.tar.gz','/tmp/cs243-runtime.tar.gz')
s3.download_file(bucket,'artifacts/retention/bootstrap-l40s.sh','/home/ubuntu/bootstrap_retention.sh')
PY
tar -xzf /tmp/cs243-runtime.tar.gz -C /home/ubuntu
chown -R ubuntu:ubuntu /home/ubuntu/cs243 /home/ubuntu/cs243-venv /home/ubuntu/bootstrap_retention.sh
sed -i 's/^systemctl stop cs243-expiry.timer$/systemctl stop cs243-expiry.timer || true/' /home/ubuntu/cs243/benchmarks/install_remote_safety.sh
deadline=$(date -u -d '+4 hours' '+%Y-%m-%d %H:%M:%S UTC')
bash /home/ubuntu/cs243/benchmarks/install_remote_safety.sh cs243-hybrid-060795944533-us-east-1 "$deadline"
systemd-run --unit=cs243-bootstrap --uid=ubuntu --property=WorkingDirectory=/home/ubuntu/cs243 \
  --property=OnFailure=cs243-expiry.service /bin/bash /home/ubuntu/bootstrap_retention.sh
