#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/cs243-retention-bootstrap.log) 2>&1
# A boot-time backstop exists even if network access or dependency setup fails.
/sbin/shutdown -h +240
deadline=$(date -u -d '+3 hours 50 minutes' '+%Y-%m-%d %H:%M:%S UTC')
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q python3-venv python3-dev build-essential ninja-build git bc pkg-config
python3 -m venv /home/ubuntu/cs243-venv
/home/ubuntu/cs243-venv/bin/pip -q install boto3
/home/ubuntu/cs243-venv/bin/python - <<'PY'
import boto3
s3=boto3.client('s3',region_name='us-east-1')
bucket='cs243-hybrid-060795944533-us-east-1'
s3.download_file(bucket,'artifacts/retention/runtime-bc7650f.tar.gz','/tmp/cs243-runtime.tar.gz')
s3.download_file(bucket,'artifacts/retention/l4-resume-bootstrap.sh','/home/ubuntu/bootstrap_retention.sh')
s3.download_file(bucket,'artifacts/retention/l4-resume-run.sh','/home/ubuntu/run_retention_campaign.sh')
s3.download_file(bucket,'artifacts/retention/l4-resume-checkpoint.py','/home/ubuntu/cs243-case-checkpoint')
s3.download_file(bucket,'artifacts/retention/l4-resume-input-20261105T165258Z.tar.gz','/tmp/cs243-l4-recovery-input.tar.gz')
PY
tar -xzf /tmp/cs243-runtime.tar.gz -C /home/ubuntu
# Only restore measurements; retain the exact independently verified runtime.
/home/ubuntu/cs243-venv/bin/python - <<'CS243_RECOVER'
import tarfile
from pathlib import Path
with tarfile.open('/tmp/cs243-l4-recovery-input.tar.gz') as bundle:
    for member in bundle.getmembers():
        if member.name == 'results' or member.name.startswith('results/'):
            bundle.extract(member,'/home/ubuntu',filter='data')
print('RECOVERED_RESULTS')
CS243_RECOVER
chown -R ubuntu:ubuntu /home/ubuntu/cs243 /home/ubuntu/cs243-venv /home/ubuntu/results /home/ubuntu/bootstrap_retention.sh /home/ubuntu/run_retention_campaign.sh /home/ubuntu/cs243-case-checkpoint
chmod 755 /home/ubuntu/cs243-case-checkpoint
sed -i 's/^systemctl stop cs243-expiry.timer$/systemctl stop cs243-expiry.timer || true/' /home/ubuntu/cs243/benchmarks/install_remote_safety.sh
bash /home/ubuntu/cs243/benchmarks/install_remote_safety.sh cs243-hybrid-060795944533-us-east-1 "$deadline"
python3 - <<'CS243_JOURNAL'
from pathlib import Path
p=Path('/usr/local/bin/cs243-safe-shutdown');s=p.read_text()
s=s.replace('stamp=$(date -u +%Y%m%dT%H%M%SZ)', 'mkdir -p /home/ubuntu/results/lifecycle\njournalctl -u cs243-bootstrap.service -u cs243-retention-l4.service --no-pager > /home/ubuntu/results/lifecycle/resume-services.log 2>&1 || true\nstamp=$(date -u +%Y%m%dT%H%M%SZ)')
p.write_text(s)
CS243_JOURNAL
systemd-run --unit=cs243-bootstrap --uid=ubuntu --property=WorkingDirectory=/home/ubuntu/cs243 \
  --property=OnFailure=cs243-expiry.service /bin/bash /home/ubuntu/bootstrap_retention.sh

systemd-run --unit=cs243-retention-l4 --uid=ubuntu --property=WorkingDirectory=/home/ubuntu/cs243 --property=OnFailure=cs243-expiry.service /bin/bash /home/ubuntu/run_retention_campaign.sh
