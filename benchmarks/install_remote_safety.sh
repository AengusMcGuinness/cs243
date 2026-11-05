#!/usr/bin/env bash
# Install on the disposable benchmark host as root. OS shutdown must terminate EC2.
# Usage: bash install_remote_safety.sh BUCKET '2026-11-05 06:10:00 UTC'
set -euo pipefail
bucket=${1:?archive bucket required}
deadline=${2:?absolute UTC shutdown deadline required}
printf 'ARCHIVE_BUCKET=%q\n' "$bucket" > /etc/cs243-benchmark.env
cat > /usr/local/bin/cs243-safe-shutdown <<'EOF'
#!/bin/bash
set -u
source /etc/cs243-benchmark.env
stamp=$(date -u +%Y%m%dT%H%M%SZ)
archive=/tmp/cs243-final-checkpoint.tar.gz
# Completed cases are already checkpointed separately. Preserve partial work too.
timeout 90 tar --ignore-failed-read --exclude=__pycache__ -czf "$archive" \
  -C /home/ubuntu results cs243 || true
if [[ -f $archive ]]; then
  timeout 90 aws s3 cp "$archive" \
    "s3://$ARCHIVE_BUCKET/runs/final-checkpoint-$stamp.tar.gz" \
    --region us-east-1 --only-show-errors || true
fi
/sbin/shutdown -h now
EOF
chmod 755 /usr/local/bin/cs243-safe-shutdown
cat > /usr/local/bin/cs243-idle-watch <<'EOF'
#!/bin/bash
set -eu
marker=/run/cs243-last-benchmark
now=$(date +%s)
if pgrep -f '(^|[ /])(run_(one|multi)_remote\.sh|run_retention_experiments\.py|bootstrap_retention\.sh|evaluate_hybrid\.py|restore_sweep\.py|transfer_microbench\.py)([ ]|$)' >/dev/null; then
  echo "$now" > "$marker"
  exit 0
fi
[[ -f $marker ]] || echo "$now" > "$marker"
last=$(cat "$marker")
if ((now - last >= 600)); then
  systemctl start --no-block cs243-expiry.service
fi
EOF
chmod 755 /usr/local/bin/cs243-idle-watch
cat > /etc/systemd/system/cs243-expiry.service <<'EOF'
[Unit]
Description=Archive and terminate temporary CS243 GPU host
[Service]
Type=oneshot
ExecStart=/usr/local/bin/cs243-safe-shutdown
TimeoutStartSec=240
ExecStopPost=/sbin/shutdown -h now
EOF
systemctl stop cs243-expiry.timer || true
cat > /etc/systemd/system/cs243-expiry.timer <<EOF
[Unit]
Description=Absolute deadline for disposable CS243 GPU host
[Timer]
OnCalendar=$deadline
AccuracySec=1s
Persistent=true
[Install]
WantedBy=timers.target
EOF
cat > /etc/systemd/system/cs243-idle-watch.service <<'EOF'
[Unit]
Description=Stop disposable CS243 GPU host after ten minutes without benchmark activity
[Service]
Type=oneshot
ExecStart=/usr/local/bin/cs243-idle-watch
EOF
cat > /etc/systemd/system/cs243-idle-watch.timer <<'EOF'
[Unit]
Description=Check disposable CS243 benchmark activity
[Timer]
OnActiveSec=1min
OnUnitActiveSec=1min
AccuracySec=1s
[Install]
WantedBy=timers.target
EOF
echo "$(date +%s)" > /run/cs243-last-benchmark
systemctl daemon-reload
systemctl enable --now cs243-expiry.timer cs243-idle-watch.timer
systemctl list-timers cs243-expiry.timer cs243-idle-watch.timer --no-pager
