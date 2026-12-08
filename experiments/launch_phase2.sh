#!/usr/bin/env bash
# Launch the Phase 2 queue under a systemd transient unit so it survives SSH
# disconnects and is protected from the OOM killer.
#
#   bash launch_phase2.sh [KVD_DIR]
#     KVD_DIR: path to prism_repro/kvstore (default: ~/cs243/prism_repro/kvstore)
#
# Requires sudo for systemd-run.  Check status with:
#   systemctl status queue-supervisor-p2
#   journalctl -u queue-supervisor-p2 -f
#   tail -f ~/supervisor_queue_dylan_phase2.log
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
KVD=${1:-$HOME/cs243/prism_repro/kvstore}

echo "Launching Phase 2 supervisor as systemd unit queue-supervisor-p2..."
echo "  Queue script: $HERE/queue_dylan_phase2.sh"
echo "  KVD_DIR: $KVD"
echo "  Supervisor log: ~/supervisor_queue_dylan_phase2.log"

sudo systemd-run \
  --unit=queue-supervisor-p2 \
  --uid=ubuntu \
  -p OOMScoreAdjust=-1000 \
  -p Restart=no \
  bash "$HERE/supervisor.sh" "$HERE/queue_dylan_phase2.sh" "$KVD"

echo "Started.  Monitor with:"
echo "  systemctl status queue-supervisor-p2"
echo "  journalctl -u queue-supervisor-p2 -f"
echo "  tail -f ~/supervisor_queue_dylan_phase2.log"
