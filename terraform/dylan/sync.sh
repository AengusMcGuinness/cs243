#!/usr/bin/env bash
set -euo pipefail

# Rsync remote results to ~/cs243-runs/<date>-dylan-<name>/ on this machine.
# Usage: sync.sh [HOST] [REMOTE_DIR] [NAME]

REGION="us-east-1"
TAG="cs243-dylan"

HOST="${1:-}"
REMOTE_DIR="${2:-/home/ubuntu/results}"
NAME="${3:-run}"

if [[ -z "$HOST" ]]; then
  # Auto-detect from running instance
  PUBLIC_IP=$(aws ec2 describe-instances --region "$REGION" \
    --filters "Name=tag:Name,Values=$TAG" "Name=instance-state-name,Values=running" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
  [[ "$PUBLIC_IP" == "None" || -z "$PUBLIC_IP" ]] && { echo "No running $TAG instance and no HOST given"; exit 1; }
  HOST="ubuntu@$PUBLIC_IP"
fi

DATE=$(date +%Y%m%d)
LOCAL_DIR="$HOME/cs243-runs/${DATE}-dylan-${NAME}"
mkdir -p "$LOCAL_DIR"

echo "Syncing $HOST:$REMOTE_DIR -> $LOCAL_DIR"
rsync -avz --progress -e "ssh -o StrictHostKeyChecking=no" "$HOST:$REMOTE_DIR/" "$LOCAL_DIR/"
echo "Done. Results in $LOCAL_DIR"
