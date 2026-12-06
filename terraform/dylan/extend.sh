#!/usr/bin/env bash
set -euo pipefail

# Reset the shutdown timer on the running cs243-dylan instance.
# Usage: extend.sh HOURS

REGION="us-east-1"
TAG="cs243-dylan"

[[ $# -lt 1 ]] && { echo "Usage: $0 HOURS"; exit 1; }
HOURS="$1"

INSTANCE_ID=$(aws ec2 describe-instances --region "$REGION" \
  --filters "Name=tag:Name,Values=$TAG" "Name=instance-state-name,Values=running" \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)

[[ "$INSTANCE_ID" == "None" || -z "$INSTANCE_ID" ]] && { echo "No running $TAG instance found"; exit 1; }

PUBLIC_IP=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

echo "Resetting shutdown timer to ${HOURS}h on $INSTANCE_ID ($PUBLIC_IP)..."
ssh -o StrictHostKeyChecking=no "ubuntu@$PUBLIC_IP" \
  "sudo shutdown -c; sudo shutdown -h +$((HOURS * 60))"
echo "Timer reset. Instance will shut down in ${HOURS}h."
