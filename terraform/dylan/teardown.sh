#!/usr/bin/env bash
set -euo pipefail

# Terminate everything tagged cs243-dylan, verify volumes deleted, audit all regions.
# Usage: teardown.sh [--region REGION]

TAG="cs243-dylan"
MAIN_REGION="${REGION:-us-east-1}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --region) MAIN_REGION="$2"; shift 2 ;;
    *) echo "Usage: $0 [--region REGION]"; exit 1 ;;
  esac
done

echo "=== Terminating cs243-dylan instances in $MAIN_REGION ==="
INSTANCE_IDS=$(aws ec2 describe-instances --region "$MAIN_REGION" \
  --filters "Name=tag:Name,Values=$TAG" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)

if [[ -n "$INSTANCE_IDS" && "$INSTANCE_IDS" != "None" ]]; then
  echo "Terminating: $INSTANCE_IDS"
  aws ec2 terminate-instances --region "$MAIN_REGION" --instance-ids $INSTANCE_IDS --output table
  echo "Waiting for termination..."
  aws ec2 wait instance-terminated --region "$MAIN_REGION" --instance-ids $INSTANCE_IDS
  echo "Terminated."
else
  echo "No running cs243-dylan instances."
fi

# Check root volumes
echo ""
echo "=== Checking for leftover cs243-dylan volumes in $MAIN_REGION ==="
VOLS=$(aws ec2 describe-volumes --region "$MAIN_REGION" \
  --filters "Name=tag:Name,Values=$TAG" \
  --query 'Volumes[].{Id:VolumeId,State:State,Size:Size}' --output table 2>/dev/null)
if [[ -n "$VOLS" && "$VOLS" != *"None"* ]]; then
  echo "$VOLS"
  echo "WARNING: leftover volumes found"
else
  echo "No leftover cs243-dylan volumes."
fi

# Audit all regions
echo ""
echo "=== Audit: cs243-dylan resources across all regions ==="
ALL_REGIONS=$(aws ec2 describe-regions --query 'Regions[].RegionName' --output text)
for r in $ALL_REGIONS; do
  instances=$(aws ec2 describe-instances --region "$r" \
    --filters "Name=tag:Name,Values=$TAG" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].{Id:InstanceId,Type:InstanceType,State:State.Name,AZ:Placement.AvailabilityZone}' \
    --output text 2>/dev/null)
  volumes=$(aws ec2 describe-volumes --region "$r" \
    --filters "Name=tag:Name,Values=$TAG" \
    --query 'Volumes[].{Id:VolumeId,State:State}' --output text 2>/dev/null)
  if [[ -n "$instances" && "$instances" != "None" ]] || [[ -n "$volumes" && "$volumes" != "None" ]]; then
    echo "  $r: instances=$instances volumes=$volumes"
  fi
done
echo "Audit complete."
