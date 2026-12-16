#!/usr/bin/env bash
set -euo pipefail

# Launch a GPU instance with shutdown timer and terminate-on-shutdown.
# Usage: launch.sh --type TYPE --market spot|ondemand --hours H [--region R] [options]

REGION="${REGION:-us-east-1}"
TAG="cs243-dylan"

# Defaults
TYPE=""
MARKET=""
HOURS=""
AMI=""
MAX_ATTEMPTS=6
DISK=300
DRY_RUN=""

usage() {
  echo "Usage: $0 --type T --market spot|ondemand --hours H [--region R] [--ami ID] [--max-attempts N] [--disk GB] [--dry-run]"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --type)        TYPE="$2"; shift 2 ;;
    --market)      MARKET="$2"; shift 2 ;;
    --hours)       HOURS="$2"; shift 2 ;;
    --ami)         AMI="$2"; shift 2 ;;
    --max-attempts) MAX_ATTEMPTS="$2"; shift 2 ;;
    --region)      REGION="$2"; shift 2 ;;
    --disk)        DISK="$2"; shift 2 ;;
    --dry-run)     DRY_RUN="--dry-run"; shift ;;
    *) usage ;;
  esac
done

[[ -z "$TYPE" || -z "$MARKET" || -z "$HOURS" ]] && usage
[[ "$MARKET" != "spot" && "$MARKET" != "ondemand" ]] && { echo "Error: --market must be spot or ondemand"; exit 1; }

# Resolve AMI from SSM if not given
if [[ -z "$AMI" ]]; then
  AMI=$(aws ssm get-parameter \
    --region "$REGION" \
    --name "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id" \
    --query 'Parameter.Value' --output text)
  echo "AMI from SSM: $AMI"
fi

# Find SSH key (first key pair matching cs243)
KEY_NAME=$(aws ec2 describe-key-pairs --region "$REGION" \
  --query "KeyPairs[?starts_with(KeyName,'cs243')].KeyName" \
  --output text | head -1)
if [[ -z "$KEY_NAME" ]]; then
  echo "Error: no SSH key pair starting with 'cs243' found in $REGION"
  exit 1
fi
echo "SSH key: $KEY_NAME"

# Get current public IP for security group
MY_IP=$(curl -s --max-time 5 https://checkip.amazonaws.com)
[[ -z "$MY_IP" ]] && { echo "Error: cannot determine public IP"; exit 1; }
echo "My IP: $MY_IP"

# Create or reuse security group
SG_NAME="${TAG}-sg"
SG_ID=$(aws ec2 describe-security-groups --region "$REGION" \
  --filters "Name=group-name,Values=$SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null)

if [[ "$SG_ID" == "None" || -z "$SG_ID" ]]; then
  # Need a VPC - use default
  VPC_ID=$(aws ec2 describe-vpcs --region "$REGION" \
    --filters "Name=isDefault,Values=true" \
    --query 'Vpcs[0].VpcId' --output text)
  SG_ID=$(aws ec2 create-security-group --region "$REGION" \
    --group-name "$SG_NAME" --description "SSH from launcher IP" \
    --vpc-id "$VPC_ID" --query 'GroupId' --output text)
  aws ec2 authorize-security-group-ingress --region "$REGION" \
    --group-id "$SG_ID" --protocol tcp --port 22 --cidr "${MY_IP}/32"
  echo "Created security group: $SG_ID"
else
  # Update ingress to current IP
  aws ec2 revoke-security-group-ingress --region "$REGION" \
    --group-id "$SG_ID" --protocol tcp --port 22 --cidr "0.0.0.0/0" 2>/dev/null || true
  # Remove old /32 rules
  old_cidrs=$(aws ec2 describe-security-groups --region "$REGION" \
    --group-ids "$SG_ID" \
    --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`].IpRanges[].CidrIp' \
    --output text 2>/dev/null)
  for cidr in $old_cidrs; do
    aws ec2 revoke-security-group-ingress --region "$REGION" \
      --group-id "$SG_ID" --protocol tcp --port 22 --cidr "$cidr" 2>/dev/null || true
  done
  aws ec2 authorize-security-group-ingress --region "$REGION" \
    --group-id "$SG_ID" --protocol tcp --port 22 --cidr "${MY_IP}/32" 2>/dev/null || true
  echo "Reused security group: $SG_ID (updated to $MY_IP/32)"
fi

# User data: shutdown timer + terminate on shutdown
SHUTDOWN_MINS=$((HOURS * 60))
USER_DATA=$(cat <<UDEOF
#!/bin/bash
shutdown -h +${SHUTDOWN_MINS}
UDEOF
)
USER_DATA_B64=$(echo "$USER_DATA" | base64 -w0)

# Find AZs offering this type
mapfile -t AZS < <(aws ec2 describe-instance-type-offerings \
  --region "$REGION" --location-type availability-zone \
  --filters "Name=instance-type,Values=$TYPE" \
  --query 'InstanceTypeOfferings[].Location' --output text | tr '\t' '\n' | sort)

if [[ ${#AZS[@]} -eq 0 ]]; then
  echo "Error: $TYPE not offered in any AZ in $REGION"
  exit 1
fi
echo "Available AZs for $TYPE: ${AZS[*]}"

# Build market options
if [[ "$MARKET" == "spot" ]]; then
  MARKET_OPT="MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}"
else
  MARKET_OPT=""
fi

# Launch with capacity hunting
attempt=0
backoffs=(0 120 300 600)  # first try immediate, then 2/5/10 min

launch_in_az() {
  local az="$1"
  # Find a subnet in this AZ
  local subnet
  subnet=$(aws ec2 describe-subnets --region "$REGION" \
    --filters "Name=availability-zone,Values=$az" "Name=default-for-az,Values=true" \
    --query 'Subnets[0].SubnetId' --output text 2>/dev/null)
  [[ "$subnet" == "None" || -z "$subnet" ]] && {
    # Try any subnet in that AZ
    subnet=$(aws ec2 describe-subnets --region "$REGION" \
      --filters "Name=availability-zone,Values=$az" \
      --query 'Subnets[0].SubnetId' --output text 2>/dev/null)
  }
  [[ "$subnet" == "None" || -z "$subnet" ]] && { echo "  No subnet in $az"; return 1; }

  local cmd=(aws ec2 run-instances --region "$REGION"
    --image-id "$AMI" --instance-type "$TYPE"
    --key-name "$KEY_NAME" --security-group-ids "$SG_ID"
    --subnet-id "$subnet" --associate-public-ip-address
    --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}"
    --user-data "$USER_DATA_B64"
    --instance-initiated-shutdown-behavior terminate
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$TAG},{Key=Project,Value=$TAG}]"
    "ResourceType=volume,Tags=[{Key=Name,Value=$TAG},{Key=Project,Value=$TAG}]")

  if [[ -n "$MARKET_OPT" ]]; then
    cmd+=(--instance-market-options "$MARKET_OPT")
  fi

  if [[ -n "$DRY_RUN" ]]; then
    cmd+=($DRY_RUN)
  fi

  "${cmd[@]}" 2>&1
}

while [[ $attempt -lt $MAX_ATTEMPTS ]]; do
  for az in "${AZS[@]}"; do
    echo "Attempt $((attempt+1))/$MAX_ATTEMPTS: trying $az ..."
    output=$(launch_in_az "$az" 2>&1) && rc=$? || rc=$?

    # DryRun success returns error code but message says "would have succeeded"
    if [[ -n "$DRY_RUN" ]]; then
      if echo "$output" | grep -q "DryRunOperation"; then
        echo "DRY RUN OK in $az - request would have succeeded"
        exit 0
      elif echo "$output" | grep -q "VcpuLimitExceeded\|MaxSpotInstanceCountExceeded"; then
        echo "OVER QUOTA: $output"
        echo "Over quota, run check-quota.sh"
        exit 1
      elif echo "$output" | grep -q "InsufficientInstanceCapacity"; then
        echo "  No capacity in $az, trying next..."
        continue
      else
        echo "DRY RUN output: $output"
        exit $rc
      fi
    fi

    if [[ $rc -eq 0 ]]; then
      INSTANCE_ID=$(echo "$output" | python3 -c "import sys,json; print(json.load(sys.stdin)['Instances'][0]['InstanceId'])")
      echo "Launched: $INSTANCE_ID in $az"
      echo "Waiting for public IP..."
      aws ec2 wait instance-running --region "$REGION" --instance-ids "$INSTANCE_ID"
      PUBLIC_IP=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
        --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
      echo ""
      echo "ssh ubuntu@$PUBLIC_IP"
      echo "Instance $INSTANCE_ID will shut down in ${HOURS}h (${SHUTDOWN_MINS}m)"
      exit 0
    fi

    # Check error type
    if echo "$output" | grep -q "VcpuLimitExceeded\|MaxSpotInstanceCountExceeded"; then
      echo "OVER QUOTA: $output"
      echo "Over quota, run check-quota.sh"
      exit 1
    elif echo "$output" | grep -q "InsufficientInstanceCapacity"; then
      echo "  No capacity in $az, trying next..."
      continue
    else
      echo "  Error in $az: $output"
      continue
    fi
  done

  attempt=$((attempt + 1))
  if [[ $attempt -lt $MAX_ATTEMPTS ]]; then
    wait_idx=$attempt
    [[ $wait_idx -ge ${#backoffs[@]} ]] && wait_idx=$(( ${#backoffs[@]} - 1 ))
    wait_secs=${backoffs[$wait_idx]}
    if [[ $wait_secs -gt 0 ]]; then
      echo "All AZs exhausted. Backing off ${wait_secs}s before retry $((attempt+1))..."
      sleep "$wait_secs"
    fi
  fi
done

echo "Failed after $MAX_ATTEMPTS attempts. No capacity found for $TYPE in $REGION."
exit 1
