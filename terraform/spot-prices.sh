#!/usr/bin/env bash
set -euo pipefail

region="${1:-us-east-1}"
now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

aws ec2 describe-spot-price-history \
  --region "$region" \
  --instance-types p4d.24xlarge p4de.24xlarge g6.12xlarge g5.12xlarge g6.xlarge \
  --product-descriptions 'Linux/UNIX' \
  --start-time "$now" \
  --query 'SpotPriceHistory[].[InstanceType,AvailabilityZone,SpotPrice,Timestamp]' \
  --output table
