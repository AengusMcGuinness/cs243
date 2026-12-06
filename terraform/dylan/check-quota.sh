#!/usr/bin/env bash
set -euo pipefail

# Check GPU quota, usage, AZ offerings, and Spot prices for G-family instances.

regions=("${@:-us-east-1}")

for region in "${regions[@]}"; do
  echo "=== Region: $region ==="
  echo ""

  # --- Quota: applied and default values ---
  echo "--- Quotas ---"
  for code_label in "L-DB2E81BA:Running On-Demand G and VT instances" "L-3819A6DF:All G and VT Spot Instance Requests"; do
    code="${code_label%%:*}"
    label="${code_label#*:}"
    applied=$(aws service-quotas get-service-quota \
      --region "$region" --service-code ec2 --quota-code "$code" \
      --query 'Quota.Value' --output text 2>/dev/null || echo "N/A")
    default=$(aws service-quotas get-aws-default-service-quota \
      --region "$region" --service-code ec2 --quota-code "$code" \
      --query 'Quota.Value' --output text 2>/dev/null || echo "N/A")
    echo "  $label ($code): applied=$applied  default=$default"
  done
  echo ""

  # --- Open and past quota requests ---
  echo "--- Quota request history (G/VT) ---"
  for code in L-DB2E81BA L-3819A6DF; do
    aws service-quotas list-requested-service-quota-change-history-by-quota \
      --region "$region" --service-code ec2 --quota-code "$code" \
      --query 'RequestedQuotas[].{Code:QuotaCode,Requested:DesiredValue,Status:Status,CaseId:CaseId,Created:Created}' \
      --output table 2>/dev/null || echo "  No requests for $code"
  done
  echo ""

  # --- Current G vCPU usage ---
  echo "--- Current G/VT vCPU usage ---"
  running=$(aws ec2 describe-instances \
    --region "$region" \
    --filters "Name=instance-state-name,Values=running,pending" \
    --query 'Reservations[].Instances[?starts_with(InstanceType,`g`) || starts_with(InstanceType,`vt`)].{Type:InstanceType,VCpus:CpuOptions.CoreCount,State:State.Name}' \
    --output table 2>/dev/null)
  if [ -z "$running" ] || [ "$running" = "None" ]; then
    echo "  No running G/VT instances"
  else
    echo "$running"
  fi
  # Sum vCPUs from running G/VT instances
  total_vcpus=$(aws ec2 describe-instances \
    --region "$region" \
    --filters "Name=instance-state-name,Values=running,pending" \
    --query 'Reservations[].Instances[?starts_with(InstanceType,`g`) || starts_with(InstanceType,`vt`)].CpuOptions.CoreCount' \
    --output text 2>/dev/null | tr '\t' '\n' | awk '{s+=$1*2} END {print s+0}')
  echo "  Total G/VT vCPUs in use: $total_vcpus"
  echo ""

  # --- AZ offerings ---
  echo "--- AZ offerings ---"
  for itype in g6.xlarge g6.2xlarge g6.12xlarge; do
    azs=$(aws ec2 describe-instance-type-offerings \
      --region "$region" --location-type availability-zone \
      --filters "Name=instance-type,Values=$itype" \
      --query 'InstanceTypeOfferings[].Location' --output text 2>/dev/null | tr '\t' ', ')
    echo "  $itype: ${azs:-none}"
  done
  echo ""

  # --- Current Spot prices ---
  echo "--- Current Spot prices ---"
  now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  aws ec2 describe-spot-price-history \
    --region "$region" \
    --instance-types g6.xlarge g6.2xlarge g6.12xlarge \
    --product-descriptions 'Linux/UNIX' \
    --start-time "$now" \
    --query 'SpotPriceHistory[].[InstanceType,AvailabilityZone,SpotPrice]' \
    --output table 2>/dev/null || echo "  No Spot data"
  echo ""

  # --- Verdict ---
  echo "--- Verdict ---"
  od_applied=$(aws service-quotas get-service-quota \
    --region "$region" --service-code ec2 --quota-code L-DB2E81BA \
    --query 'Quota.Value' --output text 2>/dev/null || echo "0")
  spot_applied=$(aws service-quotas get-service-quota \
    --region "$region" --service-code ec2 --quota-code L-3819A6DF \
    --query 'Quota.Value' --output text 2>/dev/null || echo "0")
  # g6.xlarge=4, g6.2xlarge=8, g6.12xlarge=48 vCPUs
  verdict=""
  for combo in "g6.xlarge:4" "g6.2xlarge:8" "g6.12xlarge:48"; do
    itype="${combo%%:*}"
    need="${combo#*:}"
    fits=""
    od_int=${od_applied%.*}
    spot_int=${spot_applied%.*}
    if [ "$od_int" -ge "$need" ] 2>/dev/null; then fits="on-demand"; fi
    if [ "$spot_int" -ge "$need" ] 2>/dev/null; then
      [ -n "$fits" ] && fits="$fits+spot" || fits="spot"
    fi
    [ -z "$fits" ] && fits="BLOCKED"
    verdict="$verdict $itype=$fits;"
  done
  echo " $verdict"
  echo ""
done
