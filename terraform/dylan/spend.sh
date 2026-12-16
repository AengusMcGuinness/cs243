#!/usr/bin/env bash
set -euo pipefail

# Print month-to-date EC2 cost from Cost Explorer.

start=$(date -u +%Y-%m-01)
end=$(date -u -d "+1 day" +%Y-%m-%d 2>/dev/null || date -u -v+1d +%Y-%m-%d)

echo "EC2 month-to-date spend ($start to $end):"
aws ce get-cost-and-usage \
  --time-period "Start=$start,End=$end" \
  --granularity MONTHLY \
  --metrics BlendedCost \
  --filter '{"Dimensions":{"Key":"SERVICE","Values":["Amazon Elastic Compute Cloud - Compute"]}}' \
  --query 'ResultsByTime[0].Total.BlendedCost.{Amount:Amount,Unit:Unit}' \
  --output table
