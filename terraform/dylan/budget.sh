#!/usr/bin/env bash
set -euo pipefail

# Create AWS Budget "cs243-dylan" at $400 with email alerts at 50/80/100%.
# Usage: budget.sh EMAIL

[[ $# -lt 1 ]] && { echo "Usage: $0 EMAIL_ADDRESS"; exit 1; }
EMAIL="$1"

BUDGET_NAME="cs243-dylan"
MONTH_START=$(date -u +%Y-%m-01T00:00:00Z 2>/dev/null || date -u +%Y-%m-01T00:00:00Z)

# Check if budget already exists
if aws budgets describe-budget --account-id "$(aws sts get-caller-identity --query Account --output text)" \
    --budget-name "$BUDGET_NAME" >/dev/null 2>&1; then
  echo "Budget '$BUDGET_NAME' already exists. Delete it first to recreate."
  exit 0
fi

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

aws budgets create-budget --account-id "$ACCOUNT_ID" \
  --budget '{
    "BudgetName": "'"$BUDGET_NAME"'",
    "BudgetLimit": {"Amount": "400", "Unit": "USD"},
    "BudgetType": "COST",
    "TimeUnit": "MONTHLY",
    "TimePeriod": {"Start": "'"$MONTH_START"'"}
  }' \
  --notifications-with-subscribers '[
    {"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":50,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"'"$EMAIL"'"}]},
    {"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":80,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"'"$EMAIL"'"}]},
    {"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":100,"ThresholdType":"PERCENTAGE"},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"'"$EMAIL"'"}]}
  ]'

echo "Budget '$BUDGET_NAME' created: \$400 limit, alerts at 50/80/100% to $EMAIL"
