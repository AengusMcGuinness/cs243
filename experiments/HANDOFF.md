## 2026-12-06 — Session 1: infrastructure setup

### Done
- Created branch `dylan/prism-pd` from `prism-mooncake`
- Created `experiments/CONTEXT.md` (project constraints) and this file
- Created `terraform/dylan/` with 7 scripts:
  - `check-quota.sh`: quota, usage, AZ offerings, Spot prices, verdict
  - `budget.sh`: create $400 AWS Budget with email alerts (needs email arg)
  - `spend.sh`: month-to-date EC2 cost from Cost Explorer
  - `launch.sh`: capacity-hunting launcher with shutdown timer, terminate-on-shutdown
  - `extend.sh`: reset shutdown timer on running box
  - `teardown.sh`: terminate all cs243-dylan resources, audit all regions
  - `sync.sh`: rsync results off instance
- Added "Dylan's account" section to `terraform/SETUP.md`
- Imported SSH key pair `cs243-dylan` to us-east-1
- Created security group `cs243-dylan-sg` (sg-026f212c247f9d0f4)

### Quota status (checked live)
- On-Demand G/VT (L-DB2E81BA): applied=0, requested 48 today (CASE_OPENED)
- Spot G/VT (L-3819A6DF): applied=8, requested 48 today (CASE_OPENED)
- g6.xlarge (4 vCPU) and g6.2xlarge (8 vCPU): fit in Spot quota of 8
- g6.12xlarge (48 vCPU): BLOCKED until quota approved
- Cheapest Spot: g6.12xlarge us-east-1b $0.91/h, g6.xlarge us-east-1a $0.66/h

### Dry-run test
- `launch.sh --type g6.xlarge --market spot --hours 1 --dry-run` succeeded
  in us-east-1a. Permissions, AMI lookup, SG creation, key pair all working.

### EC2 spend
- Month-to-date: $0

### Open
- Budget cs243-dylan created: $400, alerts at 50/80/100% to dylangbruckner@gmail.com
- Quota requests pending — cannot launch g6.12xlarge until approved
- No experiments run yet

### Instance state
Nothing running.
