#!/usr/bin/env bash
# Explicitly invoked on the existing host. Wait for the current campaign.
# No EC2 launches, shutdown timers, SLO changes or external source uploads.
set -euo pipefail
exec 9>/run/prism-manual-experiment.lock
flock -x 9
cd /opt/prism-bench
exec > >(tee -a results/baseline-probe.log) 2>&1
trap 'rc=$?; echo "$rc" > results/baseline-probe-exit-code.txt; exit "$rc"' EXIT
tar -xzf /opt/prism-bench/staged/baseline-runtime.tar.gz -C /opt/prism-bench
docker exec prism-runtime python3 -c 'import scipy; from scipy.optimize import milp; print("HiGHS available", scipy.__version__)'
docker exec prism-runtime python3 -m benchmarks.prism.baseline_campaign profile --out results/baseline-profile
docker exec prism-runtime python3 -m benchmarks.prism.baseline_campaign run --duration 60 --out results/baseline-smoke
