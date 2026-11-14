#!/usr/bin/env bash
# Manual host entry point after serial diagnostics. Never shuts down EC2.
set -euo pipefail
exec 9>/run/prism-manual-experiment.lock
flock -n 9
exec > >(tee -a /opt/prism-bench/results/original-slo-pipeline.log) 2>&1
trap 'rc=$?; echo "$rc" > /opt/prism-bench/results/original-slo-exit-code.txt; /opt/prism-bench/host-env/bin/python /opt/prism-bench/archive.py || true; exit "$rc"' EXIT
date -u
docker exec prism-runtime python3 -m benchmarks.prism.campaign run --profile original-slo --duration 600 \
  --case original-static-s1 --case original-elastic-s1 \
  --case original-local-s1 --case original-prism-s1 --out results/original-slo
docker exec prism-runtime python3 -m benchmarks.prism.report results/original-slo --out results/original-slo-report
