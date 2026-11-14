#!/usr/bin/env bash
# Explicitly invoked after setup. Never stops or terminates the EC2 host.
set -euo pipefail
test -f /opt/prism-bench/READY
exec 9>/run/prism-manual-experiment.lock
flock -n 9
exec > >(tee -a /opt/prism-bench/results/manual-pipeline.log) 2>&1
trap 'rc=$?; echo "$rc" > /opt/prism-bench/results/pipeline-exit-code.txt; /opt/prism-bench/host-env/bin/python /opt/prism-bench/archive.py || true; exit "$rc"' EXIT
date -u
docker exec prism-runtime bash /workspace/benchmarks/prism/job_pipeline.sh
