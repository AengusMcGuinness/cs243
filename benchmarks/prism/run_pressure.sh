#!/usr/bin/env bash
# Manually invoked secondary experiment; the requested Llama mix stays separate.
# No host shutdown, termination, or SLO recalibration.
set -euo pipefail
exec 9>/run/prism-manual-experiment.lock
flock -n 9
exec > >(tee -a /opt/prism-bench/results/pressure-pipeline.log) 2>&1
trap 'rc=$?; echo "$rc" > /opt/prism-bench/results/pressure-exit-code.txt; exit "$rc"' EXIT
date -u
case "${1:-}" in
  "") docker exec prism-runtime python3 -m benchmarks.prism.download_models --out results/controlled-downloads.json ;;
  --reuse-preflight)
    docker exec prism-runtime python3 -c 'import json; from pathlib import Path; p=json.loads(Path("results/controlled-preflight/prefill-profile.json").read_text()); assert p["status"] == "measured_dedicated_prefill"; assert len(p["parity"]) == 3 and all(c["passed"] and c["common_success_coverage"] == 1 for c in p["parity"])'
    ;;
  *) echo 'Usage: run_pressure.sh [--reuse-preflight]' >&2; exit 2 ;;
esac
docker exec prism-runtime python3 -m benchmarks.prism.campaign prepare --profile pressure --out results/controlled-preparation
if [[ "${1:-}" != --reuse-preflight ]]; then
  docker exec prism-runtime python3 -m benchmarks.prism.gpu_preflight --out results/controlled-preflight
fi
docker exec prism-runtime python3 -m benchmarks.prism.campaign run --profile pressure --duration 600 \
  --prefill-profile results/controlled-preflight/prefill-profile.json --out results/pressure
docker exec prism-runtime python3 -m benchmarks.prism.pressure_audit results/pressure --out results/observed-kvpr.json
docker exec prism-runtime python3 -m benchmarks.prism.report results/pressure --out results/pressure-report
