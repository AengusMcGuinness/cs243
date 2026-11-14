#!/usr/bin/env bash
# Runs inside the pinned container. No automatic SLO recalibration.
set -euo pipefail
cd /workspace
python3 -m benchmarks.prism.campaign prepare --out results/preflight
python3 -m benchmarks.prism.campaign run --profile smoke --duration 60 --out results/smoke
python3 -m benchmarks.prism.report results/smoke --out results/smoke-report
python3 -m benchmarks.prism.campaign run --profile original-slo --duration 600 \
  --case original-static-s1 --case original-elastic-s1 \
  --case original-local-s1 --case original-prism-s1 --out results/original-slo
python3 -m benchmarks.prism.report results/original-slo --out results/original-slo-report
python3 -m benchmarks.prism.download_models --out results/controlled-downloads.json
python3 -m benchmarks.prism.campaign prepare --profile pressure --out results/controlled-preparation
python3 -m benchmarks.prism.gpu_preflight --out results/controlled-preflight
python3 -m benchmarks.prism.campaign run --profile pressure --duration 600 \
  --prefill-profile results/controlled-preflight/prefill-profile.json --out results/pressure
python3 -m benchmarks.prism.report results/pressure --out results/pressure-report
python3 -m benchmarks.prism.pressure_audit results/pressure --out results/observed-kvpr.json
python3 -m benchmarks.prism.figures build --out results/figures --results results
date -u > results/PIPELINE_COMPLETE
