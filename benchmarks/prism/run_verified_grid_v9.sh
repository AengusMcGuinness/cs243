#!/bin/bash
set -u
cd /opt/prism-bench
exec >> results/verified-grid-v9.log 2>&1
exec 9>/run/prism-manual-experiment.lock
flock 9
run() {
  local remaining status
  remaining=$(( $(date -u -d '2026-11-14 12:18:00 UTC' +%s) - $(date -u +%s) ))
  if [ "$remaining" -le 0 ]; then return 2; fi
  printf '%s\n' "STEP $(date -u --iso-8601=seconds) $*"
  docker exec -w /workspace prism-runtime timeout --signal=INT --kill-after=40s "$remaining" python3 -m "$@"
  status=$?
  printf '%s\n' "STATUS $status $(date -u --iso-8601=seconds) $*"
  return "$status"
}
run benchmarks.prism.baseline_cadence --out results/baseline-cadence \
  --profile results/baseline-batched/profile.json || exit 1
run benchmarks.prism.idle_probe --out results/idle-eviction-probe \
  --profile results/controlled-preflight/prefill-profile.json || exit 1
run benchmarks.prism.figure_campaign run --out results/l4-figures --figures 5 \
  --baseline-profile results/baseline-batched/profile.json --continue-on-error --preempt-qlm --mps-mux \
  --reuse-equivalent-conditions || exit 1
if [ "$(date -u +%s)" -lt "$(date -u -d '2026-11-14 12:00:00 UTC' +%s)" ]; then
  run benchmarks.prism.mechanism_sensitivity --out results/mechanism-sensitivity \
    --latest-start-utc 2026-11-14T12:00:00+00:00
fi
printf '%s\n' "Queue exited $(date -u --iso-8601=seconds); preserve and inspect before teardown"
