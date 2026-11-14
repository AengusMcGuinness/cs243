#!/bin/bash
# Resume only the existing prepared host. Never acquire or replace an instance.
set -u
cd /opt/prism-bench
exec >> results/remaining-campaign-v5.log 2>&1
exec 9>/run/prism-manual-experiment.lock
flock 9

run() {
  local remaining status
  remaining=$(( $(date -u -d '2026-11-14 12:18:00 UTC' +%s) - $(date -u +%s) ))
  if [ "$remaining" -le 0 ]; then
    echo 'Budget cleanup deadline reached; no further GPU commands'
    return 2
  fi
  printf '%s\n' "STEP $(date -u --iso-8601=seconds) $*"
  docker exec -w /workspace prism-runtime timeout --signal=INT --kill-after=40s "$remaining" python3 -m "$@"
  status=$?
  printf '%s\n' "STATUS $status $(date -u --iso-8601=seconds) $*"
  return "$status"
}

# Validate the new admission-budget hook with actual timeout/recovery inference.
if ! run benchmarks.prism.cancellation_probe --out results/cancellation-probe-admission; then
  echo 'New admission-budget GPU validation failed; queue stopped for review'
  exit 1
fi
run benchmarks.prism.figure_campaign run --out results/l4-figures --figures 6 8 14 \
  --baseline-profile results/baseline-batched/profile.json --continue-on-error --preempt-qlm --mps-mux

# Preserve invalidated earlier attempts and obtain the full original-SLO baselines.
for method in muxserve-port qlm-port; do
  target="results/baseline-full/$method-s1-r0"
  if [ -f "$target/summary.json" ] && [ ! -f "$target/invalidation.json" ]; then continue; fi
  if [ -f "$target/requests.jsonl" ] && [ ! -f "$target/invalidation.json" ]; then
    echo "Refusing to replace measured non-invalidated attempt $target"
    exit 1
  fi
  mkdir -p results/failed-attempts
  if [ -d "$target" ]; then
    mv "$target" "results/failed-attempts/full-$method-before-lifecycle-repair"
  fi
  flags=()
  if [ "$method" = muxserve-port ]; then flags=(--mps-mux); else flags=(--preempt-qlm); fi
  run benchmarks.prism.baseline_campaign run --out results/baseline-full --modes "$method" \
    --profile results/baseline-batched/profile.json "${flags[@]}"
done

# Complete each mechanism/sensitivity figure before the largest end-to-end grid.
for figures in '7 15' '5'; do
  run benchmarks.prism.figure_campaign run --out results/l4-figures --figures $figures \
    --baseline-profile results/baseline-batched/profile.json --continue-on-error --preempt-qlm --mps-mux
done
if [ "$(date -u +%s)" -lt "$(date -u -d '2026-11-14 12:00:00 UTC' +%s)" ]; then
  run benchmarks.prism.mechanism_sensitivity --out results/mechanism-sensitivity \
    --latest-start-utc 2026-11-14T12:00:00+00:00
fi
printf '%s\n' "Queue exited $(date -u --iso-8601=seconds); inspect case status before claiming completion"
