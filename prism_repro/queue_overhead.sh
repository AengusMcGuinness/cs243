#!/usr/bin/env bash
# Prism appendix (Fig. 14 / Sec. 7.5): overhead of elastic memory. Two Llama-3.2-3B
# engines on one GPU at a constant (Poisson) request rate, static partition vs
# kvcached. Same seed, so both modes see identical arrivals and prompts.
# Usage: bash prism_repro/queue_overhead.sh "0.5 1 1.5 2" [DURATION_S] [TAG]
rates=${1:?space-separated per-model rates (req/s)}
dur=${2:-120}
tag=${3:-ovh}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for r in $rates; do
  for mode in static kvcached; do
    PR_SCHEDULE_A="0:$dur:$r" PR_SCHEDULE_B="0:$dur:$r" PR_SEED=${PR_SEED:-1} \
      bash "$here/run_pair.sh" $mode "$tag-$mode-r$r"
  done
done
echo OVERHEAD_DONE
