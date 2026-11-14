#!/usr/bin/env bash
# Overnight queue on one L4 (2026-11-13).
#  1. Solo baselines: each model alone on the GPU, light load -> per-model SLO base.
#  2. Prism Sec. 7.2 scaled to one L4: four models, skewed popularity (40/30/20/10%),
#     bursty arrivals (CV 2), total rate swept; static equal split vs kvcached.
#  3. Repeats of the overhead sweep and memory-over-time run with new seeds.
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=/home/ubuntu/weights
declare -A DIR=([m1]=$W/Llama-3.2-3B-Instruct [m2]=$W/Qwen2.5-1.5B-Instruct
                [m3]=$W/Llama-3.2-1B-Instruct [m4]=$W/Qwen2.5-0.5B-Instruct)
FOUR="m1=${DIR[m1]} m2=${DIR[m2]} m3=${DIR[m3]} m4=${DIR[m4]}"

for m in m1 m2 m3 m4; do
  PR_MODELS="$m=${DIR[$m]}" PR_RATES="$m=0.1" PR_DURATION=120 PR_SEED=5 \
    PR_STATIC_UTIL=0.9 PR_STATIC_KV_BYTES=8589934592 \
    bash "$here/run_multi.sh" static "solo-$m"
done

slo_sweep() {  # seed
  for total in 0.5 1 1.5 2 3 4; do
    rates=$(python3 -c "t=$total; print(' '.join(f'm{i+1}={t*s:.3f}' for i, s in enumerate((0.4, 0.3, 0.2, 0.1))))")
    for mode in static kvcached; do
      PR_MODELS="$FOUR" PR_RATES="$rates" PR_DURATION=180 PR_CV=2 PR_SEED=$1 \
        bash "$here/run_multi.sh" $mode "slo4-s$1-$mode-r$total"
    done
  done
}
slo_sweep 11
PR_SEED=3 bash "$here/queue_memtime.sh" 0.9 0.1 150 mem-s3
PR_SEED=2 bash "$here/queue_overhead.sh" "0.1 0.2 0.3 0.4 0.5" 120 ovh-s2
slo_sweep 12
PR_SEED=4 bash "$here/queue_memtime.sh" 0.9 0.1 150 mem-s4
PR_SEED=3 bash "$here/queue_overhead.sh" "0.1 0.2 0.3 0.4 0.5" 120 ovh-s3
echo ALL_DONE
