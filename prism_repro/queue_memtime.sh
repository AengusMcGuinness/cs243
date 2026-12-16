#!/usr/bin/env bash
# Prism Fig. 6: KV memory follows load. m1 is busy and m2 is light for the first half,
# then they swap. Static partition (3 GiB KV each) vs kvcached (shared pool).
# Usage: bash prism_repro/queue_memtime.sh HIGH_RATE LOW_RATE [HALF_S] [TAG]
hi=${1:?high rate (req/s)}
lo=${2:?low rate (req/s)}
half=${3:-150}
tag=${4:-mem}
end=$((2 * half))
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
for mode in static kvcached; do
  PR_SCHEDULE_A="0:$half:$hi,$half:$end:$lo" PR_SCHEDULE_B="0:$half:$lo,$half:$end:$hi" PR_SEED=${PR_SEED:-2} \
    bash "$here/run_pair.sh" $mode "$tag-$mode-h$hi-l$lo"
done
echo MEMTIME_DONE
