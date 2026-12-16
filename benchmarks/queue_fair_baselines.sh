#!/usr/bin/env bash
# Experiments for a fair comparison with a fixed split.
#   1. Fixed-split sweep: how well does the best fixed split do, not just 50/50?
#   2. Big Qwen cache: Qwen caches 12 prompts (about 3.4 GiB), more than a 2 GiB
#      share, so a fixed split cannot hold it either.
# Run on the server: bash benchmarks/queue_fair_baselines.sh
D="bash /home/ubuntu/cs243/benchmarks/diagnose_case.sh"
SAVE="BENCH_RETAIN_OWN_EVICTIONS=0 BENCH_GLOBAL_FIRST=1 BENCH_RETURN_HORIZON_S=600"
DROP="BENCH_RETAIN_OWN_EVICTIONS=0 BENCH_GLOBAL_FIRST=1 BENCH_RETURN_HORIZON_S=1"
W2="BENCH_BURST_CONCURRENCY=6 BENCH_BURST_OUTPUT_TOKENS=128"
W3="BENCH_BURST_CONCURRENCY=8 BENCH_BURST_OUTPUT_TOKENS=256"
BIG="BENCH_WARM_REQUESTS=12"

# 1. Fixed-split sweep (Llama's share of 4 GiB). Fixed-split runs vary by <1%,
#    so one run each.
for f in 0.5625 0.625 0.75; do
  $D baseline sweep-w1-static-$f BENCH_STATIC_LLAMA_FRACTION=$f
  $D baseline sweep-w2-static-$f $W2 BENCH_STATIC_LLAMA_FRACTION=$f
  $D baseline sweep-w3-static-$f $W3 BENCH_STATIC_LLAMA_FRACTION=$f
done

# 2. Big Qwen cache, medium burst.
for f in 0.25 0.5 0.75; do
  $D baseline big-static-$f $W2 $BIG BENCH_STATIC_LLAMA_FRACTION=$f
done
for t in 1 2 3; do
  $D joint big-drop-t$t $W2 $BIG $DROP
  $D joint big-save-t$t $W2 $BIG $SAVE BENCH_LEND_GAIN_FACTOR=4
done
$D joint big-decline-t1 $W2 $BIG $SAVE BENCH_LEND_GAIN_FACTOR=1
echo FAIR_DONE
