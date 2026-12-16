#!/usr/bin/env bash
# Alternating bursts: Llama is busy while Qwen trickles, then the reverse, twice.
# Compares fixed splits (Llama's share of the 4 GiB pool) with elastic lending.
# Run on the server: bash benchmarks/queue_alternating.sh
D="bash /home/ubuntu/cs243/benchmarks/diagnose_case.sh"
ALT="BENCH_WORKLOAD=alternating BENCH_BURST_CONCURRENCY=6 BENCH_BURST_OUTPUT_TOKENS=128"
DROP="BENCH_RETAIN_OWN_EVICTIONS=0 BENCH_GLOBAL_FIRST=1 BENCH_RETURN_HORIZON_S=1"
# Interleaved so an early stop still leaves a fair comparison.
$D baseline alt-static-0.5 $ALT BENCH_STATIC_LLAMA_FRACTION=0.5
$D joint alt-lend-t1 $ALT $DROP
$D baseline alt-static-0.625 $ALT BENCH_STATIC_LLAMA_FRACTION=0.625
$D joint alt-lend-t2 $ALT $DROP
$D baseline alt-static-0.75 $ALT BENCH_STATIC_LLAMA_FRACTION=0.75
$D baseline alt-static-0.375 $ALT BENCH_STATIC_LLAMA_FRACTION=0.375
$D joint alt-lend-t3 $ALT $DROP
echo ALT_DONE
