#!/usr/bin/env bash
# Prism Sec. 7.2 on one GPU of the scaled setup (run one copy per L4).
# Usage: bash prism_repro/queue_prism.sh "l0 q1 l2" BASE_JSON TRACE_DIR [TAG]
#  1. Rate sweep: Arena trace at 1-5x load; static / kvcached / prism / prism-arb.
#  2. SLO-scale sweep: prism again at 3x load with TTFT SLO scales 2, 3, 8, 10
#     (prism's admission order depends on the SLO; the baselines don't, so their
#     attainment at other scales is computed from the rate-sweep runs).
# SLOs as in Prism: scale x each model's solo P95 (TTFT scale 5, TPOT scale 2 by default).
set -u
models=${1:?model keys on this GPU}
base=${2:?slo base json}
traces=${3:?trace dir}
tag=${4:-p}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
W=/home/ubuntu/weights
PR_MODELS=""
for m in $models; do
  case $m in l*) PR_MODELS+="$m=$W/Llama-3.2-3B-Instruct " ;; q*) PR_MODELS+="$m=$W/Qwen2.5-3B-Instruct " ;; esac
done
export PR_MODELS
slo() {  # ttft_scale tpot_scale -> JSON of per-model SLOs
  python3 -c "
import json, sys
b = json.load(open('$base')); t, p = float(sys.argv[1]), float(sys.argv[2])
print(json.dumps({m: {'ttft_slo_s': t * v['ttft_p95_s'], 'tpot_slo_s': p * v['tpot_p95_s']} for m, v in b.items()}))" "$1" "$2"
}
run() {  # mode name trace
  bash ~/stop_all.sh > /dev/null
  bash "$here/run_trace.sh" "$1" "$2" "$3" | tail -1
}
export PR_SLO=$(slo 5 2)
for x in 1 2 3 4 5; do
  for mode in static kvcached prism prism-arb; do
    run $mode "$tag-$mode-x$x" "$traces/arena_x$x.jsonl"
  done
done
for s in 2 3 8 10; do
  PR_SLO=$(slo $s 2) run prism "$tag-prism-x3-slo$s" "$traces/arena_x3.jsonl"
done
echo PRISM_QUEUE_DONE
