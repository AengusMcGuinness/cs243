#!/bin/bash
# Long-context workloads for queue_longctx.sh: four independent prompt assignments
# (seeds 0-3) over the Prism trace. Needs ../ref/workload_box.sh first (ShareGPT download).
#   bash longctx_box.sh KVSTORE_DIR   -> KVSTORE_DIR/workloads/prompts_s{0..3}.json
set -eu
KV=$(readlink -f "$1")
REF=$KV/../ref
source "$HOME/prism-exp/prism-venv/bin/activate"
mkdir -p "$KV/workloads"
TOK=$(python3 -c 'from huggingface_hub import snapshot_download as s; print(s("Qwen/Qwen2.5-1.5B-Instruct", allow_patterns=["*.json","*.txt"]))')
SG=$HOME/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json
for seed in 0 1 2 3; do
  python3 "$KV/make_longctx_workload.py" "$REF/prism_trace.json" "$SG" "$TOK" "$KV/workloads/prompts_s$seed.json" \
    --seed "$seed" > "$KV/workloads/make_s$seed.log" 2>&1 &
done
wait
for seed in 0 1 2 3; do tail -1 "$KV/workloads/make_s$seed.log"; test -s "$KV/workloads/prompts_s$seed.json"; done
echo LONGCTX_WORKLOADS_DONE
