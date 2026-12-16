#!/bin/bash
# Build the multi-turn workload on the GPU box (after setup_box.sh).
#   bash workload_box.sh REF_DIR    -> REF_DIR/prompts.json
set -eux
REF=$(readlink -f "$1")
source "$HOME/prism-exp/exp/scripts/env.sh"
source "$HOME/prism-exp/prism-venv/bin/activate"
D=$HOME/datasets/sharegpt; mkdir -p "$D"
python3 - "$D" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split.json",
                      repo_type="dataset", local_dir=sys.argv[1]))
PY
TOK=$(python3 -c 'from huggingface_hub import snapshot_download as s; print(s("Qwen/Qwen2.5-1.5B-Instruct", allow_patterns=["*.json","*.txt"]))')
python3 "$REF/make_workload.py" "$REF/prism_trace.json" "$D/ShareGPT_V3_unfiltered_cleaned_split.json" "$TOK" "$REF/prompts.json"
echo WORKLOAD_DONE
