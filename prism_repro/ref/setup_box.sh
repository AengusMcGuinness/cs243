#!/bin/bash
# Set up the authors' Prism stack on a fresh GPU box (Ubuntu DLAMI, run as ubuntu).
#   bash setup_box.sh REF_DIR      (REF_DIR = this directory, copied to the box)
# Uses meojun/Prism's pinned bootstrap (reviewed at 46e1de5): prism-research @ 595ec1f
# (the authors' SGLang fork) + kvcached prism/shm @ d78649d, torch 2.4 / cu121.
set -eux
REF=$(readlink -f "$1")
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q redis-server >/dev/null
cd ~
[ -d prism-exp ] || git clone -q https://github.com/meojun/Prism prism-exp
cd prism-exp && git checkout -q 46e1de500b0df7caf4f57932eddc046a47e64bd7
export PATH=$HOME/.local/bin:$PATH
SKIP_MODELS=1 SKIP_KVCACHED_MAIN=1 ROOT=$HOME/prism-exp bash ./bootstrap.sh
# The bootstrap's env.sh hardcodes /workspace paths.
sed -i 's#^export PRISM_ROOT=/workspace/prism-exp#export PRISM_ROOT=${PRISM_ROOT:-$HOME/prism-exp}#; s#^export HF_HOME=/workspace/.hf_home#export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}#; s#DATASETS:-/workspace/datasets#DATASETS:-$HOME/datasets#' exp/scripts/env.sh
grep -q PRISM_VMEM_GB exp/scripts/env.sh || echo 'export PRISM_VMEM_GB=${PRISM_VMEM_GB:-8}  # per-worker virtual reservation (authors: 25 GB, for 80 GB GPUs)' >> exp/scripts/env.sh
source prism-venv/bin/activate
python3 "$REF/patch_prism.py" prism-research
python3 -I "$REF/read_trace.py" prism-research/benchmark/multi-model/real_trace.pkl "$REF/prism_trace.json"
python3 "$REF/make_configs.py" "$REF/prism_trace.json" "$REF/configs"
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]:
    print(m, snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
PY
echo SETUP_BOX_DONE
