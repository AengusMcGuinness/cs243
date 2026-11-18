#!/bin/bash
# After ../ref/setup_box.sh: add Mooncake Store and the KV-retention hooks to Prism.
#   bash setup_kvstore.sh KVSTORE_DIR      (this directory, copied to the box)
# Mooncake: the non-CUDA wheel (TCP transport only), so it doesn't pull CUDA libraries
# that could clash with Prism's torch 2.4 / cu121.
set -eux
KV=$(readlink -f "$1")
source ~/prism-exp/prism-venv/bin/activate
export PATH=$HOME/.local/bin:$PATH
UV_HTTP_TIMEOUT=300 uv pip install -q "mooncake-transfer-engine-non-cuda==0.3.14"
python -c "from mooncake.store import MooncakeDistributedStore; print('mooncake import OK')"
command -v mooncake_master
python3 "$KV/patch_kvstore.py" ~/prism-exp/prism-research
echo SETUP_KVSTORE_DONE
