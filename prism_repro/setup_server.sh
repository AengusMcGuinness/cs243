#!/usr/bin/env bash
# One-time setup of an L4 server for the Prism reproduction (Ubuntu DL AMI, user ubuntu).
# vLLM 0.30.0 + upstream kvcached 9cad682 in ~/prism-venv; model weights in ~/weights.
# Models are ungated mirrors, so no Hugging Face login is needed here.
set -euo pipefail
venv=$HOME/prism-venv
if [[ ! -x $venv/bin/vllm ]]; then
  python3 -m venv "$venv"
  "$venv/bin/pip" install -q --upgrade pip
  "$venv/bin/pip" install -q vllm==0.30.0 aiohttp huggingface_hub numpy posix_ipc matplotlib
fi
if [[ ! -d $HOME/kvcached-upstream ]]; then
  git clone -q https://github.com/ovg-project/kvcached.git "$HOME/kvcached-upstream"
  git -C "$HOME/kvcached-upstream" checkout -q 9cad682
  "$venv/bin/pip" install -q --no-build-isolation -e "$HOME/kvcached-upstream"
fi
"$venv/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download
for repo, name in [("unsloth/Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
                   ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct")]:
    snapshot_download(repo, local_dir=f"/home/ubuntu/weights/{name}",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print("weights ready:", name, flush=True)
EOF
"$venv/bin/python" -c "import vllm, kvcached; print('vllm', vllm.__version__, 'kvcached ok')"
echo SETUP_DONE
