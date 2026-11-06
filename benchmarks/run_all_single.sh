#!/usr/bin/env bash
# Runs every single-model configuration in sequence on the GPU host.
set -uo pipefail
for scenario in default pressure; do
  for model in llama qwen; do
    for mode in baseline kvcached mooncake; do
      if [[ ${SKIP_COMPLETED_MOONCAKE_LLAMA:-0} == 1 && $scenario == default && $model == llama && $mode == mooncake ]]; then
        echo "=== skipping completed $scenario $mode $model"
        continue
      fi
      echo "=== $scenario $mode $model $(date -u +%T)"
      bash /home/ubuntu/run_one_remote.sh "$mode" "$model" "$scenario" 2>&1 | tail -30
      echo "=== exit status ${PIPESTATUS[0]}"
    done
  done
done
echo ALL_DONE
