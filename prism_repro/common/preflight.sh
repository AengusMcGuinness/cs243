#!/usr/bin/env bash
# Preflight checks for queue scripts.  Source this, then call preflight_check.
# Aborts the whole queue with a clear message if anything is missing.
#
# Usage:
#   source preflight.sh
#   preflight_check "$R" "$C/prism.json" "$W/prompts_s0.json" "$W/prompts_s1.json" \
#                   "$PRISM_SLO_BASE" "$PRISM_REPO/benchmark/multi-model/real_trace.pkl"

preflight_check() {
  local fail=0
  echo "=== Preflight check ==="

  # Stale STOP_QUEUE from a previous session would skip every run
  if [ -f "$HOME/STOP_QUEUE" ]; then
    echo "  STALE  ~/STOP_QUEUE exists — remove it or runs will be skipped"
    fail=1
  fi

  for path in "$@"; do
    if [ -f "$path" ]; then
      echo "  OK  $path"
    else
      echo "  MISSING  $path"
      fail=1
    fi
  done

  # Check guard.sh (required by run_ref.sh and run_pd.sh)
  local guard
  for d in "$(dirname "$0")/../common" "$(dirname "$0")/../../common" "$(dirname "${BASH_SOURCE[0]}")"; do
    if [ -f "$d/guard.sh" ]; then
      guard="$d/guard.sh"
      break
    fi
  done
  if [ -n "${guard:-}" ]; then
    echo "  OK  $guard (guard.sh)"
  else
    echo "  MISSING  guard.sh (not found near script)"
    fail=1
  fi

  # Check env.sh
  local envsh="$HOME/prism-exp/exp/scripts/env.sh"
  if [ -f "$envsh" ]; then
    echo "  OK  $envsh"
  else
    echo "  MISSING  $envsh"
    fail=1
  fi

  # Check PRISM_REPO resolves and has benchmark
  source "$envsh" 2>/dev/null || true
  local trace="${PRISM_REPO:-}/benchmark/multi-model/real_trace.pkl"
  if [ -f "$trace" ]; then
    echo "  OK  $trace (real_trace.pkl)"
  else
    echo "  MISSING  $trace (real_trace.pkl)"
    fail=1
  fi

  # Check model weights exist
  local weight_count
  weight_count=$(find ~/.cache/huggingface/hub -name '*.safetensors' 2>/dev/null | wc -l)
  if [ "$weight_count" -gt 0 ]; then
    echo "  OK  $weight_count safetensors files in HF cache"
  else
    echo "  MISSING  no safetensors in ~/.cache/huggingface/hub"
    fail=1
  fi

  echo "=== End preflight ==="
  if [ $fail -ne 0 ]; then
    echo "FATAL: preflight failed — fix missing files before running the queue"
    exit 1
  fi
}
