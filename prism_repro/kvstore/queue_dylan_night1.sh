#!/usr/bin/env bash
# Night 1 (Dec 7-8): Phase 3 only, no 6x, no Phase 2.
# Wrapper around queue_dylan_phase3.sh with SKIP_6X=1.
#
#   queue_dylan_night1.sh [KVD_DIR]
#     KVD_DIR: path to prism_repro/kvstore (default: script directory)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
KVD=${1:-$HERE}

export SKIP_6X=1
exec bash "$KVD/queue_dylan_phase3.sh" "$KVD"
