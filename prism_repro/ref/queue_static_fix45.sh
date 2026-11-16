#!/usr/bin/env bash
# Re-run the static (S-Partition) runs whose server died. Cause: with 8/9 GiB of static
# KV per GPU, GPU 0 had ~190 MiB free and a large prefill batch needed 278 MiB of
# activations ("CUDA out of memory" in model_4); 6/7 GiB still OOMed at r12 (each 1.5B process
# holds ~2-2.7 GiB of prefill activations). The pools were only 5-10% used, so the
# budget drops to 4/5 GiB to leave headroom. Runs on GPUs 0,1 once queue_mt_rest's
# track (PID given) has finished.
#   bash queue_static_fix.sh REF_DIR WAIT_PID
set -u
REF=$(readlink -f "$1"); R=$REF/run_ref.sh
source "$HOME/prism-exp/prism-venv/bin/activate"
C=$REF/configs_kv45
[ -s $C/static.json ] || python3 "$REF/make_configs.py" "$REF/prism_trace.json" "$C" --static-kv-gb 4,5
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$HOME/mt_results/queue.log"; }
while kill -0 "$2" 2>/dev/null; do sleep 60; done
log "static fix (4/5 GiB) start"
# original trace workload ("Hello" prompts, no prefix caching), as in the reproduction
for rep in 8 12 16; do log "$(OUT=$HOME/ref_fix bash "$R" static static-kv45-r$rep 0,1 $C/static.json $rep)"; done
for s in 1 2; do log "$(OUT=$HOME/ref_fix SEED=$s bash "$R" static static-kv45-r8-seed$s 0,1 $C/static.json 8)"; done
# multi-turn workload, prefix caching on
for rep in 8 12 16; do log "$(OUT=$HOME/mt_results PRISM_PROMPTS=$REF/prompts.json RADIX=1 bash "$R" static static-kv45-r$rep 0,1 $C/static.json $rep)"; done
log "STATIC_FIX_DONE"
