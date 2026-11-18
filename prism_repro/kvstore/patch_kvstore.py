#!/usr/bin/env python3
"""Add Mooncake-backed KV retention (kv_store.py) to the authors' Prism fork.

Run after ../ref/patch_prism.py. Idempotent. Nothing changes unless PRISM_KV_STORE is
set to local or mooncake at server start (see kv_store.py).

  1. installs kv_store.py as sglang/srt/mem_cache/kv_store.py
  2. scheduler.update_memory_pool (every activation): bind retention to the new
     KV pool and radix tree; the tree's evict() then saves leaves before freeing
  3. scheduler.handle_deactivate_request: save the radix tree before the KV pool
     is released
  4. scheduler.get_new_batch_prefill: restore missing prefixes of waiting requests
     from the store before calc_priority matches prefixes
  5. simple_global.py: idle-eviction threshold from PRISM_IDLE_S (default 50 s)

Usage: patch_kvstore.py PRISM_RESEARCH_DIR
"""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "python/sglang/srt"
here = Path(__file__).resolve().parent
shutil.copy(here / "kv_store.py", root / "mem_cache/kv_store.py")
print("installed mem_cache/kv_store.py")

f = root / "managers/scheduler.py"
s = f.read_text()
edits = [
    ("attach",
     "        self.policy = SchedulePolicy(self.schedule_policy, self.tree_cache)\n\n    def get_memory_usage(self):",
     "        self.policy = SchedulePolicy(self.schedule_policy, self.tree_cache)\n"
     "        from sglang.srt.mem_cache import kv_store as _kv_store  # PRISM_KV_STORE\n"
     "        self.kv_retention = _kv_store.attach(self.model_name, self.token_to_kv_pool, self.tree_cache)\n"
     "\n    def get_memory_usage(self):"),
    ("save on deactivate",
     "        )\n\n        self.tp_worker.deactivate_model_runner()\n",
     "        )\n\n"
     "        if getattr(self, \"kv_retention\", None) is not None:  # PRISM_KV_STORE\n"
     "            self.kv_retention.on_deactivate()\n"
     "            self.kv_retention = None\n"
     "        self.tp_worker.deactivate_model_runner()\n"),
    ("restore before match",
     "        prefix_computed = self.policy.calc_priority(self.waiting_queue)\n",
     "        if getattr(self, \"kv_retention\", None) is not None:  # PRISM_KV_STORE\n"
     "            self.kv_retention.restore_waiting(self.waiting_queue)\n"
     "        prefix_computed = self.policy.calc_priority(self.waiting_queue)\n"),
]
if "PRISM_KV_STORE" not in s:
    for name, old, new in edits:
        assert s.count(old) == 1, f"scheduler.py: anchor for '{name}' found {s.count(old)} times"
        s = s.replace(old, new)
    f.write_text(s)
    print("patched scheduler.py (attach, save on deactivate, restore before match)")
else:
    assert s.count("PRISM_KV_STORE") == 3, "scheduler.py partially patched"
    print("scheduler.py already patched")

# 5. Experiment knob, not a policy change: Prism's idle-eviction threshold (hardcoded
#    50 s) can be set with PRISM_IDLE_S, to evaluate the store when models are evicted
#    more often. Unset = the authors' 50 s.
f = root.parent / "multi_model/scheduling/policy/simple_global.py"
s = f.read_text()
if "PRISM_IDLE_S" not in s:
    old = "self.MODEL_IDLE_THRESHOLD = 50  # seconds"
    assert s.count(old) == 1
    s = s.replace(old, 'self.MODEL_IDLE_THRESHOLD = float(__import__("os").environ.get("PRISM_IDLE_S", "50"))  # seconds')
    f.write_text(s)
    print("patched simple_global.py (PRISM_IDLE_S)")
