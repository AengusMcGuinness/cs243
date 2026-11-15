#!/usr/bin/env python3
"""Minimal, idempotent patches to the authors' Prism code (prism-research @ 595ec1f)
so it runs at L4 scale. Nothing here changes Prism's policies.

1. worker_pool_model_runner.py: the per-worker virtual reservation is hardcoded to
   25 GB (sized for 80 GB GPUs; an L4 has 23 GB). Read it from PRISM_VMEM_GB.
2. benchmark/multi-model/trace.py: the per-model SLO baselines are the authors' H100
   numbers, hardcoded. Prism's GPU scheduler orders requests by these deadlines, so
   they must be re-measured on our hardware. Read them from PRISM_SLO_BASE (JSON:
   {"model_k": {"ttft_s": .., "tpot_ms": ..}}) when set; otherwise keep the originals.

Usage: patch_prism.py PRISM_RESEARCH_DIR
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])

f = root / "python/sglang/srt/model_executor/worker_pool_model_runner.py"
s = f.read_text()
if "PRISM_VMEM_GB" not in s:
    s = s.replace("self.virtual_memory_size_gb = 25  # TODO: configurable",
                  'self.virtual_memory_size_gb = int(os.environ.get("PRISM_VMEM_GB", "25"))')
    if not re.search(r"^import os$", s, re.M):
        s = "import os\n" + s
    f.write_text(s)
    print("patched", f.name)

# 3. kvcached shared-memory segments are named ipc_{logical gpu}_{model|worker}_{user},
#    so two servers on different physical GPUs (CUDA_VISIBLE_DEVICES) collide. Append
#    PRISM_IPC_SUFFIX to the user part. Default "" keeps the original names.
for rel in ("python/sglang/multi_model/scheduling/gpu/resource_manager.py",
            "python/sglang/srt/model_executor/single_model_runner.py",
            "python/sglang/srt/model_executor/worker_pool_model_runner.py"):
    f = root / rel
    s = f.read_text()
    if "PRISM_IPC_SUFFIX" not in s:
        s = s.replace("getpass.getuser()",
                      "(getpass.getuser() + os.environ.get('PRISM_IPC_SUFFIX', ''))")
        if not re.search(r"^import os$", s, re.M):
            s = "import os\n" + s
        f.write_text(s)
        print("patched", f.name)

f = root / "benchmark/multi-model/trace.py"
s = f.read_text()
marker = "        tpot_slo_scale = config.tpot_slo_scale\n        ttft_slo_scale = config.ttft_slo_scale\n"
hook = ('        if os.environ.get("PRISM_SLO_BASE"):  # L4 re-measured baselines\n'
        '            _b = json.load(open(os.environ["PRISM_SLO_BASE"]))\n'
        '            model_ttft_slo_baseline_p95 = {k: v["ttft_s"] for k, v in _b.items()}\n'
        '            model_tpot_slo_baseline_p95 = {k: v["tpot_ms"] for k, v in _b.items()}\n')
if "PRISM_SLO_BASE" not in s:
    # Patch only generate_e2e_benchmark_reqs (the 8-model Arena path).
    start = s.index("def generate_e2e_benchmark_reqs(self, config, num_models=8")
    i = s.index(marker, start)
    s = s[:i] + hook + s[i:]
    for mod in ("os", "json"):
        if not re.search(rf"^import {mod}$", s, re.M):
            s = f"import {mod}\n" + s
    f.write_text(s)
    print("patched", f.name)
