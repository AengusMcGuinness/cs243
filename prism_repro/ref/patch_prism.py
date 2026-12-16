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

# 4. trace.py: replace the e2e path's "Hello Hello ..." prompts with PRISM_PROMPTS
#    (make_workload.py: "{trace index}:{replica}" -> {prompt, prompt_len}) when set.
f = root / "benchmark/multi-model/trace.py"
s = f.read_text()
if "PRISM_PROMPTS" not in s:
    start = s.index("def generate_e2e_benchmark_reqs(self, config, num_models=8")
    end = s.index("\n    def ", start + 10) if "\n    def " in s[start + 10:] else len(s)
    body = s[start:end]
    body = body.replace(
        "        selected_requests = []\n        for req in self.requests:\n",
        '        _wl = json.load(open(os.environ["PRISM_PROMPTS"])) if os.environ.get("PRISM_PROMPTS") else None\n'
        "        selected_requests = []\n        for _j, req in enumerate(self.requests):\n", 1)
    body = body.replace(
        "prompt=req.prompt,\n                            prompt_len=req.prompt_len,",
        'prompt=(_wl[f"{_j}:{i}"]["prompt"] if _wl else req.prompt),\n'
        '                            prompt_len=(_wl[f"{_j}:{i}"]["prompt_len"] if _wl else req.prompt_len),', 1)
    assert body.count("PRISM_PROMPTS") == 2 and body.count("_wl[") == 2, "trace.py patch did not apply"
    s = s[:start] + body + s[end:]
    f.write_text(s)
    print("patched", f.name, "(prompts)")

# 5. benchmark.py: also save each request's id, the server's prompt token count and how
#    many prompt tokens were served from the prefix cache.
f = root / "benchmark/multi-model/benchmark.py"
s = f.read_text()
if "cached_tokens" not in s:
    s = s.replace('    prompt_len: int = 0\n    error: str = ""\n',
                  '    prompt_len: int = 0\n    error: str = ""\n    req_id: str = ""\n'
                  '    cached_tokens: int = -1\n    prompt_tokens: int = -1\n', 1)
    s = s.replace("        output = RequestFuncOutput()\n        output.prompt_len = req.prompt_len\n",
                  "        output = RequestFuncOutput()\n        output.prompt_len = req.prompt_len\n"
                  "        output.req_id = req.req_id\n", 1)
    s = s.replace("                            output.decode_timestamps = decode_timestamps\n",
                  "                            output.decode_timestamps = decode_timestamps\n"
                  '                            output.cached_tokens = data["meta_info"].get("cached_tokens", -1)\n'
                  '                            output.prompt_tokens = data["meta_info"].get("prompt_tokens", -1)\n', 1)
    s = s.replace('            "model": req_output.model,\n        }\n',
                  '            "model": req_output.model,\n            "req_id": req_output.req_id,\n'
                  '            "cached_tokens": req_output.cached_tokens,\n'
                  '            "prompt_tokens": req_output.prompt_tokens,\n        }\n', 1)
    for piece in ("cached_tokens: int = -1", "output.req_id = req.req_id",
                  "output.cached_tokens = data", '"cached_tokens": req_output.cached_tokens'):
        assert s.count(piece) == 1, f"benchmark.py patch did not apply: {piece}"
    f.write_text(s)
    print("patched", f.name, "(cache stats)")

# 6. benchmark.py: the e2e path writes its per-request file with its own short field
#    list; add the same fields there.
f = root / "benchmark/multi-model/benchmark.py"
s = f.read_text()
if '"cached_tokens": output.cached_tokens' not in s:
    old = ('                "model": output.model,\n'
           '                "error": output.error,\n')
    assert s.count(old) == 1, "benchmark.py e2e saver not found"
    s = s.replace(old, old + '                "req_id": output.req_id,\n'
                             '                "prompt_len": output.prompt_len,\n'
                             '                "prompt_tokens": output.prompt_tokens,\n'
                             '                "cached_tokens": output.cached_tokens,\n')
    f.write_text(s)
    print("patched", f.name, "(e2e saver)")
