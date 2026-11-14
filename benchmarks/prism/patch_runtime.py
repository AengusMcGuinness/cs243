"""Apply a narrow, recorded token-output instrumentation patch to pinned Prism."""

import argparse
import hashlib
import json
from pathlib import Path


def patch(prism_root):
    path = Path(prism_root) / "python/sglang/srt/managers/scheduler.py"
    original = path.read_text()
    marker = '                        "completion_tokens": len(req.output_ids),\n'
    insertion = '                        "benchmark_output_ids": list(req.output_ids),\n'
    if insertion in original:
        return {"path": str(path), "status": "already_applied",
                "sha256": hashlib.sha256(original.encode()).hexdigest()}
    if original.count(marker) != 1:
        raise ValueError("Pinned scheduler instrumentation target changed")
    updated = original.replace(marker, marker + insertion)
    compile(updated, str(path), "exec")
    path.write_text(updated)
    return {"path": str(path), "status": "applied",
            "before_sha256": hashlib.sha256(original.encode()).hexdigest(),
            "sha256": hashlib.sha256(updated.encode()).hexdigest(),
            "description": "Export cumulative generated token IDs; scheduling and sampling are unchanged"}


def patch_observability(prism_root):
    """Apply recorded queue/counter hooks and explicit paper parameter overrides."""
    root = Path(prism_root) / "python/sglang"
    changes = [
        ("multi_model/scheduling/controller_global.py", "        SCHEDULE_INTERVAL = 5\n",
         '        SCHEDULE_INTERVAL = float(os.environ.get("PRISM_CONTROLLER_INTERVAL_SECONDS", "5"))\n'),
        ("multi_model/scheduling/controller_global.py", "                time.sleep(5)\n",
         "                time.sleep(SCHEDULE_INTERVAL)\n"),
        ("multi_model/scheduling/gpu/gpu_scheduler.py",
         '# Assume default instance is 0\n                        self._model_states[model_name] = "activating"',
         '# Fixed engines have completed initialization before scheduler construction.\n'
         '                        self._model_states[model_name] = "activated"'),
        ("srt/managers/scheduler.py", "        return tokenized_obj\n",
         "        tokenized_obj.is_warmup = obj.is_warmup\n"
         "        return tokenized_obj\n"),
        ("srt/managers/scheduler.py", "        req.tokenizer = self.tokenizer\n",
         "        req.tokenizer = self.tokenizer\n"
         "        req.is_warmup = getattr(recv_req, 'is_warmup', False)\n"),
        ("multi_model/multi_model_server.py", "            init_placements[gpu_id],\n",
         # Non-worker-pool engines derive residency from engine_info_dict;
         # only the worker-pool scheduler consumes this extra placement list.
         "            init_placements[gpu_id] if init_placements is not None else [],\n"),
        ("multi_model/request_handler.py", "                self.send_to_controller.send_pyobj(recv_obj)\n",
         "                if self.send_to_controller is not None:\n"
         "                    self.send_to_controller.send_pyobj(recv_obj)\n"),
        ("multi_model/request_handler_worker_pool.py", "                self.send_to_controller.send_pyobj(recv_obj)\n",
         "                if self.send_to_controller is not None:\n"
         "                    self.send_to_controller.send_pyobj(recv_obj)\n"),
        ("srt/managers/scheduler.py", "            recv_other_requests = self.recv_other_requests()\n",
         "            from benchmarks.prism.instrumentation import engine_sample\n"
         "            if self._activated:\n"
         "                engine_sample(self)\n"
         "            recv_other_requests = self.recv_other_requests()\n"),
        ("multi_model/scheduling/gpu/gpu_scheduler.py", "                # Pop requests from priority queue with admission control\n",
         "                from benchmarks.prism.instrumentation import gpu_sample\n"
         "                gpu_sample(self, available_kv_cache_memory, model_backend_queue_lens)\n\n"
         "                # Pop requests from priority queue with admission control\n"),
        ("multi_model/scheduling/gpu/gpu_scheduler.py", "                self.queue.add_requests(reqs)\n",
         "                self.queue.add_requests(reqs)\n"
         "                if reqs:\n"
         "                    from benchmarks.prism.instrumentation import emit\n"
         "                    emit('gpu_arrival', gpu=self.gpu_id, request_ids=[r.rid for r in reqs],\n"
         "                         available_kv_bytes=self.resource_manager.get_available_kv_cache_memory())\n"),
        ("multi_model/scheduling/policy/simple_global.py", "import logging\n",
         "import logging\nimport os  # benchmark parameter overrides\n"),
        ("multi_model/scheduling/policy/simple_global.py", "self.MODEL_IDLE_THRESHOLD = 50  # seconds",
         'self.MODEL_IDLE_THRESHOLD = float(os.environ.get("PRISM_IDLE_THRESHOLD_SECONDS", "45"))  # seconds'),
        ("multi_model/scheduling/policy/simple_global.py", "window_size_seconds=30",
         'window_size_seconds=float(os.environ.get("PRISM_HISTORY_WINDOW_SECONDS", "60"))'),
    ]
    records = []
    for relative, old, new in changes:
        path = root / relative
        source = path.read_text()
        if new in source:
            continue
        if old not in source:
            raise ValueError(f"Instrumentation target changed: {relative}: {old}")
        updated = source.replace(old, new)
        compile(updated, str(path), "exec")
        path.write_text(updated)
        records.append({"path": relative, "before_sha256": hashlib.sha256(source.encode()).hexdigest(),
                        "sha256": hashlib.sha256(updated.encode()).hexdigest()})
    pool = root / "srt/mem_cache/memory_pool.py"
    source = pool.read_text()
    marker = "# CS243 token allocation telemetry\n"
    if marker not in source:
        updated = source + ("\n\n" + marker + "from benchmarks.prism.instrumentation import install_pool_counters\n"
                            "install_pool_counters(MHATokenToKVPool)\n")
        compile(updated, str(pool), "exec")
        pool.write_text(updated)
        records.append({"path": str(pool), "before_sha256": hashlib.sha256(source.encode()).hexdigest(),
                        "sha256": hashlib.sha256(updated.encode()).hexdigest()})
    return records


def patch_paper_adapters(prism_root):
    """Install opt-in adapters without changing the pinned submodule commit.

    Patch only a disposable deployment checkout. Return content hashes so each
    measured run identifies the actual source, not just its upstream ancestor.
    """
    root = Path(prism_root) / "python/sglang"
    additions = {
        "srt/mem_cache/memory_pool.py":
            "from benchmarks.prism.native_memory import install_pool\ninstall_pool(MHATokenToKVPool)\n",
        "multi_model/scheduling/gpu/request_queue.py":
            "from benchmarks.prism.native_policy import install_queue\ninstall_queue(RequestQueue)\n",
        "multi_model/scheduling/gpu/resource_manager.py":
            "from benchmarks.prism.native_memory import install_resource_manager\ninstall_resource_manager(ResourceManager)\n",
        "srt/managers/scheduler.py":
            "from benchmarks.prism.native_policy import install_engine\ninstall_engine(Scheduler)\n",
        "srt/model_executor/model_runner.py":
            "from benchmarks.prism.native_memory import install_model_runner\ninstall_model_runner(BaseModelRunner)\n",
        "multi_model/request_handler_worker_pool.py":
            "from benchmarks.prism.native_policy import install_handler\ninstall_handler(RequestHandlerWorkerPool, ReqState)\n",
        "multi_model/request_handler.py":
            "from benchmarks.prism.native_cancel import install_handler\ninstall_handler(RequestHandler)\n",
        "multi_model/scheduling/policy/simple_global.py":
            "from benchmarks.prism.native_policy import specification, policy_class\n"
            "if specification():\n    SimpleGlobalPolicy = policy_class()\n",
    }
    records = []
    for relative, addition in additions.items():
        path = root / relative
        source = path.read_text()
        marker = "# CS243 opt-in paper-v3 adapters\n"
        # Upgrade checkouts patched before the pinned base-class name was corrected.
        if relative == "srt/model_executor/model_runner.py":
            source = source.replace("install_model_runner(ModelRunner)",
                                    "install_model_runner(BaseModelRunner)")
            path.write_text(source)
        if marker not in source:
            updated = source + "\n\n" + marker + addition
            compile(updated, str(path), "exec")
            path.write_text(updated)
        records.append({"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    path = root / "srt/managers/tp_worker.py"
    old = "    def deactivate_model_runner(self):\n        self.model_runner.deactivate()\n"
    new = ("    def deactivate_model_runner(self):\n"
           "        pool = getattr(self.model_runner, 'token_to_kv_pool', None)\n"
           "        self.model_runner.deactivate()\n"
           "        from benchmarks.prism.native_memory import after_deactivate\n"
           "        after_deactivate(pool)\n")
    source = path.read_text()
    source = source.replace("        pool = self.model_runner.token_to_kv_pool\n",
                            "        pool = getattr(self.model_runner, 'token_to_kv_pool', None)\n")
    path.write_text(source)
    if new not in source:
        if source.count(old) != 1:
            raise ValueError("Pinned deactivation hook changed")
        path.write_text(source.replace(old, new))
    records.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    path = root / "srt/model_executor/worker_pool_model_runner.py"
    source = path.read_text()
    old = "        virtual_page_size = 2 * 1024 * 1024 # 2MB"
    new = ("        from benchmarks.prism.native_memory import logical_page_bytes\n"
           "        virtual_page_size = logical_page_bytes()")
    if new not in source:
        if source.count(old) != 1:
            raise ValueError("Pinned virtual memory alignment target changed")
        path.write_text(source.replace(old, new))
    records.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prism_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(patch(args.prism_root), indent=2))


if __name__ == "__main__":
    main()
