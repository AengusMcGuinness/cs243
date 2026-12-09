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
    # May need incremental patches on top of an already-patched file.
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

# 6-8. Activation memory: fix + valve (both off unless PRISM_ACT_MEM_FIX=1 / PRISM_VALVE=1).
#   6. installs mem_valve.py
#   7. worker_pool_model_runner.py: in worker-pool mode model_gpu_mem_usage is left at 0,
#      so an activation only waits for the reserve (other models' activation headroom) and
#      then loads its weights into memory nobody checked for (OOM in weight load or in
#      kvcached's page preallocation). With PRISM_ACT_MEM_FIX=1 it is set to the model's
#      weight bytes. While an activation waits, it posts its shortfall to the valve.
#   8. scheduler.py: resident models poll the valve and give up cached prefixes.
import re as _re
shutil.copy(here / "mem_valve.py", root / "mem_cache/mem_valve.py")
print("installed mem_cache/mem_valve.py")

f = root / "model_executor/worker_pool_model_runner.py"
s = f.read_text()
if "PRISM_ACT_MEM_FIX" not in s:
    old = "        self.cpu_model_ref = self._get_cpu_model_ref(model_name)\n"
    assert s.count(old) == 1
    s = s.replace(old, old +
        '        if os.environ.get("PRISM_ACT_MEM_FIX") == "1":  # PRISM_ACT_MEM_FIX: count the weights\n'
        '            self.model_gpu_mem_usage = sum(t.numel() * t.element_size()\n'
        '                                           for t in self.cpu_model_ref.state_dict().values()) / (1 << 30)\n')
    pat = _re.compile(r'(                    f"Waiting for enough memory to load the model[^\n]*\n                \)\n)(                time\.sleep\(0\.1\)\n)')
    s, n = pat.subn(r'\1                from sglang.srt.mem_cache import mem_valve as _mem_valve  # PRISM_VALVE\n'
                    r'                _mem_valve.request(self.gpu_id, self.model_gpu_mem_usage + self.min_reserve_mem\n'
                    r'                                   - get_available_gpu_memory(self.device, self.gpu_id))\n\2', s)
    assert n == 2, f"expected 2 activation wait loops, found {n}"
    f.write_text(s)
    print("patched worker_pool_model_runner.py (PRISM_ACT_MEM_FIX, valve request in 2 wait loops)")

f = root / "managers/scheduler.py"
s = f.read_text()
if "PRISM_VALVE" not in s:
    old = ('        """A normal blocking scheduler loop."""\n        self.last_batch = None\n\n'
           "        while True:\n            recv_other_requests = self.recv_other_requests()\n")
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        '        """A normal blocking scheduler loop."""\n        self.last_batch = None\n\n'
        "        from sglang.srt.mem_cache import mem_valve as _mem_valve  # PRISM_VALVE\n"
        "        _mem_relief = _mem_valve.Relief()\n"
        "        while True:\n"
        "            if self._activated:  # PRISM_VALVE: give up cached prefixes to a waiting activation\n"
        "                _mem_relief.poll(self)\n"
        "            recv_other_requests = self.recv_other_requests()\n")
    f.write_text(s)
    print("patched scheduler.py (valve poll in event_loop_normal)")

# 9. model_sevice.py: Prism loads weights in parallel through "broker" GPUs (each slice is
#    staged on another GPU, then copied to the target), which the paper pairs with NVLink.
#    L4s have no NVLink, and the staging needs free memory on GPUs the activation never
#    checks (an OOM on GPU 1 while loading onto GPU 0). PRISM_DIRECT_LOAD=1 copies every
#    slice straight to the target GPU.
f = root.parent / "multi_model/model_sevice.py"
s = f.read_text()
if "PRISM_DIRECT_LOAD" not in s:
    old = "    with torch.cuda.stream(stream):\n        if broker_gpu_id == target_gpu_id:\n"
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old, "    if __import__('os').environ.get('PRISM_DIRECT_LOAD') == '1':  # PRISM_DIRECT_LOAD\n"
                       "        broker_gpu_id = target_gpu_id\n" + old)
    f.write_text(s)
    print("patched model_sevice.py (PRISM_DIRECT_LOAD)")

# 10. worker_pool_model_runner.py (with PRISM_ACT_MEM_FIX=1): serialize activations per GPU
#     (mem_valve.activation_lock) and count kvcached's preallocated pages in the requirement.
f = root / "model_executor/worker_pool_model_runner.py"
s = f.read_text()
if "PRISM_ACT_LOCK" not in s:
    old = ("        tic = time.time()\n        self._set_model_params(model_name)\n\n"
           "        if self.server_args.async_loading:\n            self.activate_async()\n"
           "        else:\n            self.load_gpu_model(use_model_service=self.use_model_service)\n"
           "            self.init_token_to_kv_pool()\n            self.init_attention_backend()\n\n"
           "        self.is_active = True\n")
    assert s.count(old) == 1, s.count(old)
    new = ("        tic = time.time()\n"
           "        from sglang.srt.mem_cache import mem_valve as _mem_valve  # PRISM_ACT_LOCK\n"
           "        with _mem_valve.activation_lock(self.gpu_id):\n"
           "            self._set_model_params(model_name)\n"
           "            if self.server_args.async_loading:\n                self.activate_async()\n"
           "            else:\n                self.load_gpu_model(use_model_service=self.use_model_service)\n"
           "                self.init_token_to_kv_pool()\n                self.init_attention_backend()\n\n"
           "        self.is_active = True\n")
    s = s.replace(old, new)
    old = "                                           for t in self.cpu_model_ref.state_dict().values()) / (1 << 30)\n"
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old, old +
        "            from sglang.srt.mem_cache import mem_valve as _mem_valve  # PRISM_ACT_PREALLOC\n"
        "            self.model_gpu_mem_usage += _mem_valve.prealloc_gb(self.model_config.num_hidden_layers)\n")
    f.write_text(s)
    print("patched worker_pool_model_runner.py (activation lock, preallocated pages)")

# 11. schedule_batch.py (with PRISM_VALVE=1 or PRISM_REQUEUE=1): when a batch can't get KV slots, SGLang
#     retries for ~0.2 s and then exit(1)s the worker, which Prism never restarts (its
#     queued requests wait forever). Ask the valve for room and retry for up to
#     PRISM_VALVE_ALLOC_WAIT_S (30 s) first.
f = root / "managers/schedule_batch.py"
s = f.read_text()
if "PRISM_VALVE" not in s:
    old = ("        if out_cache_loc is None:\n            if self.tree_cache is not None:\n"
           "                self.tree_cache.evict(num_tokens, self.token_to_kv_pool.free)\n"
           "                out_cache_loc = self.token_to_kv_pool.alloc(num_tokens)\n\n"
           "            if out_cache_loc is None:\n                phase_str")
    assert s.count(old) == 1, s.count(old)
    new = ("        if out_cache_loc is None:  # PRISM_VALVE: ask other models on this GPU for room\n"
           "            from sglang.srt.mem_cache import mem_valve as _mem_valve\n"
           "            if _mem_valve.ALLOC_RETRY:\n"
           "                out_cache_loc = _mem_valve.wait_for_alloc(self.token_to_kv_pool, self.tree_cache, num_tokens)\n\n"
           + old)
    s = s.replace(old, new)
    f.write_text(s)
    print("patched schedule_batch.py (valve before exiting on KV alloc failure)")

# 12. Conductor (PRISM_CONDUCTOR=1): cache-aware latest-start ordering in the GPU
#     scheduler's request queue (kv_conductor.py). Installs kv_conductor.py, gives it the
#     model paths, and routes RequestWrapper._calculate_priority through it.
shutil.copy(here / "kv_conductor.py", root / "mem_cache/kv_conductor.py")
print("installed mem_cache/kv_conductor.py")
f = root.parent / "multi_model/scheduling/gpu/gpu_scheduler.py"
s = f.read_text()
if "PRISM_CONDUCTOR" not in s:
    old = "        self.queue = RequestQueue(model_name_to_cell_size)\n"
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old, old + "        from sglang.srt.mem_cache import kv_conductor as _kc  # PRISM_CONDUCTOR\n"
                             "        _kc.set_model_paths(self._model_name_to_paths)\n")
    f.write_text(s)
    print("patched gpu_scheduler.py (conductor model paths)")
f = root.parent / "multi_model/scheduling/gpu/request_queue.py"
s = f.read_text()
if "PRISM_CONDUCTOR" not in s:
    old = '        """Calculate request priority."""\n'
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old, old + "        from sglang.srt.mem_cache import kv_conductor as _kc  # PRISM_CONDUCTOR\n"
                             "        if _kc.ENABLED:\n            return _kc.priority(req)\n")
    f.write_text(s)
    print("patched request_queue.py (conductor priority)")

# 13. Requeue instead of exit (PRISM_VALVE=1, PRISM_VALVE_REQUEUE=1 by default): when a
#     prefill batch still can't get KV slots after a short valve wait, prepare_for_extend
#     frees its request slots and raises KVAllocFailed; get_new_batch_prefill releases
#     the prefix locks the adder took, restores the in-flight chunked request, puts the
#     requests back at the head of the waiting queue and skips prefill for COOLDOWN_S so
#     running decodes can finish and free memory.
f = root / "managers/schedule_batch.py"
s = f.read_text()
if "PRISM_VALVE_REQUEUE" not in s:
    old = ("                out_cache_loc = _mem_valve.wait_for_alloc(self.token_to_kv_pool, self.tree_cache, num_tokens)\n")
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        "                _extend = self.forward_mode is not None and self.forward_mode.is_extend()\n"
        "                out_cache_loc = _mem_valve.wait_for_alloc(self.token_to_kv_pool, self.tree_cache, num_tokens,\n"
        "                                                          _mem_valve.PREFILL_WAIT_S if _extend else None)\n"
        "                if out_cache_loc is None and _extend and _mem_valve.REQUEUE:  # PRISM_VALVE_REQUEUE\n"
        "                    raise _mem_valve.KVAllocFailed(num_tokens)\n")
    old = ("        req_pool_indices = self.alloc_req_slots(bs)\n"
           "        out_cache_loc = self.alloc_token_slots(extend_num_tokens)\n")
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        "        req_pool_indices = self.alloc_req_slots(bs)\n"
        "        try:  # PRISM_VALVE_REQUEUE: give the request slots back if the batch is handed back\n"
        "            out_cache_loc = self.alloc_token_slots(extend_num_tokens)\n"
        "        except Exception:\n"
        "            self.req_to_token_pool.free(req_pool_indices)\n"
        "            raise\n")
    f.write_text(s)
    print("patched schedule_batch.py (requeue on prefill KV alloc failure)")
f = root / "managers/scheduler.py"
s = f.read_text()
if "PRISM_VALVE_REQUEUE" not in s:
    old = ("    def get_new_batch_prefill(self) -> Optional[ScheduleBatch]:\n"
           "        # Handle the cases where prefill is not allowed\n")
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        "    def get_new_batch_prefill(self) -> Optional[ScheduleBatch]:\n"
        "        if getattr(self, '_prism_prefill_cooldown', 0.0) > time.time():  # PRISM_VALVE_REQUEUE\n"
        "            return None\n"
        "        _orig_inflight = self.current_inflight_req\n"
        "        # Handle the cases where prefill is not allowed\n")
    old = "        new_batch.prepare_for_extend()\n\n        # Mixed-style chunked prefill\n"
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        "        from sglang.srt.mem_cache import mem_valve as _mem_valve\n"
        "        try:\n"
        "            new_batch.prepare_for_extend()\n"
        "        except _mem_valve.KVAllocFailed:  # PRISM_VALVE_REQUEUE: hand the batch back\n"
        "            if self.current_inflight_req is not None:\n"
        "                self.current_inflight_req.is_inflight_req -= 1\n"
        "            for req in can_run_list:\n"
        "                if req is not _orig_inflight:\n"
        "                    self.tree_cache.dec_lock_ref(req.last_node)\n"
        "            self.current_inflight_req = _orig_inflight\n"
        "            self.waiting_queue = [r for r in can_run_list if r is not _orig_inflight] + self.waiting_queue\n"
        "            self._prism_prefill_cooldown = time.time() + _mem_valve.COOLDOWN_S\n"
        "            _mem_valve.note_requeue(len(can_run_list))\n"
        "            return None\n"
        "\n        # Mixed-style chunked prefill\n")
    f.write_text(s)
    print("patched scheduler.py (requeue a prefill batch that can't get KV slots)")

# 14. trace.py: take output_len from the PRISM_PROMPTS workload when it sets one
#     (make_longctx_workload.py --out-min/--out-max, for short-answer workloads);
#     otherwise keep the trace's output length.
f = root.parent.parent.parent / "benchmark/multi-model/trace.py"
s = f.read_text()
if "PRISM_OUTPUT_LEN" not in s:
    old = ("                            prompt_len=(_wl[f\"{_j}:{i}\"][\"prompt_len\"] if _wl else req.prompt_len),\n"
           "                            output_len=req.output_len,\n")
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        "                            prompt_len=(_wl[f\"{_j}:{i}\"][\"prompt_len\"] if _wl else req.prompt_len),\n"
        "                            output_len=(_wl[f\"{_j}:{i}\"].get(\"output_len\", req.output_len) if _wl else req.output_len),  # PRISM_OUTPUT_LEN\n")
    f.write_text(s)
    print("patched trace.py (output_len from the workload)")

# 15. Prefill/decode disaggregation (PRISM_PD_ROLE=decode, see kv_store.py and pd_proxy.py):
#     a decode server holds requests whose KV is still arriving outside its waiting queue.
#     Put the ready ones back before get_new_batch_prefill's empty-queue check, and all of
#     them before a deactivation hands the waiting queue back to Prism.
f = root / "managers/scheduler.py"
s = f.read_text()
if "PRISM_PD_ROLE" not in s:
    old = ("    def get_new_batch_prefill(self) -> Optional[ScheduleBatch]:\n"
           "        if getattr(self, '_prism_prefill_cooldown', 0.0) > time.time():  # PRISM_VALVE_REQUEUE\n")
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        "    def get_new_batch_prefill(self) -> Optional[ScheduleBatch]:\n"
        "        if getattr(self, \"kv_retention\", None) is not None:  # PRISM_PD_ROLE\n"
        "            self.kv_retention.pd_release(self.waiting_queue)\n"
        "        if getattr(self, '_prism_prefill_cooldown', 0.0) > time.time():  # PRISM_VALVE_REQUEUE\n")
    old = ("        start_time = time.perf_counter()\n"
           "        logger.info(\n"
           "            f\"In handle deactivate request, waiting queue size:")
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        "        if getattr(self, \"kv_retention\", None) is not None:  # PRISM_PD_ROLE: held requests first\n"
        "            self.kv_retention.pd_release(self.waiting_queue, all_held=True)\n" + old)
    f.write_text(s)
    print("patched scheduler.py (decode role: release held requests)")

# 16. trace.py: replay a synthetic request list instead of the trace when PRISM_ARRIVALS
#     is set (make_burst_workload.py: models that share a GPU take turns bursting).
f = root.parent.parent.parent / "benchmark/multi-model/trace.py"
s = f.read_text()
if "PRISM_ARRIVALS" not in s:
    old = ('        _wl = json.load(open(os.environ["PRISM_PROMPTS"])) if os.environ.get("PRISM_PROMPTS") else None\n')
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old,
        '        if os.environ.get("PRISM_ARRIVALS"):  # PRISM_ARRIVALS: a synthetic request list replaces the trace\n'
        '            _arr = sorted(json.load(open(os.environ["PRISM_ARRIVALS"])), key=lambda r: r["arrival"])\n'
        '            return [Request(req_id=str(req_count + _k), prompt=_r["prompt"], prompt_len=_r["prompt_len"],\n'
        '                            output_len=_r["output_len"], arrival_time=_r["arrival"], model=_r["model"],\n'
        '                            slo=model_ttft_slo[_r["model"]], slo_ttft=model_ttft_slo[_r["model"]],\n'
        '                            slo_tpot=model_tpot_slo[_r["model"]]) for _k, _r in enumerate(_arr)]\n'
        + old)
    f.write_text(s)
    print("patched trace.py (PRISM_ARRIVALS replays a synthetic request list)")

# 17. Install step_logger.py and tpot_cap.py
shutil.copy(here / "step_logger.py", root / "mem_cache/step_logger.py")
shutil.copy(here / "tpot_cap.py", root / "mem_cache/tpot_cap.py")
print("installed mem_cache/step_logger.py, mem_cache/tpot_cap.py")

# 18. Step instrumentation (PRISM_STEP_LOG=1) and TPOT cap (PRISM_TPOT_CAP=1).
#     Initialize _step_logger and _tpot_ctrl in Scheduler.__init__ (None when off)
#     so every code path that runs steps can log. On activation, create or rebind.
f = root / "managers/scheduler.py"
s = f.read_text()
if "PRISM_STEP_LOG" not in s:
    # 18a. In __init__, after the tput thread start, initialize to None.
    old_init = ("        self.tput_update_thread = threading.Thread(\n"
                "            target=self._send_token_tput_updates, daemon=True\n"
                "        )\n"
                "        self.tput_update_thread.start()\n")
    assert s.count(old_init) == 1, f"scheduler.py: __init__ anchor not found ({s.count(old_init)})"
    s = s.replace(old_init, old_init +
        "\n        # PRISM_STEP_LOG / PRISM_TPOT_CAP: initialized here, created lazily on first activation\n"
        "        self._step_logger = None\n"
        "        self._tpot_ctrl = None\n")

    # 18b. On activation (update_memory_pool), create or rebind.
    old = ("        from sglang.srt.mem_cache import kv_store as _kv_store  # PRISM_KV_STORE\n"
           "        self.kv_retention = _kv_store.attach(self.model_name, self.token_to_kv_pool, self.tree_cache)\n")
    assert s.count(old) == 1, f"scheduler.py: step_logger activation anchor not found"
    s = s.replace(old, old +
        "        from sglang.srt.mem_cache import step_logger as _step_logger  # PRISM_STEP_LOG\n"
        "        if self._step_logger is None:\n"
        "            self._step_logger = _step_logger.StepLogger(self.gpu_id, self.model_name)\n"
        "        else:\n"
        "            self._step_logger.rebind(self.model_name)\n"
        "        from sglang.srt.mem_cache import tpot_cap as _tpot_cap  # PRISM_TPOT_CAP\n"
        "        if self._tpot_ctrl is None:\n"
        "            self._tpot_ctrl = _tpot_cap.DecodePressureController(self.gpu_id, self.model_name)\n"
        "        else:\n"
        "            self._tpot_ctrl.rebind(self.model_name)\n")

    # 18c. In event_loop_normal, log after each step and set step timer.
    #      Pass running_kv and batch_size to tpot_ctrl for AIMD, and kv_limit to logger.
    old = ("            if self._activated:  # PRISM_VALVE: give up cached prefixes to a waiting activation\n"
           "                _mem_relief.poll(self)\n"
           "            recv_other_requests = self.recv_other_requests()\n")
    assert s.count(old) == 1, f"scheduler.py: step timing anchor not found"
    s = s.replace(old,
        "            if self._activated:  # PRISM_VALVE: give up cached prefixes to a waiting activation\n"
        "                _mem_relief.poll(self)\n"
        "            if self._activated and self.last_batch is not None and self._step_logger is not None:  # PRISM_STEP_LOG\n"
        "                self._prism_step_ms = (time.perf_counter() - getattr(self, '_prism_step_t0', time.perf_counter())) * 1000\n"
        "                _sl_batch = self.last_batch\n"
        "                _sl_step_ms = self._prism_step_ms\n"
        "                _sl_mode = getattr(_sl_batch, 'forward_mode', None)\n"
        "                if _sl_mode is not None:\n"
        "                    _sl_type = 'decode' if _sl_mode.is_decode() else ('prefill' if _sl_mode.is_extend() else 'mixed')\n"
        "                    _sl_bs = getattr(_sl_batch, 'batch_size', lambda: 0)()\n"
        "                    _sl_kv = sum(getattr(r, 'extend_input_len', 0) + getattr(r, 'output_ids_unfinished_count', lambda: 0)() for r in getattr(_sl_batch, 'reqs', [])) if hasattr(_sl_batch, 'reqs') else 0\n"
        "                    _sl_kv_limit = None\n"
        "                    if self._tpot_ctrl is not None:\n"
        "                        self._tpot_ctrl.report_step(_sl_type, _sl_step_ms, _sl_kv, _sl_bs)\n"
        "                        _sl_mc = self._tpot_ctrl._controllers.get(self.model_name)\n"
        "                        _sl_kv_limit = _sl_mc.kv_limit if _sl_mc else None\n"
        "                    self._step_logger.log(_sl_type, _sl_step_ms, _sl_bs, _sl_kv, _sl_kv_limit)\n"
        "            self._prism_step_t0 = time.perf_counter()  # PRISM_STEP_TIMER\n"
        "            recv_other_requests = self.recv_other_requests()\n")

    f.write_text(s)
    print("patched scheduler.py (step logger + tpot_cap init, logging, timer)")

# 18b. kv_store attach in __init__ for static/elastic modes.
# The original attach (#4) only fires in update_memory_pool (Prism's activation path).
# In static/elastic mode, models are loaded at startup in __init__ and never go
# through update_memory_pool. Add a second attach point after the _step_logger/
# _tpot_ctrl init lines (which patch #18a just added). Gated on self._activated
# (True in static/elastic, False in Prism worker-pool mode — so Prism mode
# does NOT double-attach).
s = f.read_text()
init_anchor = ("        self._step_logger = None\n"
               "        self._tpot_ctrl = None\n")
init_attach = ("        self._step_logger = None\n"
               "        self._tpot_ctrl = None\n"
               "        # PRISM_KV_STORE __init__: attach for static/elastic modes (no update_memory_pool call)\n"
               "        if self._activated and hasattr(self, 'token_to_kv_pool'):\n"
               "            from sglang.srt.mem_cache import kv_store as _kv_store\n"
               "            self.kv_retention = _kv_store.attach(self.model_name, self.token_to_kv_pool, self.tree_cache)\n")
if "PRISM_KV_STORE __init__" not in s:
    assert s.count(init_anchor) == 1, f"scheduler.py: __init__ attach anchor not found ({s.count(init_anchor)})"
    s = s.replace(init_anchor, init_attach)
    f.write_text(s)
    print("patched scheduler.py __init__ (kv_store attach for static/elastic modes)")
else:
    print("scheduler.py __init__ already patched")

# 19. TPOT cap: AIMD admission check and static per-model cap in get_new_batch_prefill.
#     Instead of a GPU-wide gate, check per-model running KV against the AIMD limit
#     before admitting each request. This is checked after calc_priority picks the
#     candidates, by filtering the can_run_list. For simplicity, we gate the whole
#     prefill batch if the model is over its limit (the scheduler runs one model at a time).
f = root / "managers/scheduler.py"
s = f.read_text()
if "PRISM_TPOT_GATE" not in s:
    old = ("        if getattr(self, '_prism_prefill_cooldown', 0.0) > time.time():  # PRISM_VALVE_REQUEUE\n"
           "            return None\n")
    assert s.count(old) == 1, f"scheduler.py: tpot gate anchor not found"
    s = s.replace(old,
        "        if getattr(self, '_prism_prefill_cooldown', 0.0) > time.time():  # PRISM_VALVE_REQUEUE\n"
        "            return None\n"
        "        if self._tpot_ctrl is not None:  # PRISM_TPOT_GATE\n"
        "            from sglang.srt.mem_cache import tpot_cap as _tpot_cap\n"
        "            _tc_running_kv = sum(getattr(r, 'extend_input_len', 0) + len(getattr(r, 'output_ids', [])) for r in self.running_batch.reqs) if hasattr(self, 'running_batch') and self.running_batch is not None else 0\n"
        "            _tc_oldest_wait_s = 0.0\n"
        "            if self.waiting_queue:\n"
        "                _tc_oldest_arr = min(getattr(r, 'arrival_time', 0) or 0 for r in self.waiting_queue)\n"
        "                if _tc_oldest_arr > 0:\n"
        "                    _tc_oldest_wait_s = time.time() - _tc_oldest_arr\n"
        "            if _tpot_cap.ENABLED and not self._tpot_ctrl.should_admit(0, _tc_running_kv, oldest_wait_s=_tc_oldest_wait_s):\n"
        "                return None\n"
        "            if _tpot_cap.KV_TOKEN_CAP > 0 and _tpot_cap.check_kv_token_cap(self.model_name, _tc_running_kv):\n"
        "                return None\n")
    f.write_text(s)
    print("patched scheduler.py (TPOT cap AIMD admission in get_new_batch_prefill)")

# 20. Starve detection (PRISM_VALVE_ON_STARVE=1): when get_new_batch_prefill
#     returns None because batch_is_full (memory limit) with a non-empty waiting
#     queue, post a valve request so other models on the same GPU evict cached
#     prefixes. This handles the case where a model is starved at admission
#     (the PrefillAdder rejects it before any alloc), which the alloc-failure
#     valve (patch #11) can't see.
f = root / "managers/scheduler.py"
s = f.read_text()
if "PRISM_VALVE_STARVE" not in s:
    # Add StarveDetector to __init__
    old_init = ("        # PRISM_KV_STORE __init__: attach for static/elastic modes (no update_memory_pool call)\n")
    assert s.count(old_init) == 1, f"scheduler.py: starve init anchor not found ({s.count(old_init)})"
    s = s.replace(old_init,
        "        from sglang.srt.mem_cache import mem_valve as _starve_mv  # PRISM_VALVE_STARVE\n"
        "        self._starve_detector = _starve_mv.StarveDetector() if _starve_mv.STARVE_ENABLED else None\n"
        + old_init)

    # Hook starve into decode-reserve refusal (the first return None for memory)
    old_reserve = ("            if current_available_size < reserved_for_decode:\n"
                   "                return None\n")
    assert s.count(old_reserve) == 1, f"scheduler.py: decode-reserve anchor not found ({s.count(old_reserve)})"
    s = s.replace(old_reserve,
        "            if current_available_size < reserved_for_decode:\n"
        "                if self._starve_detector is not None:  # PRISM_VALVE_STARVE (decode-reserve)\n"
        "                    _sv_head_kv = 0\n"
        "                    if self.waiting_queue:\n"
        "                        _sv_h = self.waiting_queue[0]\n"
        "                        _sv_head_kv = getattr(_sv_h, 'origin_input_ids_unpadded_length', 0) + getattr(_sv_h, 'sampling_params', type('', (), {'max_new_tokens': 512})).max_new_tokens\n"
        "                    self._starve_detector.check(\n"
        "                        len(self.waiting_queue), True,\n"
        "                        self.gpu_id, self.token_to_kv_pool, _sv_head_kv)\n"
        "                return None\n")

    # Call starve detector when can_run_list is empty (PrefillAdder rejection)
    old_empty = ("        can_run_list = adder.can_run_list\n"
                 "        if len(can_run_list) == 0:\n"
                 "            return None\n")
    assert s.count(old_empty) == 1, f"scheduler.py: can_run_list empty anchor not found ({s.count(old_empty)})"
    s = s.replace(old_empty,
        "        can_run_list = adder.can_run_list\n"
        "        if len(can_run_list) == 0:\n"
        "            if self._starve_detector is not None:  # PRISM_VALVE_STARVE\n"
        "                _sv_head_kv = 0\n"
        "                if self.waiting_queue:\n"
        "                    _sv_h = self.waiting_queue[0]\n"
        "                    _sv_head_kv = getattr(_sv_h, 'origin_input_ids_unpadded_length', 0) + getattr(_sv_h, 'sampling_params', type('', (), {'max_new_tokens': 512})).max_new_tokens\n"
        "                self._starve_detector.check(\n"
        "                    len(self.waiting_queue), self.batch_is_full,\n"
        "                    self.gpu_id, self.token_to_kv_pool, _sv_head_kv)\n"
        "            return None\n")
    f.write_text(s)
    print("patched scheduler.py (starve detection in get_new_batch_prefill)")
else:
    print("scheduler.py starve detection already patched")

# 21. Headroom guard (PRISM_VALVE_HEADROOM_GB): in v0 elastic mode, available_size()
#     bypasses _physical_free_size and returns the slab allocator's value directly.
#     Cap it at the token count that fits in (physical_free - headroom_gb), so the
#     PrefillAdder and decode-reserve checks stop admitting work that would eat
#     torch's activation headroom.  Flag unset or 0 = no change.
f = root / "mem_cache/memory_pool.py"
s = f.read_text()
if "PRISM_VALVE_HEADROOM" not in s:
    old = ("            if self.use_kvcached_v0:\n"
           "                return self.kv_allocator.available_size()\n")
    assert s.count(old) == 1, f"memory_pool.py: v0 available_size anchor not found ({s.count(old)})"
    s = s.replace(old,
        "            if self.use_kvcached_v0:  # PRISM_VALVE_HEADROOM\n"
        "                _avail = self.kv_allocator.available_size()\n"
        "                _headroom_gb = float(__import__('os').environ.get('PRISM_VALVE_HEADROOM_GB', '0'))\n"
        "                if _headroom_gb > 0:\n"
        "                    _avail = min(_avail, max(0, self._physical_free_size(_headroom_gb)))\n"
        "                return _avail\n")
    f.write_text(s)
    print("patched memory_pool.py (headroom guard in v0 available_size)")
else:
    print("memory_pool.py headroom guard already patched")
