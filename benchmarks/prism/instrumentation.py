"""Optional native telemetry. No CUDA synchronization or tensor copies are added."""

import json
import os
import time


def emit(kind, **fields):
    path = os.environ.get("PRISM_BENCH_EVENT_FILE")
    if not path:
        return
    row = {"kind": kind, "monotonic_s": time.monotonic(), "wall_s": time.time(),
           "pid": os.getpid(), **fields}
    payload = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def engine_sample(engine):
    now = time.monotonic()
    if now - getattr(engine, "_benchmark_last_sample", float("-inf")) < .5:
        return
    engine._benchmark_last_sample = now
    pool = engine.token_to_kv_pool
    live = getattr(pool, "_benchmark_live_tokens", None)
    cell = pool.head_num * pool.head_dim * pool.layer_num * 2 * pool.dtype.itemsize
    if os.environ.get("PRISM_BASELINE_SPEC"):
        from benchmarks.prism.native_baselines import engine_state
        engine_state(engine, live * cell if live is not None else None)
    emit("engine_queue", gpu=engine.gpu_id, model=engine.model_name,
         waiting=len(engine.waiting_queue), running=len(engine.running_batch.reqs) if engine.running_batch else 0,
         used_kv_bytes=live * cell if live is not None else None,
         live_token_counter_valid=live is not None and live >= 0)


def gpu_sample(scheduler, available_bytes, backend_queues):
    now = time.monotonic()
    if now - getattr(scheduler, "_benchmark_last_sample", float("-inf")) < .5:
        return
    scheduler._benchmark_last_sample = now
    with scheduler.queue._lock:
        local = {model: len(requests) for model, requests in scheduler.queue._model_requests.items()}
    emit("gpu_queue", gpu=scheduler.gpu_id, local_waiting=local,
         backend_waiting=backend_queues, available_kv_bytes=available_bytes)


def install_pool_counters(pool_class):
    """Count successful token allocations and actual frees, including grouped static frees."""
    if getattr(pool_class, "_benchmark_counters_installed", False):
        return
    alloc, free, clear = pool_class.alloc, pool_class.free, pool_class.clear

    def tracked_alloc(self, count):
        result = alloc(self, count)
        if result is not None:
            self._benchmark_live_tokens = getattr(self, "_benchmark_live_tokens", 0) + count
        return result

    def tracked_free(self, indices):
        immediate = self.enable_elastic_memory or self.is_not_in_free_group
        result = free(self, indices)
        if immediate:
            count = indices.numel() if hasattr(indices, "numel") else len(indices)
            self._benchmark_live_tokens = getattr(self, "_benchmark_live_tokens", 0) - count
        return result

    def tracked_clear(self):
        result = clear(self)
        self._benchmark_live_tokens = 0
        return result

    pool_class.alloc, pool_class.free, pool_class.clear = tracked_alloc, tracked_free, tracked_clear
    pool_class._benchmark_counters_installed = True
