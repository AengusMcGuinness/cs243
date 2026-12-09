"""Memory valve: let a model activation that waits for GPU memory make other resident
models give up cached prefixes (offloading them to the KV store when one is enabled).

Why: in Prism's worker pool, an activating worker waits until free GPU memory exceeds
its reserve (+ its weights, with PRISM_ACT_MEM_FIX=1). The memory it waits for is mostly
held by other resident models' radix caches, which only shrink when those models run
out of space themselves, so the activation can wait for minutes (requests queued for that
model stall) or, without the fix, start loading weights into memory that isn't there.

Protocol (one GPU = one file, per server via PRISM_IPC_SUFFIX):
  waiting worker:  request(gpu, need_gb) every loop iteration while it waits, clear() after
  resident models: poll() from the scheduler loop; when a fresh request from another
                   process is pending, evict up to need_gb (x PRISM_VALVE_FACTOR) of
                   unlocked radix-cache leaves (LRU first; the kv_store wrapper saves them
                   first), trim kvcached's free pages and empty torch's cache.

Env: PRISM_VALVE=1 enables both sides. PRISM_VALVE_FACTOR (2.0): evict this many times
the shortfall (freed tokens are scattered over pages, so not all of it frees pages).
"""
import json
import logging
import os
import time

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("PRISM_VALVE", "0") == "1"
FACTOR = float(os.environ.get("PRISM_VALVE_FACTOR", "2.0"))
FRESH_S = 2.0
# When a prefill batch still can't get KV slots, hand it back to the waiting queue
# (PRISM_VALVE_REQUEUE=1, default) instead of exiting the worker: running decodes then
# finish and free memory. Prefill waits briefly before requeueing; decode, which has no
# requeue path, keeps the longer wait.
REQUEUE = os.environ.get("PRISM_VALVE_REQUEUE", "1") == "1"
# The allocation retry + requeue is a bug fix (SGLang exits the worker), not offloading:
# PRISM_REQUEUE=1 turns it on without the valve, for a fixed-Prism baseline. Without the
# valve, the retry only re-runs the model's own radix eviction; no other model is asked.
ALLOC_RETRY = ENABLED or os.environ.get("PRISM_REQUEUE", "0") == "1"
ALLOC_WAIT_S = float(os.environ.get("PRISM_VALVE_ALLOC_WAIT_S", "30"))
PREFILL_WAIT_S = float(os.environ.get("PRISM_VALVE_PREFILL_WAIT_S", "2" if REQUEUE else str(ALLOC_WAIT_S)))
COOLDOWN_S = float(os.environ.get("PRISM_VALVE_COOLDOWN_S", "0.5"))


STARVE_ENABLED = os.environ.get("PRISM_VALVE_ON_STARVE", "0") == "1"
STARVE_INTERVAL_S = float(os.environ.get("PRISM_VALVE_STARVE_INTERVAL_S", "0.5"))

# Headroom guard: keep at least this much physical GPU memory free so torch can
# allocate activation tensors after kvcached maps pages.  Unset or 0 = no change.
# Prevents the OOM where Relief.empty_cache() frees activation cache, kvcached's
# preallocator maps it as KV pages, and the next forward pass has no room.
HEADROOM_GB = float(os.environ.get("PRISM_VALVE_HEADROOM_GB", "0"))


class KVAllocFailed(RuntimeError):
    """A prefill batch could not get KV slots; the scheduler requeues it."""
POLL_S = 0.1
_stats = {"requests": 0, "relief_events": 0, "evicted_tokens": 0, "freed_gb": 0.0,
          "starve_requests": 0}


class StarveDetector:
    """Detects when a model is starved at admission (waiting queue non-empty,
    no prefill batch formed because of memory) and asks other models for room."""

    def __init__(self):
        self.last_request_t = 0.0
        self.starve_start = 0.0  # when starvation began (0 = not starved)

    def check(self, waiting_queue_len, batch_is_full, gpu_id, pool,
              head_kv_tokens=0):
        """Call after get_new_batch_prefill returns None.
        head_kv_tokens: prompt_len + output_len of head waiting request (0 = use default 4096)."""
        if not STARVE_ENABLED or not ENABLED:
            return
        if waiting_queue_len == 0:
            self.starve_start = 0.0
            return
        # Fire on batch_is_full OR decode-reserve refusal (both mean "can't prefill due to memory")
        now = time.time()
        if self.starve_start == 0.0:
            self.starve_start = now
        if now - self.starve_start < STARVE_INTERVAL_S:
            return
        if now - self.last_request_t < STARVE_INTERVAL_S:
            return
        self.last_request_t = now
        tok_bytes = pool.cell_size * 2 * pool.layer_num
        need_tokens = max(head_kv_tokens, 4096)
        need_gb = need_tokens * tok_bytes / (1 << 30)
        request(gpu_id, need_gb)
        _stats["starve_requests"] += 1
        logger.info(f"mem_valve: STARVE request gpu={gpu_id} need={need_gb:.3f} GB "
                    f"({need_tokens} tokens) waiting={waiting_queue_len} "
                    f"(totals: {_stats['starve_requests']})")


def _path(gpu_id):
    return f"/dev/shm/prism_valve{os.environ.get('PRISM_IPC_SUFFIX', '')}_g{gpu_id}.json"


def request(gpu_id, need_gb):
    if not ENABLED:
        return
    p = _path(gpu_id)
    tmp = f"{p}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"pid": os.getpid(), "t": time.time(), "need_gb": float(need_gb)}, f)
    os.replace(tmp, p)
    _stats["requests"] += 1


def clear(gpu_id):
    if not ENABLED:
        return
    try:
        p = _path(gpu_id)
        with open(p) as f:
            if json.load(f).get("pid") == os.getpid():
                os.remove(p)
    except (OSError, ValueError):
        pass


class Relief:
    """Scheduler-side poller (one per scheduler process)."""

    def __init__(self):
        self.next_poll = 0.0
        self.last_handled = 0.0

    def poll(self, scheduler):
        if not ENABLED:
            return
        now = time.time()
        if now < self.next_poll:
            return
        self.next_poll = now + POLL_S
        try:
            with open(_path(scheduler.gpu_id)) as f:
                req = json.load(f)
        except (OSError, ValueError):
            return
        if req.get("pid") == os.getpid() or now - req.get("t", 0) > FRESH_S:
            return
        if now - self.last_handled < 1.0:  # at most one relief per second per process
            return
        self.last_handled = now
        self.relieve(scheduler, req["need_gb"])

    def relieve(self, scheduler, need_gb):
        import torch
        from sglang.srt.utils import get_available_gpu_memory

        tree, pool = scheduler.tree_cache, scheduler.token_to_kv_pool
        if getattr(tree, "disable", True) or not hasattr(tree, "evict"):
            return
        tok_bytes = pool.cell_size * 2 * pool.layer_num  # K and V, every layer
        want = int(need_gb * FACTOR * (1 << 30) / tok_bytes)
        n = min(tree.evictable_size(), want)
        before = get_available_gpu_memory("cuda", scheduler.gpu_id)
        if n > 0:
            tree.evict(n, pool.free)  # kv_store's wrapper saves the leaves first
            alloc = getattr(pool, "kv_allocator", None)
            if alloc is not None and hasattr(alloc, "trim"):
                alloc.trim()  # unmap kvcached's free pages
        # Headroom guard: skip empty_cache() when free memory already exceeds the
        # headroom, so torch's cached activation blocks stay reserved and kvcached's
        # preallocator cannot map them as KV pages.  Without this, the freed
        # activation cache becomes KV pages and the next forward pass OOMs.
        skip_empty = False
        if HEADROOM_GB > 0:
            free_now = get_available_gpu_memory("cuda", scheduler.gpu_id)
            if free_now >= HEADROOM_GB:
                skip_empty = True
                _stats["headroom_skips"] = _stats.get("headroom_skips", 0) + 1
        if not skip_empty:
            torch.cuda.empty_cache()  # release torch's cached activation blocks too
        after = get_available_gpu_memory("cuda", scheduler.gpu_id)
        _stats["relief_events"] += 1
        _stats["evicted_tokens"] += n
        _stats["freed_gb"] += max(0.0, after - before)
        logger.info(f"mem_valve: relief for {need_gb:.2f} GB: evicted {n} cached tokens, "
                    f"free {before:.2f} -> {after:.2f} GB"
                    f"{' (empty_cache skipped, headroom OK)' if skip_empty else ''}"
                    f"; totals {json.dumps(_stats)}")


# -- activation lock (with PRISM_ACT_MEM_FIX=1) -------------------------------------------
# Several activations on one GPU can pass the memory check at the same moment and then
# together load more than fits (seen: three activations on GPU 1 within one second, then
# kvcached page preallocation failed in cuMemCreate). Serialize them per GPU, from the
# check through weight load and KV-pool init, and give kvcached's preallocation thread a
# moment to map its pages before the next activation measures free memory.
import contextlib
import fcntl

ACT_FIX = os.environ.get("PRISM_ACT_MEM_FIX", "0") == "1"
SETTLE_S = float(os.environ.get("PRISM_ACT_SETTLE_S", "0.5"))
KVCACHED_PREALLOC_PAGES = 5  # PageAllocator.min_reserved_pages
KVCACHED_PAGE_BYTES = 2 << 20


def prealloc_gb(num_layers):
    """GPU memory kvcached maps right after a model's KV pool is created."""
    return KVCACHED_PREALLOC_PAGES * KVCACHED_PAGE_BYTES * 2 * num_layers / (1 << 30)


@contextlib.contextmanager
def activation_lock(gpu_id):
    if not ACT_FIX:
        yield
        return
    path = f"/dev/shm/prism_actlock{os.environ.get('PRISM_IPC_SUFFIX', '')}_g{gpu_id}"
    with open(path, "a") as f:
        t0 = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        waited = time.time() - t0
        if waited > 0.05:
            logger.info(f"mem_valve: waited {waited:.2f}s for the GPU {gpu_id} activation lock")
        try:
            yield
            time.sleep(SETTLE_S)  # let kvcached's page preallocation map before the next check
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def headroom_ok(gpu_id):
    """Return True if free GPU memory is at or above the headroom threshold.
    Always True when PRISM_VALVE_HEADROOM_GB is unset or 0."""
    if HEADROOM_GB <= 0:
        return True
    import torch
    free, _total = torch.cuda.mem_get_info(gpu_id)
    return free / (1 << 30) >= HEADROOM_GB


def wait_for_alloc(pool, tree_cache, num_tokens, wait_s=None):
    """A batch could not get KV slots (SGLang would exit the worker): ask the other models
    on this GPU for room and retry for up to wait_s (ALLOC_WAIT_S). Returns the slots or None."""
    wait_s = ALLOC_WAIT_S if wait_s is None else wait_s
    tok_bytes = pool.cell_size * 2 * pool.layer_num
    need_gb = num_tokens * tok_bytes / (1 << 30)
    t0 = time.time()
    out = None
    while out is None and time.time() - t0 < wait_s:
        request(pool.gpu_id, need_gb)
        time.sleep(0.1)
        if tree_cache is not None:
            tree_cache.evict(num_tokens, pool.free)
        if not headroom_ok(pool.gpu_id):
            continue  # wait for more memory before letting kvcached map pages
        out = pool.alloc(num_tokens)
    _stats["alloc_waits"] = _stats.get("alloc_waits", 0) + 1
    logger.info(f"mem_valve: KV alloc of {num_tokens} tokens ({need_gb:.2f} GB) "
                f"{'succeeded' if out is not None else 'still failed'} after {time.time() - t0:.1f}s of relief")
    return out


def note_requeue(n_reqs):
    _stats["requeues"] = _stats.get("requeues", 0) + 1
    logger.info(f"mem_valve: requeued a prefill batch of {n_reqs} requests (no KV slots); "
                f"totals {json.dumps(_stats)}")
