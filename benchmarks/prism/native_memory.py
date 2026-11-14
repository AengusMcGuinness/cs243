"""Opt-in adapter for the pinned allocator; exercised by GPU preflight first.

The controlled experiment disables speculative slab preallocation in every
elastic comparison. Allocation is serialized per GPU for a hard budget. This
adds overhead and is explicitly an experimental adaptation, not paper code.
"""

import inspect
import json
import os
from pathlib import Path

from benchmarks.prism.memory_budget import Ledger, physical_offsets

_contexts = {}


def specification():
    path = os.environ.get("PRISM_CONTROLLED_SPEC")
    return json.loads(Path(path).read_text()) if path else None


def logical_page_bytes():
    spec = specification()
    return (spec["logical_slab_pages"] if spec else 1) * 2**21


def install_resource_manager(resource_class):
    """Admission must see the same logical budget that actual allocation enforces.

    Preserve the native physical-memory reserve as a second, independent bound.
    Mapped unused pages remain charged, as in the native resource manager.
    This is conservative admission headroom, not the sum of free token slots
    inside each engine's already mapped slabs.
    """
    spec=specification()
    if not spec or getattr(resource_class,'_prism_budget_resources_installed',False):
        return
    original=resource_class.get_available_kv_cache_memory
    def available(self):
        native=original(self)
        ledger=Ledger(os.environ['PRISM_MEMORY_LEDGER'],self.gpu_id,spec['capacity_bytes'])
        logical=ledger.remaining()
        result=max(0,min(native,logical))
        import time
        now=time.monotonic()
        if now-getattr(self,'_prism_last_budget_sample',float('-inf'))>=.5:
            self._prism_last_budget_sample=now
            from benchmarks.prism.instrumentation import emit
            emit('controlled_admission_budget',gpu=self.gpu_id,
                 native_available_bytes=native,logical_unmapped_bytes=logical,
                 effective_available_bytes=result)
        return result
    resource_class.get_available_kv_cache_memory=available
    resource_class._prism_budget_resources_installed=True


def install_model_runner(runner_class):
    if not specification():
        return
    def max_tokens(self, memory_pool_size):
        # Controlled KV budgets exclude request tables/runtime overhead. Charge
        # the static pool's padded token slot too, leaving <1 token of slack.
        tokens = int(memory_pool_size * 2**30 // self.cell_size) - 1
        if self.server_args.max_total_tokens is not None:
            tokens = min(tokens, self.server_args.max_total_tokens)
        if tokens <= 0:
            raise ValueError("No KV tokens fit the controlled pool")
        return tokens
    runner_class._get_max_total_num_tokens = max_tokens


def install_allocator(spec):
    import torch
    import kvcached.slab_allocator as slab
    if getattr(slab, "_prism_budget_installed", False):
        return
    slab.PAGE_SIZE = spec["logical_slab_pages"] * 2**21
    # ops imports PAGE_SIZE by value; it may already have been imported.
    import kvcached.ops as ops
    ops.PAGE_SIZE = slab.PAGE_SIZE
    raw_map, raw_unmap = slab.map_to_kv_tensors, slab.unmap_from_kv_tensors

    def context():
        return _contexts[torch.cuda.current_device()]

    def mapped(offsets):
        ctx = context()
        amount = len(offsets) * slab.PAGE_SIZE * ctx["layers"] * 2
        ctx["ledger"].change(ctx["owner"] + ":kv", amount)
        try:
            return raw_map(physical_offsets(offsets, spec["logical_slab_pages"]))
        except BaseException:
            # A partial CUDA mapping cannot safely be rolled back from Python.
            # Retain the charge, fail the case, and let process teardown unmap.
            raise

    def unmapped(offsets):
        ctx = context()
        result = raw_unmap(physical_offsets(offsets, spec["logical_slab_pages"]))
        ctx["ledger"].change(ctx["owner"] + ":kv", -len(offsets) * slab.PAGE_SIZE * ctx["layers"] * 2)
        return result

    slab.map_to_kv_tensors, slab.unmap_from_kv_tensors = mapped, unmapped
    page_init = slab.PageAllocator.__init__
    slab.PageAllocator._start_prealloc_thread = lambda self: None
    slab.PageAllocator._trigger_preallocation = lambda self: None

    def initialize_page(self, *args, **kwargs):
        page_init(self, *args, **kwargs)
        self.min_reserved_pages = self.max_reserved_pages = 0

    slab.PageAllocator.__init__ = initialize_page
    raw_alloc, raw_free_size = slab.KVCacheManager.alloc, slab.KVCacheManager._physical_free_size
    raw_free = slab.KVCacheManager.free

    def free_size(self):
        ctx = context()
        page_bytes = slab.PAGE_SIZE * self.num_layers * 2
        budget_blocks = (ctx["ledger"].remaining() // page_bytes) * (slab.PAGE_SIZE // self.block_mem_size)
        return min(raw_free_size(self), budget_blocks)

    def alloc(self, count):
        with context()["ledger"].transaction():
            return raw_alloc(self, count)

    def free(self, indices):
        with context()["ledger"].transaction():
            return raw_free(self, indices)

    slab.KVCacheManager.alloc, slab.KVCacheManager.free = alloc, free
    slab.KVCacheManager._physical_free_size = free_size
    slab._prism_budget_installed = True


def install_pool(pool_class):
    spec = specification()
    if not spec or getattr(pool_class, "_prism_budget_installed", False):
        return
    import torch
    original = pool_class.__init__
    signature = inspect.signature(original)

    def initialize(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        gpu, name = values["gpu_id"], values["model_name"]
        slot = spec["slots"][name]
        owner = f"{os.getpid()}:{name}"
        ledger = Ledger(os.environ["PRISM_MEMORY_LEDGER"], gpu, spec["capacity_bytes"])
        ctx = {"owner": owner, "ledger": ledger, "layers": values["layer_num"],
               "weight_bytes": slot["weight_charge_bytes"], "ballast": None, "static_bytes": 0}
        if gpu in _contexts:
            raise RuntimeError("Previous residency has not been released")
        ledger.change(owner + ":weights", ctx["weight_bytes"])
        _contexts[gpu] = ctx
        ctx["ballast"] = torch.zeros(slot["ballast_bytes"], dtype=torch.uint8, device=f"cuda:{gpu}")
        self._prism_budget_gpu = gpu
        if values["enable_elastic_memory"]:
            install_allocator(spec)
        else:
            cell = values["head_num"] * values["head_dim"] * values["layer_num"] * 2 * values["dtype"].itemsize
            ctx["static_bytes"] = (values["size"] + 1) * cell
            ledger.change(owner + ":kv", ctx["static_bytes"])
        original(self, *args, **kwargs)
        from benchmarks.prism.instrumentation import emit
        emit("controlled_residency", gpu=gpu, model=name, weight_charge_bytes=ctx["weight_bytes"],
             ballast_bytes=slot["ballast_bytes"], capacity_bytes=spec["capacity_bytes"],
             logical_slab_pages=spec["logical_slab_pages"])

    pool_class.__init__ = initialize
    pool_class._prism_budget_installed = True


def after_deactivate(pool):
    """Called only after native model deactivation has released weight tensors."""
    if not hasattr(pool, "_prism_budget_gpu"):
        return
    import torch
    gpu = pool._prism_budget_gpu
    ctx = _contexts[gpu]
    ctx["ballast"] = None
    torch.cuda.empty_cache()
    with ctx["ledger"].transaction() as state:
        kv_key = ctx["owner"] + ":kv"
        if ctx["static_bytes"]:
            ctx["ledger"].change(kv_key, -ctx["static_bytes"])
        if state["owners"].get(kv_key, 0):
            raise RuntimeError("Mapped KV remains after native deactivation")
        ctx["ledger"].change(ctx["owner"] + ":weights", -ctx["weight_bytes"])
    del _contexts[gpu]
    del pool._prism_budget_gpu
    from benchmarks.prism.instrumentation import emit
    emit("controlled_release", gpu=gpu, owner=ctx["owner"])
