"""Experimental vLLM 0.30.0 / kvcached 04ccd1da single-GPU connector.

Dense, owned snapshots deliberately trade copy overhead for simple transfer
safety. No native Mooncake transfer ever sees a recyclable VMM address.
Unsupported geometry fails at startup rather than advertising partial hits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import wraps
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import socket
import threading
import time

import torch
import numpy as np
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorHandshakeMetadata, KVConnectorMetadata,
    KVConnectorRole, SupportsHMA,
)
from vllm.v1.kv_cache_interface import group_kernel_blocks
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config, resolve_kv_cache_block_sizes,
)

from .core import Candidate, Catalog, Tier, block_key, digest, pack, unpack
from .control import Control
from .profiling import recorder
from .staging import SlabPool, copy_segments

_worker = None
logger = logging.getLogger(__name__)


@dataclass
class Load:
    request_id: str
    keys: list[str]
    block_ids: tuple[list[int], ...]
    start: int


@dataclass
class Metadata(KVConnectorMetadata):
    loads: list[Load] = field(default_factory=list)


@dataclass(frozen=True)
class Handshake(KVConnectorHandshakeMetadata):
    identity: str
    model: str
    namespace: str
    block_size: int
    hash_size: int
    page_bytes: int
    group_ids: tuple[int, ...]


def worker_snapshot(worker, bundles, page_keys):
    """Called through ordered collective_rpc before the engine frees blocks."""
    if _worker is None:
        raise RuntimeError("hybrid worker connector is not registered")
    return _worker.snapshot(bundles, page_keys)


class HybridConnector(KVConnectorBase_V1, SupportsHMA):
    @property
    def requires_kv_delivery(self):
        # Completed prefixes are a best-effort cache. Preempting an active
        # request does not owe KV to a remote consumer.
        return False

    def __init__(self, vllm_config, role, kv_cache_config=None):
        if version("vllm") != "0.30.0":
            raise RuntimeError("HybridConnector requires the audited vLLM 0.30.0 API")
        if version("kvcached") != "0.1.6":
            raise RuntimeError("HybridConnector requires kvcached 0.1.6 at 04ccd1da")
        super().__init__(vllm_config, role, kv_cache_config)
        if vllm_config.parallel_config.world_size != 1:
            raise ValueError("hybrid prototype supports one local GPU worker per engine")
        if vllm_config.scheduler_config.async_scheduling is not False:
            raise ValueError("hybrid snapshot RPCs require --no-async-scheduling")
        if os.environ.get("ENABLE_KVCACHED", "").lower() not in {"1", "true"}:
            raise ValueError("HybridConnector requires kvcached")
        if vllm_config.kv_transfer_config.kv_load_failure_policy != "recompute":
            raise ValueError("set kv_load_failure_policy=recompute for safe misses")
        if not vllm_config.cache_config.prefix_caching_hash_algo.startswith("sha256"):
            raise ValueError("a stable SHA-256 prefix hash algorithm is required")
        self.config = json.loads(Path(os.environ["HYBRID_CONFIG_PATH"]).read_text())
        c = self.config
        if c.get("restore_staging_mode", "pooled") not in {"pooled", "fresh"}:
            raise ValueError("restore_staging_mode must be pooled or fresh")
        if c.get("restore_assembly_mode", "buffer") not in {"buffer", "numpy"}:
            raise ValueError("restore_assembly_mode must be buffer or numpy")
        if c.get("reclaim_order", "local_first") not in {"local_first", "global_first"}:
            raise ValueError("reclaim_order must be local_first or global_first")
        prewarm = c.get("restore_staging_prewarm_bytes", 0)
        if type(prewarm) is not int or not 0 <= prewarm <= c["staging_bytes_per_engine"]:
            raise ValueError("restore_staging_prewarm_bytes must fit the host staging budget")
        if prewarm and (c.get("restore_mode", "legacy") != "packed"
                        or c.get("restore_staging_mode", "pooled") != "pooled"):
            raise ValueError("restore staging prewarm requires packed restore and pooled staging")
        self.catalog = Catalog(c["catalog"], c["store_admission_bytes"], c["namespace"],
                               c.get("model_store_floor_bytes", 0))
        self.control = Control(self.catalog, c["gpu_kv_bytes"], c["policy"], c.get("model_floor_bytes", 0),
                               c.get("store_admission_mode", "reclaimable"))
        self.model = os.environ["HYBRID_MODEL_FINGERPRINT"]
        c.update(c.get("model_costs", {}).get(self.model, {}))
        horizon = c.get("return_horizon_s", 60)
        if isinstance(horizon, bool) or not math.isfinite(horizon) or horizon <= 0:
            raise ValueError("return_horizon_s must be finite and positive")
        self.group_ids = tuple(kv_cache_config.prefix_cacheable_group_ids)
        if self.group_ids != tuple(range(len(kv_cache_config.kv_cache_groups))):
            raise ValueError("all cache groups must be prefix-cacheable in this prototype")
        self.groups = kv_cache_config.kv_cache_groups
        from kvcached.integration.vllm.model_runner_v2 import cache_geometry
        from kvcached.utils import PAGE_SIZE, get_page_size_for_block
        geometry = cache_geometry(kv_cache_config)
        self.page_bytes = geometry.page_bytes
        self.page_size = get_page_size_for_block(self.page_bytes, PAGE_SIZE)
        # Workers retain UniformTypeKVCacheSpecs; the scheduler receives a
        # representative spec. Apply vLLM's conversion for validation only.
        scheduler_groups = generate_scheduler_kv_cache_config([kv_cache_config]).kv_cache_groups
        sizes = {g.kv_cache_spec.block_size for g in scheduler_groups}
        if len(sizes) != 1:
            raise ValueError("atomic restore currently requires equal group block sizes")
        self.block_size = sizes.pop()
        _, self.hash_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        if self.block_size % self.hash_size:
            raise ValueError("physical blocks must contain whole prefix hash blocks")
        for group in scheduler_groups:
            mode = getattr(group.kv_cache_spec, "mamba_cache_mode", "align")
            if mode != "align":
                raise ValueError("Mamba state requires align mode")
        geometry = [(type(g.kv_cache_spec).__name__, repr(g.kv_cache_spec), g.layer_names) for g in self.groups]
        self.identity = digest({"snapshot": self.model, "geometry": geometry,
                                "model": vllm_config.model_config.hf_config.to_dict(),
                                "dtype": str(vllm_config.cache_config.cache_dtype),
                                "compute_dtype": str(vllm_config.model_config.dtype),
                                "attention": str(vllm_config.attention_config),
                                "layout": str(vllm_config.cache_config.get_resolved_kv_cache_layout()),
                                "hash": vllm_config.cache_config.prefix_caching_hash_algo,
                                "hash_seed": os.getenv("PYTHONHASHSEED", "vllm-none-hash"),
                                "tp": 1, "pp": 1, "format": 1})
        # Only the worker knows the complete per-layer storage description.
        # EngineCore exchanges its handshake after cache registration, before
        # requests arrive. Hashing the scheduler's collapsed specs loses hits.
        if role == KVConnectorRole.SCHEDULER:
            self.identity = None
        self.pending = []
        self.matches = {}
        self.received, self.errors = set(), set()
        self.tensors = {}
        self.tier = None
        self.state = None
        if role == KVConnectorRole.SCHEDULER:
            self._install_engine_hook()
        else:
            global _worker
            if _worker is not None:
                raise RuntimeError("only one hybrid connector per worker is supported")
            from mooncake.store import MooncakeDistributedStore
            store = MooncakeDistributedStore()
            mc = c["mooncake"]
            status = store.setup(socket.gethostbyname(socket.gethostname()),
                                 mc["metadata_server"], mc["global_segment_size"],
                                 mc["local_buffer_size"], "tcp", "",
                                 mc["master_server_address"])
            if status != 0:
                raise RuntimeError(f"Mooncake setup failed: {status}")
            self.tier = Tier(store, self.catalog, self.model, c["staging_bytes_per_engine"],
                             c.get("get_timeout_s", 1))
            _worker = self

    def key(self, prefix_hash):
        if self.identity is None:
            raise RuntimeError("hybrid worker identity handshake is missing")
        return block_key(self.config["namespace"], self.identity, bytes(prefix_hash))

    def get_handshake_metadata(self):
        if self.role != KVConnectorRole.WORKER:
            return None
        return Handshake(self.identity, self.model, self.config["namespace"],
                         self.block_size, self.hash_size, self.page_bytes, self.group_ids)

    def set_xfer_handshake_metadata(self, metadata):
        if set(metadata) != {0} or not isinstance(metadata[0], Handshake):
            raise ValueError("expected one local hybrid worker handshake")
        worker = metadata[0]
        expected = (self.model, self.config["namespace"], self.block_size,
                    self.hash_size, self.page_bytes, self.group_ids)
        actual = (worker.model, worker.namespace, worker.block_size,
                  worker.hash_size, worker.page_bytes, worker.group_ids)
        if actual != expected or len(worker.identity) != 64:
            raise ValueError("hybrid scheduler/worker configuration mismatch")
        self.identity = worker.identity

    def _install_engine_hook(self):
        from vllm.v1.engine.core import EngineCore
        original = getattr(EngineCore, "_kvcached_install_ordered_unmap", None)
        if original is None:
            raise RuntimeError("the audited kvcached ordered-release hook is missing")
        if getattr(original, "_hybrid_hook", False):
            return

        @wraps(original)
        def attach(engine):
            original(engine)
            connector = engine.scheduler.connector
            if not isinstance(connector, HybridConnector):
                return
            if connector.state is not None:
                raise RuntimeError("hybrid connector attached to multiple engines")
            connector.state = EngineState(connector, engine)
        attach._hybrid_hook = True
        EngineCore._kvcached_install_ordered_unmap = attach

    def bind_gpu_block_pool(self, gpu_block_pool):
        self.pool = gpu_block_pool
        if not hasattr(gpu_block_pool, "_evict_block_ids"):
            raise RuntimeError("expected kvcached ElasticBlockPool")

    def register_kv_caches(self, kv_caches):
        for group_id, group in enumerate(self.groups):
            entries = []
            for name in sorted(group.layer_names):
                value = kv_caches[name]
                for index, tensor in enumerate(value if isinstance(value, list) else [value]):
                    view = group_kernel_blocks(tensor, self._kv_cache_config.num_blocks)
                    # Full shape and dtype travel in the label, not a stride-based
                    # byte length. Dense snapshots omit interleaved neighboring layers.
                    label = json.dumps([group_id, name, index, list(view.shape[1:]), str(view.dtype)])
                    entries.append((label, view))
            self.tensors[group_id] = entries
        prewarm = self.config.get("restore_staging_prewarm_bytes", 0)
        if prewarm:
            device = next(tensor.device for group in self.group_ids for _, tensor in self.tensors[group])
            with recorder().span("staging_prewarm", bytes=prewarm):
                self._restore_staging_pool(device).prewarm(prewarm)

    def _restore_staging_pool(self, device):
        pool = getattr(self, "_restore_staging", None)
        if pool is None:
            pool = self._restore_staging = SlabPool(
                self.config["staging_bytes_per_engine"], pin_memory=device.type == "cuda")
        elif pool.pin_memory != (device.type == "cuda"):
            raise RuntimeError("staging pool device mode changed")
        return pool

    def _views(self, block_ids):
        if len(block_ids) != len(self.groups):
            raise ValueError("missing cache groups")
        if any(type(bid) is not int or bid <= 0 for bid in block_ids):
            raise ValueError("a complete bundle requires non-null block destinations")
        return [(label, tensor[block_ids[group]]) for group in self.group_ids
                for label, tensor in self.tensors[group]]

    def snapshot(self, bundles, page_keys):
        # This RPC is ordered after all earlier model work. References remain
        # held on the scheduler thread until the owned host copy has completed.
        profile = recorder()
        with profile.span("snapshot_fence"):
            torch.cuda.synchronize()
        payloads = {}
        staged = 0
        assert self.tier is not None
        with profile.span("snapshot_catalog_lookup", blocks=len(bundles)):
            retained = self.catalog.contains(list(bundles))
        available = self.tier.available_staging_bytes()
        selected = []
        for key, block_ids in bundles.items():
            if key in retained:
                continue
            views = self._views(block_ids)
            size = sum(v.numel() * v.element_size() for _, v in views)
            if staged + size + 65536 > available:
                continue
            selected.append((key, views))
            staged += size + 65536
        # One host transfer per tensor across the selected blocks, rather than
        # a synchronizing .cpu() for every block/layer pair. Stack gathers only
        # the occupied views; neighboring interleaved layers never enter a PUT.
        buffers = {key: [] for key, _ in selected}
        if selected:
            for i, (label, _) in enumerate(selected[0][1]):
                with profile.span("snapshot_gather_d2h"):
                    host = torch.stack([views[i][1] for _, views in selected]).cpu()
                for j, (key, _) in enumerate(selected):
                    buffers[key].append((label, host[j].reshape(-1).view(torch.uint8).numpy().tobytes()))
            with profile.span("snapshot_pack", blocks=len(buffers)):
                payloads = {key: pack(key, parts) for key, parts in buffers.items()}
        torch.cuda.synchronize()
        self.tier.submit(payloads, page_keys, already_retained=retained)
        # Snapshot lifetime is independent of the GPU slot generation now.
        return True

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        # No Store operation for a full local hit. Only acknowledged catalog
        # entries are candidates; a racing native eviction is a recompute miss.
        end = (request.num_tokens - 1) // self.block_size
        if num_computed_tokens % self.block_size:
            return 0, False
        start = num_computed_tokens // self.block_size
        keys = [self.key(request.block_hashes[(i + 1) * self.block_size // self.hash_size - 1])
                for i in range(start, end)]
        with recorder().span("catalog_lookup", trace_id=request.request_id, blocks=len(keys)):
            ready = self.catalog.contains(keys) if keys else set()
        length = 0
        for key in keys:
            if key not in ready:
                break
            length += 1
        keys = keys[:length]
        self.matches[request.request_id] = (keys, start)
        tokens = max(0, (start + length) * self.block_size - num_computed_tokens) if length else 0
        return tokens, bool(tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            keys, start = self.matches[request.request_id]
            bids = blocks.get_block_ids(group_ids=self.group_ids)
            self.pending.append(Load(request.request_id, keys, bids, start))

    def build_connector_meta(self, scheduler_output):
        if self.state:
            self.state.tick()
        result = Metadata(self.pending)
        self.pending = []
        return result

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, Metadata):
            raise TypeError("invalid hybrid metadata")
        assert self.tier is not None
        profile = recorder()
        for load in metadata.loads:
            staged = []
            total = 0
            staging_lease = None
            staging_fenced = False
            started = time.perf_counter_ns()
            cuda_events = []
            packed_restore = self.config.get("restore_mode", "legacy") == "packed"
            try:
                owned_buffers = None
                views = self._views([ids[load.start] for ids in load.block_ids])
                expected = [(label, v.numel() * v.element_size()) for label, v in views]
                def validate(key, value, expected=expected, trace_id=load.request_id):
                    try:
                        with profile.span("unpack_validate", trace_id=trace_id, bytes=len(value)):
                            return unpack(key, value, expected, zero_copy=True)
                    except ValueError:
                        self.tier.invalidate(key)
                        raise
                values = self.tier.get_many(load.keys, trace_id=load.request_id,
                                            validate=validate) if packed_restore else None
                if packed_restore and values is None:
                    raise ValueError("Store batch miss or timeout")
                for i, key in enumerate(load.keys, load.start):
                    ids = [ids[i] for ids in load.block_ids]
                    if any(type(bid) is not int or bid <= 0 for bid in ids):
                        raise ValueError("a complete bundle requires non-null block destinations")
                    value = values[i - load.start] if packed_restore else self.tier.get(key, trace_id=load.request_id)
                    if value is None:
                        self.tier.invalidate(key)
                        raise ValueError("Store miss or timeout")
                    try:
                        if packed_restore:
                            buffers = value
                        else:
                            with profile.span("unpack_validate", trace_id=load.request_id, bytes=len(value)):
                                buffers = unpack(key, value, expected)
                    except ValueError:
                        self.tier.invalidate(key)
                        raise
                    total += sum(len(data) for data in buffers)
                    if total > self.config["staging_bytes_per_engine"]:
                        raise ValueError("restore exceeds host staging budget")
                    staged.extend((view, data) for (_, view), data in zip(views, buffers, strict=True))
                # Validate the entire requested prefix and all state groups
                # before copying anything into GPU tensors.
                entries = [(group, label, tensor) for group in self.group_ids
                           for label, tensor in self.tensors[group]]
                if packed_restore:
                    host = None
                    if self.config.get("restore_staging_mode", "pooled") == "pooled":
                        pool = self._restore_staging_pool(entries[0][2].device)
                        with profile.span("staging_acquire", trace_id=load.request_id, bytes=total):
                            staging_lease = pool.acquire(total)
                        profile.event("staging_pool", 0, trace_id=load.request_id,
                                      reused=staging_lease.reused,
                                      capacity_bytes=pool.capacity_bytes,
                                      allocations=pool.allocations)
                        host = staging_lease.tensor
                    owned_buffers = self._restore_packed(load, staged, entries, profile, cuda_events, host=host)
                else:
                    self._restore_legacy(load, staged, entries, profile, cuda_events)
                with profile.span("cuda_fence", trace_id=load.request_id):
                    torch.cuda.synchronize()
                staging_fenced = True
                for begin, end, scatter_end in cuda_events:
                    profile.event("h2d_cuda", int(begin.elapsed_time(end) * 1e6), trace_id=load.request_id)
                    profile.event("scatter_cuda", int(end.elapsed_time(scatter_end) * 1e6), trace_id=load.request_id)
                pages = {int(bid) * self.page_bytes // self.page_size
                         for g, ids in enumerate(load.block_ids)
                         for bid in ids[load.start:load.start + len(load.keys)] if bid}
                self.catalog.count(self.model, blocks_restored_total=len(load.keys),
                                   pages_restored_total=len(pages),
                                   restore_page_bundles_touched_total=len(pages),
                                   bytes_restored_total=sum(len(data) for _, data in staged))
            except Exception:
                self.errors.update(bid for ids in load.block_ids for bid in ids if bid)
                self.catalog.count(self.model, recomputations_total=1)
                logger.warning("Hybrid restore failed for %s; recomputing prefix",
                               load.request_id, exc_info=True)
            finally:
                if staging_lease is not None:
                    if not staging_fenced:
                        # A failing allocation/scatter can occur after H2D was
                        # submitted. Never return the host slab to the pool
                        # until its device users finish, including error paths.
                        try:
                            with profile.span("staging_failure_fence", trace_id=load.request_id):
                                torch.cuda.synchronize()
                            staging_fenced = True
                        except Exception:
                            logger.error("Retaining unfenced staging slab for %s", load.request_id,
                                         exc_info=True)
                    if staging_fenced:
                        staging_lease.release()
                profile.event("restore_request", time.perf_counter_ns() - started,
                              trace_id=load.request_id, bytes=total, blocks=len(load.keys))
            self.received.add(load.request_id)

    def _restore_legacy(self, load, staged, entries, profile, cuda_events):
        for j, (group, _, tensor) in enumerate(entries):
            parts = staged[j::len(entries)]
            with profile.span("cpu_assemble", trace_id=load.request_id):
                source = torch.stack([
                    torch.frombuffer(bytearray(data), dtype=torch.uint8)
                    .view(view.dtype).reshape(view.shape) for view, data in parts])
            ids = load.block_ids[group][load.start:load.start + len(load.keys)]
            with profile.span("index_metadata", trace_id=load.request_id):
                indices = torch.tensor(ids, dtype=torch.long, device=tensor.device)
            if profile.enabled:
                begin, end, scatter_end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                begin.record()
            with profile.span("h2d_wall", trace_id=load.request_id,
                              bytes=source.numel() * source.element_size()):
                device_source = source.to(tensor.device)
            if profile.enabled:
                end.record()
            with profile.span("scatter_submit", trace_id=load.request_id):
                tensor.index_copy_(0, indices, device_source)
            if profile.enabled:
                scatter_end.record()
                cuda_events.append((begin, end, scatter_end))

    def _restore_packed(self, load, staged, entries, profile, cuda_events, *, host=None):
        # All checksums/groups have passed before this method is called. Views
        # keep their immutable native payloads alive until the owned pinned
        # slab has been filled. One slab transfer replaces many pageable copies.
        device = entries[0][2].device
        size = sum(len(data) for _, data in staged)
        with profile.span("cpu_assemble", trace_id=load.request_id, bytes=size):
            if host is None:
                host = torch.empty(size, dtype=torch.uint8, pin_memory=device.type == "cuda")
            target = host.numpy()
            regions = []
            offset = 0
            for j, (group, _, tensor) in enumerate(entries):
                begin = offset
                parts = staged[j::len(entries)]
                if self.config.get("restore_assembly_mode", "buffer") == "buffer":
                    end = offset + sum(len(data) for _, data in parts)
                    copy_segments(target[offset:end], (data for _, data in parts))
                    offset = end
                else:
                    for _, data in parts:
                        target[offset:offset + len(data)] = np.frombuffer(data, dtype=np.uint8)
                        offset += len(data)
                regions.append((group, tensor, begin, offset, parts[0][0].shape))
        indices = {}
        with profile.span("index_metadata", trace_id=load.request_id):
            for group in self.group_ids:
                ids = load.block_ids[group][load.start:load.start + len(load.keys)]
                indices[group] = torch.tensor(ids, dtype=torch.long, device=device)
        if profile.enabled:
            start, transferred, scattered = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            start.record()
        with profile.span("h2d_wall", trace_id=load.request_id, bytes=size):
            values = host.to(device, non_blocking=device.type == "cuda")
        if profile.enabled:
            transferred.record()
        for group, tensor, begin, end, shape in regions:
            source = values[begin:end].view(tensor.dtype).reshape((len(load.keys), *shape))
            with profile.span("scatter_submit", trace_id=load.request_id):
                tensor.index_copy_(0, indices[group], source)
        if profile.enabled:
            scattered.record()
            cuda_events.append((start, transferred, scattered))
        # The caller retains both buffers through its explicit completion fence.
        return host, values

    def get_finished(self, finished_req_ids):
        received, self.received = self.received, set()
        return set(), received

    def get_block_ids_with_load_errors(self):
        errors, self.errors = self.errors, set()
        return errors

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(self, request, block_ids):
        self.matches.pop(request.request_id, None)
        if self.config.get("audit_prefixes", False) and request.prompt_token_ids is not None:
            end = max(0, (len(request.prompt_token_ids) - 1) // self.block_size)
            keys = [self.key(request.block_hashes[(i + 1) * self.block_size // self.hash_size - 1])
                    for i in range(end)]
            self.catalog.observe_prefix(self.model, digest(request.prompt_token_ids),
                                        len(request.prompt_token_ids), self.block_size, keys)
        return False, None

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass

    def shutdown(self):
        global _worker
        if self.state:
            self.state.stop.set()
            self.state.watch_thread.join(timeout=1)
            self.control.finish(self.model)
        if self.tier:
            self.tier.close()
            self.tier = None
            _worker = None
        staging = getattr(self, "_restore_staging", None)
        if staging is not None:
            # close() deliberately refuses to free an unfenced outstanding
            # lease. A failed CUDA context must not recycle its source bytes.
            staging.close()


class EngineState:
    def __init__(self, connector, engine):
        self.connector, self.engine = connector, engine
        if getattr(engine, "batch_queue", None) is not None:
            raise RuntimeError("queued model batches are not supported by the snapshot RPC path")
        if not hasattr(engine, "input_queue") or not isinstance(getattr(engine, "_idle_state_callbacks", None), list):
            raise RuntimeError("hybrid idle reclaim requires the EngineCoreProc input loop")
        self.pool, self.manager = connector.pool, connector.pool.kv_cache_manager
        calibrated_page = connector.config.get("page_bundle_bytes")
        actual_page = self.manager.page_size * self.manager.num_layers * self.manager.num_kv_buffers
        if calibrated_page is not None and calibrated_page != actual_page:
            raise ValueError("calibrated costs use a different native page geometry")
        self.hard_budget = connector.config.get("hard_gpu_budget", False)
        if self.hard_budget:
            from kvcached.utils import PAGE_PREALLOC_ENABLED, MIN_RESERVED_PAGES, MAX_RESERVED_PAGES
            if PAGE_PREALLOC_ENABLED or MIN_RESERVED_PAGES or MAX_RESERVED_PAGES:
                raise ValueError("hard GPU budget requires disabled page preallocation and zero native reserve")
        self.catalog, self.control, self.model = connector.catalog, connector.control, connector.model
        self.seen = {}
        self.last_tick = 0
        self.allocation_audit = {}
        self.forced_action = None
        self.stop = threading.Event()
        self.original_evict = self.pool._evict_block_ids
        self.original_allocate = self.pool.get_new_blocks
        self.original_num_free = self.pool.get_num_free_blocks
        self.pool._evict_block_ids = self.evict
        self.pool.get_new_blocks = self.allocate
        if self.hard_budget:
            self.pool.get_num_free_blocks = self.num_free
        if not hasattr(self.pool, "_page_eviction") or self.pool._page_eviction is None:
            raise RuntimeError("hybrid requires the kvcached whole-page eviction index")
        self._start_idle_watch()

    def page(self, page_id):
        ids = list(self.pool._page_eviction.pages.get(page_id, {}))
        if (not ids or any(self.pool.kv_block_pool[bid].ref_cnt != 0 for bid in ids)
                or self.manager.get_page_occupancy([page_id]).get(page_id) != len(ids)):
            return None
        version = digest([(bid, self.pool._block_id_to_key[bid].hex(),
                           self.pool._page_eviction.pages[page_id][bid]) for bid in ids])
        return ids, version

    def tick(self, force=False):
        if not force and time.monotonic() - self.last_tick < 0.2:
            return
        self.last_tick = time.monotonic()
        for command_id, raw_page, expected, action, created in self.control.commands(self.model):
            current = self.page(int(raw_page))
            if current is None or current[1] != expected or time.time() - created > 2:
                self.control.ack(command_id, "stale")
                continue
            self.forced_action = action
            try:
                self.evict(current[0])
                # Native free() can retain a page in its mapped reserve. A
                # donor command must return that memory to the GPU driver so
                # another engine can claim it. The synchronous-only contract
                # and snapshot RPC fence make this trim safe for prior work.
                self.manager.trim()
                self.control.ack(command_id, "executed")
            finally:
                self.forced_action = None
        pages = []
        now = time.monotonic()
        bundle_bytes = self.manager.page_size * self.manager.num_layers * self.manager.num_kv_buffers
        for page_id in list(self.pool._page_eviction.pages):
            current = self.page(page_id)
            if current is None:
                continue
            ids, token = current
            previous = self.seen.get(page_id)
            since = previous[1] if previous and previous[0] == token else now
            self.seen[page_id] = (token, since)
            age = now - since
            c = self.connector.config
            probability = math.exp(-age / c.get("return_horizon_s", 60))
            pages.append(Candidate(self.model, str(page_id), bundle_bytes, bundle_bytes,
                                   probability, c.get("prefill_ms_per_page", 10),
                                   c.get("restore_ms_per_page", 2), c.get("demote_ms_per_page", 1),
                                   age, version=token))
        live_pages = {int(p.page) for p in pages}
        self.seen = {p: data for p, data in self.seen.items() if p in live_pages}
        native = {"pool": self.manager.observability_snapshot_dict(integration="hybrid"),
                  "operations": self.manager.operation_snapshot_dict(integration="hybrid"),
                  "allocation_path": dict(getattr(self, "allocation_audit", {})),
                  "physical_map_unmap_counters_available": False}
        get_mapping_counters = getattr(self.manager.page_allocator, "get_mapping_counters", None)
        if get_mapping_counters is not None:
            maps, unmaps = get_mapping_counters()
            native["physical_map_unmap_counters_available"] = True
            native["physical_mapping_counters"] = {
                "mapped_page_bundles_total": maps,
                "unmapped_page_bundles_total": unmaps,
                "mapped_bytes_total": maps * bundle_bytes,
                "unmapped_bytes_total": unmaps * bundle_bytes,
                "page_bundle_bytes": bundle_bytes,
            }
        resident = native["pool"]["total_mapped_bytes"]
        if resident is None:
            raise RuntimeError("native allocator cannot report total mapped KV bytes")
        self.control.publish(self.model, resident, pages, native=native)

    def num_free(self):
        # Scheduler preflight describes logical slots, not an allocation lease.
        # A cap left at the preceding allocation must not stop the scheduler
        # from asking the controller for growth or cross-model reclaim. The
        # allocation path below acquires the actual byte lease and caps native
        # mappings before admission, including races with another engine.
        allocated = self.manager._get_num_alloced_blocks()
        return max(0, len(self.pool.kv_block_pool) - allocated
                   + len(self.manager.reserved_blocks) + len(self.pool._evictable_blocks))

    def growth_bytes(self, num_blocks, *, reuse_cached=False):
        free = self.manager.num_avail_blocks + len(self.manager.reserved_blocks)
        if self.hard_budget and reuse_cached:
            # Local cached slots can be evicted and reused without mapping new
            # pages. Count those before reserving physical growth.
            free += len(self.pool._evictable_blocks)
        extra_blocks = max(0, num_blocks - free)
        pages = math.ceil(extra_blocks * self.manager.block_mem_size / self.manager.page_size)
        if extra_blocks and self.manager.page_size % self.manager.block_mem_size:
            pages += 1  # conservative allowance for blocks crossing a page boundary
        # Reusing the native mapped reserve does not grow resident bytes.
        pages = max(0, pages - self.manager.page_allocator.get_num_reserved_pages())
        return pages * self.manager.page_size * self.manager.num_layers * self.manager.num_kv_buffers

    def allocate(self, num_blocks):
        self.tick(force=True)
        additional = self.growth_bytes(num_blocks)
        if self.hard_budget:
            from kvcached.utils import KVCachePoolExhausted
            # Keep these counters in the already published native sample;
            # recording one SQL transaction per counter would slow decoding.
            if not hasattr(self, "allocation_audit"):
                self.allocation_audit = {}
            audit = self.allocation_audit
            audit["requests"] = audit.get("requests", 0) + 1
            # Preserve cached prefixes while shared physical capacity is free.
            # Only fall back to local slot reuse when growth cannot be granted.
            if not self.control.acquire_growth(self.model, additional):
                audit["growth_denied"] = audit.get("growth_denied", 0) + 1
                config = getattr(getattr(self, "connector", None), "config", {})
                local_first = config.get("reclaim_order", "local_first") == "local_first"
                # The old path counts local cached slots before global donor
                # planning. A zero-growth result bypasses cross-model ranking
                # even when an idle donor has cheaper pages to surrender.
                # Global-first ranks the original growth requirement instead;
                # commands can reclaim either local or remote eligible pages.
                planned = self.growth_bytes(num_blocks, reuse_cached=local_first)
                if planned < additional:
                    audit["local_reuse_bytes_before_global"] = audit.get(
                        "local_reuse_bytes_before_global", 0) + additional - planned
                additional = planned
                self.control.plan(additional)
                self.tick(force=True)
                additional = self.growth_bytes(num_blocks, reuse_cached=local_first)
                if not self.control.acquire_growth(self.model, additional):
                    # Avoid evicting both local and remote cache for the same
                    # shortage. Pending global work must complete first. With
                    # no actionable donor, local reuse still handles partial
                    # pages that cannot be globally unmapped.
                    reusable = self.growth_bytes(num_blocks, reuse_cached=True)
                    if (not local_first and reusable < additional
                            and not self.control.has_pending_commands()
                            and self.control.acquire_growth(self.model, reusable)):
                        additional = reusable
                        audit["global_plan_then_local_reuse"] = audit.get(
                            "global_plan_then_local_reuse", 0) + 1
                    else:
                        audit["waiting_for_reclaim"] = audit.get("waiting_for_reclaim", 0) + 1
                        raise KVCachePoolExhausted("waiting for shared hybrid GPU KV budget")
            try:
                # available_size() normally includes unmapped driver memory.
                # Bound the native allocator too, so a zero-growth lease reuses
                # local cached slots instead of silently mapping spare GPU RAM.
                native = self.manager.observability_snapshot_dict(integration="hybrid")
                revision = self.manager.memory_limit_state()["revision"] + 1
                self.manager.set_memory_limit(native["total_mapped_bytes"] + additional,
                                              revision=revision)
                return self.original_allocate(num_blocks)
            finally:
                # Publish actual mappings and release the lease in one catalog
                # transaction, including failed/preempted native allocations.
                self.tick(force=True)
        # Physical allocation/preemption remains kvcached's authority, including
        # a donor that is too busy to respond within this scheduler step.
        self.control.plan(additional)
        self.tick(force=True)
        return self.original_allocate(num_blocks)

    def evict(self, block_ids):
        # The engine thread is the sole owner of logical block generations.
        if any(bid not in self.pool._evictable_blocks or self.pool.kv_block_pool[bid].ref_cnt
               for bid in block_ids):
            raise RuntimeError("attempt to reclaim active or stale prefix blocks")
        all_bundles = {}
        key_by_bid = {}
        for bid in block_ids:
            composite = self.pool._block_id_to_key.get(bid)
            if composite is None:
                continue
            prefix_hash = composite[:-4]
            block_ids_by_group = []
            for group_id in self.connector.group_ids:
                # The pinned native mixin stores hashes in vLLM's index; its
                # legacy _cached_blocks dictionary stays empty. Include native
                # aliases, which recurrent boundary states can also carry.
                key = prefix_hash + group_id.to_bytes(4, "big")
                blocks = self.pool.cached_block_hash_to_block._cache.get(key)
                choices = blocks.values() if isinstance(blocks, dict) else (() if blocks is None else (blocks,))
                block = next((b for b in choices if b.ref_cnt == 0 and
                              b.block_id in self.pool._evictable_blocks), None)
                if block is None:
                    break
                block_ids_by_group.append(block.block_id)
            if len(block_ids_by_group) != len(self.connector.groups):
                continue
            key = self.connector.key(prefix_hash)
            all_bundles[key] = block_ids_by_group
            key_by_bid[bid] = key
        # Page counters describe whole physical page bundles. Partial retention
        # gets its own counter and is never counted as a fully demoted page.
        pages = {}
        chosen = set(block_ids)
        for bid in block_ids:
            page_id = self.pool._page_eviction.page_id(bid)
            current = self.page(page_id)
            if current and set(current[0]) <= chosen:
                pages[str(page_id)] = [key_by_bid.get(b, f"missing:{b}") for b in current[0]]
        action = self.forced_action
        if action is None and self.connector.config["policy"] == "joint":
            c = self.connector.config
            action = ("demote" if c.get("prefill_ms_per_page", 10) - c.get("restore_ms_per_page", 2)
                      > c.get("demote_ms_per_page", 1) else "drop")
        if all_bundles and action != "drop":
            # Only RPC/transport failures propagate: freeing after an unconfirmed
            # worker RPC would leave GPU lifetime safety uncertain. Store misses
            # and admission failures are handled inside the owned-buffer tier.
            with recorder().span("snapshot_rpc", blocks=len(all_bundles)):
                replies = self.engine.model_executor.collective_rpc(worker_snapshot, args=(all_bundles, pages))
            if replies != [True]:
                raise RuntimeError(f"hybrid snapshot fence failed: {replies}")
        else:
            self.catalog.count(self.model, pages_dropped_total=len(pages))
        result = self.original_evict(block_ids)
        self.catalog.count(self.model, blocks_evicted_total=len(block_ids), page_bundles_evicted_total=len(pages))
        # Native release counters are captured separately in observability logs;
        # no claim that a logical eviction immediately unmapped a CUDA page.
        return result

    def _start_idle_watch(self):
        from vllm.v1.engine import EngineCoreRequestType
        from kvcached.integration.vllm.patches import _release_retired_pages_if_idle

        def apply(engine):
            try:
                if not self.stop.is_set():
                    self.tick(force=True)
                    _release_retired_pages_if_idle(engine, self.manager)
            finally:
                self._callback_pending = False

        self._callback_pending = False

        def watch():
            while not self.stop.wait(0.2):
                if not self._callback_pending:
                    self._callback_pending = True
                    self.engine._idle_state_callbacks.append(apply)
                    self.engine.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))

        self.watch_thread = threading.Thread(target=watch, name="hybrid-reclaim-watch", daemon=True)
        self.watch_thread.start()
