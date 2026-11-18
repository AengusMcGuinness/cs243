"""KV-cache retention for Prism's SGLang fork (v0.3.4.post2), backed by Mooncake Store.

Prism throws a model's radix-cached prefixes away in two places:
  - deactivation (idle eviction or migration): the KV pool is released wholesale;
  - radix eviction: when the model's allocation fails, LRU leaves are freed.
This module saves those prefixes to a CPU store at that moment and restores them
when a later request misses on the GPU, before the scheduler matches prefixes.

Install: copied to sglang/srt/mem_cache/kv_store.py; patch_kvstore.py adds three
hooks to scheduler.py (attach on activation, save on deactivation, restore before
calc_priority). Off unless PRISM_KV_STORE is set.

Storage unit: a chunk of C consecutive tokens (PRISM_KV_CHUNK, default 64) at an
absolute position that is a multiple of C. Its key hashes the namespace (run,
model, chunk size) and every token up to the chunk's end, so a chunk only ever
matches the exact prefix it was computed for, and chunk k can only be used if
chunks 0..k-1 are on the GPU or restored too. The value is the chunk's K and V
for every layer, laid out [layer, k/v, token, head, dim].

Backends (PRISM_KV_STORE):
  local     an LRU dict of CPU tensors in the worker process (our CPU-offloading
            prototype's design). Prism hands a reactivated model to whichever
            worker is free, so a model often comes back in a different process
            and misses this store.
  mooncake  Mooncake Store (mooncake-transfer-engine). Every worker process is a
            client of one mooncake_master and contributes a segment of CPU memory
            to a pool that all workers, on all GPUs, read and write.

Env:
  PRISM_KV_STORE          none | local | mooncake
  PRISM_KV_CHUNK          tokens per chunk (64)
  PRISM_KV_SAVE_EVICT     1: also save radix-evicted leaves (default 1)
  PRISM_KV_DEACT_BUDGET_S max seconds spent saving on deactivation (5); most
                          recently used prefixes are saved first
  PRISM_KV_RESTORE_MAX    max tokens restored per scheduling step (16384)
  PRISM_KV_LOCAL_GB       local store capacity per process (8)
  PRISM_KV_MC_MASTER      mooncake master address (127.0.0.1:50063)
  PRISM_KV_MC_SEGMENT_GB  CPU memory each process contributes to the pool (4)
  PRISM_KV_MC_STAGING_MB  pinned staging buffer per process (256)
  PRISM_KV_NS             key namespace, e.g. the run name ("prismkv")
  PRISM_KV_STATS_DIR      if set, append JSON stats lines to kvstats_<pid>.jsonl
"""
from __future__ import annotations

import hashlib
import heapq
import json
import logging
import os
import time
from collections import OrderedDict
from typing import List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

GPU_TMP_BYTES = 64 << 20  # cap on the GPU-side gather/scatter buffer per batch


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


def chunk_keys(ns: str, tokens, chunk: int, n_chunks: int) -> List[str]:
    """Key k identifies tokens[:(k+1)*chunk] under namespace ns (hash chain)."""
    if n_chunks <= 0:
        return []
    buf = np.asarray(tokens[: n_chunks * chunk], dtype=np.int64).tobytes()
    step = chunk * 8
    h = hashlib.blake2b(ns.encode(), digest_size=16).digest()
    keys = []
    for k in range(n_chunks):
        h = hashlib.blake2b(h + buf[k * step:(k + 1) * step], digest_size=16).digest()
        keys.append(f"{ns}/{h.hex()}")
    return keys


# ----------------------------------------------------------------------------- backends
class LocalBackend:
    """Process-local LRU of chunk bytes in (pageable) CPU memory."""

    name = "local"

    def __init__(self, capacity_bytes: int):
        self.capacity = capacity_bytes
        self.used = 0
        self.d: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        self.evicted = 0

    def exists(self, keys: List[str]) -> List[bool]:
        return [k in self.d for k in keys]

    def put(self, keys: List[str], staging: torch.Tensor, nbytes: int) -> int:
        ok = 0
        for i, k in enumerate(keys):
            if k in self.d:
                self.d.move_to_end(k)
                ok += 1
                continue
            while self.used + nbytes > self.capacity and self.d:
                _, old = self.d.popitem(last=False)
                self.used -= old.numel()
                self.evicted += 1
            if nbytes > self.capacity:
                break
            self.d[k] = staging[i * nbytes:(i + 1) * nbytes].clone()
            self.used += nbytes
            ok += 1
        return ok

    def get(self, keys: List[str], staging: torch.Tensor, nbytes: int) -> int:
        """Copy consecutive hits into staging; return how many leading keys were found."""
        for i, k in enumerate(keys):
            t = self.d.get(k)
            if t is None or t.numel() != nbytes:
                return i
            self.d.move_to_end(k)
            staging[i * nbytes:(i + 1) * nbytes].copy_(t)
        return len(keys)


class MooncakeBackend:
    """Mooncake Store client; staging is registered once for zero-copy put/get."""

    name = "mooncake"

    def __init__(self, staging: torch.Tensor):
        from mooncake.store import MooncakeDistributedStore

        self.store = MooncakeDistributedStore()
        host = _env("PRISM_KV_MC_HOST", "127.0.0.1")
        seg = int(_env("PRISM_KV_MC_SEGMENT_GB", 4.0, float) * (1 << 30))
        master = _env("PRISM_KV_MC_MASTER", "127.0.0.1:50063")
        t0 = time.perf_counter()
        rc = self.store.setup(host, "P2PHANDSHAKE", seg, 64 << 20, "tcp", "", master)
        if rc != 0:
            raise RuntimeError(f"Mooncake setup returned {rc} (master {master})")
        self.base = staging.data_ptr()
        rc = self.store.register_buffer(self.base, staging.numel())
        if rc != 0:
            raise RuntimeError(f"Mooncake register_buffer returned {rc}")
        logger.info(f"kv_store: Mooncake client up in {time.perf_counter() - t0:.2f}s, "
                    f"segment {seg >> 30} GiB, master {master}")

    def exists(self, keys: List[str]) -> List[bool]:
        if not keys:
            return []
        return [r == 1 for r in self.store.batch_is_exist(keys)]

    def put(self, keys: List[str], staging: torch.Tensor, nbytes: int) -> int:
        ptrs = [self.base + i * nbytes for i in range(len(keys))]
        rs = self.store.batch_put_from(keys, ptrs, [nbytes] * len(keys))
        return sum(1 for r in rs if r == 0)

    def get(self, keys: List[str], staging: torch.Tensor, nbytes: int) -> int:
        ptrs = [self.base + i * nbytes for i in range(len(keys))]
        rs = self.store.batch_get_into(keys, ptrs, [nbytes] * len(keys))
        for i, r in enumerate(rs):
            if r != nbytes:
                return i
        return len(keys)


# ----------------------------------------------------------------------------- retention
class KVRetention:
    """One per scheduler process; rebound to a model's pool and tree on each activation."""

    def __init__(self, backend_name: str):
        self.chunk = _env("PRISM_KV_CHUNK", 64, int)
        self.save_evict = _env("PRISM_KV_SAVE_EVICT", 1, int) == 1
        self.deact_budget_s = _env("PRISM_KV_DEACT_BUDGET_S", 5.0, float)
        self.restore_max = _env("PRISM_KV_RESTORE_MAX", 16384, int)
        self.ns_root = _env("PRISM_KV_NS", "prismkv")
        self.stats_dir = os.environ.get("PRISM_KV_STATS_DIR")
        staging_bytes = _env("PRISM_KV_MC_STAGING_MB", 256, int) << 20
        self.staging = torch.empty(staging_bytes, dtype=torch.uint8, pin_memory=True)
        if backend_name == "mooncake":
            self.backend = MooncakeBackend(self.staging)
        elif backend_name == "local":
            self.backend = LocalBackend(int(_env("PRISM_KV_LOCAL_GB", 8.0, float) * (1 << 30)))
        else:
            raise ValueError(f"unknown PRISM_KV_STORE={backend_name}")
        self.known: "OrderedDict[str, None]" = OrderedDict()  # keys this process saved
        self.pool = self.tree = None
        self.model = None
        self.stats = {k: 0 for k in (
            "save_calls", "saved_chunks", "save_skipped", "save_failed", "save_s",
            "deact_saves", "deact_chunks", "deact_s", "deact_truncated",
            "restore_lookups", "restore_hits", "restored_chunks", "restored_tokens",
            "restore_s", "restore_nomem", "restore_short")}
        self.last_log = time.time()

    # -- binding ---------------------------------------------------------------
    def bind(self, model_name: str, pool, tree):
        self.model, self.pool, self.tree = model_name, pool, tree
        self.ns = f"{self.ns_root}/{model_name}/c{self.chunk}"
        k0 = pool.k_buffer[0]
        self.layers = len(pool.k_buffer)
        self.dtype = k0.dtype
        self.device = k0.device
        self.tok_shape = tuple(k0.shape[1:])  # (heads, head_dim)
        self.tok_bytes = int(np.prod(self.tok_shape)) * k0.element_size()
        self.chunk_bytes = 2 * self.layers * self.chunk * self.tok_bytes
        self.batch = max(1, min(self.staging.numel(), GPU_TMP_BYTES) // self.chunk_bytes)
        orig_evict = tree.evict
        tree.evict = lambda num_tokens, cb: self._evict(num_tokens, cb, orig_evict)
        logger.info(f"kv_store: bound {model_name} backend={self.backend.name} chunk={self.chunk} "
                    f"chunk_bytes={self.chunk_bytes} batch={self.batch}")

    # -- GPU <-> staging ---------------------------------------------------------
    def _view(self, n):
        return self.staging[: n * self.chunk_bytes].view(self.dtype).view(
            n, self.layers, 2, self.chunk, *self.tok_shape)

    def _gather(self, idx: torch.Tensor, n: int):
        tmp = torch.empty((n, self.layers, 2, self.chunk) + self.tok_shape,
                          dtype=self.dtype, device=self.device)
        for l in range(self.layers):
            tmp[:, l, 0] = self.pool.k_buffer[l][idx].view(n, self.chunk, *self.tok_shape)
            tmp[:, l, 1] = self.pool.v_buffer[l][idx].view(n, self.chunk, *self.tok_shape)
        self._view(n).copy_(tmp)  # synchronous D2H into pinned staging

    def _scatter(self, idx: torch.Tensor, n: int):
        tmp = self._view(n).to(self.device, non_blocking=False)
        flat = (n * self.chunk,) + self.tok_shape
        for l in range(self.layers):
            self.pool.k_buffer[l][idx] = tmp[:, l, 0].reshape(flat)
            self.pool.v_buffer[l][idx] = tmp[:, l, 1].reshape(flat)

    # -- save --------------------------------------------------------------------
    def _remember(self, keys):
        for k in keys:
            self.known[k] = None
            self.known.move_to_end(k)
        while len(self.known) > 2_000_000:
            self.known.popitem(last=False)

    def save_spans(self, spans, deadline: Optional[float] = None) -> int:
        """spans: [(tokens, indices, k_lo, k_hi)] -> save chunks k_lo..k_hi-1 of each path.
        tokens/indices cover the path from the root to at least chunk k_hi's end."""
        t0 = time.perf_counter()
        C = self.chunk
        todo_keys, todo_idx = [], []
        for tokens, indices, k_lo, k_hi in spans:
            if k_hi <= k_lo:
                continue
            keys = chunk_keys(self.ns, tokens, C, k_hi)
            for k in range(k_lo, k_hi):
                if keys[k] in self.known:
                    self.stats["save_skipped"] += 1
                    continue
                todo_keys.append(keys[k])
                todo_idx.append(indices[k * C:(k + 1) * C])
        # Another worker may already hold these chunks in the shared pool.
        if todo_keys and self.backend.name == "mooncake":
            ex = self.backend.exists(todo_keys)
            self._remember([k for k, e in zip(todo_keys, ex) if e])
            self.stats["save_skipped"] += sum(ex)
            todo = [(k, i) for k, i, e in zip(todo_keys, todo_idx, ex) if not e]
        else:
            todo = list(zip(todo_keys, todo_idx))
        saved = 0
        for b in range(0, len(todo), self.batch):
            if deadline is not None and time.perf_counter() > deadline:
                self.stats["deact_truncated"] += 1
                break
            part = todo[b:b + self.batch]
            keys = [k for k, _ in part]
            idx = torch.cat([i for _, i in part]).to(self.device).long()
            self._gather(idx, len(part))
            ok = self.backend.put(keys, self.staging, self.chunk_bytes)
            if ok < len(part):
                self.stats["save_failed"] += len(part) - ok
            self._remember(keys[:ok] if self.backend.name == "local" else keys)
            saved += ok
        self.stats["save_calls"] += 1
        self.stats["saved_chunks"] += saved
        self.stats["save_s"] += time.perf_counter() - t0
        return saved

    def _path(self, node):
        nodes = []
        while node is not None and node is not self.tree.root_node:
            nodes.append(node)
            node = node.parent
        nodes.reverse()
        tokens = [t for n in nodes for t in n.key]
        indices = torch.cat([n.value for n in nodes]) if nodes else None
        return tokens, indices

    def _evict(self, num_tokens, evict_callback, orig_evict):
        """RadixCache.evict, but each evicted leaf's full chunks are saved before freeing."""
        tree = self.tree
        if tree.disable:
            return
        if not self.save_evict:
            return orig_evict(num_tokens, evict_callback)
        leaves = tree._collect_leaves()
        heapq.heapify(leaves)
        freed, spans, num_evicted = [], [], 0
        C = self.chunk
        while num_evicted < num_tokens and len(leaves):
            x = heapq.heappop(leaves)
            if x == tree.root_node:
                break
            if x.lock_ref > 0:
                continue
            tokens, indices = self._path(x)
            start = len(tokens) - len(x.key)
            k_lo, k_hi = start // C, len(tokens) // C
            if k_hi > k_lo:
                spans.append((tokens, indices, k_lo, k_hi))
            freed.append(x.value)
            num_evicted += len(x.value)
            tree._delete_leaf(x)
            if len(x.parent.children) == 0:
                heapq.heappush(leaves, x.parent)
        if spans:
            try:  # values are freed only after the copy, so their slots still hold this KV
                self.save_spans(spans)
            except Exception as e:  # never break serving over the store
                logger.warning(f"kv_store: save on evict failed: {e!r}")
        for v in freed:
            evict_callback(v)
        self._maybe_log()

    def on_deactivate(self):
        """Save the whole radix tree, most recently used paths first, within the budget."""
        if self.tree is None:
            return
        t0 = time.perf_counter()
        C = self.chunk
        spans = []
        stack = [(self.tree.root_node, [], [])]
        while stack:
            node, toks, vals = stack.pop()
            for child in node.children.values():
                t = toks + list(child.key)
                v = vals + [child.value]
                start, end = len(toks), len(t)
                if end // C > start // C:
                    spans.append((child.last_access_time, t, v, start // C, end // C))
                stack.append((child, t, v))
        spans.sort(key=lambda s: -s[0])
        ready = [(t, torch.cat(v), lo, hi) for _, t, v, lo, hi in spans]
        n = 0
        try:
            n = self.save_spans(ready, deadline=t0 + self.deact_budget_s)
        except Exception as e:
            logger.warning(f"kv_store: save on deactivate failed: {e!r}")
        dt = time.perf_counter() - t0
        self.stats["deact_saves"] += 1
        self.stats["deact_chunks"] += n
        self.stats["deact_s"] += dt
        logger.info(f"kv_store: deactivate {self.model}: saved {n} chunks "
                    f"({n * self.chunk_bytes / (1 << 20):.0f} MiB) in {dt:.2f}s")
        self._log("deactivate")
        self.pool = self.tree = None

    # -- restore -----------------------------------------------------------------
    def restore_waiting(self, waiting_queue):
        """For each waiting request not tried yet, extend its GPU prefix from the store."""
        if self.tree is None or self.tree.disable or not waiting_queue:
            return
        t0 = time.perf_counter()
        budget = self.restore_max
        C = self.chunk
        for r in waiting_queue[:64]:
            if budget < C:
                break
            if getattr(r, "_kv_tried", False):
                continue
            r._kv_tried = True
            key = r.adjust_max_prefix_ids()
            n_full = len(key) // C
            if n_full == 0:
                continue
            value, last_node = self.tree.match_prefix(rid=r.rid, key=key)
            k0 = len(value) // C
            if k0 >= n_full:
                continue
            self.stats["restore_lookups"] += 1
            keys = chunk_keys(self.ns, key, C, n_full)[k0:]
            keys = keys[: budget // C]
            ex = self.backend.exists(keys)
            j = next((i for i, e in enumerate(ex) if not e), len(ex))
            if j == 0:
                continue
            try:
                got = self._restore(key, value, last_node, k0, keys[:j])
            except Exception as e:
                logger.warning(f"kv_store: restore failed: {e!r}")
                got = 0
            if got:
                self.stats["restore_hits"] += 1
                self.stats["restored_chunks"] += got
                self.stats["restored_tokens"] += got * C
                budget -= got * C
            if got < j:
                self.stats["restore_short"] += 1
        self.stats["restore_s"] += time.perf_counter() - t0
        self._maybe_log()

    def _restore(self, key, value, last_node, k0, keys) -> int:
        C, pool, tree = self.chunk, self.pool, self.tree
        need = len(keys) * C
        tree.inc_lock_ref(last_node)  # keep the matched GPU prefix through evictions below
        try:
            idx = pool.alloc(need)
            if idx is None:
                tree.evict(need, pool.free)
                idx = pool.alloc(need)
            if idx is None:
                self.stats["restore_nomem"] += 1
                return 0
            got = 0
            for b in range(0, len(keys), self.batch):
                part = keys[b:b + self.batch]
                ok = self.backend.get(part, self.staging, self.chunk_bytes)
                if ok:
                    self._scatter(idx[(b) * C:(b + ok) * C].long(), ok)
                got += ok
                if ok < len(part):
                    break
            if got < len(keys):
                pool.free(idx[got * C:])
            if got == 0:
                return 0
            new = idx[: got * C]
            if k0 > 0:
                full = torch.cat([value[: k0 * C].to(new.device), new])
            else:
                full = new
            end = (k0 + got) * C
            p = tree.insert(key[:end], full)
            if p > k0 * C:  # positions already on the GPU: drop our duplicate copies
                pool.free(full[k0 * C:p])
            return got
        finally:
            tree.dec_lock_ref(last_node)

    # -- stats -------------------------------------------------------------------
    def _maybe_log(self):
        if time.time() - self.last_log > 30:
            self._log("periodic")

    def _log(self, event):
        self.last_log = time.time()
        s = dict(self.stats, event=event, t=self.last_log, pid=os.getpid(),
                 model=self.model, backend=self.backend.name)
        logger.info("kv_store stats: " + json.dumps(s))
        if self.stats_dir:
            try:
                with open(os.path.join(self.stats_dir, f"kvstats_{os.getpid()}.jsonl"), "a") as f:
                    f.write(json.dumps(s) + "\n")
            except OSError:
                pass


_RETENTION: Optional[KVRetention] = None


def attach(model_name, pool, tree) -> Optional[KVRetention]:
    """Called from Scheduler.update_memory_pool on every activation."""
    global _RETENTION
    backend = os.environ.get("PRISM_KV_STORE", "none")
    if backend in ("", "none") or getattr(tree, "disable", True) or not hasattr(tree, "root_node"):
        return None
    if not hasattr(pool, "k_buffer"):
        return None
    if _RETENTION is None:
        _RETENTION = KVRetention(backend)
    _RETENTION.bind(model_name, pool, tree)
    return _RETENTION
