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
  PRISM_KV_ASYNC          1: put saved chunks to the store from a background thread;
                          the scheduler thread only copies them GPU -> pinned CPU (0)
  PRISM_KV_SAVE_SLOTS     64 MiB pinned save buffers per process (3); a save waits
                          for a free one
  PRISM_KV_PREFETCH       1: read a waiting request's chunks from the store in the
                          background when it is first seen; the scheduler then only
                          copies them to the GPU (0)
  PRISM_KV_PF_MB          pinned prefetch buffer per process (512)
  PRISM_KV_PF_BLOCK       wait for unfinished prefetches of the first N waiting requests (64)
  PRISM_KV_WRITE_THROUGH  1: also save each finished request's prompt chunks (needs
                          PRISM_KV_ASYNC=1 to keep the put off the scheduler thread)
  PRISM_KV_NS             key namespace, e.g. the run name ("prismkv")
  PRISM_KV_STATS_DIR      if set, append JSON stats lines to kvstats_<pid>.jsonl
"""
from __future__ import annotations

import hashlib
import heapq
import json
import logging
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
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

    def register(self, buf: torch.Tensor):
        pass

    def put(self, keys: List[str], buf: torch.Tensor, nbytes: int) -> List[bool]:
        ok = []
        for i, k in enumerate(keys):
            if k in self.d:
                self.d.move_to_end(k)
                ok.append(True)
                continue
            while self.used + nbytes > self.capacity and self.d:
                _, old = self.d.popitem(last=False)
                self.used -= old.numel()
                self.evicted += 1
            if nbytes > self.capacity:
                ok.append(False)
                continue
            self.d[k] = buf[i * nbytes:(i + 1) * nbytes].clone()
            self.used += nbytes
            ok.append(True)
        return ok

    def get_at(self, keys: List[str], buf: torch.Tensor, offsets: List[int], nbytes: int) -> int:
        for i, (k, o) in enumerate(zip(keys, offsets)):
            t = self.d.get(k)
            if t is None or t.numel() != nbytes:
                return i
            self.d.move_to_end(k)
            buf[o:o + nbytes].copy_(t)
        return len(keys)

    def get(self, keys: List[str], buf: torch.Tensor, nbytes: int) -> int:
        """Copy consecutive hits into buf; return how many leading keys were found."""
        for i, k in enumerate(keys):
            t = self.d.get(k)
            if t is None or t.numel() != nbytes:
                return i
            self.d.move_to_end(k)
            buf[i * nbytes:(i + 1) * nbytes].copy_(t)
        return len(keys)


class MooncakeBackend:
    """Mooncake Store client; the pinned buffers are registered once for zero-copy put/get."""

    name = "mooncake"

    def __init__(self):
        from mooncake.store import MooncakeDistributedStore

        self.store = MooncakeDistributedStore()
        host = _env("PRISM_KV_MC_HOST", "127.0.0.1")
        seg = int(_env("PRISM_KV_MC_SEGMENT_GB", 4.0, float) * (1 << 30))
        master = _env("PRISM_KV_MC_MASTER", "127.0.0.1:50063")
        t0 = time.perf_counter()
        rc = self.store.setup(host, "P2PHANDSHAKE", seg, 64 << 20, "tcp", "", master)
        if rc != 0:
            raise RuntimeError(f"Mooncake setup returned {rc} (master {master})")
        logger.info(f"kv_store: Mooncake client up in {time.perf_counter() - t0:.2f}s, "
                    f"segment {seg >> 30} GiB, master {master}")

    def register(self, buf: torch.Tensor):
        rc = self.store.register_buffer(buf.data_ptr(), buf.numel())
        if rc != 0:
            raise RuntimeError(f"Mooncake register_buffer returned {rc}")

    def exists(self, keys: List[str]) -> List[bool]:
        if not keys:
            return []
        return [r == 1 for r in self.store.batch_is_exist(keys)]

    def put(self, keys: List[str], buf: torch.Tensor, nbytes: int) -> List[bool]:
        base = buf.data_ptr()
        ptrs = [base + i * nbytes for i in range(len(keys))]
        rs = self.store.batch_put_from(keys, ptrs, [nbytes] * len(keys))
        return [r == 0 for r in rs]

    def get_at(self, keys: List[str], buf: torch.Tensor, offsets: List[int], nbytes: int) -> int:
        base = buf.data_ptr()
        rs = self.store.batch_get_into(keys, [base + o for o in offsets], [nbytes] * len(keys))
        for i, r in enumerate(rs):
            if r != nbytes:
                return i
        return len(keys)

    def get(self, keys: List[str], buf: torch.Tensor, nbytes: int) -> int:
        base = buf.data_ptr()
        ptrs = [base + i * nbytes for i in range(len(keys))]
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
        # Save path: the scheduler thread gathers a batch into a free slot (GPU -> pinned
        # CPU, before the slots are freed) and, with PRISM_KV_ASYNC=1, a background thread
        # checks which chunks the store already has and puts the rest. Restores use their
        # own buffer, so they never touch a slot that is still being put.
        self.async_save = _env("PRISM_KV_ASYNC", 0, int) == 1
        # Write-through: save a finished request's prompt chunks right away (async put), so
        # the store holds every cached prefix, GPU-resident or not, and works as a global
        # index of prefixes (kv_conductor.py reads it to estimate each request's prefill).
        self.write_through = _env("PRISM_KV_WRITE_THROUGH", 0, int) == 1
        nslots = _env("PRISM_KV_SAVE_SLOTS", 3, int)
        self.slots = [torch.empty(GPU_TMP_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(nslots)]
        self.free_slots: "queue.Queue[int]" = queue.Queue()
        for i in range(nslots):
            self.free_slots.put(i)
        self.restore_buf = torch.empty(GPU_TMP_BYTES, dtype=torch.uint8, pin_memory=True)
        if backend_name == "mooncake":
            self.backend = MooncakeBackend()
        elif backend_name == "local":
            self.backend = LocalBackend(int(_env("PRISM_KV_LOCAL_GB", 8.0, float) * (1 << 30)))
        else:
            raise ValueError(f"unknown PRISM_KV_STORE={backend_name}")
        # Prefetch (PRISM_KV_PREFETCH=1): a waiting request's stored chunks are read into
        # pinned slots by a background thread when the request is first seen; at
        # scheduling time only the copy to the GPU remains.
        self.prefetch = _env("PRISM_KV_PREFETCH", 0, int) == 1
        bufs = self.slots + [self.restore_buf]
        if self.prefetch:
            self.pf_buf = torch.empty(_env("PRISM_KV_PF_MB", 512, int) << 20, dtype=torch.uint8, pin_memory=True)
            bufs.append(self.pf_buf)
            # decode role: fetches may poll for in-flight puts, so allow more at once
            self.pf_exec = ThreadPoolExecutor(max_workers=8 if os.environ.get("PRISM_PD_ROLE") == "decode" else 2,
                                              thread_name_prefix="kv_store_pf")
            self.pf_jobs = {}  # id(req) -> (req, job)
            self.pf_free: List[int] = []
        # Prefill/decode disaggregation (pd_proxy.py). A prefill-pool server writes every
        # finished prompt through to the store. A decode-pool server reads it back as a
        # prefix hit: a request whose chunks are still being fetched is held out of the
        # waiting queue (pd_hold) until the fetch ends, so the decode batch never waits on
        # it; the fetch polls the store for up to PRISM_PD_WAIT_S for chunks still being put.
        self.pd_role = os.environ.get("PRISM_PD_ROLE", "")
        self.pd_wait = _env("PRISM_PD_WAIT_S", 2.0, float)
        self.pd_hold: list = []
        # PRISM_RESTORE_RETRY=1: on restore_nomem, clear _kv_tried so the request
        # is retried next cycle instead of pending forever. After _retry_max failures
        # or _retry_timeout_s, fall back to normal prefill (mark _kv_tried=True).
        # In PD decode mode there is no prefill fallback, so retry indefinitely.
        self.restore_retry = _env("PRISM_RESTORE_RETRY", 0, int) == 1
        self._retry_max = _env("PRISM_RESTORE_RETRY_MAX", 60, int)
        self._retry_timeout_s = _env("PRISM_RESTORE_RETRY_TIMEOUT_S", 120.0, float)
        # PRISM_VALVE_ON_RESTORE=1: on restore_nomem, post a valve request() for the
        # needed GB so other models' Relief evicts cached prefixes and trims pages.
        self.valve_on_restore = _env("PRISM_VALVE_ON_RESTORE", 0, int) == 1
        if self.pd_role == "decode" and not self.prefetch:
            raise ValueError("PRISM_PD_ROLE=decode needs PRISM_KV_PREFETCH=1")
        for b in bufs:
            self.backend.register(b)
        self.known: "OrderedDict[str, None]" = OrderedDict()  # keys this process saved
        self.pool = self.tree = None
        self.model = None
        self.stats = {k: 0 for k in (
            "save_calls", "saved_chunks", "save_skipped", "save_failed", "save_s",
            "gather_s", "slot_wait_s", "put_s", "exists_s", "put_jobs",
            "deact_saves", "deact_chunks", "deact_s", "deact_truncated",
            "restore_lookups", "restore_hits", "restored_chunks", "restored_tokens",
            "restore_s", "restore_get_s", "restore_nomem", "restore_short",
            "restore_retry_requeued", "restore_retry_gave_up", "restore_valve_requests",
            "pf_started", "pf_ready", "pf_waited", "pf_wait_s", "pf_noslot", "pf_discarded",
            "wt_requests", "pd_held", "pd_hold_s", "pd_short", "pd_poll_s")}
        self.last_log = time.time()
        if self.async_save:
            self.jobs: "queue.Queue" = queue.Queue()
            threading.Thread(target=self._put_worker, daemon=True, name="kv_store_put").start()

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
        self.batch = max(1, GPU_TMP_BYTES // self.chunk_bytes)
        if self.prefetch:
            for _, job in self.pf_jobs.values():
                job.future.result()
            self.pf_jobs = {}
            self.pf_free = list(range(self.pf_buf.numel() // self.chunk_bytes))
        orig_evict = tree.evict
        tree.evict = lambda num_tokens, cb: self._evict(num_tokens, cb, orig_evict)
        if self.write_through:
            orig_finished = tree.cache_finished_req

            def cache_finished_req(req, token_ids=None):
                orig_finished(req, token_ids)
                try:
                    self._write_through(req)
                except Exception as e:
                    logger.warning(f"kv_store: write-through failed: {e!r}")
            tree.cache_finished_req = cache_finished_req
        logger.info(f"kv_store: bound {model_name} backend={self.backend.name} chunk={self.chunk} "
                    f"chunk_bytes={self.chunk_bytes} batch={self.batch}")

    # -- GPU <-> staging ---------------------------------------------------------
    def _view(self, buf, n):
        return buf[: n * self.chunk_bytes].view(self.dtype).view(
            n, self.layers, 2, self.chunk, *self.tok_shape)

    def _gather(self, idx: torch.Tensor, n: int, buf):
        tmp = torch.empty((n, self.layers, 2, self.chunk) + self.tok_shape,
                          dtype=self.dtype, device=self.device)
        for l in range(self.layers):
            tmp[:, l, 0] = self.pool.k_buffer[l][idx].view(n, self.chunk, *self.tok_shape)
            tmp[:, l, 1] = self.pool.v_buffer[l][idx].view(n, self.chunk, *self.tok_shape)
        self._view(buf, n).copy_(tmp)  # synchronous D2H into pinned memory

    def _scatter(self, idx: torch.Tensor, n: int):
        tmp = self._view(self.restore_buf, n).to(self.device, non_blocking=False)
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
        todo = list(zip(todo_keys, todo_idx))
        queued = 0
        for b in range(0, len(todo), self.batch):
            if deadline is not None and time.perf_counter() > deadline:
                self.stats["deact_truncated"] += 1
                break
            part = todo[b:b + self.batch]
            keys = [k for k, _ in part]
            idx = torch.cat([i for _, i in part]).to(self.device).long()
            tw = time.perf_counter()
            slot = self.free_slots.get()  # blocks only if every slot is still being put
            tg = time.perf_counter()
            self.stats["slot_wait_s"] += tg - tw
            self._gather(idx, len(part), self.slots[slot])
            self.stats["gather_s"] += time.perf_counter() - tg
            job = (slot, keys, self.chunk_bytes)
            if self.async_save:
                self.jobs.put(job)
            else:
                self._put_job(job)
            queued += len(part)
        self.stats["save_calls"] += 1
        self.stats["save_s"] += time.perf_counter() - t0
        return queued

    def _put_job(self, job):
        """Skip chunks the store already holds (another worker may have saved them), put
        the rest from the slot, then release the slot."""
        slot, keys, nbytes = job
        buf = self.slots[slot]
        try:
            t0 = time.perf_counter()
            if self.backend.name == "mooncake":
                ex = self.backend.exists(keys)
            else:
                ex = [False] * len(keys)
            t1 = time.perf_counter()
            self.stats["exists_s"] += t1 - t0
            # put needs each key's bytes at i * nbytes, so compact the new ones to the front
            new = [i for i, e in enumerate(ex) if not e]
            if len(new) < len(keys):
                # The slots were made in the scheduler's inference mode; an in-place copy
                # on this thread must run in inference mode too, or it raises (which lost
                # every partly-stored batch's put).
                with torch.inference_mode():
                    for j, i in enumerate(new):
                        if j != i:
                            buf[j * nbytes:(j + 1) * nbytes].copy_(buf[i * nbytes:(i + 1) * nbytes])
            new_keys = [keys[i] for i in new]
            ok = self.backend.put(new_keys, buf, nbytes) if new_keys else []
            self.stats["put_s"] += time.perf_counter() - t1
            self.stats["put_jobs"] += 1
            self.stats["save_skipped"] += len(keys) - len(new)
            self.stats["saved_chunks"] += sum(ok)
            self.stats["save_failed"] += len(ok) - sum(ok)
            self._remember([k for k, e in zip(keys, ex) if e] + [k for k, o in zip(new_keys, ok) if o])
        except Exception as e:
            logger.warning(f"kv_store: put failed: {e!r}")
        finally:
            self.free_slots.put(slot)

    def _put_worker(self):
        while True:
            self._put_job(self.jobs.get())

    def flush(self, timeout=60.0):
        """Wait until every queued put has finished (tests)."""
        end = time.time() + timeout
        while self.free_slots.qsize() < len(self.slots) and time.time() < end:
            time.sleep(0.001)

    def _write_through(self, req):
        """Save the full chunks of a finished request's prompt that the store lacks."""
        tokens = list(req.origin_input_ids)
        n = len(tokens) // self.chunk
        if n == 0:
            return
        value, _ = self.tree.match_prefix(key=tokens)
        n = min(n, len(value) // self.chunk)
        if n:
            self.save_spans([(tokens, value, 0, n)])
            self.stats["wt_requests"] += 1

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
        logger.info(f"kv_store: deactivate {self.model}: copied out {n} chunks "
                    f"({n * self.chunk_bytes / (1 << 20):.0f} MiB) in {dt:.2f}s")
        self._log("deactivate")
        self.pool = self.tree = None

    # -- restore -----------------------------------------------------------------
    def restore_waiting(self, waiting_queue):
        """For each waiting request not tried yet, extend its GPU prefix from the store."""
        if self.tree is None or self.tree.disable or not waiting_queue:
            return
        if self.prefetch:
            return self._restore_waiting_prefetch(waiting_queue)
        t0 = time.perf_counter()
        budget = self.restore_max
        C = self.chunk
        now = time.time()
        for r in waiting_queue[:64]:
            if budget < C:
                break
            if getattr(r, "_kv_tried", False):
                continue
            if getattr(r, "_kv_retry_after", 0) > now:
                continue  # backoff: wait before retrying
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
            else:
                self._handle_restore_nomem(r, len(keys) * C)
            if got < j:
                self.stats["restore_short"] += 1
        self.stats["restore_s"] += time.perf_counter() - t0
        self._maybe_log()

    # Backoff between restore retries: start at 1 s, double each time, cap at 10 s.
    _RETRY_BACKOFF_INIT = 1.0
    _RETRY_BACKOFF_MAX = 10.0

    def _handle_restore_nomem(self, r, need_tokens):
        """PRISM_RESTORE_RETRY / PRISM_VALVE_ON_RESTORE: on restore_nomem, optionally
        retry the request and/or post a valve request for the needed memory."""
        if not self.restore_retry and not self.valve_on_restore:
            return
        count = getattr(r, "_kv_nomem_count", 0) + 1
        r._kv_nomem_count = count
        if not hasattr(r, "_kv_nomem_t0"):
            r._kv_nomem_t0 = time.time()
        elapsed = time.time() - r._kv_nomem_t0
        # Valve request: tell other models on this GPU to free memory.
        if self.valve_on_restore:
            try:
                pool = self.pool
                tok_bytes = getattr(pool, "cell_size", 0) * 2 * getattr(pool, "layer_num", 0)
                if tok_bytes > 0:
                    need_gb = need_tokens * tok_bytes / (1 << 30)
                    gpu_id = getattr(pool, "gpu_id", None)
                    if gpu_id is not None:
                        from sglang.srt.mem_cache import mem_valve as _mem_valve
                        _mem_valve.request(gpu_id, need_gb)
                        self.stats["restore_valve_requests"] += 1
                        logger.info(f"kv_store: valve request for {need_gb:.2f} GB on GPU {gpu_id} "
                                    f"(restore_nomem #{count}, {elapsed:.1f}s)")
            except Exception as e:
                logger.warning(f"kv_store: valve_on_restore failed: {e!r}")
        # Retry: clear _kv_tried so restore_waiting tries again after a backoff.
        # Same cap for all modes (including PD decode): fall back to recompute.
        if self.restore_retry:
            if count < self._retry_max and elapsed < self._retry_timeout_s:
                r._kv_tried = False
                # Exponential backoff: don't re-fetch from the store every cycle.
                backoff = min(self._RETRY_BACKOFF_INIT * (2 ** (count - 1)),
                              self._RETRY_BACKOFF_MAX)
                r._kv_retry_after = time.time() + backoff
                self.stats["restore_retry_requeued"] += 1
            else:
                # Give up: let the request fall through to normal prefill recompute.
                self.stats["restore_retry_gave_up"] += 1
                logger.warning(f"kv_store: restore retry gave up after {count} attempts / "
                               f"{elapsed:.1f}s, falling back to recompute")

    # -- prefetch ------------------------------------------------------------------
    # Wait for an unfinished prefetch only for the first PF_BLOCK requests. Requests reach
    # the engine right before they are scheduled (they queue in Prism's GPU scheduler), so
    # with a small value most requests are scheduled before their read finishes and lose the
    # restore (first runs used 4: 1,384 of 4,136 prefetches discarded). Waiting for all
    # admitted requests still overlaps their reads with each other.
    PF_BLOCK_FIRST = _env("PRISM_KV_PF_BLOCK", 64, int)

    def pd_release(self, waiting_queue, all_held=False):
        """Decode role: put held requests whose fetch has ended (or all, before a
        deactivation) back at the head of the waiting queue. Called at the top of
        get_new_batch_prefill, which returns early on an empty queue."""
        if not self.pd_hold:
            return
        back = [r for r in self.pd_hold
                if all_held or id(r) not in self.pf_jobs or self.pf_jobs[id(r)][1].future.done()]
        if back:
            now = time.time()
            for r in back:
                self.pd_hold.remove(r)
                self.stats["pd_hold_s"] += now - r._pd_t0
            waiting_queue[:0] = back

    def _restore_waiting_prefetch(self, waiting_queue):
        t0 = time.perf_counter()
        now = time.time()
        C, budget, live = self.chunk, self.restore_max, {id(r) for r in self.pd_hold}
        for i, r in enumerate(list(waiting_queue[:64])):
            live.add(id(r))
            if getattr(r, "_kv_tried", False) or budget < C:
                continue
            if getattr(r, "_kv_retry_after", 0) > now:
                continue  # backoff: wait before retrying
            ent = self.pf_jobs.get(id(r))
            if ent is None:
                job = self._start_prefetch(r)
                if job is None:
                    r._kv_tried = True
                    continue
                self.pf_jobs[id(r)] = (r, job)
            else:
                job = ent[1]
            if not job.future.done():
                if self.pd_role == "decode":  # KV still arriving from the prefill pool
                    waiting_queue.remove(r)
                    r._pd_t0 = time.time()
                    self.pd_hold.append(r)
                    self.stats["pd_held"] += 1
                    continue
                if i >= self.PF_BLOCK_FIRST:
                    continue
                tw = time.perf_counter()
                job.future.result()  # never longer than the synchronous read it replaces
                self.stats["pf_wait_s"] += time.perf_counter() - tw
                self.stats["pf_waited"] += 1
            else:
                self.stats["pf_ready"] += 1
            r._kv_tried = True
            del self.pf_jobs[id(r)]
            try:
                got = self._apply_prefetch(r, job)
            except Exception as e:
                logger.warning(f"kv_store: prefetch apply failed: {e!r}")
                self._release(job)
                got = 0
            if got:
                self.stats["restore_hits"] += 1
                self.stats["restored_chunks"] += got
                self.stats["restored_tokens"] += got * C
                budget -= got * C
            elif job.got > 0:
                # Prefetch succeeded but GPU alloc failed (restore_nomem).
                self._handle_restore_nomem(r, job.got * C)
        for rid in [k for k in self.pf_jobs if k not in live]:  # left the queue unrestored
            if self.pf_jobs[rid][1].future.done():
                self._release(self.pf_jobs.pop(rid)[1])
                self.stats["pf_discarded"] += 1
        self.stats["restore_s"] += time.perf_counter() - t0
        self._maybe_log()

    def _start_prefetch(self, r):
        C = self.chunk
        key = r.adjust_max_prefix_ids()
        n_full = len(key) // C
        if n_full == 0:
            return None
        value, _ = self.tree.match_prefix(rid=r.rid, key=key)
        k0 = len(value) // C
        if k0 >= n_full:
            return None
        self.stats["restore_lookups"] += 1
        keys = chunk_keys(self.ns, key, C, n_full)[k0:][: max(1, self.restore_max // C)]
        n = min(len(keys), len(self.pf_free))
        if n == 0:
            self.stats["pf_noslot"] += 1
            return None
        job = SimpleNamespace(k0=k0, keys=keys[:n], slots=[self.pf_free.pop() for _ in range(n)],
                              nbytes=self.chunk_bytes, got=0, to_end=(k0 + n == n_full))
        job.future = self.pf_exec.submit(self._pf_fetch, job)
        self.stats["pf_started"] += 1
        return job

    def _pf_fetch(self, job):
        try:
            ex = self.backend.exists(job.keys)
            j = next((i for i, e in enumerate(ex) if not e), len(ex))
            if self.pd_role == "decode":
                # The prefill server's put may still be in flight. Its last chunk can be
                # one the prefill side never had: the decode prompt ends with the first
                # output token, which may complete a chunk.
                need = len(job.keys) - (1 if job.to_end and len(job.keys) > 1 else 0)
                tp, end = time.perf_counter(), time.time() + self.pd_wait
                while j < need and time.time() < end:
                    time.sleep(0.01)
                    ex = self.backend.exists(job.keys)
                    j = next((i for i, e in enumerate(ex) if not e), len(ex))
                self.stats["pd_poll_s"] += time.perf_counter() - tp
                if j < need:
                    self.stats["pd_short"] += 1
            if j:
                tg = time.perf_counter()
                job.got = self.backend.get_at(job.keys[:j], self.pf_buf,
                                              [s * job.nbytes for s in job.slots[:j]], job.nbytes)
                self.stats["restore_get_s"] += time.perf_counter() - tg
        except Exception as e:
            logger.warning(f"kv_store: prefetch read failed: {e!r}")
            job.got = 0
        return job.got

    def _release(self, job):
        self.pf_free.extend(job.slots)
        job.slots = []

    def _apply_prefetch(self, r, job) -> int:
        """Copy the prefetched chunks that extend the request's current GPU prefix."""
        C, pool, tree, cb = self.chunk, self.pool, self.tree, self.chunk_bytes
        if job.got == 0:
            self._release(job)
            return 0
        key = r.adjust_max_prefix_ids()
        value, last_node = tree.match_prefix(rid=r.rid, key=key)
        k1 = len(value) // C
        lo = k1 - job.k0  # the GPU prefix may have grown (or shrunk) since the prefetch began
        if lo < 0 or lo >= job.got:
            self._release(job)
            return 0
        use = job.got - lo
        tree.inc_lock_ref(last_node)
        try:
            idx = pool.alloc(use * C)
            if idx is None:
                tree.evict(use * C, pool.free)
                idx = pool.alloc(use * C)
            if idx is None:
                self.stats["restore_nomem"] += 1
                return 0
            shape = (self.layers, 2, C) + self.tok_shape
            flat_n = lambda n: (n * C,) + self.tok_shape
            for b in range(0, use, self.batch):
                n = min(self.batch, use - b)
                tmp = torch.empty((n,) + shape, dtype=self.dtype, device=self.device)
                for i in range(n):
                    s = job.slots[lo + b + i]
                    tmp[i].copy_(self.pf_buf[s * cb:(s + 1) * cb].view(self.dtype).view(shape), non_blocking=True)
                part = idx[b * C:(b + n) * C].long()
                for l in range(self.layers):
                    pool.k_buffer[l][part] = tmp[:, l, 0].reshape(flat_n(n))
                    pool.v_buffer[l][part] = tmp[:, l, 1].reshape(flat_n(n))
            torch.cuda.current_stream(self.device).synchronize()  # slots are reused after this
            full = torch.cat([value[: k1 * C].to(idx.device), idx]) if k1 > 0 else idx
            p = tree.insert(key[: (k1 + use) * C], full)
            if p > k1 * C:
                pool.free(full[k1 * C:p])
            return use
        finally:
            tree.dec_lock_ref(last_node)
            self._release(job)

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
                tg = time.perf_counter()
                ok = self.backend.get(part, self.restore_buf, self.chunk_bytes)
                self.stats["restore_get_s"] += time.perf_counter() - tg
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
                 model=self.model, backend=self.backend.name,
                 pf_block=self.PF_BLOCK_FIRST if self.prefetch else None)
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
