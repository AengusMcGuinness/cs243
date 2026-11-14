"""Cross-process physical allocation ledger for the controlled scaling profile.

The ledger charges resident weights plus real ballast and *mapped* KV pages,
including unused cached pages. It must never be inferred from live token count.
An entire allocation holds a GPU lock so availability and mapping are atomic
across engines. State is per case; a crashed owner is deliberately not reclaimed
until the whole server exits (fail closed, CUDA cleanup must be established).
"""

import contextlib
import fcntl
import json
import os
import threading
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, directory, gpu, capacity_bytes):
        self.path = Path(directory) / f"gpu-{gpu}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.capacity = int(capacity_bytes)
        if self.capacity <= 0:
            raise ValueError("Positive capacity required")
        self._lock = threading.RLock()
        self._local = threading.local()

    @contextlib.contextmanager
    def transaction(self):
        with self._lock:
            if getattr(self._local, "state", None) is not None:
                yield self._local.state
                return
            with self.path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = json.loads(self.path.read_text()) if self.path.exists() else {
                    "capacity_bytes": self.capacity, "owners": {}}
                if state["capacity_bytes"] != self.capacity:
                    raise ValueError("Inconsistent shared GPU budget")
                self._local.state = state
                try:
                    yield state
                finally:
                    # Persist successful reservations even if a later operation
                    # fails; never erase allocations that CUDA may still own.
                    temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
                    temporary.write_text(json.dumps(state, sort_keys=True) + "\n")
                    temporary.replace(self.path)
                    self._local.state = None
                    fcntl.flock(lock, fcntl.LOCK_UN)

    def remaining(self):
        with self.transaction() as state:
            return self.capacity - sum(state["owners"].values())

    def change(self, owner, delta):
        if not isinstance(delta, int):
            raise ValueError("Byte charges must be integers")
        with self.transaction() as state:
            value = state["owners"].get(owner, 0) + delta
            if value < 0:
                raise ValueError("Release exceeds reservation")
            if delta > self.capacity - sum(state["owners"].values()):
                raise BudgetExceeded(f"GPU budget exhausted for {owner}")
            if value:
                state["owners"][owner] = value
            else:
                state["owners"].pop(owner, None)


def physical_offsets(logical_offsets, group_pages=1):
    """Keep native 2 MiB CUDA pages, grouping three for SmolLM's 384-byte cell.

6 MiB is divisible by 384; 2 MiB is not. Only Python slab bookkeeping changes.
The CUDA address alignment and cuMemCreate allocation size remain 2 MiB.
"""
    if group_pages not in (1, 3):
        raise ValueError("Only audited one/three-page slab geometries supported")
    slab = group_pages * 2**21
    if any(offset < 0 or offset % slab for offset in logical_offsets):
        raise ValueError("Unaligned logical slab offset")
    return [offset + part * 2**21 for offset in logical_offsets for part in range(group_pages)]
