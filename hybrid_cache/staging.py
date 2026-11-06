"""Bounded, explicitly leased CPU slabs for synchronous KV restore.

A lease must not be released until all GPU users of its bytes have completed.
If a CUDA fence fails, the connector leaves that lease outstanding: the pool
then refuses reuse instead of overwriting memory still visible to the device.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading

import torch


@dataclass
class SlabLease:
    pool: "SlabPool"
    tensor: torch.Tensor
    reused: bool
    released: bool = False

    def release(self):
        self.pool.release(self)


class SlabPool:
    """Keep at most one reusable allocation, never exceeding ``max_bytes``.

    The audited connector restores requests serially, so a busy pool is an
    ownership violation, not a reason to allocate a second unbudgeted slab.
    Geometric growth avoids repeated pinned allocations for slightly larger
    prefixes. A growing pool drops its unused old buffer before allocating.
    This bounds the live owned slab; PyTorch may cache freed pinned buffers
    outside the pool. Prewarming the maximum needed size avoids resize peaks.
    """

    def __init__(self, max_bytes: int, *, pin_memory: bool = False, allocator=None):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("positive integer staging budget required")
        self.max_bytes = max_bytes
        self.pin_memory = pin_memory
        self._allocator = allocator or self._allocate
        self._buffer = None
        self._active = None
        self._closed = False
        self._lock = threading.Lock()
        self.allocations = 0
        self.reuses = 0
        self.peak_bytes = 0

    def _allocate(self, size):
        return torch.empty(size, dtype=torch.uint8, pin_memory=self.pin_memory)

    @property
    def capacity_bytes(self):
        return self._buffer.numel() if self._buffer is not None else 0

    def acquire(self, size: int) -> SlabLease:
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= self.max_bytes:
            raise ValueError("restore exceeds host staging budget")
        with self._lock:
            if self._closed:
                raise RuntimeError("staging pool is closed")
            if self._active is not None:
                raise RuntimeError("previous staging lease has no completion fence")
            reused = self.capacity_bytes >= size
            if not reused:
                capacity = min(self.max_bytes, max(size, self.capacity_bytes * 2))
                self._buffer = None
                buffer = self._allocator(capacity)
                if (buffer.device.type != "cpu" or buffer.dtype != torch.uint8
                        or buffer.ndim != 1 or not buffer.is_contiguous()
                        or buffer.numel() != capacity
                        or (self.pin_memory and not buffer.is_pinned())):
                    raise ValueError("invalid owned staging allocation")
                self._buffer = buffer
                self.allocations += 1
                self.peak_bytes = max(self.peak_bytes, capacity)
            else:
                self.reuses += 1
            lease = SlabLease(self, self._buffer[:size], reused)
            self._active = lease
            return lease

    def release(self, lease: SlabLease):
        with self._lock:
            if self._active is not lease or lease.released:
                raise RuntimeError("staging lease is not active")
            lease.released = True
            self._active = None

    def close(self):
        with self._lock:
            if self._active is not None:
                # Retain ownership when an earlier CUDA fence did not finish.
                raise RuntimeError("cannot close staging before completion fence")
            self._closed = True
            self._buffer = None

    def prewarm(self, size: int):
        """Allocate and touch bytes at worker startup, before any GPU reader."""
        lease = self.acquire(size)
        try:
            lease.tensor.zero_()
        finally:
            lease.release()


def copy_segments(destination, segments):
    """Copy validated byte segments without a NumPy wrapper per KV block.

    Python's buffer assignment performs the copy directly. Immutable payload
    views remain owned by the caller until assembly finishes. Only the CPU
    slab is written here; GPU writes still follow complete prefix validation.
    """
    target = memoryview(destination).cast("B")
    offset = 0
    for data in segments:
        source = (data if isinstance(data, memoryview) and data.format == "B" and data.ndim == 1
                  else memoryview(data).cast("B"))
        end = offset + len(source)
        if end > len(target):
            raise ValueError("staging segment exceeds destination")
        target[offset:end] = source
        offset = end
    if offset != len(target):
        raise ValueError("staging segments do not fill destination")
    return offset
