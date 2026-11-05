"""Opt-in process-safe stage traces; durations are inclusive, not additive.

Each process appends to its own JSONL file. No fsync occurs on the request path.
Set HYBRID_PROFILE_DIR before worker startup. CUDA event timings are supplied
by the connector after its existing completion fence.
"""

from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import threading
import time


class Recorder:
    def __init__(self, directory=None):
        self.enabled = bool(directory)
        self.fd = None
        self.lock = threading.Lock()
        if self.enabled:
            Path(directory).mkdir(parents=True, exist_ok=True)
            self.fd = os.open(str(Path(directory) / f"stages-{os.getpid()}.jsonl"),
                              os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)

    def event(self, stage, duration_ns, **fields):
        if not self.enabled:
            return
        row = {"stage": stage, "duration_ns": duration_ns, "wall_ns": time.time_ns(),
               "pid": os.getpid(), "thread": threading.current_thread().name,
               "inclusive": True, **fields}
        data = (json.dumps(row, separators=(",", ":")) + "\n").encode()
        with self.lock:
            offset = 0
            while offset < len(data):
                offset += os.write(self.fd, data[offset:])

    @contextmanager
    def span(self, stage, **fields):
        if not self.enabled:
            yield fields
            return
        started = time.perf_counter_ns()
        try:
            yield fields
        except BaseException:
            fields["failed"] = True
            raise
        finally:
            self.event(stage, time.perf_counter_ns() - started, **fields)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


@lru_cache(maxsize=4)
def _recorder(directory, pid):
    return Recorder(directory)


def recorder():
    return _recorder(os.getenv("HYBRID_PROFILE_DIR", ""), os.getpid())
