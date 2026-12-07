"""Per-step instrumentation for the Prism scheduler (PRISM_STEP_LOG=1).

Each scheduler process (one per GPU) appends a JSON line after every forward step:
  {"t": <unix>, "gpu": <int>, "model": <str>, "step": "prefill"|"decode"|"mixed",
   "step_ms": <float>, "batch_size": <int>, "kv_tokens": <int>}

The log file is PRISM_STEP_LOG_DIR/<run_name>_steplog_g<gpu>.jsonl.  If PRISM_STEP_LOG_DIR
is unset, writes to /tmp.  PRISM_STEP_LOG_RUN sets the run name (default "run").

Overhead: one json.dumps + one file write per step (~0.02 ms on NVMe).  The file handle
is opened once and flushed every FLUSH_INTERVAL lines.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

ENABLED = os.environ.get("PRISM_STEP_LOG", "0") == "1"
_FLUSH_INTERVAL = 50


class StepLogger:
    """One per scheduler process."""

    def __init__(self, gpu_id: int, model_name: str):
        self.gpu_id = gpu_id
        self.model_name = model_name
        self._fh: Optional[object] = None
        self._count = 0
        if ENABLED:
            d = os.environ.get("PRISM_STEP_LOG_DIR", "/tmp")
            run = os.environ.get("PRISM_STEP_LOG_RUN", "run")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{run}_steplog_g{gpu_id}.jsonl")
            self._fh = open(path, "a")

    def log(self, step_type: str, step_ms: float, batch_size: int, kv_tokens: int):
        if self._fh is None:
            return
        self._fh.write(json.dumps({
            "t": time.time(),
            "gpu": self.gpu_id,
            "model": self.model_name,
            "step": step_type,
            "step_ms": round(step_ms, 3),
            "batch_size": batch_size,
            "kv_tokens": kv_tokens,
        }) + "\n")
        self._count += 1
        if self._count % _FLUSH_INTERVAL == 0:
            self._fh.flush()

    def rebind(self, model_name: str):
        self.model_name = model_name

    def close(self):
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None
