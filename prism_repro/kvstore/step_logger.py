"""Per-step instrumentation for the Prism scheduler (PRISM_STEP_LOG=1).

Each scheduler process (one per GPU) appends a JSON line after every forward step:
  {"t": <unix>, "gpu": <int>, "model": <str>, "step": "prefill"|"decode"|"mixed",
   "step_ms": <float>, "batch_size": <int>, "kv_tokens": <int>,
   "tpot_ms": <float|null>, "kv_limit": <float|null>}

tpot_ms: experienced inter-token time for this model (wall time since its last
  decode step, in ms). null for the first decode step or for prefill steps.
kv_limit: current AIMD KV token limit for this model (null when unlimited or off).

The log file is PRISM_STEP_LOG_DIR/<run_name>_steplog_g<gpu>.jsonl.  If PRISM_STEP_LOG_DIR
is unset, writes to /tmp.  PRISM_STEP_LOG_RUN sets the run name (default "run").

Overhead: one json.dumps + one file write per step (~0.02 ms on NVMe).  The file handle
is opened once and flushed every FLUSH_INTERVAL lines.
"""
from __future__ import annotations

import json
import os
import sys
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
        self._last_decode_t: dict[str, float] = {}  # per model
        if ENABLED:
            d = os.environ.get("PRISM_STEP_LOG_DIR", "/tmp")
            run = os.environ.get("PRISM_STEP_LOG_RUN", "run")
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{run}_steplog_g{gpu_id}.jsonl")
            self._fh = open(path, "a")

    def log(self, step_type: str, step_ms: float, batch_size: int, kv_tokens: int,
            kv_limit: Optional[float] = None):
        if self._fh is None:
            return
        now = time.time()
        model = self.model_name
        # Compute experienced TPOT for this model
        tpot_ms = None
        if step_type in ("decode", "mixed"):
            prev = self._last_decode_t.get(model)
            if prev is not None:
                tpot_ms = round((now - prev) * 1000.0, 3)
            self._last_decode_t[model] = now
        # Format kv_limit
        kv_lim_out = None
        if kv_limit is not None and kv_limit < sys.maxsize / 2:
            kv_lim_out = round(kv_limit, 0)
        self._fh.write(json.dumps({
            "t": now,
            "gpu": self.gpu_id,
            "model": model,
            "step": step_type,
            "step_ms": round(step_ms, 3),
            "batch_size": batch_size,
            "kv_tokens": kv_tokens,
            "tpot_ms": tpot_ms,
            "kv_limit": kv_lim_out,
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
