"""Per-model AIMD admission controller (PRISM_TPOT_CAP=1).

Problem: with KV prefixes restored from the store, prefills are cheap, so busy
models admit too many long decodes.  At 3x, model_4 ran 37 concurrent decodes
vs 19 and experienced TPOT rose from ~45 ms to ~75 ms, past its ~50 ms SLO.

Design (v2 — replaces the GPU-wide on/off gate from Session 5):

Signal: per MODEL, the experienced inter-token time = wall time between
  consecutive decode steps of that model (includes waiting behind co-located
  models).  Rolling p90 over a ~2 s window.

Target: each model's OWN TPOT SLO (base_long.json tpot_ms * 2) *
  PRISM_TPOT_MARGIN (default 0.9).  No GPU-wide min.

Actuator: an adaptive per-model limit on running decode KV tokens (AIMD).
  - Start unlimited (sys.maxsize) until the first violation.
  - Over target: limit *= PRISM_TPOT_MD (default 0.8), floor = 2 * avg_req_kv.
  - Under target for PRISM_TPOT_AI_WAIT (default 2.0 s):
    limit += one average request's tokens.
  - Admit a waiting prefill only if running_kv + request_kv <= limit.
  Bounds admission continuously: no gate, no backlog flush.

Simpler ablation:
  PRISM_KV_TOKEN_CAP=N   static per-model cap on running decode KV tokens.

Env:
  PRISM_TPOT_CAP=1            enable AIMD controller
  PRISM_TPOT_MARGIN=0.9       target = model SLO * 2 * margin
  PRISM_TPOT_MD=0.8            multiplicative decrease factor
  PRISM_TPOT_AI_WAIT=2.0       seconds under target before additive increase
  PRISM_TPOT_WINDOW_S=2.0      rolling window duration for experienced TPOT
  PRISM_KV_TOKEN_CAP=N         static per-model cap (0 = off)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections import deque
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("PRISM_TPOT_CAP", "0") == "1"
KV_TOKEN_CAP = int(os.environ.get("PRISM_KV_TOKEN_CAP", "0"))  # 0 = disabled
MARGIN = float(os.environ.get("PRISM_TPOT_MARGIN", "0.9"))
MD_FACTOR = float(os.environ.get("PRISM_TPOT_MD", "0.8"))
AI_WAIT_S = float(os.environ.get("PRISM_TPOT_AI_WAIT", "2.0"))
WINDOW_S = float(os.environ.get("PRISM_TPOT_WINDOW_S", "2.0"))


def _load_tpot_slos() -> dict:
    """Load per-model TPOT SLO baselines (ms) from PRISM_SLO_BASE."""
    p = os.environ.get("PRISM_SLO_BASE", "")
    if not p or not os.path.exists(p):
        return {}
    with open(p) as f:
        data = json.load(f)
    return {k: v["tpot_ms"] for k, v in data.items() if "tpot_ms" in v}


class AIMDController:
    """Per-model AIMD controller.  One instance per model, owned by the scheduler."""

    def __init__(self, model_name: str, target_ms: float):
        self.model_name = model_name
        self.target_ms = target_ms
        # AIMD state
        self.kv_limit: float = float(sys.maxsize)  # unlimited until first violation
        self._ever_limited = False
        # Experienced TPOT tracking: wall times of recent decode steps
        self._decode_times: deque = deque()  # (wall_time,) for decode steps
        self._last_decode_t: Optional[float] = None
        self._tpot_samples: deque = deque()  # (wall_time, tpot_ms)
        # Additive increase timing
        self._under_since: Optional[float] = None
        self._last_ai_t = 0.0
        # Running KV tracking
        self._avg_req_kv = 2000.0  # running estimate of avg request KV tokens
        self._req_kv_samples = 0
        # Stats
        self._md_count = 0
        self._ai_count = 0
        self._deny_count = 0
        self._total_limited_s = 0.0
        self._limited_since: Optional[float] = None
        logger.info(f"tpot_cap: model={model_name} target_ms={target_ms:.1f} "
                    f"margin={MARGIN} md={MD_FACTOR} ai_wait={AI_WAIT_S}s")

    def report_decode_step(self, now: float, running_kv: int, batch_size: int):
        """Called after each decode/mixed step with the wall clock time."""
        # Compute experienced TPOT: time since this model's last decode step
        if self._last_decode_t is not None:
            tpot_ms = (now - self._last_decode_t) * 1000.0
            self._tpot_samples.append((now, tpot_ms))
        self._last_decode_t = now
        # Prune old samples outside window
        cutoff = now - WINDOW_S
        while self._tpot_samples and self._tpot_samples[0][0] < cutoff:
            self._tpot_samples.popleft()
        # Update avg request KV estimate
        if batch_size > 0 and running_kv > 0:
            avg = running_kv / batch_size
            if self._req_kv_samples == 0:
                self._avg_req_kv = avg
            else:
                # Exponential moving average
                alpha = min(0.1, 1.0 / (self._req_kv_samples + 1))
                self._avg_req_kv = (1 - alpha) * self._avg_req_kv + alpha * avg
            self._req_kv_samples += 1
        # AIMD logic
        p90 = self.experienced_tpot_p90()
        if p90 <= 0 or self.target_ms <= 0 or self.target_ms == float("inf"):
            return
        if p90 > self.target_ms:
            # Multiplicative decrease
            old = self.kv_limit
            floor = max(2 * self._avg_req_kv, 1000)
            self.kv_limit = max(self.kv_limit * MD_FACTOR, floor)
            # First violation: start from current running KV
            if not self._ever_limited:
                self.kv_limit = max(running_kv * MD_FACTOR, floor)
                self._ever_limited = True
            self._md_count += 1
            self._under_since = None
            if self._limited_since is None:
                self._limited_since = now
            if self._md_count <= 20 or self._md_count % 50 == 0:
                logger.info(f"tpot_cap: MD model={self.model_name} p90={p90:.1f}ms > "
                            f"target={self.target_ms:.1f}ms limit={old:.0f}->{self.kv_limit:.0f}")
        else:
            # Under target: additive increase after AI_WAIT_S
            if self._under_since is None:
                self._under_since = now
            if self._ever_limited and now - self._under_since >= AI_WAIT_S:
                if now - self._last_ai_t >= 0.5:  # rate limit AI
                    self.kv_limit += self._avg_req_kv
                    self._ai_count += 1
                    self._last_ai_t = now
            # Track time at limit
            if self._limited_since is not None and self.kv_limit >= sys.maxsize / 2:
                self._total_limited_s += now - self._limited_since
                self._limited_since = None

    def experienced_tpot_p90(self) -> float:
        if len(self._tpot_samples) < 3:
            return 0.0
        vals = [s[1] for s in self._tpot_samples]
        return float(np.percentile(vals, 90))

    def experienced_tpot_p50(self) -> float:
        if len(self._tpot_samples) < 3:
            return 0.0
        vals = [s[1] for s in self._tpot_samples]
        return float(np.percentile(vals, 50))

    def should_admit(self, request_kv: int, running_kv: int) -> bool:
        """Return True if this request can be admitted under the AIMD limit."""
        if not ENABLED:
            return True
        if not self._ever_limited:
            return True
        if running_kv + request_kv <= self.kv_limit:
            return True
        self._deny_count += 1
        return False

    def stats(self) -> dict:
        now = time.time()
        limited_s = self._total_limited_s
        if self._limited_since is not None:
            limited_s += now - self._limited_since
        return {
            "model": self.model_name,
            "target_ms": round(self.target_ms, 1),
            "kv_limit": round(self.kv_limit, 0) if self.kv_limit < sys.maxsize / 2 else "unlimited",
            "avg_req_kv": round(self._avg_req_kv, 0),
            "md_count": self._md_count,
            "ai_count": self._ai_count,
            "deny_count": self._deny_count,
            "limited_s": round(limited_s, 2),
            "p90_tpot": round(self.experienced_tpot_p90(), 1),
            "p50_tpot": round(self.experienced_tpot_p50(), 1),
            "tpot_samples": len(self._tpot_samples),
        }


class DecodePressureController:
    """One per scheduler process.  Manages per-model AIMDControllers.
    Models are created on first activation and rebound on subsequent ones."""

    def __init__(self, gpu_id: int, model_name: str):
        self.gpu_id = gpu_id
        self.model_name = model_name
        self._slos = _load_tpot_slos()
        self._controllers: dict[str, AIMDController] = {}
        self._ensure_controller(model_name)

    def _target_for(self, model_name: str) -> float:
        slo = self._slos.get(model_name, 0.0)
        if slo <= 0:
            return float("inf")
        return slo * 2.0 * MARGIN

    def _ensure_controller(self, model_name: str) -> AIMDController:
        if model_name not in self._controllers:
            self._controllers[model_name] = AIMDController(
                model_name, self._target_for(model_name))
        return self._controllers[model_name]

    def rebind(self, model_name: str):
        self.model_name = model_name
        self._ensure_controller(model_name)

    def report_step(self, step_type: str, step_ms: float,
                    running_kv: int = 0, batch_size: int = 0):
        """Called after each forward step."""
        if step_type == "prefill":
            return
        ctrl = self._ensure_controller(self.model_name)
        ctrl.report_decode_step(time.time(), running_kv, batch_size)

    def should_admit(self, request_kv: int, running_kv: int) -> bool:
        """Check AIMD limit for current model."""
        ctrl = self._controllers.get(self.model_name)
        if ctrl is None:
            return True
        return ctrl.should_admit(request_kv, running_kv)

    def stats(self) -> dict:
        return {
            "gpu": self.gpu_id,
            "models": {m: c.stats() for m, c in self._controllers.items()},
        }


def check_kv_token_cap(model_name: str, running_kv: int) -> bool:
    """Return True if static per-model KV token cap is exceeded."""
    if KV_TOKEN_CAP <= 0:
        return False
    return running_kv >= KV_TOKEN_CAP
