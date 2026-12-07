"""Per-GPU decode-pressure controller (PRISM_TPOT_CAP=1).

Problem: with KV prefixes restored from the store, prefills are cheap, so the busy
models admit more long decodes.  At 3x load, model_4 ran 37 concurrent decodes vs 19
and TPOT rose from ~45 ms to ~75 ms, past its ~50 ms SLO.

Design: models on the same GPU share state through /dev/shm (like mem_valve.py).
Each GPU tracks a rolling p90 decode step time.  The target comes from the tightest
TPOT SLO among the GPU's active models (from base_long.json via PRISM_SLO_BASE),
times a margin knob (PRISM_TPOT_MARGIN, default 0.85).  When the p90 exceeds the
target, models on that GPU stop admitting new prefills (waiting requests stay queued;
running decodes are never preempted).  When the p90 drops below (target * hysteresis),
admission resumes.

/dev/shm protocol (one file per GPU):
  /dev/shm/prism_tpotcap{PRISM_IPC_SUFFIX}_g{gpu}.json
  {"target_ms": <float>, "gate_until": <unix>, "p90_ms": <float>,
   "decode_steps": [<step_ms>, ...]}

The decode_steps array is a rolling window of the last WINDOW decode step times from
all models on that GPU.  Each scheduler process appends its step times and reads back
the shared p90.

Env:
  PRISM_TPOT_CAP=1          enable
  PRISM_TPOT_MARGIN=0.85    target = tightest TPOT SLO * margin
  PRISM_TPOT_WINDOW=100     rolling window size
  PRISM_TPOT_GATE_S=1.0     minimum gate duration (hysteresis)
  PRISM_TPOT_HYST=0.80      resume when p90 < target * hysteresis factor

Simpler ablation:
  PRISM_KV_TOKEN_CAP=N      static per-GPU cap on total running decode KV tokens
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("PRISM_TPOT_CAP", "0") == "1"
KV_TOKEN_CAP = int(os.environ.get("PRISM_KV_TOKEN_CAP", "0"))  # 0 = disabled
MARGIN = float(os.environ.get("PRISM_TPOT_MARGIN", "0.85"))
WINDOW = int(os.environ.get("PRISM_TPOT_WINDOW", "100"))
GATE_S = float(os.environ.get("PRISM_TPOT_GATE_S", "1.0"))
HYST = float(os.environ.get("PRISM_TPOT_HYST", "0.80"))
_IPC_SUFFIX = os.environ.get("PRISM_IPC_SUFFIX", "")


def _slo_path():
    return os.environ.get("PRISM_SLO_BASE", "")


def _shm_path(gpu_id: int) -> str:
    return f"/dev/shm/prism_tpotcap{_IPC_SUFFIX}_g{gpu_id}.json"


def _load_tpot_slos() -> dict:
    """Load per-model TPOT SLO baselines (ms) from PRISM_SLO_BASE."""
    p = _slo_path()
    if not p or not os.path.exists(p):
        return {}
    with open(p) as f:
        data = json.load(f)
    return {k: v["tpot_ms"] for k, v in data.items() if "tpot_ms" in v}


class DecodePressureController:
    """One per scheduler process.  Call report_step() after each forward step and
    should_gate() before admitting a prefill batch."""

    def __init__(self, gpu_id: int, model_name: str):
        self.gpu_id = gpu_id
        self.model_name = model_name
        self._shm = _shm_path(gpu_id)
        self._slos = _load_tpot_slos()
        self._target_ms = self._compute_target()
        self._local_steps: List[float] = []
        self._gate_until = 0.0
        self._last_write = 0.0
        self._gated_since: Optional[float] = None
        self._total_gated_s = 0.0
        self._gate_count = 0
        logger.info(f"tpot_cap: gpu={gpu_id} model={model_name} "
                    f"target_ms={self._target_ms:.1f} margin={MARGIN} hyst={HYST}")

    def rebind(self, model_name: str):
        self.model_name = model_name
        self._target_ms = self._compute_target()

    def _compute_target(self) -> float:
        """Target = tightest TPOT SLO on this GPU * margin.  For now we use just this
        model's SLO; shared state file merges all models' SLOs on the GPU."""
        slo = self._slos.get(self.model_name, 0.0)
        if slo <= 0:
            return float("inf")
        return slo * 2.0 * MARGIN  # SLO attainment uses 2x solo P95

    def report_step(self, step_type: str, step_ms: float):
        """Called after each forward step.  Only decode and mixed steps count."""
        if step_type == "prefill":
            return
        self._local_steps.append(step_ms)
        if len(self._local_steps) > WINDOW:
            self._local_steps = self._local_steps[-WINDOW:]
        # Write to shared state periodically (every 5 steps or 0.5s)
        now = time.time()
        if now - self._last_write > 0.5 or len(self._local_steps) % 5 == 0:
            self._write_shared(now)

    def _write_shared(self, now: float):
        """Merge this process's steps into the shared /dev/shm file."""
        self._last_write = now
        try:
            shared = self._read_shared()
        except (OSError, ValueError, KeyError):
            shared = {"decode_steps": [], "target_ms": float("inf"),
                      "gate_until": 0.0, "p90_ms": 0.0}

        # Merge: take the last WINDOW steps from all contributors
        steps = shared.get("decode_steps", [])
        steps.extend(self._local_steps[-20:])  # contribute recent local steps
        steps = steps[-WINDOW:]

        p90 = float(np.percentile(steps, 90)) if steps else 0.0
        target = min(shared.get("target_ms", float("inf")), self._target_ms)

        gate_until = shared.get("gate_until", 0.0)
        if p90 > target and gate_until < now:
            gate_until = now + GATE_S
            self._gate_count += 1
            logger.info(f"tpot_cap: GATING gpu={self.gpu_id} p90={p90:.1f}ms > "
                        f"target={target:.1f}ms, gate for {GATE_S}s")
        elif p90 < target * HYST and gate_until > now:
            # Resume early only if well below target (hysteresis)
            gate_until = 0.0
            logger.info(f"tpot_cap: RESUME gpu={self.gpu_id} p90={p90:.1f}ms < "
                        f"target*hyst={target * HYST:.1f}ms")

        self._gate_until = gate_until
        data = {"target_ms": target, "gate_until": gate_until,
                "p90_ms": p90, "decode_steps": steps}
        tmp = f"{self._shm}.{os.getpid()}"
        try:
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, self._shm)
        except OSError as e:
            logger.warning(f"tpot_cap: write failed: {e}")

    def _read_shared(self) -> dict:
        with open(self._shm) as f:
            return json.load(f)

    def should_gate(self) -> bool:
        """Return True if this GPU should stop admitting new prefills."""
        if not ENABLED:
            return False
        now = time.time()
        # Re-read shared state (another process may have updated it)
        try:
            shared = self._read_shared()
            gate_until = shared.get("gate_until", 0.0)
        except (OSError, ValueError):
            gate_until = self._gate_until

        gated = now < gate_until
        if gated and self._gated_since is None:
            self._gated_since = now
        elif not gated and self._gated_since is not None:
            self._total_gated_s += now - self._gated_since
            self._gated_since = None
        return gated

    def stats(self) -> dict:
        now = time.time()
        gated_s = self._total_gated_s
        if self._gated_since is not None:
            gated_s += now - self._gated_since
        return {
            "gpu": self.gpu_id, "model": self.model_name,
            "target_ms": self._target_ms, "gate_count": self._gate_count,
            "gated_s": round(gated_s, 2),
            "local_steps": len(self._local_steps),
            "p90_local": round(float(np.percentile(self._local_steps, 90)), 1) if self._local_steps else 0.0,
        }


def check_kv_token_cap(gpu_id: int, running_kv_tokens: int) -> bool:
    """Return True if the static KV token cap is exceeded (gate prefill)."""
    if KV_TOKEN_CAP <= 0:
        return False
    return running_kv_tokens >= KV_TOKEN_CAP
