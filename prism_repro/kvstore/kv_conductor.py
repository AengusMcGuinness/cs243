"""Cache-aware request ordering for Prism's GPU scheduler (a "conductor" for one box).

Prism's GPU scheduler holds the queue of every model on a GPU and releases requests to
the engines in order of latest start time: arrival + TTFT SLO - estimated prefill. The
public code estimates prefill as 0.5 s per 1,024 prompt tokens, clamped to 0.2-2 s:
an H100 constant that ignores the prefix cache. With KV retention, the prefill a
request actually needs is its uncached suffix plus a restore.

Mooncake's Conductor answers "how much of this prompt is cached, and where?" from an
index of KV blocks. Here the KV store itself is the index: with write-through
(PRISM_KV_WRITE_THROUGH=1) every engine saves each finished prompt's chunks, so the
chunks present in Mooncake cover every cached prefix, GPU-resident or offloaded. For each
arriving request the GPU scheduler tokenizes the prompt exactly as the engine will,
checks which chunk keys exist, and orders by

    priority = arrival + slo - (a_m * uncached_tokens + b * cached_tokens + c)

with a_m the measured per-token prefill time of model m on this GPU and b, c the restore
cost (restore_sweep.py: ~0.012 ms/token + ~30 ms).

Env:
  PRISM_CONDUCTOR=1           enable (GPU scheduler process)
  PRISM_COND_RATES            JSON {model path substring: seconds per prefill token};
                              defaults below (Qwen2.5 on L4)
  PRISM_COND_RESTORE          JSON [b, c] (default [1.2e-5, 0.03])
  PRISM_KV_NS, PRISM_KV_CHUNK, PRISM_KV_MC_MASTER: as for kv_store.py (must match engines)
"""
import json
import logging
import os
import time

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("PRISM_CONDUCTOR", "0") == "1"
RATES = {"0.5B": 2.5e-5, "1.5B": 7.5e-5, "3B": 1.5e-4, "7B": 3.5e-4}
RATES.update(json.loads(os.environ.get("PRISM_COND_RATES", "{}")))
RESTORE_B, RESTORE_C = json.loads(os.environ.get("PRISM_COND_RESTORE", "[1.2e-5, 0.03]"))


class _Oracle:
    def __init__(self):
        from sglang.srt.mem_cache.kv_store import chunk_keys
        from mooncake.store import MooncakeDistributedStore

        self.chunk_keys = chunk_keys
        self.chunk = int(os.environ.get("PRISM_KV_CHUNK", "64"))
        self.ns_root = os.environ.get("PRISM_KV_NS", "prismkv")
        self.store = MooncakeDistributedStore()
        rc = self.store.setup(os.environ.get("PRISM_KV_MC_HOST", "127.0.0.1"), "P2PHANDSHAKE",
                              16 << 20, 16 << 20, "tcp", "",
                              os.environ.get("PRISM_KV_MC_MASTER", "127.0.0.1:50063"))
        if rc != 0:
            raise RuntimeError(f"conductor: Mooncake setup returned {rc}")
        self.tok = {}
        self.paths = {}
        self.stats = {"requests": 0, "cached_tokens": 0, "prompt_tokens": 0, "lookup_s": 0.0}
        self.last_log = time.time()

    def _tokenizer(self, model_path):
        t = self.tok.get(model_path)
        if t is None:
            from transformers import AutoTokenizer
            t = self.tok[model_path] = AutoTokenizer.from_pretrained(model_path)
        return t

    def rate(self, model_path):
        for k, v in RATES.items():
            if k in model_path:
                return v
        return 7.5e-5

    def estimate(self, model_name, model_path, text):
        """(prompt tokens, cached tokens, estimated prefill seconds)."""
        t0 = time.perf_counter()
        ids = self._tokenizer(model_path).encode(text)
        n = len(ids)
        n_full = max(0, n - 1) // self.chunk  # the engine always computes the last token
        hit = 0
        if n_full:
            keys = self.chunk_keys(f"{self.ns_root}/{model_name}/c{self.chunk}", ids, self.chunk, n_full)
            ex = self.store.batch_is_exist(keys)
            hit = next((i for i, e in enumerate(ex) if e != 1), len(ex)) * self.chunk
        est = self.rate(model_path) * (n - hit) + (RESTORE_B * hit + RESTORE_C if hit else 0.0)
        s = self.stats
        s["requests"] += 1; s["cached_tokens"] += hit; s["prompt_tokens"] += n
        s["lookup_s"] += time.perf_counter() - t0
        if time.time() - self.last_log > 30:
            self.last_log = time.time()
            logger.info("conductor stats: " + json.dumps(s))
        return n, hit, est


_ORACLE = None
_MODEL_PATHS = {}


def set_model_paths(m):
    """model name -> model path (from the GPU scheduler's model configs)."""
    _MODEL_PATHS.update(m)


def priority(req):
    """Latest start time with a cache-aware prefill estimate; falls back to Prism's."""
    global _ORACLE
    try:
        if _ORACLE is None:
            _ORACLE = _Oracle()
        path = _MODEL_PATHS.get(req.model, req.model)
        _, _, est = _ORACLE.estimate(req.model, path, req.text)
        return req.arrival_time + req.slo - est
    except Exception as e:  # never break admission over the oracle
        logger.warning(f"conductor: falling back to Prism's estimate: {e!r}")
        est = min(max((req.prompt_len or 1024) * (0.5 / 1024), 0.2), 2)
        return req.arrival_time + req.slo - est
