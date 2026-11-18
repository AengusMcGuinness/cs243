#!/usr/bin/env python3
"""Prefill time by prompt length: recompute vs. GPU prefix hit vs. restore from the store.

Against a running Prism server (restore_sweep.sh starts one with Mooncake). For each
length L, with a prompt not seen before:
  cold     first request: the whole prompt is prefilled
  gpu_hit  same prompt again: the prefix is still in the GPU radix cache
  restore  after deactivating and reactivating the model (the KV pool is released and
           the model usually lands in another worker process), same prompt again: the
           prefix comes back from the store
Each request generates one token, so its latency is its time to first token.

  restore_sweep.py URL MODEL OUT_JSON
"""
import json
import random
import sys
import time

import requests

url, model, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
LENGTHS = [256, 512, 1024, 2048, 4096, 8192]
REPEATS = 3


def gen(text):
    t0 = time.perf_counter()
    r = requests.post(f"{url}/generate", json={
        "text": text, "model": model, "slo": 100.0, "slo_ttft": 100.0, "slo_tpot": 100.0,
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0}}, timeout=300)
    r.raise_for_status()
    m = r.json()["meta_info"]
    return time.perf_counter() - t0, m.get("cached_tokens", -1), m["prompt_tokens"]


def cycle():
    for path, body in (("deactivate", {"preempt": False, "preempt_mode": "RECOMPUTE", "evict_waiting_requests": True}),
                       ("activate", {"memory_pool_size": 6})):
        r = requests.post(f"{url}/{path}", json={"model_name": model, "instance_idx": 0, "gpu_id": 0, **body}, timeout=600)
        assert r.status_code == 200 and r.json().get("success"), r.text
        time.sleep(1)


rng = random.Random(0)
words = [f"w{i}" for i in range(5000)]
gen("warm up " * 20)
rows = []
for L in LENGTHS:
    for rep in range(REPEATS):
        # roughly one token per "wN" word for Qwen's tokenizer; prompt_tokens is recorded
        p = " ".join(rng.choice(words) for _ in range(L // 2))
        cold = gen(p)
        hit = gen(p)
        cycle()
        gen("warm up after activation " * 4)  # first request after activation pays one-off setup
        rest = gen(p)
        row = {"len": cold[2], "rep": rep, "cold_s": cold[0], "gpu_hit_s": hit[0], "gpu_hit_cached": hit[1],
               "restore_s": rest[0], "restore_cached": rest[1]}
        rows.append(row)
        print(json.dumps(row), flush=True)
json.dump(rows, open(out_path, "w"), indent=1)
print("SWEEP_DONE")
