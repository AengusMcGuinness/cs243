#!/usr/bin/env python3
"""End-to-end check against a running Prism server (smoke_kv.sh starts one).

For one model: send prompts greedily, deactivate the model (Prism's eviction path),
reactivate it, and send the same prompts plus longer continuations. The repeated
prompts must produce exactly the same greedy output as before. With Mooncake they must
also report cached tokens restored from the store (the model usually comes back in a
different worker process); without a store, nothing is cached after reactivation.

  smoke_kv.py URL MODEL GPU KVSTORE
"""
import json
import sys
import time

import requests

url, model, gpu, kv = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]


def gen(text, n=24):
    t0 = time.perf_counter()
    r = requests.post(f"{url}/generate", json={
        "text": text, "model": model, "slo": 100.0, "slo_ttft": 100.0, "slo_tpot": 100.0,
        "sampling_params": {"max_new_tokens": n, "temperature": 0.0}}, timeout=300)
    r.raise_for_status()
    d = r.json()
    return d["text"], d["meta_info"].get("cached_tokens", -1), d["meta_info"]["prompt_tokens"], time.perf_counter() - t0


def post(path, body):
    r = requests.post(f"{url}/{path}", json=body, timeout=600)
    print(path, r.status_code, json.dumps(r.json())[:200], flush=True)
    assert r.status_code == 200 and r.json().get("success"), r.text


words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()
prompts = [" ".join(f"{words[(i * 7 + j) % len(words)]}{j % 97}" for j in range(n))
           for i, n in enumerate([120, 400, 900])]

before = []
for p in prompts:
    before.append(gen(p))
    print("first   ", before[-1][1:], flush=True)

post("deactivate", {"model_name": model, "instance_idx": gpu, "gpu_id": gpu,
                    "preempt": False, "preempt_mode": "RECOMPUTE", "evict_waiting_requests": True})
time.sleep(2)
post("activate", {"model_name": model, "instance_idx": gpu, "gpu_id": gpu, "memory_pool_size": 6})
time.sleep(2)

ok = True
for p, (out0, _, plen, _) in zip(prompts, before):
    out, cached, plen2, dt = gen(p)
    print("again   ", (cached, plen2, round(dt, 3)), "same output" if out == out0 else "OUTPUT DIFFERS", flush=True)
    ok &= out == out0
    if kv == "mooncake":
        ok &= cached >= (plen - 1) // 64 * 64 - 64  # restored from the store (chunk-aligned)
    elif kv == "none":
        ok &= cached <= 0
    # local: Prism reactivates the model on whichever worker is free, usually another
    # process, whose private store is empty; only the output is checked.
    cont = p + " " + " ".join(words[:20])
    out, cached, plen3, dt = gen(cont)
    print("continue", (cached, plen3, round(dt, 3)), flush=True)
print("SMOKE_PASS" if ok else "SMOKE_FAIL", kv)
sys.exit(0 if ok else 1)
