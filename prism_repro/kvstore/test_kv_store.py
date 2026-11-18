#!/usr/bin/env python3
"""Round-trip tests for kv_store.py against the fork's real RadixCache, on one GPU.

  PRISM_KV_STORE=local    python test_kv_store.py
  PRISM_KV_STORE=mooncake python test_kv_store.py   (needs a mooncake_master on :50063)
  add PRISM_KV_ASYNC=1 and/or PRISM_KV_PREFETCH=1 to test those paths

A fake KV pool stands in for MHATokenToKVPool (same k_buffer/v_buffer layout, alloc/free).
Each token's KV is filled with a value derived from its prefix, so a restored slot is
correct only if it holds exactly the KV computed for that prefix.
"""
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv_store  # noqa: E402
from sglang.srt.mem_cache.radix_cache import RadixCache  # noqa: E402

L, H, D, SIZE = 4, 2, 8, 4096
dev = "cuda:0"


class FakePool:
    def __init__(self):
        self.k_buffer = [torch.zeros(SIZE, H, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
        self.v_buffer = [torch.zeros(SIZE, H, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
        self.free_slots = list(range(1, SIZE))

    def alloc(self, n):
        if n > len(self.free_slots):
            return None
        out, self.free_slots = self.free_slots[:n], self.free_slots[n:]
        return torch.tensor(out, dtype=torch.int32, device=dev)

    def free(self, idx):
        self.free_slots += [int(i) for i in idx.tolist()]

    def available_size(self):
        return len(self.free_slots)


def kv_value(tokens, pos, layer, kv):
    # deterministic function of (prefix hash, position, layer, k/v); fits bf16 exactly
    return float((hash(tuple(tokens[: pos + 1])) % 61) + layer * 3 + kv)


def compute(pool, tokens, idx):
    for p, slot in enumerate(idx.tolist()):
        for l in range(L):
            pool.k_buffer[l][slot] = kv_value(tokens, p, l, 0)
            pool.v_buffer[l][slot] = kv_value(tokens, p, l, 1)


def check(pool, tokens, idx):
    bad = 0
    for p, slot in enumerate(idx.tolist()):
        for l in range(L):
            bad += int(pool.k_buffer[l][slot][0, 0].item() != kv_value(tokens, p, l, 0))
            bad += int(pool.v_buffer[l][slot][0, 0].item() != kv_value(tokens, p, l, 1))
    return bad


class Req:
    def __init__(self, tokens):
        self.tokens, self.rid = tokens, str(random.random())

    def adjust_max_prefix_ids(self):
        return self.tokens[: len(self.tokens) - 1]


def serve(pool, tree, tokens):
    """Prefill tokens as SGLang would: reuse the matched prefix, compute the rest, cache."""
    value, node = tree.match_prefix(key=tokens)
    m = len(value)
    new = pool.alloc(len(tokens) - m)
    if new is None:
        tree.evict(len(tokens) - m, pool.free)
        new = pool.alloc(len(tokens) - m)
    compute(pool, tokens, torch.cat([value.to(dev), new]) if m else new)  # recompute writes same values
    full = torch.cat([value.to(dev), new]) if m else new
    p = tree.insert(tokens, full)
    pool.free(full[m:p]) if p > m else None
    return m


def main():
    random.seed(0)
    C = int(os.environ.get("PRISM_KV_CHUNK", 64))
    os.environ["PRISM_KV_NS"] = f"test{random.randint(0, 1 << 30)}"
    convs = []
    for _ in range(12):  # conversations: each later turn extends the previous prompt
        base = [random.randint(1, 30000) for _ in range(random.randint(50, 300))]
        convs.append([base[:k] for k in sorted({len(base) // 3, 2 * len(base) // 3, len(base)})])

    # --- phase 1: serve under memory pressure (evictions save), then deactivate (tree save)
    pool, tree = FakePool(), None
    tree = RadixCache(None, pool, disable=False)
    ret = kv_store.attach("model_x", pool, tree)
    assert ret is not None
    for turns in convs:
        for t in turns:
            serve(pool, tree, t)
    pool.free_slots = pool.free_slots  # keep
    tree.evict(SIZE // 2, pool.free)  # force evictions through the wrapper
    print("after evict:", {k: v for k, v in ret.stats.items() if v})
    ret.on_deactivate()
    ret.flush()
    print("after deactivate:", {k: v for k, v in ret.stats.items() if v})
    assert ret.stats["saved_chunks"] > 0

    # --- phase 2: a fresh pool and tree (reactivation); restore must give the same KV
    pool2 = FakePool()
    tree2 = RadixCache(None, pool2, disable=False)
    ret2 = kv_store.attach("model_x", pool2, tree2)
    reqs = [Req(t) for turns in convs for t in turns]
    ret2.restore_waiting(reqs)
    for _ in range(200):  # prefetch path: later requests are applied on later steps
        if all(getattr(r, "_kv_tried", False) for r in reqs):
            break
        time.sleep(0.01)
        ret2.restore_waiting(reqs)
    print("after restore:", {k: v for k, v in ret2.stats.items() if v})
    bad = total = expect = 0
    for r in reqs:
        key = r.adjust_max_prefix_ids()
        value, _ = tree2.match_prefix(key=key)
        expect += len(key) // C * C
        total += len(value)
        if len(value):
            bad += check(pool2, key, value)
    print(f"restored prefix tokens {total} of {expect} chunk-aligned; mismatched values {bad}")
    assert bad == 0, "restored KV differs from computed KV"
    assert total > 0.9 * expect, "too few prefixes restored"

    # --- phase 3: other model's namespace must not match
    pool3 = FakePool()
    tree3 = RadixCache(None, pool3, disable=False)
    ret3 = kv_store.attach("model_y", pool3, tree3)
    before = ret3.stats["restored_tokens"]
    r3 = [Req(t) for turns in convs for t in turns]
    for _ in range(50):
        ret3.restore_waiting(r3)
        time.sleep(0.01)
    assert ret3.stats["restored_tokens"] == before, "cross-model hit"
    print("PASS", os.environ.get("PRISM_KV_STORE"))


if __name__ == "__main__":
    main()
