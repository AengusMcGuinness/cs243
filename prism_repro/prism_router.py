#!/usr/bin/env python3
"""Prism-style GPU-local request arbitration (Prism Sec. 4.3), as a router in front of
the vLLM engines that share one GPU.

Prism keeps one shared queue per GPU instead of one queue per model. Each request i
gets a prefill deadline d_i = a_i + s_i (arrival + its model's TTFT SLO) and an
execution cost e_i = p_i / c_i (prompt tokens / that model's prefill speed). Requests
are admitted in the order chosen by Moore-Hodgson, which minimizes the number of
missed deadlines: walk the queue in deadline order, and whenever the running finish
time passes the current request's deadline, drop the longest job taken so far. The
paper does not say what happens to dropped requests; here they are deferred (served
after all on-time requests, earliest deadline first), never rejected.

Admission control: requests are released in the arbitrated order while the prompt
tokens in prefill (sent to an engine, no first token yet) fit in --prefill-budget
tokens across the whole GPU (one engine step's batch; at least one request is always
admitted). Short prompts flow straight through; under load, the GPU's prefill capacity
goes to requests in deadline order rather than to whichever engine got them first.
Decode then proceeds inside each engine, limited by kvcached's shared memory.

Clients send OpenAI /v1/completions requests here; the "model" field picks the engine.
Usage:
  prism_router.py --port 9000 --config router.json
router.json: {"m1": {"port": 8000, "ttft_slo_s": 0.6, "prefill_tok_per_s": 9000}, ...}
"""
import argparse
import asyncio
import itertools
import json
import time

import aiohttp
from aiohttp import web


class Request:
    __slots__ = ("id", "model", "arrival", "deadline", "cost", "tokens", "go")

    def __init__(self, rid, model, arrival, deadline, cost, tokens=1):
        self.id, self.model, self.arrival = rid, model, arrival
        self.deadline, self.cost, self.tokens = deadline, cost, tokens
        self.go = asyncio.Event()


def moore_hodgson(queue, start):
    """Split queue into (on_time, late). on_time is in deadline order and is the largest
    set that can all meet their deadlines if run back to back from `start`."""
    on_time, late, t = [], [], start
    for r in sorted(queue, key=lambda r: r.deadline):
        on_time.append(r)
        t += r.cost
        if t > r.deadline:
            longest = max(on_time, key=lambda x: x.cost)
            on_time.remove(longest)
            late.append(longest)
            t -= longest.cost
    return on_time, sorted(late, key=lambda r: r.deadline)


class Arbiter:
    def __init__(self, config, prefill_budget, mode):
        self.config, self.prefill_budget, self.mode = config, prefill_budget, mode
        self.waiting = []
        self.in_prefill = {}  # id -> Request
        self.ids = itertools.count()
        self.wake = asyncio.Event()
        self.stats = {"admitted": 0, "deferred_at_admit": 0}

    def submit(self, model, prompt_tokens):
        cfg = self.config[model]
        now = time.time()
        r = Request(next(self.ids), model, now, now + cfg["ttft_slo_s"],
                    prompt_tokens / cfg["prefill_tok_per_s"], prompt_tokens)
        self.waiting.append(r)
        self.wake.set()
        return r

    def first_token(self, r):
        if self.in_prefill.pop(r.id, None) is not None:
            self.wake.set()

    def pick(self):
        if self.mode == "fcfs":
            return min(self.waiting, key=lambda r: r.arrival), False
        now = time.time()
        # Work already admitted runs before anything picked now (upper bound: assumes
        # none of it has started).
        backlog = sum(r.cost for r in self.in_prefill.values())
        on_time, late = moore_hodgson(self.waiting, now + backlog)
        return (on_time[0], False) if on_time else (late[0], True)

    async def run(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.waiting:
                r, deferred = self.pick()
                busy = sum(x.tokens for x in self.in_prefill.values())
                if self.in_prefill and busy + r.tokens > self.prefill_budget:
                    break
                self.waiting.remove(r)
                self.in_prefill[r.id] = r
                self.stats["admitted"] += 1
                self.stats["deferred_at_admit"] += deferred
                r.go.set()


def prompt_len(payload):
    p = payload.get("prompt")
    if isinstance(p, list) and p and isinstance(p[0], int):
        return len(p)
    if isinstance(p, str):
        return max(1, len(p) // 4)  # rough; the trace loader sends token ids
    return 1


async def handle(request):
    app = request.app
    payload = await request.json()
    model = payload["model"]
    arb = app["arbiter"]
    r = arb.submit(model, prompt_len(payload))
    await r.go.wait()
    url = f"http://127.0.0.1:{app['config'][model]['port']}/v1/completions"
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    try:
        async with app["session"].post(url, json=payload) as up:
            if up.status != 200:
                await resp.write(f"data: {json.dumps({'error': up.status})}\n\n".encode())
                return resp
            async for chunk in up.content.iter_any():
                arb.first_token(r)
                await resp.write(chunk)
    finally:
        arb.first_token(r)  # no-op if already released
    return resp


async def stats(request):
    arb = request.app["arbiter"]
    return web.json_response({**arb.stats, "waiting": len(arb.waiting), "in_prefill": len(arb.in_prefill)})


async def start(app):
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900),
                                           connector=aiohttp.TCPConnector(limit=0))
    app["task"] = asyncio.create_task(app["arbiter"].run())


async def stop(app):
    app["task"].cancel()
    await app["session"].close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--config", required=True)
    p.add_argument("--prefill-budget", type=int, default=512,
                   help="prompt tokens allowed in prefill at once (vLLM batched tokens)")
    p.add_argument("--mode", choices=["prism", "fcfs"], default="prism",
                   help="fcfs = same admission control without deadline ordering (ablation)")
    a = p.parse_args()
    config = json.load(open(a.config))
    app = web.Application(client_max_size=64 * 2**20)
    app["config"] = config
    app["arbiter"] = Arbiter(config, a.prefill_budget, a.mode)
    app.router.add_post("/v1/completions", handle)
    app.router.add_get("/stats", stats)
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    web.run_app(app, host="127.0.0.1", port=a.port, access_log=None)


if __name__ == "__main__":
    main()
