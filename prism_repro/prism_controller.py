#!/usr/bin/env python3
"""Prism-style cluster controller: model placement by KV pressure, time sharing, and
the per-GPU request arbitration, as one front door for all models (Prism Sec. 4).

Each GPU ("node") runs one vLLM engine per model it may host, all with kvcached and
vLLM sleep mode. A model is *active* on at most one node; on every other node its
engine sleeps (weights released). The controller:

  * Arbitrates requests per node with one shared, deadline-ordered queue
    (Moore-Hodgson admission; see prism_router.Arbiter).
  * Placement (Prism Alg. 1): every --placement-interval seconds, compute each model's
    weighted token rate  w = token_rate * kv_bytes_per_token / tpot_slo  over a
    --window (60 s) moving window, and each node's KVPR = sum(w) / shared_kv, where
    shared_kv = GPU memory left for KV after the weights of the models active there.
    Models are visited in descending w; a model moves to the node minimizing KVPR only
    if that lowers its KVPR by more than --tau. A move is evict-and-reactivate (the
    paper's fallback without NVLink/GPUDirect): the old engine keeps serving until the
    new one is awake.
  * Time sharing: a model idle for --idle-evict seconds (Prism: ~45 s) is put to sleep
    when its node is memory-constrained (weights of active models would exceed
    --max-active-bytes). A request for a sleeping model wakes it on the node with the
    lowest KVPR that has room, evicting that node's longest-idle model if needed.

Usage: prism_controller.py --port 9000 --config cluster.json [--mode prism|fcfs]
cluster.json:
  {"nodes": {"g0": {"host": "10.0.0.5", "gpu_bytes": 23e9, "max_active_bytes": 14e9}, ...},
   "models": {"llama-a": {"weights_bytes": 6.4e9, "kv_bytes_per_token": 114688,
                          "ttft_slo_s": 0.6, "tpot_slo_s": 0.06, "prefill_tok_per_s": 6000,
                          "ports": {"g0": 8000, "g1": 8000}, "home": "g0"}, ...}}
"""
import argparse
import asyncio
import collections
import json
import logging
import time

import aiohttp
from aiohttp import web

from prism_router import Arbiter, prompt_len

log = logging.getLogger("prism")


class Model:
    def __init__(self, name, cfg):
        self.name, self.cfg = name, cfg
        self.node = cfg["home"]           # node where it is active (None = asleep everywhere)
        self.last_request = time.time()
        self.inflight = 0
        self.tokens = collections.deque()  # (time, tokens) for the moving window
        self.lock = asyncio.Lock()         # serializes activation / migration

    def token_rate(self, window):
        cutoff = time.time() - window
        while self.tokens and self.tokens[0][0] < cutoff:
            self.tokens.popleft()
        return sum(n for _, n in self.tokens) / window

    def weight(self, window):
        c = self.cfg
        return self.token_rate(window) * c["kv_bytes_per_token"] / c["tpot_slo_s"]


class Cluster:
    def __init__(self, cfg, args):
        self.args = args
        self.nodes = cfg["nodes"]
        self.models = {k: Model(k, v) for k, v in cfg["models"].items()}
        # One arbiter per node; its config maps model -> port on that node.
        self.arbiters = {}
        for node in self.nodes:
            per_model = {m: {**v, "port": v["ports"][node]} for m, v in cfg["models"].items()
                         if node in v["ports"]}
            self.arbiters[node] = Arbiter(per_model, args.prefill_budget, args.mode)
        self.events = []  # (time, kind, model, from, to, why) for the paper's activation counts
        self.node_locks = {n: asyncio.Lock() for n in self.nodes}

    # ---- memory accounting -------------------------------------------------------
    def active_on(self, node):
        return [m for m in self.models.values() if m.node == node]

    def shared_kv(self, node, extra=None, without=None):
        ms = [m for m in self.active_on(node) if m is not without] + ([extra] if extra else [])
        return self.nodes[node]["gpu_bytes"] - sum(m.cfg["weights_bytes"] for m in ms)

    def fits(self, node, model):
        used = sum(m.cfg["weights_bytes"] for m in self.active_on(node) if m is not model)
        return used + model.cfg["weights_bytes"] <= self.nodes[node]["max_active_bytes"]

    def kv_charged(self, node):
        """Physical KV bytes the node's awake engines hold, from kvcached's shared-memory
        ledger (local nodes only; remote nodes report 0)."""
        if self.nodes[node]["host"] not in ("127.0.0.1", "localhost"):
            return 0
        try:
            from kvcached.cli.utils import get_segment_control
        except ImportError:
            return 0
        total = 0
        for m in self.active_on(node):
            try:
                total += sum(g["charged_bytes"] for g in get_segment_control(m.name, observe=False)["gpus"])
            except Exception:
                pass
        return total

    def constrained(self, node):
        """Prism evicts idle models only when GPU memory is constrained for the others:
        here, when awake models' KV fills --kv-pressure of the memory left after weights."""
        return self.kv_charged(node) > self.args.kv_pressure * self.shared_kv(node)

    def kvpr(self, node, extra=None, without=None):
        w = self.args.window
        ms = [m for m in self.active_on(node) if m is not without] + ([extra] if extra else [])
        return sum(m.weight(w) for m in ms) / max(self.shared_kv(node, extra, without), 1)

    # ---- engine control ----------------------------------------------------------
    async def call(self, node, model, path):
        url = f"http://{self.nodes[node]['host']}:{model.cfg['ports'][node]}{path}"
        async with self.session.post(url, timeout=aiohttp.ClientTimeout(total=120)) as r:
            if r.status != 200:
                raise RuntimeError(f"{path} on {node}/{model.name}: HTTP {r.status}")

    async def wake(self, model, node):
        t = time.time()
        await self.call(node, model, "/wake_up")
        log.info("wake %s on %s in %.2fs", model.name, node, time.time() - t)

    async def sleep(self, model, node):
        t = time.time()
        await self.call(node, model, "/sleep?level=1&mode=wait")
        log.info("sleep %s on %s in %.2fs", model.name, node, time.time() - t)

    async def evict(self, model, why):
        """Sleep a model (caller holds its node's lock). Its new requests now wait for a
        reactivation; with mode=wait, vLLM drains running requests before offloading."""
        node = model.node
        model.node = None
        await self.sleep(model, node)
        self.events.append((time.time(), "evict", model.name, node, None, why))

    async def activate(self, model):
        """Wake a sleeping model on the node with the lowest KVPR, making room first.

        kvcached cannot yet shrink a live KV pool on demand (reclaim is planned upstream),
        and the awake engines' KV may have taken the GPU's free memory, so a wake must
        never overlap another wake or a sleep on the same GPU, and the model being
        displaced must be fully asleep (weights and KV released) before the new one wakes.
        Prefer displacing an idle model; otherwise drain the least busy one."""
        candidates = [n for n in self.nodes if n in model.cfg["ports"]]
        node = min(candidates, key=lambda n: self.kvpr(n, extra=model))
        async with self.node_locks[node]:
            while not self.fits(node, model):
                active = self.active_on(node)
                if not active:
                    break
                victim = min(active, key=lambda m: (m.inflight, m.last_request))
                await self.evict(victim, "make-room" if victim.inflight == 0 else "drain")
            await self.wake(model, node)
            model.node = node
        self.events.append((time.time(), "activate", model.name, None, node, "request"))

    async def migrate(self, model, dst):
        src = model.node
        async with self.node_locks[dst]:
            await self.wake(model, dst)      # new copy ready before the old one stops
        model.node = dst
        async with self.node_locks[src]:
            await self.sleep(model, src)
        self.events.append((time.time(), "migrate", model.name, src, dst, "kvpr"))

    # ---- policies ----------------------------------------------------------------
    async def placement_loop(self):
        while True:
            await asyncio.sleep(self.args.placement_interval)
            w = self.args.window
            for m in sorted(self.models.values(), key=lambda m: -m.weight(w)):
                if m.node is None or m.lock.locked():
                    continue
                cur = self.kvpr(m.node)
                best, best_v = None, cur
                for n in self.nodes:
                    if n == m.node or n not in m.cfg["ports"] or not self.fits(n, m):
                        continue
                    v = max(self.kvpr(n, extra=m), self.kvpr(m.node, without=m))
                    if v < best_v:
                        best, best_v = n, v
                if best and cur - best_v > self.args.tau:
                    async with m.lock:
                        await self.migrate(m, best)

    async def idle_loop(self):
        while True:
            await asyncio.sleep(5)
            now = time.time()
            for node in self.nodes:
                async with self.node_locks[node]:
                    if not self.constrained(node):
                        continue
                    idle = [m for m in self.active_on(node)
                            if m.inflight == 0 and now - m.last_request > self.args.idle_evict]
                    if idle:  # one at a time: freeing one model's weights may be enough
                        await self.evict(max(idle, key=lambda m: now - m.last_request), "idle")

    # ---- request path ------------------------------------------------------------
    async def handle(self, request):
        payload = await request.json()
        model = self.models[payload["model"]]
        model.last_request = time.time()
        model.inflight += 1
        try:
            async with model.lock:
                if model.node is None:
                    await self.activate(model)
                node = model.node
            p = prompt_len(payload)
            model.tokens.append((time.time(), p))
            arb = self.arbiters[node]
            r = arb.submit(model.name, p)
            await r.go.wait()
            url = f"http://{self.nodes[node]['host']}:{model.cfg['ports'][node]}/v1/completions"
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            try:
                async with self.session.post(url, json=payload) as up:
                    async for chunk in up.content.iter_any():
                        arb.first_token(r)
                        model.tokens.append((time.time(), chunk.count(b'"text"')))
                        await resp.write(chunk)
            finally:
                arb.first_token(r)
            return resp
        finally:
            model.inflight -= 1
            model.last_request = time.time()

    async def status(self, request):
        return web.json_response({
            "placement": {m.name: m.node for m in self.models.values()},
            "kvpr": {n: self.kvpr(n) for n in self.nodes},
            "events": self.events,
            "arbiters": {n: a.stats for n, a in self.arbiters.items()}})

    async def start(self, app):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900),
                                             connector=aiohttp.TCPConnector(limit=0))
        self.tasks = [asyncio.create_task(a.run()) for a in self.arbiters.values()]
        if self.args.placement:
            self.tasks.append(asyncio.create_task(self.placement_loop()))
        if self.args.time_sharing:
            self.tasks.append(asyncio.create_task(self.idle_loop()))

    async def stop(self, app):
        for t in self.tasks:
            t.cancel()
        await self.session.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--config", required=True)
    p.add_argument("--mode", choices=["prism", "fcfs"], default="prism")
    p.add_argument("--prefill-budget", type=int, default=512,
                   help="prompt tokens allowed in prefill at once per GPU (vLLM batched tokens)")
    p.add_argument("--window", type=float, default=60.0)
    p.add_argument("--placement-interval", type=float, default=10.0)
    p.add_argument("--tau", type=float, default=0.0,
                   help="minimum KVPR improvement to migrate (unspecified in the paper)")
    p.add_argument("--idle-evict", type=float, default=45.0)
    p.add_argument("--kv-pressure", type=float, default=0.7,
                   help="node is memory-constrained when awake models' KV exceeds this "
                        "fraction of the memory left after their weights")
    p.add_argument("--no-placement", dest="placement", action="store_false")
    p.add_argument("--no-time-sharing", dest="time_sharing", action="store_false")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cluster = Cluster(json.load(open(a.config)), a)
    app = web.Application(client_max_size=64 * 2**20)
    app.router.add_post("/v1/completions", cluster.handle)
    app.router.add_get("/status", cluster.status)
    app.on_startup.append(cluster.start)
    app.on_cleanup.append(cluster.stop)
    web.run_app(app, host="0.0.0.0", port=a.port, access_log=None)


if __name__ == "__main__":
    main()
