#!/usr/bin/env python3
"""Mooncake-style Conductor in front of Prism: prefill/decode disaggregation and admission control.

Mooncake (Qin et al., FAST '25) splits serving into a prefill pool and a decode pool
that share a KV cache pool in CPU memory: prefill nodes compute a prompt's KV and put
it in the pool, decode nodes load it and generate. Its Conductor routes each request
through both and rejects requests early when the system is overloaded. Here each pool
is a full Prism server (multi-model sharing, ballooning KV memory, placement), the
shared pool is the Mooncake Store that kv_store.py already uses, and this proxy is the
Conductor.

Routing (--decode given; otherwise colocated: the whole request goes to one server):
  1. send the request to the prefill server with max_new_tokens=1; the server writes
     the prompt's KV chunks through to Mooncake (PRISM_PD_ROLE=prefill +
     PRISM_KV_WRITE_THROUGH=1) and returns the first token;
  2. send prompt + first token to the decode server with the remaining tokens to
     generate; it restores the prompt's chunks from Mooncake as a prefix hit (holding
     the request out of its batch until they arrive, PRISM_PD_ROLE=decode) and decodes;
  3. return one response with Prism's meta_info, so benchmark.py's metrics apply:
     arrival = when the proxy got the request, prefill_finish = the first token (TTFT),
     finish = the last token. The KV handoff therefore counts in TPOT.

Admission (--conductor), checked when a request arrives. A rejected request is returned
as aborted and counts as an SLO miss in every metric. Rejecting a request that would
miss anyway frees the capacity it would have used for requests that can still make it.
  - TTFT guard, per model: if the model's oldest request still waiting for its first
    token has been waiting longer than its TTFT SLO, the model's queue is already
    missing SLOs and a new request would wait behind it; reject it.
  - Decode-load cap: D is the KV footprint (prompt + output tokens) of every admitted
    request that hasn't finished (counting from admission, so a burst still in prefill
    can't overshoot the cap when it reaches decode). Per-request TPOT tracks D
    closely (in the 2P+2D smoke run, correlation 0.81 with TPOT/SLO: 15% TPOT misses
    below 200k tokens, all of them above 400k). A request is rejected if it would
    push D over the cap. The cap adapts like TCP congestion control: a finished
    request that missed its TPOT SLO sets it to --cap-md x the load it finished under
    (at most once per --cap-cooldown s), and one that met it with room to spare while
    the cap was nearly reached grows it by --cap-ai of the first cap. There is no cap
    until the first TPOT miss: the conductor never rejects without evidence of overload.
The SLOs are benchmark.py's: TTFT_SCALE x and TPOT_SCALE x each model's solo P95 from
--slo-base (the PRISM_SLO_BASE file).

The client (benchmark.py) posts non-streaming /generate and reads one JSON line. Other
routes go to the prefill server (flush_cache goes to both).

  pd_proxy.py --port 30000 --prefill http://127.0.0.1:31000 [--decode http://127.0.0.1:31200]
              [--conductor --slo-base base.json] [--log pd_requests.jsonl]
"""
import argparse
import collections
import json
import math
import time

import aiohttp
from aiohttp import web


class Conductor:
    def __init__(self, a):
        b = json.load(open(a.slo_base))
        self.ttft = {m: a.ttft_scale * v["ttft_s"] for m, v in b.items()}
        self.tpot = {m: a.tpot_scale * v["tpot_ms"] / 1000 for m, v in b.items()}
        self.enabled = a.conductor
        self.cap = math.inf  # no cap until a request actually misses its TPOT SLO
        self.floor, self.md, self.ai_frac, self.cooldown = a.cap_floor, a.cap_md, a.cap_ai, a.cap_cooldown
        self.ai = 0.0
        # v2 (--cap-window N): shrink only when >= --cap-miss-frac of the last N finished
        # requests missed TPOT; grow by --cap-ai-mult of the current cap per comfortable one
        self.window, self.miss_frac, self.ai_mult = a.cap_window, a.cap_miss_frac, a.cap_ai_mult
        self.recent = collections.deque(maxlen=a.cap_window or 1)
        self.last_md = 0.0
        self.colocated = not a.decode
        self.ttft_ewma = {}  # colocated: model -> moving average of TTFT / SLO of finished requests
        self.waiting = {}  # model -> {rid: arrival} (no first token yet)
        self.load = {}     # rid -> tokens counted in D
        self.D = 0.0
        self.n = {"admitted": 0, "rej_ttft": 0, "rej_tpot": 0}

    def admit(self, rid, model, tokens, now):
        if self.enabled:
            if self.colocated:  # the first token is only seen when the request finishes
                # decays while nothing finishes (e.g. while every arrival is rejected), so a
                # model is never locked out: e-folding time max(1 s, 2x its TTFT SLO)
                e, t = self.ttft_ewma.get(model, (0.0, now))
                tau = max(1.0, 2 * self.ttft.get(model, 0.5))
                late = e * math.exp(-(now - t) / tau) > 1.0
            else:
                w = self.waiting.get(model)
                late = bool(w) and model in self.ttft and now - min(w.values()) > self.ttft[model]
            if late:
                self.n["rej_ttft"] += 1
                return "ttft"
            if self.D > 0 and self.D + tokens > self.cap:
                self.n["rej_tpot"] += 1
                return "tpot"
        self.n["admitted"] += 1
        self.load[rid] = tokens  # counted in D from admission until it finishes
        self.D += tokens
        if not self.colocated:
            self.waiting.setdefault(model, {})[rid] = now
        return None

    def observe_ttft(self, model, ttft_s):
        if model in self.ttft and ttft_s is not None:
            r = ttft_s / self.ttft[model]
            e = self.ttft_ewma.get(model, (r, 0.0))[0]
            self.ttft_ewma[model] = (0.7 * e + 0.3 * r, time.time())

    def first_token(self, rid, model):
        self.waiting.get(model, {}).pop(rid, None)

    def finish(self, rid, model, tpot_s, now):
        """tpot_s: the request's TPOT as benchmark.py computes it (None if unknown)."""
        self.first_token(rid, model)
        d_before = self.D
        self.D -= self.load.pop(rid, 0)
        if tpot_s is None or model not in self.tpot:
            return
        r = tpot_s / self.tpot[model]
        if self.window:  # v2: react to the recent miss rate, grow in proportion to the cap
            self.recent.append(r > 1.0)
            miss = sum(self.recent) / len(self.recent)
            if len(self.recent) >= self.window // 2 and miss >= self.miss_frac:
                if now - self.last_md >= self.cooldown:
                    self.cap = max(self.floor, min(self.cap, d_before) * self.md)
                    self.last_md = now
            elif r < 0.8 and miss < self.miss_frac / 2 and self.cap < math.inf and d_before > 0.7 * self.cap:
                self.cap *= 1 + self.ai_mult
            return
        if r > 1.0:
            if now - self.last_md >= self.cooldown:
                self.cap = max(self.floor, min(self.cap, d_before) * self.md)
                self.ai = self.ai or self.ai_frac * self.cap  # step size from the first cap
                self.last_md = now
        elif r < 0.8 and self.cap < math.inf and d_before > 0.7 * self.cap:
            self.cap += self.ai


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--prefill", required=True, help="prefill server (or the only server, if no --decode)")
    p.add_argument("--decode")
    p.add_argument("--log")
    p.add_argument("--conductor", action="store_true", help="enable admission control")
    p.add_argument("--slo-base", help="PRISM_SLO_BASE json (needed for --conductor; also logs SLO ratios)")
    p.add_argument("--ttft-scale", type=float, default=5)
    p.add_argument("--tpot-scale", type=float, default=2)
    p.add_argument("--cap-floor", type=float, default=30000)
    p.add_argument("--cap-md", type=float, default=0.9)
    p.add_argument("--cap-ai", type=float, default=0.02, help="additive increase, as a share of the first cap")
    p.add_argument("--cap-cooldown", type=float, default=1.0)
    p.add_argument("--cap-window", type=int, default=0, help="v2 cap control: window of finished requests (0 = v1)")
    p.add_argument("--cap-miss-frac", type=float, default=0.25)
    p.add_argument("--cap-ai-mult", type=float, default=0.02)
    p.add_argument("--cap-signal", choices=["tpot", "decode"], default="tpot",
                   help="v3 (disaggregated): adapt the cap to the decode server's per-token time")
    a = p.parse_args()
    if a.conductor and not a.slo_base:
        p.error("--conductor needs --slo-base")
    logf = open(a.log, "a", buffering=1) if a.log else None
    cond = Conductor(a) if a.slo_base else None
    state = {}

    def log(rec):
        if logf:
            if cond:
                rec.update(D=round(cond.D), cap=None if cond.cap == math.inf else round(cond.cap))
            logf.write(json.dumps(rec) + "\n")

    async def on_start(app):
        state["s"] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                           timeout=aiohttp.ClientTimeout(total=None))

    async def on_stop(app):
        await state["s"].close()

    async def post(url, body):
        async with state["s"].post(url + "/generate", json=body) as r:
            return r.status, await r.text()

    def rejected(t):
        return web.json_response({"text": "", "meta_info": {
            "finish_reason": {"type": "abort", "message": "rejected by conductor"},
            "arrival_timestamp": t, "out_queue_timestamp": t, "prefill_finish_timestamp": t,
            "decode_timestamps": [], "finish_timestamp": t, "cached_tokens": 0, "prompt_tokens": 0}})

    async def generate(request):
        t_arr = time.time()
        body = await request.json()
        rid, model = str(body.get("rid", "")), body.get("model")
        sp = dict(body.get("sampling_params") or {})
        out_len = int(sp.get("max_new_tokens", 16))
        tokens = int(body.get("prompt_len") or len(body.get("text", "")) // 4) + out_len
        if cond:
            why = cond.admit(rid, model, tokens, t_arr)
            if why:
                log({"rid": rid, "model": model, "out_len": out_len, "arrival": t_arr, "rejected": why})
                return rejected(t_arr)
        try:
            if not a.decode:  # colocated: one server does both phases
                st, txt = await post(a.prefill, body)
                if st != 200:
                    return web.Response(status=st, text=txt, content_type="application/json")
                r = json.loads(txt)
                m = r.get("meta_info") or {}
                m["arrival_timestamp"] = t_arr
                pf, fin = m.get("prefill_finish_timestamp"), m.get("finish_timestamp")
                tpot = (fin - pf) / out_len if pf and fin and out_len > 1 else None
                if cond:
                    cond.observe_ttft(model, pf - t_arr if pf else None)
                    cond.finish(rid, model, tpot, time.time())
                log({"rid": rid, "model": model, "out_len": out_len, "arrival": t_arr,
                     "first_token": pf, "finish": fin, "tpot": tpot,
                     "cached": m.get("cached_tokens"), "prompt_tokens": m.get("prompt_tokens")})
                return web.json_response(r)

            pb = dict(body, sampling_params=dict(sp, max_new_tokens=1))
            st, txt = await post(a.prefill, pb)
            if st != 200:
                return web.Response(status=st, text=txt, content_type="application/json")
            pr = json.loads(txt)
            pm = pr.get("meta_info") or {}
            t_p = time.time()
            if cond:
                cond.first_token(rid, model)
            if out_len <= 1 or pm.get("finish_reason", {}).get("type") == "abort":
                pm["arrival_timestamp"] = t_arr
                return web.json_response(pr)
            db = dict(body, text=body["text"] + pr["text"], rid=f"{rid}_d",
                      sampling_params=dict(sp, max_new_tokens=out_len - 1))
            st, txt = await post(a.decode, db)
            if st != 200:
                return web.Response(status=st, text=txt, content_type="application/json")
            dr = json.loads(txt)
            dm = dr.get("meta_info") or {}
            # Prism leaves finish_timestamp unset when the decode leg's only token comes out
            # of its prefill (out_len 2): the request finished at that first token.
            if dm.get("finish_timestamp") is None:
                dm["finish_timestamp"] = dm.get("prefill_finish_timestamp")
            pf, fin = pm.get("prefill_finish_timestamp"), dm.get("finish_timestamp")
            tpot = (fin - pf) / out_len if pf and fin else None
            sig = tpot
            if a.cap_signal == "decode":
                # v3: the decode server's own per-token time, without the handoff and any
                # wait for the decode server to reactivate the model; those are not
                # caused by load, and counting them made the cap collapse (rejections idle
                # models, idle models get deactivated, reactivation delays read as overload).
                dpf = dm.get("prefill_finish_timestamp")
                sig = (fin - dpf) / (out_len - 2) if dpf and fin and out_len > 2 else None
            if cond:
                cond.finish(rid, model, sig, time.time())
            meta = dict(dm)
            meta.update(
                arrival_timestamp=t_arr,
                out_queue_timestamp=pm.get("out_queue_timestamp"),
                prefill_finish_timestamp=pf,
                decode_timestamps=(pm.get("decode_timestamps") or []) + (dm.get("decode_timestamps") or []),
                cached_tokens=pm.get("cached_tokens", -1),  # the prefill pool's prefix reuse
                prompt_tokens=pm.get("prompt_tokens", -1),
                pd_decode_cached_tokens=dm.get("cached_tokens", -1),  # handed over through Mooncake
                pd_decode_prompt_tokens=dm.get("prompt_tokens", -1),
            )
            log({"rid": rid, "model": model, "out_len": out_len, "arrival": t_arr,
                 "prefill_first_token": pf, "prefill_returned": t_p,
                 "decode_arrival": dm.get("arrival_timestamp"),
                 "decode_first_token": dm.get("prefill_finish_timestamp"), "finish": fin, "tpot": tpot,
                 "prefill_cached": pm.get("cached_tokens"), "prompt_tokens": pm.get("prompt_tokens"),
                 "decode_cached": dm.get("cached_tokens"), "decode_prompt": dm.get("prompt_tokens")})
            return web.json_response({"text": pr["text"] + dr["text"], "meta_info": meta})
        finally:
            if cond:  # error paths: never leave a request counted as waiting or in D
                if rid in cond.load:
                    cond.D -= cond.load.pop(rid)
                cond.first_token(rid, model)

    async def stats(request):
        return web.json_response({"conductor": cond.n if cond else None,
                                  "D": cond.D if cond else None,
                                  "cap": (None if cond.cap == math.inf else cond.cap) if cond else None})

    async def forward(request):
        path = request.match_info["tail"]
        data = await request.read()
        targets = [a.prefill, a.decode] if path == "flush_cache" and a.decode else [a.prefill]
        res = None
        for t in targets:
            async with state["s"].request(request.method, f"{t}/{path}", data=data,
                                          headers={"Content-Type": request.content_type}) as r:
                res = (r.status, await r.read(), r.content_type)
        return web.Response(status=res[0], body=res[1], content_type=res[2])

    app = web.Application(client_max_size=64 << 20)
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)
    app.router.add_route("POST", "/generate", generate)
    app.router.add_route("PUT", "/generate", generate)
    app.router.add_route("GET", "/conductor_stats", stats)
    app.router.add_route("*", "/{tail:.*}", forward)
    web.run_app(app, host="127.0.0.1", port=a.port, access_log=None)


if __name__ == "__main__":
    main()
