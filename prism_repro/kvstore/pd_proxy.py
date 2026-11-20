#!/usr/bin/env python3
"""Prefill/decode disaggregation in front of two Prism servers (Mooncake's structure, scaled to L4s).

Mooncake (Qin et al., FAST '25) splits serving into a prefill pool and a decode pool
that share a KV cache pool in CPU memory: prefill nodes compute a prompt's KV and put
it in the pool, decode nodes load it and generate. Its Conductor routes each request
through both. Here each pool is a full Prism server (multi-model sharing, placement,
eviction) on its own GPUs, the shared pool is the Mooncake Store that kv_store.py
already uses, and this proxy plays the Conductor's routing role:

  1. send the request to the prefill server with max_new_tokens=1; the server writes
     the prompt's KV chunks through to Mooncake (PRISM_PD_ROLE=prefill +
     PRISM_KV_WRITE_THROUGH=1) and returns the first token;
  2. send prompt + first token to the decode server with the remaining tokens to
     generate; it restores the prompt's chunks from Mooncake as a prefix hit (holding
     the request out of its batch until they arrive, PRISM_PD_ROLE=decode) and decodes;
  3. return one response with Prism's meta_info, so benchmark.py's metrics apply:
     arrival = when the proxy got the request, prefill_finish = the prefill server's
     first token (TTFT), finish = the decode server's last token. The KV handoff
     therefore counts in TPOT, as it does for a real disaggregated system.

The client (benchmark.py) posts non-streaming /generate and reads one JSON line. Other
routes go to the prefill server (flush_cache goes to both).

  pd_proxy.py --port 30000 --prefill http://127.0.0.1:31000 --decode http://127.0.0.1:31200
              [--log pd_requests.jsonl]
"""
import argparse
import asyncio
import json
import time

import aiohttp
from aiohttp import web


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--prefill", required=True)
    p.add_argument("--decode", required=True)
    p.add_argument("--log")
    a = p.parse_args()
    logf = open(a.log, "a", buffering=1) if a.log else None
    state = {}

    async def on_start(app):
        state["s"] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                           timeout=aiohttp.ClientTimeout(total=None))

    async def on_stop(app):
        await state["s"].close()

    async def post(url, body):
        async with state["s"].post(url + "/generate", json=body) as r:
            txt = await r.text()
            return r.status, txt

    async def generate(request):
        t_arr = time.time()
        body = await request.json()
        sp = dict(body.get("sampling_params") or {})
        out_len = int(sp.get("max_new_tokens", 16))
        pb = dict(body, sampling_params=dict(sp, max_new_tokens=1))
        st, txt = await post(a.prefill, pb)
        if st != 200:
            return web.Response(status=st, text=txt, content_type="application/json")
        pr = json.loads(txt)
        pm = pr.get("meta_info") or {}
        t_p = time.time()
        if out_len <= 1 or pm.get("finish_reason", {}).get("type") == "abort":
            pm["arrival_timestamp"] = t_arr
            return web.json_response(pr)
        db = dict(body, text=body["text"] + pr["text"], rid=f"{body.get('rid', '')}_d",
                  sampling_params=dict(sp, max_new_tokens=out_len - 1))
        st, txt = await post(a.decode, db)
        if st != 200:
            return web.Response(status=st, text=txt, content_type="application/json")
        dr = json.loads(txt)
        dm = dr.get("meta_info") or {}
        meta = dict(dm)
        meta.update(
            arrival_timestamp=t_arr,
            out_queue_timestamp=pm.get("out_queue_timestamp"),
            prefill_finish_timestamp=pm.get("prefill_finish_timestamp"),
            decode_timestamps=(pm.get("decode_timestamps") or []) + (dm.get("decode_timestamps") or []),
            cached_tokens=pm.get("cached_tokens", -1),  # the prefill pool's prefix reuse
            prompt_tokens=pm.get("prompt_tokens", -1),
            pd_decode_cached_tokens=dm.get("cached_tokens", -1),  # handed over through Mooncake
            pd_decode_prompt_tokens=dm.get("prompt_tokens", -1),
        )
        if logf:
            logf.write(json.dumps({
                "rid": body.get("rid"), "model": body.get("model"), "out_len": out_len,
                "arrival": t_arr, "prefill_first_token": pm.get("prefill_finish_timestamp"),
                "prefill_returned": t_p, "decode_arrival": dm.get("arrival_timestamp"),
                "decode_first_token": dm.get("prefill_finish_timestamp"),
                "finish": dm.get("finish_timestamp"),
                "prefill_cached": pm.get("cached_tokens"), "prompt_tokens": pm.get("prompt_tokens"),
                "decode_cached": dm.get("cached_tokens"), "decode_prompt": dm.get("prompt_tokens")}) + "\n")
        return web.json_response({"text": pr["text"] + dr["text"], "meta_info": meta})

    async def forward(request):
        path = request.match_info["tail"]
        data = await request.read()
        targets = [a.prefill, a.decode] if path == "flush_cache" else [a.prefill]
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
    app.router.add_route("*", "/{tail:.*}", forward)
    web.run_app(app, host="127.0.0.1", port=a.port, access_log=None)


if __name__ == "__main__":
    main()
