#!/usr/bin/env python3
"""Open-loop load generator for multi-model serving experiments.

Each target is one OpenAI-compatible endpoint (one model). Requests arrive as a
Poisson process whose rate follows a piecewise-constant schedule, so the client
never waits for the server (unlike a fixed-concurrency client). Every request is
recorded so latency and SLO attainment can be recomputed offline.

Usage:
  loadgen.py --target m1=8000 --target m2=8001 \
      --schedule m1=0:60:2.0,60:120:0.2 --schedule m2=0:60:0.2,60:120:2.0 \
      --input-len 1913 --output-len 162 --out requests.jsonl

Prompts are random token ids, distinct per request, so no prefix is ever shared.
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp


def parse_schedule(text):
    """'0:60:2.0,60:120:0.2' -> [(0, 60, 2.0), (60, 120, 0.2)]"""
    out = []
    for part in text.split(","):
        start, end, rate = part.split(":")
        out.append((float(start), float(end), float(rate)))
    return out


def gap(rng, rate, cv):
    """One inter-arrival gap: exponential (Poisson) when cv == 1, else Gamma with that
    coefficient of variation (cv > 1 is burstier), as in AlpaServe/MuxServe/Prism."""
    if cv == 1:
        return rng.expovariate(rate)
    shape = 1 / cv**2
    return rng.gammavariate(shape, 1 / (rate * shape))


def arrivals(schedule, rng, cv=1.0):
    """Arrival times (seconds from start) for a piecewise rate schedule."""
    times = []
    for start, end, rate in schedule:
        if rate <= 0:
            continue
        t = start + gap(rng, rate, cv)
        while t < end:
            times.append(t)
            t += gap(rng, rate, cv)
    return times


async def one(session, url, model, prompt, output_len, record):
    payload = {"model": model, "prompt": prompt, "max_tokens": output_len,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    record["send"] = time.time()
    first = None
    tokens = 0
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event.get("usage"):
                    tokens = event["usage"].get("completion_tokens", tokens)
                choices = event.get("choices") or []
                if choices and choices[0].get("text") is not None and first is None:
                    first = time.time()
        record.update(ok=first is not None, first=first, end=time.time(), output_tokens=tokens)
    except Exception as exc:  # recorded, never raised: one failure must not stop the run
        record.update(ok=False, end=time.time(), error=str(exc)[:300])


async def main_async(args):
    rng = random.Random(args.seed)
    targets = dict(t.split("=") for t in args.target)
    names = dict(n.split("=") for n in args.served_name) if args.served_name else {}
    plan = []
    if args.trace:  # replay: one JSON line per request {t, model, input_len, output_len}
        for line in open(args.trace):
            r = json.loads(line)
            if r["model"] in targets:
                prompt = [rng.randrange(1000, 30000) for _ in range(r["input_len"])]
                plan.append((r["t"], r["model"], prompt, r["output_len"]))
    schedules = {k: parse_schedule(v) for k, v in (s.split("=", 1) for s in args.schedule or [])}
    for name, sched in schedules.items():
        for t in arrivals(sched, rng, args.cv):
            prompt = [rng.randrange(1000, 30000) for _ in range(args.input_len)]
            plan.append((t, name, prompt, args.output_len))
    plan.sort(key=lambda x: x[0])
    print(f"{len(plan)} requests over {max((p[0] for p in plan), default=0):.0f} s", flush=True)

    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    connector = aiohttp.TCPConnector(limit=0)
    records = []
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        start = time.time() + 1.0
        tasks = []
        for i, (t, name, prompt, output_len) in enumerate(plan):
            delay = start + t - time.time()
            if delay > 0:
                await asyncio.sleep(delay)
            record = {"id": i, "model": name, "scheduled": start + t, "input_tokens": len(prompt),
                      "max_tokens": output_len}
            records.append(record)
            url = f"http://127.0.0.1:{targets[name]}/v1/completions"
            tasks.append(asyncio.create_task(
                one(session, url, names.get(name, name), prompt, output_len, record)))
        await asyncio.gather(*tasks)
    with open(args.out, "w") as f:
        f.write(json.dumps({"start": start, "config": vars(args)}) + "\n")
        for r in records:
            f.write(json.dumps(r) + "\n")
    ok = sum(r.get("ok", False) for r in records)
    print(f"done: {ok}/{len(records)} ok", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", action="append", required=True, help="name=port")
    p.add_argument("--served-name", action="append", help="name=served_model_name (default: name)")
    p.add_argument("--schedule", action="append", help="name=start:end:rate,...")
    p.add_argument("--trace", help="JSONL trace to replay (arena_trace.py output)")
    p.add_argument("--input-len", type=int, default=1913)
    p.add_argument("--output-len", type=int, default=162)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cv", type=float, default=1.0, help="inter-arrival CV (1 = Poisson)")
    p.add_argument("--request-timeout", type=float, default=600)
    p.add_argument("--out", required=True)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
