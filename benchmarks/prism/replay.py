"""Replay intended arrivals against Prism's native /generate streaming endpoint."""

import argparse
import asyncio
import hashlib
import json
import math
import time
from pathlib import Path

from benchmarks.prism.metrics import summarize
from benchmarks.prism.slos import scaled_slos


def materialize(rows, model_configs):
    from transformers import AutoTokenizer
    paths = {c["model_name"]: c["model_path"] for c in model_configs}
    tokenizers = {p: AutoTokenizer.from_pretrained(p, local_files_only=True) for p in set(paths.values())}
    out = []
    for row in rows:
        tokenizer = tokenizers[paths[row["model"]]]
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if not ids:
            raise ValueError("Empty tokenized source prompt")
        n = row["input_tokens"]
        # Preserve source requested lengths despite the tokenizer/model substitution.
        ids = (ids * ((n + len(ids) - 1) // len(ids)))[:n]
        out.append({**row, "input_ids": ids})
    return out


def validate_context(rows, context_limit=4096):
    too_long = [row["id"] for row in rows if row["input_tokens"] + row["output_tokens"] > context_limit]
    if too_long:
        raise ValueError(f"{len(too_long)} requests exceed context {context_limit}; primary replay will not silently truncate")


async def request(session, endpoint, row, epoch, slos, scale, timeout_s):
    import aiohttp
    arrival = epoch + row["offset_s"]
    sent = time.monotonic()
    result = {"id": row["id"], "model": row["model"], "offset_s": row["offset_s"],
              "sent_s": sent - epoch, "client_lag_s": sent - arrival, "ok": False,
              "ttft_slo_s": slos[row["model"]]["ttft_s"] * scale,
              "tpot_slo_s": slos[row["model"]]["tpot_s"] * scale}
    first = last = None
    first_count = None
    last_count = 0
    final = None
    done = False
    deadline = arrival + timeout_s
    if sent >= deadline:
        return {**result, "status": "client_overload", "end_s": sent - epoch}
    payload = {"model": row["model"], "input_ids": row["input_ids"], "rid": row["id"],
               "sampling_params": {"temperature": 0, "max_new_tokens": row["output_tokens"], "ignore_eos": True},
               "prompt_len": len(row["input_ids"]), "output_len": row["output_tokens"],
               "stream": True, "return_logprob": False,
               "slo": max(.001, slos[row["model"]]["ttft_s"] * scale - (sent - arrival))}
    try:
        async with session.post(endpoint.rstrip("/") + "/generate", json=payload,
                                timeout=aiohttp.ClientTimeout(total=deadline - sent)) as response:
            if response.status != 200:
                return {**result, "status": "http_error", "http_status": response.status,
                        "error": (await response.text())[:1000], "end_s": time.monotonic() - epoch}
            # aiohttp's line iterator buffers partial TCP chunks until newline.
            async for raw in response.content:
                if not raw.startswith(b"data:"):
                    continue
                value = raw[5:].strip()
                if value == b"[DONE]":
                    done = True
                    break
                event = json.loads(value)
                if "error" in event:
                    raise ValueError(event["error"])
                meta = event.get("meta_info", {})
                count = meta.get("completion_tokens", 0)
                if count > last_count:
                    now = time.monotonic()
                    if first_count is None:
                        first_count = count
                    first = first if first is not None else now
                    last = now
                    last_count = count
                final = event
            ended = time.monotonic()
        if not done or first is None or final is None:
            raise ValueError("Incomplete stream")
        meta = final["meta_info"]
        ids = meta.get("benchmark_output_ids", [])
        finish = meta.get("finish_reason") or {}
        if (finish.get("type") == "abort" or last_count != row["output_tokens"] or
                meta.get("prompt_tokens") != len(row["input_ids"]) or len(ids) != last_count):
            raise ValueError(f"Token/finish validation failed: {meta.get('prompt_tokens')}, {last_count}, {len(ids)}, {finish}")
        server_prefill = meta.get("prefill_finish_timestamp")
        server_finish = meta.get("finish_timestamp")
        if not (isinstance(server_prefill, (int, float)) and isinstance(server_finish, (int, float))
                and math.isfinite(server_prefill) and math.isfinite(server_finish)
                and server_finish >= server_prefill):
            raise ValueError("Missing or invalid native token timing")
        return {**result, "ok": True, "status": "ok", "end_s": ended - epoch,
                "ttft_s": first - arrival, "service_ttft_s": first - sent,
                "tpot_s": (server_finish - server_prefill) / (last_count - 1) if last_count > 1 else None,
                "client_tpot_s": (last - first) / (last_count - 1) if last_count > 1 else None,
                "first_observed_token_count": first_count,
                "e2e_s": ended - arrival, "input_tokens": len(row["input_ids"]),
                "output_tokens": last_count, "output_ids": ids,
                "server_decode_timestamps": meta.get("decode_timestamps", []),
                "output_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "server_timing": {k: meta[k] for k in ("arrival_timestamp", "prefill_finish_timestamp",
                    "finish_timestamp", "out_queue_timestamp") if k in meta}}
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError) as exc:
        return {**result, "status": "request_failed", "error": str(exc), "end_s": time.monotonic() - epoch}


async def replay(rows, endpoint, slos, output, scale=1, timeout_s=120, max_inflight=512, duration=0):
    import aiohttp
    if max_inflight < 1 or timeout_s <= 0:
        raise ValueError("Concurrency and timeout must be positive")
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError("Replay needs nonempty requests with unique IDs")
    for row in rows:
        if row["model"] not in slos or row["offset_s"] < 0:
            raise ValueError("Missing calibration or invalid arrival")
    epoch = time.monotonic() + 1
    pending = set()
    all_tasks = []
    results = []
    Path(output).with_suffix(".replay.json").write_text(json.dumps({
        "monotonic_epoch_s": epoch, "wall_epoch_s": time.time() + epoch - time.monotonic(),
        "offered_duration_s": duration, "slo_provenance": slos.get("_metadata", {})}, indent=2) + "\n")
    with Path(output).open("w") as sink:
        def record(row):
            results.append(row)
            sink.write(json.dumps(row, sort_keys=True) + "\n")
            sink.flush()

        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
            async def run_one(row):
                record(await request(session, endpoint, row, epoch, slos, scale, timeout_s))

            for row in sorted(rows, key=lambda r: (r["offset_s"], r["id"])):
                await asyncio.sleep(max(0.0, epoch + row["offset_s"] - time.monotonic()))
                pending = {t for t in pending if not t.done()}
                if len(pending) >= max_inflight:
                    record({"id": row["id"], "model": row["model"], "offset_s": row["offset_s"],
                            "ok": False, "status": "client_overload", "end_s": time.monotonic() - epoch,
                            "ttft_slo_s": slos[row["model"]]["ttft_s"] * scale,
                            "tpot_slo_s": slos[row["model"]]["tpot_s"] * scale})
                else:
                    task = asyncio.create_task(run_one(row))
                    pending.add(task)
                    all_tasks.append(task)
            if all_tasks:
                await asyncio.gather(*all_tasks)
    return summarize(results, slos, scale, duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--slos", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:30000")
    parser.add_argument("--scale", type=float, default=5, help="Common scale, overridden by metric-specific scales")
    parser.add_argument("--ttft-scale", type=float)
    parser.add_argument("--tpot-scale", type=float)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-inflight", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.plan.read_text().splitlines()]
    rows = materialize(rows, json.loads(args.config.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.plan.with_suffix(".meta.json").read_text())
    slos = scaled_slos(json.loads(args.slos.read_text()),
                       args.ttft_scale if args.ttft_scale is not None else args.scale,
                       args.tpot_scale if args.tpot_scale is not None else args.scale)
    summary = asyncio.run(replay(rows, args.endpoint, slos, args.out,
                                 1, args.timeout, args.max_inflight, meta["duration_s"]))
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
