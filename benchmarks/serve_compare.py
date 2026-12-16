#!/usr/bin/env python3
"""Small, fixed-workload OpenAI completions benchmark for KV systems.

Runs against the same vLLM endpoint for baseline, kvcached, and Mooncake.
Saves every request so summaries can be recomputed without trusting a console log.
"""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer


CORPUS = (
    "A cache stores the key and value tensors used by attention during text "
    "generation. Reusing a previously computed prefix can reduce prefill work, "
    "while evicting old entries frees memory for active requests. The scheduler "
    "must balance latency, throughput, and memory pressure across users. "
)


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    rank = (len(values) - 1) * p / 100
    lo, hi = math.floor(rank), math.ceil(rank)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def make_prompts(tokenizer, count, input_tokens, phase, tag="", start=0):
    corpus = CORPUS * (input_tokens // 12 + 4)
    if phase == "reuse":
        # Distinct long prompts, sent twice: round 2 can only skip prefill if the
        # first round's KV survived the GPU cache pressure (or was offloaded).
        phase = "unique"
    if phase == "shared":
        prefix = tokenizer.decode(
            tokenizer.encode(corpus, add_special_tokens=False)[:input_tokens],
            skip_special_tokens=True,
        )
        return [f"{prefix}\nTask number {i:05d}: give a short explanation." for i in range(count)]
    prompts = []
    for i in range(start, start + count):
        marker = f"Unique benchmark {tag}request {i:05d}. " * 8
        text = marker + corpus
        prompts.append(
            tokenizer.decode(
                tokenizer.encode(text, add_special_tokens=False)[:input_tokens],
                skip_special_tokens=True,
            )
        )
    return prompts


def request(host, port, model, prompt, output_tokens, index):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    conn = http.client.HTTPConnection(host, port, timeout=180)
    started = time.perf_counter()
    first = None
    generated = ""
    usage = None
    try:
        conn.request(
            "POST", "/v1/completions", json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(512)!r}")
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices and choices[0].get("text"):
                if first is None:
                    first = time.perf_counter()
                generated += choices[0]["text"]
        ended = time.perf_counter()
        if first is None:
            raise RuntimeError("No streamed output token")
        return {
            "index": index,
            "ok": True,
            "ttft_s": first - started,
            "e2e_s": ended - started,
            "output_tokens": usage.get("completion_tokens") if usage else None,
            "input_tokens": usage.get("prompt_tokens") if usage else None,
            "output_sha256": hashlib.sha256(generated.encode()).hexdigest(),
            "output_text": generated,
        }
    except Exception as exc:
        return {"index": index, "ok": False, "error": str(exc)}
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local model directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--phase", choices=["unique", "shared", "reuse"], required=True)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--input-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hybrid-failure", choices=["missing", "corrupt"])
    parser.add_argument("--tag", default="",
                        help="Prompt marker, so different phases never share a prefix")
    parser.add_argument("--stop-file", type=Path,
                        help="Background traffic: keep sending requests (--requests is "
                             "ignored) until this file exists")
    parser.add_argument("--gap-s", type=float, default=0.0,
                        help="With --stop-file: pause between a worker's requests")
    args = parser.parse_args()
    if args.tag:
        args.tag = args.tag + " "
    if args.hybrid_failure and args.phase != "reuse":
        parser.error("hybrid failure injection requires the two-pass reuse phase")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.stop_file:
        run_until_stop(args, tokenizer)
        return
    prompts = make_prompts(tokenizer, args.requests, args.input_tokens, args.phase, args.tag)
    if args.phase == "shared":
        warm = request(args.host, args.port, args.model, prompts[0], args.output_tokens, -1)
        if not warm["ok"]:
            raise RuntimeError(f"Warm-up failed: {warm['error']}")

    rounds = 2 if args.phase == "reuse" else 1
    result = {"config": vars(args) | {"output": str(args.output)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    for round_no in range(rounds):
        phase_start = time.time_ns()
        summary, rows = run_round(args, tokenizer, prompts)
        phase_end = time.time_ns()
        with args.output.with_suffix(".phases.jsonl").open("a") as timeline:
            timeline.write(json.dumps({"round": round_no + 1, "start_wall_ns": phase_start,
                                       "end_wall_ns": phase_end}) + "\n")
        key = "summary" if round_no == rounds - 1 else f"summary_round{round_no + 1}"
        result[key] = summary
        result["requests" if round_no == rounds - 1 else f"requests_round{round_no + 1}"] = rows
        print(json.dumps({key: summary}, indent=2))
        failed = failed or not summary["succeeded"] or summary["failed"]
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        if round_no == 0 and args.hybrid_failure:
            subprocess.run([sys.executable, str(Path(__file__).with_name("inject_store_failure.py")),
                            "--run-dir", str(args.output.parent), "--mode", args.hybrid_failure], check=True)
    if args.phase == "reuse":
        first = {r["index"]: r.get("output_sha256") for r in result["requests_round1"] if r["ok"]}
        second = {r["index"]: r.get("output_sha256") for r in result["requests"] if r["ok"]}
        result["round_output_hash_mismatches"] = sum(
            first.get(i) != second.get(i) for i in first.keys() & second.keys()
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if failed:
        raise SystemExit(1)


def summarize(rows, duration):
    good = [r for r in rows if r["ok"]]
    return {
        "requested": len(rows),
        "succeeded": len(good),
        "failed": len(rows) - len(good),
        "wall_s": duration,
        "requests_per_s": len(good) / duration,
        "output_tokens_per_s": sum(r["output_tokens"] or 0 for r in good) / duration,
        "mean_input_tokens": statistics.mean(r["input_tokens"] or 0 for r in good) if good else None,
        "mean_output_tokens": statistics.mean(r["output_tokens"] or 0 for r in good) if good else None,
        "ttft_p50_ms": 1000 * percentile([r["ttft_s"] for r in good], 50) if good else None,
        "ttft_p95_ms": 1000 * percentile([r["ttft_s"] for r in good], 95) if good else None,
        "e2e_p50_ms": 1000 * percentile([r["e2e_s"] for r in good], 50) if good else None,
        "e2e_p95_ms": 1000 * percentile([r["e2e_s"] for r in good], 95) if good else None,
    }


def run_until_stop(args, tokenizer):
    """Light background traffic that lasts exactly as long as another phase."""
    import itertools
    import threading
    counter = itertools.count()
    lock = threading.Lock()
    rows = []

    def worker():
        while not args.stop_file.exists():
            with lock:
                i = next(counter)
            prompt = make_prompts(tokenizer, 1, args.input_tokens, "unique", args.tag, i)[0]
            row = request(args.host, args.port, args.model, prompt, args.output_tokens, i)
            row.pop("output_text", None)
            with lock:
                rows.append(row)
            if args.gap_s:
                time.sleep(args.gap_s)

    started = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows.sort(key=lambda r: r["index"])
    summary = summarize(rows, time.perf_counter() - started)
    result = {"config": {k: str(v) for k, v in vars(args).items()},
              "summary": summary, "requests": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"summary": summary}, indent=2))
    if summary["failed"]:
        raise SystemExit(1)


def run_round(args, tokenizer, prompts):
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(request, args.host, args.port, args.model, prompt,
                        args.output_tokens, i)
            for i, prompt in enumerate(prompts)
        ]
        rows = [f.result() for f in futures]
    duration = time.perf_counter() - started
    good = [r for r in rows if r["ok"]]
    for row in good:
        if row["output_tokens"] is None:
            row["output_tokens"] = len(
                tokenizer.encode(row["output_text"], add_special_tokens=False)
            )
        if row["input_tokens"] is None:
            row["input_tokens"] = len(
                tokenizer.encode(prompts[row["index"]], add_special_tokens=False)
            )
        del row["output_text"]
    summary = {
        "requested": len(rows),
        "succeeded": len(good),
        "failed": len(rows) - len(good),
        "wall_s": duration,
        "requests_per_s": len(good) / duration,
        "output_tokens_per_s": sum(r["output_tokens"] for r in good) / duration,
        "mean_input_tokens": statistics.mean(r["input_tokens"] for r in good) if good else None,
        "mean_output_tokens": statistics.mean(r["output_tokens"] for r in good) if good else None,
        "ttft_p50_ms": 1000 * percentile([r["ttft_s"] for r in good], 50) if good else None,
        "ttft_p95_ms": 1000 * percentile([r["ttft_s"] for r in good], 95) if good else None,
        "e2e_p50_ms": 1000 * percentile([r["e2e_s"] for r in good], 50) if good else None,
        "e2e_p95_ms": 1000 * percentile([r["e2e_s"] for r in good], 95) if good else None,
    }
    return summary, rows


if __name__ == "__main__":
    main()
