#!/usr/bin/env python3
"""Open-loop HTTP replay of a sealed plan against existing model endpoints.

Each request retains its intended arrival. A bounded client queue rejects
excess arrivals instead of silently turning a trace into closed-loop traffic.
TTFT includes that queue delay. All failed/rejected/deadline requests remain
in the offered-request denominator. Prompt construction is outside timing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from urllib.parse import urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.trace_workload import canonical, prompt_tokens, validate_plan


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    rank = (len(values) - 1) * p
    lo, hi = math.floor(rank), math.ceil(rank)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def _failure(row, status, **extra):
    return {"id": row["id"], "target": row["target"], "offset_s": row["offset_s"],
            "ok": False, "status": status, **extra}


def stream_completion(row, prompt, endpoint, *, arrival, deadline):
    """Force the sealed output length; enforce an arrival-relative deadline."""
    sent = time.monotonic()
    if sent >= deadline:
        return _failure(row, "expired_in_client_queue", client_queue_s=sent-arrival)
    url = urlsplit(endpoint["base_url"])
    if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
        raise ValueError("endpoint must be an HTTP(S) base URL")
    klass = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = klass(url.hostname, url.port, timeout=max(.001, deadline-sent))
    expired = threading.Event()
    response = None

    def cancel():
        expired.set()
        sock = conn.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    timer = threading.Timer(max(.001, deadline-sent), cancel)
    timer.daemon = True
    timer.start()
    first = last = None
    chunks = []
    usage = None
    done = False
    try:
        path = url.path.rstrip("/")
        path += "/completions" if path.endswith("/v1") else "/v1/completions"
        payload = {"model": endpoint["model"], "prompt": prompt,
                   "max_tokens": row["output_tokens"], "temperature": 0,
                   "ignore_eos": True, "stream": True,
                   "stream_options": {"include_usage": True}}
        conn.request("POST", path, canonical(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return _failure(row, "http_error", http_status=response.status,
                            error=response.read(512).decode(errors="replace"),
                            client_queue_s=sent-arrival)
        while True:
            if expired.is_set() or time.monotonic() >= deadline:
                return _failure(row, "deadline", client_queue_s=sent-arrival)
            line = response.readline()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices and choices[0].get("text"):
                now = time.monotonic()
                first = first or now
                last = now
                chunks.append(choices[0]["text"])
        ended = time.monotonic()
        if expired.is_set() or ended >= deadline:
            return _failure(row, "deadline", client_queue_s=sent-arrival)
        if not done or first is None or usage is None:
            return _failure(row, "incomplete_stream_or_usage", client_queue_s=sent-arrival)
        count = usage.get("completion_tokens")
        if usage.get("prompt_tokens") != len(prompt) or count != row["output_tokens"]:
            return _failure(row, "token_count_mismatch", usage=usage,
                            expected_input_tokens=len(prompt), expected_output_tokens=row["output_tokens"],
                            client_queue_s=sent-arrival)
        return {"id": row["id"], "target": row["target"], "offset_s": row["offset_s"],
                "ok": True, "status": "ok", "client_queue_s": sent-arrival,
                "ttft_s": first-arrival, "service_ttft_s": first-sent,
                "e2e_s": ended-arrival, "service_e2e_s": ended-sent,
                # Include the whole decode through stream completion. Ignored
                # special tokens can make the last visible-text chunk precede
                # the final generated token substantially under ignore_eos.
                "tpot_s": (ended-first)/(count-1) if count > 1 else 0,
                "input_tokens": len(prompt), "output_tokens": count,
                "output_sha256": hashlib.sha256("".join(chunks).encode()).hexdigest()}
    except Exception as exc:
        return _failure(row, "deadline" if expired.is_set() or time.monotonic() >= deadline
                        else "transport_error", error=f"{type(exc).__name__}: {exc}",
                        client_queue_s=sent-arrival)
    finally:
        timer.cancel()
        if response is not None:
            response.close()
        conn.close()


def summarize(rows, elapsed_s, *, ttft_slo_s, tpot_slo_s):
    good = [r for r in rows if r["ok"]]
    slo = [r for r in good if r["ttft_s"] <= ttft_slo_s and r["tpot_s"] <= tpot_slo_s]
    return {"offered": len(rows), "completed": len(good), "failed_or_rejected": len(rows)-len(good),
            "elapsed_including_drain_s": elapsed_s,
            "status_counts": {status: sum(r["status"] == status for r in rows)
                              for status in sorted({r["status"] for r in rows})},
            "arrival_ttft_p50_s_successful": percentile([r["ttft_s"] for r in good], .5),
            "arrival_ttft_p95_s_successful": percentile([r["ttft_s"] for r in good], .95),
            "service_ttft_p95_s_successful": percentile([r["service_ttft_s"] for r in good], .95),
            "arrival_e2e_p95_s_successful": percentile([r["e2e_s"] for r in good], .95),
            "client_queue_p95_s": percentile([r["client_queue_s"] for r in rows if "client_queue_s" in r], .95),
            "tpot_p95_s_successful": percentile([r["tpot_s"] for r in good], .95),
            "slo_ttft_s": ttft_slo_s, "slo_tpot_s": tpot_slo_s,
            "slo_good": len(slo), "slo_attainment_all_offered": len(slo)/len(rows) if rows else 0,
            "slo_good_requests_per_s": len(slo)/elapsed_s,
            "ttft_1s_sensitivity_good": sum(r["ttft_s"] <= 1 and r["tpot_s"] <= tpot_slo_s for r in good),
            "output_tokens_per_s": sum(r["output_tokens"] for r in good)/elapsed_s}


def replay(plan, endpoints, prompts, *, workers, max_pending, request_deadline_s,
           ttft_slo_s, tpot_slo_s, output, sender=stream_completion):
    validate_plan(plan)
    if workers < 1 or max_pending < workers or request_deadline_s <= 0:
        raise ValueError("positive workers/deadline and max_pending >= workers required")
    if ttft_slo_s <= 0 or tpot_slo_s <= 0:
        raise ValueError("positive SLO thresholds required")
    if {r["id"] for r in plan["requests"]} != set(prompts):
        raise ValueError("every request needs its preconstructed prompt")
    for row in plan["requests"]:
        if row["target"] not in endpoints or len(prompts[row["id"]]) != row["input_tokens"]:
            raise ValueError("endpoint or prompt geometry missing")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pending, rows = {}, []
    start_wall_ns = time.time_ns()
    started = time.monotonic()
    timeline = (output / "requests.jsonl").open("x", buffering=1)

    def append(row):
        rows.append(row)
        timeline.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")

    def collect():
        for future, event in list(pending.items()):
            if future.done():
                try:
                    append(future.result())
                except Exception as exc:
                    append(_failure(event, "client_worker_error", error=f"{type(exc).__name__}: {exc}"))
                del pending[future]

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in plan["requests"]:
                arrival = started + row["offset_s"]
                while time.monotonic() < arrival:
                    collect()
                    time.sleep(min(.01, max(0, arrival-time.monotonic())))
                collect()
                now = time.monotonic()
                if now >= arrival + request_deadline_s:
                    append(_failure(row, "missed_arrival_deadline", client_queue_s=now-arrival))
                elif len(pending) >= max_pending:
                    append(_failure(row, "client_overload", client_queue_s=now-arrival))
                else:
                    future = pool.submit(sender, row, prompts[row["id"]], endpoints[row["target"]],
                                         arrival=arrival, deadline=arrival+request_deadline_s)
                    pending[future] = row
            observation_end = started + plan["duration_s"]
            while pending or time.monotonic() < observation_end:
                collect()
                time.sleep(.01)
    finally:
        timeline.close()
    elapsed = max(plan["duration_s"], time.monotonic()-started)
    ordered = sorted(rows, key=lambda r: (r["offset_s"], r["id"]))
    result = {"schema": "hybrid-trace-result-v1", "plan_sha256": plan["sha256"],
              "start_wall_ns": start_wall_ns, "end_wall_ns": time.time_ns(),
              "client": {"workers": workers, "max_pending": max_pending,
                         "request_deadline_s": request_deadline_s, "arrival_mode": "open-loop",
                         "ttft_measurement": "first nonempty streamed text minus intended arrival",
                         "tpot_measurement": "stream completion minus first visible text, divided by generated tokens minus one"},
              "summary": summarize(ordered, elapsed, ttft_slo_s=ttft_slo_s, tpot_slo_s=tpot_slo_s),
              "by_target": {target: summarize([r for r in ordered if r["target"] == target], elapsed,
                                               ttft_slo_s=ttft_slo_s, tpot_slo_s=tpot_slo_s)
                            for target in sorted({r["target"] for r in ordered})},
              "requests": ordered}
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--endpoints", type=Path, required=True,
                   help='JSON: alias -> {"base_url": "http://127.0.0.1:8000", "model": "...", "tokenizer": "..."}')
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--label", required=True, help="static, independent, joint-fresh, joint-pooled, etc.")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-pending", type=int, default=64)
    p.add_argument("--request-deadline-s", type=float, default=120)
    p.add_argument("--ttft-slo-s", type=float, default=5)
    p.add_argument("--tpot-slo-s", type=float, default=.1)
    a = p.parse_args()
    plan = validate_plan(json.loads(a.plan.read_text()))
    endpoints = json.loads(a.endpoints.read_text())
    from transformers import AutoTokenizer
    vocabularies, fingerprints = {}, {}
    for alias in sorted({r["target"] for r in plan["requests"]}):
        cfg = endpoints[alias]
        tokenizer = AutoTokenizer.from_pretrained(cfg.get("tokenizer", cfg["model"]))
        special = set(tokenizer.all_special_ids)
        valid = sorted(set(tokenizer.get_vocab().values())-special)
        vocabularies[alias] = valid
        fingerprints[alias] = {"model": cfg["model"], "tokenizer": cfg.get("tokenizer", cfg["model"]),
                               "valid_token_ids_sha256": hashlib.sha256(canonical(valid)).hexdigest(),
                               "special_ids": sorted(special)}
    prompts = {r["id"]: prompt_tokens(r, vocabularies[r["target"]], plan["seed"])
               for r in plan["requests"]}
    result = replay(plan, endpoints, prompts, workers=a.workers, max_pending=a.max_pending,
                    request_deadline_s=a.request_deadline_s, ttft_slo_s=a.ttft_slo_s,
                    tpot_slo_s=a.tpot_slo_s, output=a.output)
    result["label"] = a.label
    result["model_tokenizers"] = fingerprints
    result["prompt_hashes"] = {key: hashlib.sha256(canonical(value)).hexdigest() for key, value in prompts.items()}
    result["fidelity"] = plan["fidelity"]
    (a.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["summary"], indent=2))
    # Failures are retained and can constitute a valid overload measurement.


if __name__ == "__main__":
    main()
