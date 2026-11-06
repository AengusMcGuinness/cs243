#!/usr/bin/env python3
"""Capture small parity replays against existing servers; never starts servers.

Exact mode uses the primary request body. Tokens mode adds only response
instrumentation, after checking the server's advertised CompletionRequest.
Raw SSE bytes and every request survive parser errors and request deadlines.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import socket
import sys
import threading
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.trace_workload import canonical, fingerprint, prompt_tokens, validate_plan

PLAN_SHA256 = "8780c3686f419cb22b9899b1deda8e9efe9725a2e0dc9fcee59e56e8beb020e8"
SELECTED_IDS = ("conversation:3676", "conversation:3683", "toolagent:9024")
SCENARIOS = {"llama-alone": SELECTED_IDS[:1], "llama-pair": SELECTED_IDS[:2],
             "qwen-alone": SELECTED_IDS[2:]}
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_LINE_BYTES = 1024 * 1024
API_SOURCE = "https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/protocol.py"


def write_json(path, value):
    Path(path).write_bytes(json.dumps(value, indent=2, allow_nan=False).encode()+b"\n")


def selection(plan, scenario):
    validate_plan(plan)
    if plan["sha256"] != PLAN_SHA256:
        raise ValueError("diagnostic requires the exact primary window2 plan")
    rows = {r["id"]: r for r in plan["requests"]}
    chosen = [rows[key] for key in SCENARIOS[scenario]]
    origin = min(r["offset_s"] for r in chosen)
    return [(row, row["offset_s"]-origin) for row in chosen]


def request_payload(row, prompt, endpoint, capture):
    payload = {"model": endpoint["model"], "prompt": prompt,
               "max_tokens": row["output_tokens"], "temperature": 0,
               "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    if capture == "tokens":
        payload.update(return_token_ids=True, logprobs=5, return_tokens_as_token_ids=True)
    elif capture != "exact":
        raise ValueError("unknown capture mode")
    return payload


def parse_sse(raw):
    """Parse complete SSE data events; retain empty-text token deltas."""
    events, errors, data = [], [], []
    done = False

    def emit():
        nonlocal done
        if not data:
            return
        payload = b"\n".join(data)
        data.clear()
        if payload == b"[DONE]":
            done = True
            return
        try:
            event = json.loads(payload)
            if not isinstance(event, dict):
                raise ValueError("event must be an object")
            events.append(event)
        except (ValueError, UnicodeError) as exc:
            errors.append(str(exc))

    for line in raw.splitlines():
        if not line:
            emit()
        elif line.startswith(b"data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(b" ") else value)
    if data:
        errors.append("unterminated SSE event")
        emit()
    text, token_ids, prompt_ids, logprobs, usage = [], [], None, [], None
    tokens_observed = False
    server_errors, finish_reasons = [], []
    for event in events:
        if event.get("error"):
            server_errors.append(event["error"])
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                errors.append("unexpected choice index")
                continue
            text.append(choice.get("text") or "")
            if choice.get("token_ids") is not None:
                tokens_observed = True
                token_ids.extend(choice["token_ids"])
            if choice.get("prompt_token_ids") is not None:
                if prompt_ids is not None and prompt_ids != choice["prompt_token_ids"]:
                    errors.append("conflicting returned prompt IDs")
                prompt_ids = choice["prompt_token_ids"]
            if choice.get("logprobs") is not None:
                logprobs.append(choice["logprobs"])
            if choice.get("finish_reason") is not None:
                finish_reasons.append(choice["finish_reason"])
    text = "".join(text)
    return {"done": done, "parse_errors": errors, "server_errors": server_errors,
            "text": text, "visible_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "token_ids": token_ids if tokens_observed else None,
            "prompt_token_ids": prompt_ids, "logprob_chunks": logprobs,
            "usage": usage, "finish_reasons": finish_reasons, "events": events}


def connection(base_url, timeout):
    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment or url.username:
        raise ValueError("expected HTTP(S) base URL without credentials/query/fragment")
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    return cls(url.hostname, url.port, timeout=timeout), url.path.rstrip("/")


def close_http_sockets(conn, response):
    # HTTP/1.0 may hand ownership to the response and clear conn.sock.
    stream = getattr(getattr(response, "fp", None), "raw", None)
    for sock in (conn.sock, getattr(stream, "_sock", None)):
        if sock is None:
            continue
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()


def advertised_fields(base_url, output, timeout):
    conn, base = connection(base_url, timeout)
    # Match a /v1 base URL as used by trace_replay, including a proxy prefix.
    path = base[:-3] if base.endswith("/v1") else base
    response = None
    expired = threading.Event()

    def cancel():
        expired.set()
        close_http_sockets(conn, response)

    timer = threading.Timer(timeout, cancel)
    timer.daemon = True
    timer.start()
    try:
        conn.request("GET", path+"/openapi.json")
        response = conn.getresponse()
        raw = response.read(MAX_RESPONSE_BYTES+1)
        output.write_bytes(raw)
        if expired.is_set() or response.status != 200 or len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("cannot verify advertised completion schema")
        schema = json.loads(raw)
        fields = schema["components"]["schemas"]["CompletionRequest"]["properties"]
        required = {"return_token_ids", "logprobs", "return_tokens_as_token_ids"}
        if not required <= fields.keys():
            raise ValueError("server does not advertise the requested token instrumentation")
        return sorted(required)
    finally:
        timer.cancel()
        if response is not None:
            response.close()
        conn.close()


def capture_completion(row, prompt, endpoint, payload, output, *, arrival, deadline_s):
    output.mkdir()
    request_bytes = canonical(payload)
    (output/"request.json").write_bytes(request_bytes)
    started = time.monotonic()
    deadline = arrival+deadline_s
    metadata = {"id": row["id"], "target": row["target"], "source_offset_s": row["offset_s"],
                "arrival_monotonic_s": arrival, "sent_monotonic_s": started,
                "sent_wall_ns": time.time_ns(), "client_lateness_s": started-arrival,
                "request_sha256": hashlib.sha256(request_bytes).hexdigest()}
    conn, base = connection(endpoint["base_url"], max(.001, deadline-started))
    expired = threading.Event()
    status, response = "transport_error", None

    def cancel():
        expired.set()
        close_http_sockets(conn, response)

    timer = threading.Timer(max(.001, deadline-started), cancel)
    timer.daemon = True
    timer.start()
    try:
        if started >= deadline:
            raise TimeoutError("expired before HTTP dispatch")
        path = base+"/completions" if base.endswith("/v1") else base+"/v1/completions"
        conn.request("POST", path, request_bytes, {"Content-Type": "application/json"})
        response = conn.getresponse()
        metadata.update(http_status=response.status, response_headers=response.getheaders())
        received = 0
        with (output/"response.sse").open("wb") as raw, (output/"receive.jsonl").open("w", buffering=1) as timeline:
            while True:
                if expired.is_set() or time.monotonic() >= deadline:
                    raise TimeoutError("arrival-relative deadline")
                line = response.readline(MAX_LINE_BYTES+1)
                if not line:
                    break
                raw.write(line)
                raw.flush()
                timeline.write(json.dumps({"byte_offset": received, "nbytes": len(line),
                                           "monotonic_ns": time.monotonic_ns(), "wall_ns": time.time_ns()})+"\n")
                received += len(line)
                if len(line) > MAX_LINE_BYTES or received > MAX_RESPONSE_BYTES:
                    raise ValueError("response capture size bound exceeded")
                # A completed SSE stream can leave the connection alive.
                if line.strip() == b"data: [DONE]":
                    # Retain its following event separator as part of the payload.
                    trailing = response.readline(MAX_LINE_BYTES+1)
                    raw.write(trailing)
                    break
        status = ("deadline" if expired.is_set() or time.monotonic() >= deadline
                  else "captured" if response.status == 200 else "http_error")
    except Exception as exc:
        status = "deadline" if expired.is_set() or isinstance(exc, TimeoutError) else "transport_error"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        timer.cancel()
        if response is not None:
            response.close()
        conn.close()
    body = (output/"response.sse").read_bytes() if (output/"response.sse").exists() else b""
    parsed = parse_sse(body)
    usage = parsed["usage"] or {}
    valid = (status == "captured" and parsed["done"] and not parsed["parse_errors"]
             and not parsed["server_errors"] and usage.get("prompt_tokens") == len(prompt)
             and usage.get("completion_tokens") == row["output_tokens"])
    if payload.get("return_token_ids"):
        valid = (valid and parsed["prompt_token_ids"] == prompt
                 and len(parsed["token_ids"] or []) == row["output_tokens"]
                 and sum(len(chunk.get("tokens", [])) for chunk in parsed["logprob_chunks"]) == row["output_tokens"])
    (output/"completion.txt").write_bytes(parsed["text"].encode())
    write_json(output/"parsed.json", parsed)
    metadata.update(status=status, capture_valid=bool(valid), ended_wall_ns=time.time_ns(),
                    elapsed_s=time.monotonic()-started, response_sha256=hashlib.sha256(body).hexdigest(),
                    visible_text_sha256=parsed["visible_text_sha256"], token_ids=parsed["token_ids"])
    write_json(output/"metadata.json", metadata)
    return metadata


def prepare_prompts(plan, endpoints, reference):
    from transformers import AutoTokenizer
    prompts, fingerprints = {}, {}
    rows = {r["id"]: r for r in plan["requests"]}
    for alias in ("llama", "qwen"):
        cfg = endpoints[alias]
        tokenizer = AutoTokenizer.from_pretrained(cfg.get("tokenizer", cfg["model"]), local_files_only=True)
        special = set(tokenizer.all_special_ids)
        valid = sorted(set(tokenizer.get_vocab().values())-special)
        actual = {"model": cfg["model"], "tokenizer": cfg.get("tokenizer", cfg["model"]),
                  "valid_token_ids_sha256": hashlib.sha256(canonical(valid)).hexdigest(),
                  "special_ids": sorted(special)}
        if actual != reference["model_tokenizers"][alias]:
            raise ValueError(f"primary model/tokenizer fingerprint mismatch: {alias}")
        fingerprints[alias] = actual
        for key in SELECTED_IDS:
            if rows[key]["target"] != alias:
                continue
            prompts[key] = prompt_tokens(rows[key], valid, plan["seed"])
            if hashlib.sha256(canonical(prompts[key])).hexdigest() != reference["prompt_hashes"][key]:
                raise ValueError(f"primary prompt hash mismatch: {key}")
    return prompts, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT/"benchmarks/optimization_20261106/plans/mooncake/window2.json")
    parser.add_argument("--reference", type=Path, required=True, help="primary w2-static trace-replay/result.json")
    parser.add_argument("--endpoints", type=Path, required=True, help="same model/tokenizer bindings as primary")
    parser.add_argument("--server-provenance", type=Path, required=True, help="operator-captured server/configuration evidence JSON")
    parser.add_argument("--label", required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--capture", choices=("exact", "tokens"), default="exact")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--request-deadline-s", type=float, default=120)
    parser.add_argument("--gap-s", type=float, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", help="reconstruct and verify prompts; send no HTTP requests")
    args = parser.parse_args()
    if not args.label.strip() or not 1 <= args.repeats <= 20 or not math.isfinite(args.request_deadline_s) or not 0 < args.request_deadline_s <= 120 or not math.isfinite(args.gap_s) or not 0 <= args.gap_s <= 60:
        parser.error("need label, 1..20 repeats, 0<deadline<=120 s and 0<=gap<=60 s")
    plan = json.loads(args.plan.read_text())
    schedule = selection(plan, args.scenario)
    reference = json.loads(args.reference.read_text())
    if reference.get("plan_sha256") != PLAN_SHA256 or reference.get("label") != "static":
        raise ValueError("reference must be the primary w2-static result")
    endpoints = json.loads(args.endpoints.read_text())
    json.loads(args.server_provenance.read_text())
    prompts, fingerprints = prepare_prompts(plan, endpoints, reference)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, path in [("plan.json", args.plan), ("primary-reference.json", args.reference),
                       ("endpoints.json", args.endpoints), ("server-provenance.json", args.server_provenance)]:
        shutil.copyfile(path, args.output/name)
    versions = {}
    for package in ("transformers", "tokenizers", "vllm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {"schema": "trace-parity-diagnostic-v1", "label": args.label,
                "scenario": args.scenario, "capture": args.capture, "repeats": args.repeats,
                "plan_sha256": PLAN_SHA256, "model_tokenizers": fingerprints,
                "schedule": [{"id": row["id"], "relative_offset_s": offset} for row, offset in schedule],
                "request_deadline_s": args.request_deadline_s, "gap_s": args.gap_s,
                "python": platform.python_version(), "local_packages": versions,
                "harness_sha256": fingerprint(__file__),
                "prompt_generator_sha256": fingerprint(ROOT/"benchmarks/trace_workload.py"),
                "primary_client_sha256": fingerprint(ROOT/"benchmarks/trace_replay.py"),
                "reference_sha256": fingerprint(args.reference),
                "server_provenance_sha256": fingerprint(args.server_provenance),
                "api_source": API_SOURCE, "started_wall_ns": time.time_ns(),
                "cache_reset_by_harness": False, "performance_claim": False,
                "prepare_only": args.prepare_only}
    write_json(args.output/"prompts.json", prompts)
    write_json(args.output/"manifest.json", manifest)
    if args.prepare_only:
        return 0
    if args.capture == "tokens":
        for alias in sorted({row["target"] for row, _ in schedule}):
            advertised_fields(endpoints[alias]["base_url"], args.output/f"openapi-{alias}.json", 10)
    rows = []
    with (args.output/"requests.jsonl").open("w", buffering=1) as timeline:
        for repeat in range(args.repeats):
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = []
                for row, offset in schedule:
                    arrival = started+offset
                    while time.monotonic() < arrival:
                        time.sleep(min(.01, max(0, arrival-time.monotonic())))
                    path = args.output/f"r{repeat:02d}-{row['id'].replace(':', '-')}"
                    pending.append(pool.submit(capture_completion, row, prompts[row["id"]],
                                               endpoints[row["target"]],
                                               request_payload(row, prompts[row["id"]], endpoints[row["target"]], args.capture),
                                               path, arrival=arrival, deadline_s=args.request_deadline_s))
                for future in pending:
                    result = future.result()
                    rows.append(result | {"repeat": repeat})
                    timeline.write(json.dumps(rows[-1], allow_nan=False)+"\n")
            if repeat+1 < args.repeats:
                time.sleep(args.gap_s)
    primary_rows = {r["id"]: r for r in reference["requests"]}
    summary = {"label": args.label, "capture_complete": all(r["capture_valid"] for r in rows),
               "comparisons": {key: {"observed_hashes": sorted({r["visible_text_sha256"] for r in rows if r["id"] == key}),
                                     "primary_static_hash": primary_rows[key].get("output_sha256"),
                                     "valid_captures": sum(r["capture_valid"] for r in rows if r["id"] == key)}
                               for key in SCENARIOS[args.scenario]},
               "interpretation": "Repeated baseline variation cannot exonerate the hybrid; no correctness or performance gate is relaxed."}
    write_json(args.output/"summary.json", summary)
    return 0 if summary["capture_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
