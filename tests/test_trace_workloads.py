import csv
import copy
import json
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from benchmarks.trace_workload import (burstgpt_plan, canonical, mooncake_plan,
                                       prompt_tokens, seal, validate_plan)
from benchmarks.trace_replay import replay, stream_completion, summarize
from benchmarks.trace_compare import compare


def source(tmp_path, rows, name="conversation"):
    path = tmp_path / f"{name}_trace.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    return path


def record(ts=0, n=1025, out=20, hashes=None):
    return {"timestamp": ts, "input_length": n, "output_length": out,
            "hash_ids": hashes if hashes is not None else [0, 1, 2]}


def plan(tmp_path, rows=None, **kw):
    path = source(tmp_path, rows or [record()])
    return mooncake_plan({"conversation": path}, {"conversation": "llama"},
                         start_s=0, duration_s=.05, **kw)


def test_window_timing_caps_and_source_failures_are_explicit(tmp_path):
    p = plan(tmp_path, [record(ts=40), record(ts=10, out=0), record(ts=100)],
             time_scale=2, input_cap=600, output_cap=10)
    assert len(p["requests"]) == 1
    r = p["requests"][0]
    assert r["offset_s"] == .02 and p["duration_s"] == .025
    assert (r["input_tokens"], r["source_input_tokens"], r["hash_ids"]) == (600, 1025, [0, 1])
    assert p["statistics"]["source_window_requests"] == 2
    assert p["statistics"]["source_zero_output_excluded"] == 1
    assert p["statistics"]["input_clipped_requests"] == 1
    assert p["statistics"]["input_tokens_removed"] == 425


def test_prefix_reconstruction_preserves_full_and_partial_block_equality(tmp_path):
    p = plan(tmp_path, [record(n=1200), record(n=1100, hashes=[0, 1, 3]),
                        record(n=37, hashes=[0])])
    a, b, c = [prompt_tokens(r, list(range(100, 300)), p["seed"]) for r in p["requests"]]
    assert len(a) == 1200 and len(b) == 1100 and len(c) == 37
    assert a[:1024] == b[:1024] and a[1024:1100] != b[1024:]
    assert c == a[:37]
    other_model = p["requests"][0] | {"target": "qwen"}
    assert prompt_tokens(other_model, list(range(100, 300)), p["seed"]) != a


def test_hash_parent_inconsistency_is_rejected_even_outside_selected_window(tmp_path):
    with pytest.raises(ValueError, match="inconsistent prefix hash parent"):
        plan(tmp_path, [record(), record(ts=1000, hashes=[4, 1, 2])])


def test_hash_geometry_and_nonfinite_timestamp_rejected(tmp_path):
    with pytest.raises(ValueError, match="hash length mismatch"):
        plan(tmp_path, [record(n=512)])
    with pytest.raises(ValueError, match="timestamp"):
        plan(tmp_path, [record(ts=float("nan"))])


def test_group_sampling_retains_or_excludes_whole_observed_prefix_group(tmp_path):
    rows = [record(hashes=[0, 1, 2]), record(hashes=[0, 1, 3]),
            record(hashes=[0, 4, 5])]
    path = source(tmp_path, rows)
    for seed in range(20):
        try:
            p = mooncake_plan({"conversation": path}, {"conversation": "llama"},
                              start_s=0, duration_s=1, sample_modulus=2, seed=seed)
        except ValueError as exc:
            assert "no replayable" in str(exc)
            continue
        selected = {r["source_line"] for r in p["requests"]}
        assert (1 in selected) == (2 in selected)
        assert len(selected)+p["statistics"].get("prefix_group_sample_excluded", 0) == 3


def test_plan_tampering_and_missing_mapping_rejected(tmp_path):
    p = plan(tmp_path)
    p["requests"][0]["output_tokens"] += 1
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_plan(p)
    with pytest.raises(ValueError, match="mapping"):
        mooncake_plan({"conversation": tmp_path / "x"}, {}, start_s=0, duration_s=1)


def test_burstgpt_sorts_source_rows_and_never_invents_reuse(tmp_path):
    path = tmp_path / "source.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Timestamp", "Model", "Request tokens", "Response tokens"])
        w.writerows([[2, "GPT-4", 900, 600], [1, "ChatGPT", 300, 40], [1.5, "ChatGPT", 8, 0]])
    p = burstgpt_plan(path, {"ChatGPT": "llama", "GPT-4": "qwen"}, start_s=0,
                      duration_s=3, time_scale=2, output_cap=512)
    assert [r["offset_s"] for r in p["requests"]] == [.5, 1]
    assert p["statistics"]["source_unsuccessful_or_empty_excluded"] == 1
    assert p["statistics"]["output_clipped_requests"] == 1
    assert all(r["hash_ids"] is None for r in p["requests"])
    assert "unknown" in p["fidelity"]["prefixes"]
    a, b = [prompt_tokens(r, list(range(64)), p["seed"]) for r in p["requests"]]
    assert a[:100] != b[:100]


def test_open_loop_admission_keeps_overload_in_denominator(tmp_path):
    p = plan(tmp_path, [record(), record(), record()])
    seen = []

    def slow(row, prompt, endpoint, *, arrival, deadline):
        seen.append(row["id"])
        time.sleep(.02)
        return {"id": row["id"], "target": row["target"], "offset_s": row["offset_s"],
                "ok": True, "status": "ok", "client_queue_s": 0,
                "ttft_s": .01, "service_ttft_s": .01, "e2e_s": .02,
                "tpot_s": .001, "input_tokens": len(prompt), "output_tokens": 20}

    result = replay(p, {"llama": {}}, {r["id"]: [1]*r["input_tokens"] for r in p["requests"]},
                    workers=1, max_pending=1, request_deadline_s=1, ttft_slo_s=5,
                    tpot_slo_s=.1, output=tmp_path / "replay", sender=slow)
    assert len(seen) == 1
    assert result["summary"]["status_counts"] == {"client_overload": 2, "ok": 1}
    assert result["summary"]["offered"] == 3
    assert result["summary"]["slo_attainment_all_offered"] == 1/3
    assert len((tmp_path / "replay/requests.jsonl").read_text().splitlines()) == 3


def test_arrival_queue_delay_changes_slo_even_when_service_is_fast():
    rows = [{"ok": True, "status": "ok", "client_queue_s": 6, "ttft_s": 6.1,
             "service_ttft_s": .1, "e2e_s": 7, "tpot_s": .01, "output_tokens": 20}]
    result = summarize(rows, 10, ttft_slo_s=5, tpot_slo_s=.1)
    assert result["slo_good"] == 0
    assert result["arrival_ttft_p95_s_successful"] == 6.1
    assert result["service_ttft_p95_s_successful"] == .1


class StreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    delay = 0
    output_count = 2

    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(self.delay)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        events = [{"choices": [{"text": "a"}]}, {"choices": [{"text": "b"}]},
                  {"usage": {"prompt_tokens": len(payload["prompt"]),
                             "completion_tokens": self.output_count}}]
        try:
            for item in events:
                self.wfile.write(b"data: "+canonical(item)+b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), StreamHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_http_stream_requires_complete_counts_and_includes_queue_delay(server):
    row = {"id": "r", "target": "m", "offset_s": 0, "output_tokens": 2}
    now = time.monotonic()
    result = stream_completion(row, [1, 2, 3], {"base_url": server, "model": "m"},
                               arrival=now-.1, deadline=now+2)
    assert result["ok"] and result["client_queue_s"] >= .1
    assert result["ttft_s"] >= .1 and result["output_tokens"] == 2


def test_http_deadline_and_output_mismatch_remain_failures(server, monkeypatch):
    row = {"id": "r", "target": "m", "offset_s": 0, "output_tokens": 3}
    now = time.monotonic()
    result = stream_completion(row, [1], {"base_url": server, "model": "m"},
                               arrival=now, deadline=now+2)
    assert result["status"] == "token_count_mismatch"
    monkeypatch.setattr(StreamHandler, "delay", .1)
    now = time.monotonic()
    result = stream_completion(row, [1], {"base_url": server, "model": "m"},
                               arrival=now, deadline=now+.02)
    assert not result["ok"] and result["status"] == "deadline"


def comparable_results():
    row = {"id": "r", "target": "llama", "offset_s": 0, "ok": True, "status": "ok",
           "client_queue_s": 0, "ttft_s": .1, "service_ttft_s": .1, "e2e_s": .2,
           "tpot_s": .01, "output_tokens": 20, "output_sha256": "known-output"}
    summary = summarize([row], 1, ttft_slo_s=5, tpot_slo_s=.1)
    base = {"label": "static", "plan_sha256": "plan", "requests": [row], "summary": summary,
            "client": {"workers": 1}, "model_tokenizers": {"llama": "fp"},
            "prompt_hashes": {"r": "prompt"}, "fidelity": {"prefixes": "observed"}}
    other = copy.deepcopy(base)
    other["label"] = "joint"
    return base, other


def test_comparison_checks_plans_models_prompts_deadlines_and_outputs():
    base, other = comparable_results()
    assert compare([base, other], ["static", "joint"], expected_plan_hashes=["plan"])["client_comparison_valid"]
    for field in ["client", "model_tokenizers", "prompt_hashes", "fidelity"]:
        modified = copy.deepcopy(other)
        modified[field] = {}
        assert not compare([base, modified], ["static", "joint"])["client_comparison_valid"]
    modified = copy.deepcopy(other)
    modified["requests"][0]["output_sha256"] = "wrong"
    assert not compare([base, modified], ["static", "joint"])["client_comparison_valid"]
    assert not compare([base, other], ["static", "joint"],
                       expected_plan_hashes=["plan", "missing-window"])["client_comparison_valid"]


def test_comparison_keeps_failed_population_and_rejects_invented_summary():
    base, other = comparable_results()
    other["requests"][0] = {"id": "r", "target": "llama", "offset_s": 0,
                            "ok": False, "status": "client_overload"}
    other["summary"] = summarize(other["requests"], 1, ttft_slo_s=5, tpot_slo_s=.1)
    result = compare([base, other], ["static", "joint"])
    assert result["client_comparison_valid"]
    joint = next(r for r in result["cases"] if r["label"] == "joint")
    assert joint["common_success_parity_coverage"] == 0
    assert not joint["same_success_population_as_baseline"]
    other["summary"]["slo_good"] = 99
    assert not compare([base, other], ["static", "joint"])["client_comparison_valid"]
