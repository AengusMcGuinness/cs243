"""Validate benchmark conclusions, source fidelity, and actual streaming transport."""

import ast
import asyncio
import io
import json
import pickle
import time
from pathlib import Path

import pytest

from benchmarks.prism.configure import command, configuration
from benchmarks.prism.metrics import calibrate, parity, summarize, union_duration
from benchmarks.prism.workload import ROOT, TraceReader, freeze


def measured(rid="r", **extra):
    return {"id": rid, "model": "model_1", "ok": True, "ttft_s": .1,
            "tpot_s": .02, "sent_s": 0, "end_s": 1, "output_tokens": 3,
            "output_ids": [7, 8, 9], **extra}


SLOS = {"model_1": {"ttft_s": .2, "tpot_s": .03}}


def test_native_batch_limit_followup_does_not_change_primary_default():
    bounded=command('models.json',2,'prism')
    assert bounded[bounded.index('--max-running-requests')+1]=='128'
    assert '--max-running-requests' not in command('models.json',2,'prism',max_running_requests=None)
    with pytest.raises(ValueError):command('models.json',2,'prism',max_running_requests=0)


def test_failures_and_single_token_requests_do_not_inflate_attainment():
    rows = [measured("ok"), {"id": "failed", "model": "model_1", "ok": False},
            measured("one", tpot_s=None, output_tokens=1)]
    report = summarize(rows, SLOS)
    assert report["ttft_attainment"] == 2 / 3
    assert report["tpot_attainment"] == report["joint_attainment"] == 1 / 3
    assert report["failed"] == report["tpot_undefined_successes"] == 1


def test_rates_distinguish_active_time_from_paid_wall_time():
    rows = [measured("a", sent_s=0, end_s=2), measured("b", sent_s=1, end_s=3),
            measured("c", sent_s=5, end_s=7)]
    report = summarize(rows, SLOS, offered_duration=10)
    assert union_duration([(0, 2), (1, 3), (5, 7)]) == 5
    assert report["wall_tokens_per_s"] == .9
    assert report["active_tokens_per_s"] == 1.8


def test_calibration_refuses_failed_or_undersampled_dedicated_runs():
    with pytest.raises(ValueError, match="Insufficient"):
        calibrate([measured()], minimum=20)
    assert calibrate([measured(str(i), ttft_s=i + 1) for i in range(20)])["model_1"]["ttft_s"] == 19.05
    with pytest.raises(ValueError, match="Insufficient"):
        calibrate([measured(str(i)) for i in range(20)] + [measured("bad", ok=False)])


def test_parity_checks_token_ids_and_common_success_coverage():
    left = [measured("a"), measured("b", ok=False)]
    right = [measured("a", output_ids=[7, 8, 10]), measured("b")]
    report = parity(left, right)
    assert report["mismatches"] == ["a"]
    assert report["common_success_coverage"] == .5
    assert not report["passed"]
    assert not parity([measured()], [measured(output_ids=None)])["passed"]


def test_replication_preserves_arrivals_and_model_popularity():
    path = ROOT / "prism/benchmark/multi-model/real_trace.pkl"
    rows, meta = freeze(path)
    copies, _ = freeze(path, replication=3)
    assert len(rows) == 753 and meta["per_model"]["model_8"] == 2
    assert len(copies) == len(rows) * 3
    arrivals = [(r["model"], r["offset_s"], r["input_tokens"], r["output_tokens"]) for r in rows]
    from collections import Counter
    assert Counter((r["model"], r["offset_s"], r["input_tokens"], r["output_tokens"]) for r in copies) == Counter({k: v * 3 for k, v in Counter(arrivals).items()})
    assert all(0 <= row["offset_s"] < 600 for row in rows)


def test_caps_are_explicit_and_source_lengths_survive():
    rows, meta = freeze(ROOT / "prism/benchmark/multi-model/real_trace.pkl", input_cap=32, output_cap=8)
    assert max(r["input_tokens"] for r in rows) <= 32
    assert any(r["source_input_tokens"] > r["input_tokens"] for r in rows)
    assert meta["input_cap"] == 32 and meta["output_cap"] == 8


def test_trace_loader_rejects_executable_globals():
    class Exploit:
        def __reduce__(self):
            return eval, ("1+1",)
    with pytest.raises(pickle.UnpicklingError, match="Unsupported trace global"):
        TraceReader(io.BytesIO(pickle.dumps(Exploit()))).load()


def test_model_replicas_are_charged_independently_and_commands_use_real_weights():
    config = configuration(8, 2, "static")
    assert len(config) == 8
    assert len({c["model_name"] for c in config}) == 8
    assert all(c["init_placements"][0]["on"] for c in config)
    for mode in ("static", "elastic", "local", "prism"):
        args = command("models.json", 2, mode)
        assert "--load-format" not in args
        assert ("--enable-elastic-memory" in args) == (mode != "static")
        assert ("--enable-controller" in args) == (mode == "prism")
    with pytest.raises(ValueError, match="cannot all remain resident"):
        configuration(18, 1, "static")


def test_generated_flags_exist_in_the_pinned_runtime():
    source = ROOT / "prism/python/sglang/multi_model/multi_model_server_args.py"
    tree = ast.parse(source.read_text())
    flags = {a.value for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
             for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    generated = {x for x in command("models.json", 4, "prism") if x.startswith("--")}
    assert generated <= flags


def test_runtime_instrumentation_is_narrow_and_idempotent(tmp_path):
    from benchmarks.prism.patch_runtime import patch
    original = ROOT / "prism/python/sglang/srt/managers/scheduler.py"
    target = tmp_path / "python/sglang/srt/managers/scheduler.py"
    target.parent.mkdir(parents=True)
    target.write_text(original.read_text())
    before = target.read_text()
    first = patch(tmp_path)
    second = patch(tmp_path)
    assert first["status"] == "applied" and second["status"] == "already_applied"
    assert target.read_text().replace('                        "benchmark_output_ids": list(req.output_ids),\n', '') == before


def test_report_refuses_to_plot_unmeasured_experiments(tmp_path):
    from benchmarks.prism.report import collect
    with pytest.raises(ValueError, match="No completed GPU runs"):
        collect(tmp_path)


def test_native_stream_reassembles_tcp_chunks_and_validates_actual_token_ids(tmp_path):
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web
    from benchmarks.prism.replay import replay

    async def scenario():
        async def handler(request):
            payload = await request.json()
            if payload["rid"] == "bad":
                return web.Response(status=503, text="Unavailable")
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for count in (1, 2):
                event = {"text": "a" * count, "meta_info": {"completion_tokens": count,
                         "prompt_tokens": 2, "benchmark_output_ids": [i + 7 for i in range(count)],
                         "prefill_finish_timestamp": 10, "finish_timestamp": 10.02 if count == 2 else None,
                         "finish_reason": {"type": "length"} if count == 2 else None}}
                data = ("data: " + json.dumps(event) + "\n\n").encode()
                await response.write(data[:8])
                await asyncio.sleep(.002)
                await response.write(data[8:])
            await response.write(b"data: [DONE]\n\n")
            return response
        app = web.Application()
        app.router.add_post("/generate", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        rows = [{"id": name, "model": "model_1", "offset_s": 0, "input_ids": [1, 2], "output_tokens": 2}
                for name in ("ok", "bad")]
        try:
            report = await replay(rows, f"http://127.0.0.1:{port}", SLOS, tmp_path / "out.jsonl")
        finally:
            await runner.cleanup()
        assert report["offered"] == 2 and report["successful"] == 1
        output = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
        assert next(r for r in output if r["ok"])["output_ids"] == [7, 8]
    asyncio.run(scenario())


def test_client_overload_remains_in_offered_denominator(tmp_path, monkeypatch):
    pytest.importorskip("aiohttp")
    import benchmarks.prism.replay as runner

    async def slow_request(session, endpoint, row, epoch, slos, scale, timeout):
        await asyncio.sleep(.03)
        return measured(row["id"], sent_s=0, end_s=.03)
    monkeypatch.setattr(runner, "request", slow_request)
    rows = [{"id": str(i), "model": "model_1", "offset_s": 0, "input_ids": [1], "output_tokens": 3}
            for i in range(3)]
    summary = asyncio.run(runner.replay(rows, "http://127.0.0.1:1", SLOS,
                                       tmp_path / "out.jsonl", max_inflight=1))
    assert summary["offered"] == 3 and summary["successful"] == 1
    assert summary["ttft_attainment"] == 1 / 3
def test_checkpoint_excludes_atomic_ledger_staging_but_keeps_measurements(tmp_path):
    import io
    import tarfile
    from benchmarks.prism.checkpoint import add_results
    results=tmp_path/'results';ledger=results/'run'/'memory-ledger';ledger.mkdir(parents=True)
    (ledger/'gpu-0.json').write_text('{"resident":1}')
    (ledger/'gpu-0.123.tmp').write_text('partial')
    (results/'run'/'requests.jsonl').write_text('{"ok":true}\n')
    state=results/'run'/'baseline-state';(state/'resume').mkdir(parents=True)
    (state/'resume'/'consumed.json').write_text('{"rid":"ephemeral"}')
    (state/'decision.123.tmp').write_text('partial')
    (state/'decision.json').write_text('{"heads":{}}')
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w') as archive:
        add_results(archive,results)
    stream.seek(0)
    with tarfile.open(fileobj=stream,mode='r') as archive:
        assert 'results/run/memory-ledger/gpu-0.123.tmp' not in archive.getnames()
        assert 'results/run/baseline-state/resume/consumed.json' not in archive.getnames()
        assert 'results/run/baseline-state/decision.123.tmp' not in archive.getnames()
        assert archive.extractfile('results/run/baseline-state/decision.json').read()==b'{"heads":{}}'
        assert archive.extractfile('results/run/requests.jsonl').read()==b'{"ok":true}\n'
        assert archive.extractfile('results/run/memory-ledger/gpu-0.json').read()==b'{"resident":1}'


def test_server_death_during_replay_invalidates_the_trial(tmp_path,monkeypatch):
    import contextlib,sys,time,types
    from benchmarks.prism import runtime
    config=tmp_path/'models.json';config.write_text('[{"init_placements":[{"on":false}]}]')
    monkeypatch.setattr(runtime,'monitor',lambda path,stop:None)
    monkeypatch.setattr(runtime.urllib.request,'urlopen',
                        lambda *a,**k:contextlib.nullcontext(types.SimpleNamespace(status=200)))
    args=[sys.executable,'-c','import time; time.sleep(.15); raise SystemExit(7)',
          '--port','12345','--model-config-file',str(config)]
    with pytest.raises(RuntimeError,match='exited during measured replay: 7'):
        with runtime.server(args,tmp_path/'run',startup_timeout=2):time.sleep(.3)
    cleanup=json.loads((tmp_path/'run/process-cleanup.json').read_text())
    assert cleanup['parent_returncode_before']==7
