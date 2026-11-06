from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from hybrid_cache.profiling import Recorder
from benchmarks.summarize_profile import summarize


def test_concurrent_traces_are_complete_and_inclusive(tmp_path):
    trace = Recorder(tmp_path)
    def emit(i):
        with trace.span("parent", trace_id=i):
            trace.event("child", 1000, bytes=12, trace_id=i)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(emit, range(20)))
    trace.close()
    rows = [json.loads(s) for file in tmp_path.glob("*.jsonl") for s in file.read_text().splitlines()]
    assert len(rows) == 40
    assert all(r["inclusive"] and r["duration_ns"] >= 0 for r in rows)
    summary = summarize(tmp_path)
    assert summary["stages"]["child"]["calls"] == 20
    assert summary["stages"]["child"]["bytes"] == 240
    assert summary["stages"]["child"]["sum_inclusive_ms"] == pytest.approx(.02)


def test_failed_spans_preserve_exception_and_disabled_traces_write_nothing(tmp_path):
    trace = Recorder(tmp_path)
    with pytest.raises(ValueError):
        with trace.span("failed"):
            raise ValueError("test")
    trace.close()
    assert summarize(tmp_path)["stages"]["failed"]["failures"] == 1
    disabled = Recorder()
    with disabled.span("noop"):
        pass
    assert disabled.fd is None
