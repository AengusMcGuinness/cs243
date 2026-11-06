"""CPU-only tests kept outside the frozen primary benchmarks/tests roots."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("supplemental_trace", ROOT / "report/supplemental_trace.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_only_arrival_spacing_changes_and_original_plan_is_unmodified():
    original = json.loads((ROOT / "benchmarks/optimization_20261106/plans/mooncake/window2.json").read_text())
    before = copy.deepcopy(original)
    derived = module.derive_plan(original)
    assert original == before
    assert len(derived["requests"]) == 82 and derived["duration_s"] == 600
    assert derived["selection"]["time_scale"] == 1.5
    assert derived["seed"] == original["seed"]
    assert derived["derivation"]["original_plan_sha256"] == original["sha256"]
    for a, b in zip(original["requests"], derived["requests"], strict=True):
        assert b["offset_s"] == a["offset_s"]*2
        assert {k:v for k,v in a.items() if k != "offset_s"} == {k:v for k,v in b.items() if k != "offset_s"}
    committed = json.loads((ROOT / "report/supplemental_trace_plan.json").read_text())
    assert derived == committed


def test_three_pairs_have_fixed_randomized_order_and_reference_metadata():
    cases = module.paired_cases()
    assert [c["id"] for c in cases] == ["r1-static", "r1-joint-pooled", "r2-static",
                                        "r2-joint-pooled", "r3-joint-pooled", "r3-static"]
    for repetition in range(1, 4):
        pair = [c for c in cases if c["repetition"] == repetition]
        assert {c["label"] for c in pair} == {"static", "joint-pooled"}
        assert all(c["window"] == 2 and c["baseline_case_id"] == f"r{repetition}-static" for c in pair)


def test_supplement_requires_terminal_primary_and_different_host(tmp_path):
    repo = tmp_path / "repo"
    plan_dir = repo / "benchmarks/optimization_20261106/plans/mooncake"
    plan_dir.mkdir(parents=True)
    (repo / "report").mkdir()
    for name in module.OWN_FILES:
        if name.endswith(("_plan.json", "_protocol.json")):
            continue
        shutil.copyfile(ROOT / name, repo / name)
    for plan in (ROOT / "benchmarks/optimization_20261106/plans/mooncake").glob("window*.json"):
        shutil.copyfile(plan, plan_dir / plan.name)
    primary = tmp_path / "primary"
    module.frozen.initialize(repo, primary, hourly_cost=1, deadline_epoch=time.time()+3600)
    old_host = tmp_path / "old-host.json"
    old_host.write_text('{"instanceId":"i-old","instanceType":"g6.4xlarge"}')
    module.declare(primary / "CONFIG.json", old_host, plan_dir / "window2.json",
                   repo / "report/supplemental_trace_plan.json", repo / "report/supplemental_trace_protocol.json")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"attempted_cases": 11, "cases": [{"status":"completed"}]*11}))
    termination = tmp_path / "terminated.json"
    termination.write_text('{"instance_id":"i-old","state":"terminated"}')
    new_host = tmp_path / "new-host.json"
    new_host.write_text('{"instanceId":"i-new","instanceType":"g6.4xlarge"}')
    hardware = {"hostname":"newhost", "gpus":[{"uuid":"GPU-new","name":"NVIDIA L4"}],
                "visible_vcpus":16, "allowed_cpus":list(range(16)), "host_mem_total_kib":64000000}
    args = (repo, tmp_path / "supplement", primary / "CONFIG.json", state, termination, new_host)
    with pytest.raises(ValueError, match="all 12 primary cases"):
        module.initialize(*args, hourly_cost=1, deadline_epoch=time.time()+3600, observed_hardware=hardware)
    state.write_text(json.dumps({"attempted_cases":12, "cases":[{"status":"completed"}]*12}))
    cases = module.initialize(*args, hourly_cost=1, deadline_epoch=time.time()+3600, observed_hardware=hardware)
    assert len(cases) == 6
    assert all(c["environment"]["BENCH_TRACE_TIMEOUT_S"] == "900" for c in cases)
    assert all(c["environment"]["BENCH_TRACE_DEADLINE_S"] == "120" for c in cases)
    assert all(c["environment"]["BENCH_TRACE_WORKERS"] == "16" for c in cases)
    summary = module.summary(tmp_path / "supplement")
    assert summary["expected_cases"] == 6 and summary["attempted_cases"] == 0
    assert not summary["client_comparison_valid"]
    new_host.write_text(old_host.read_text())
    with pytest.raises(ValueError, match="distinct physical"):
        module.initialize(repo, tmp_path / "samehost", primary / "CONFIG.json", state, termination,
                          new_host, hourly_cost=1, deadline_epoch=time.time()+3600, observed_hardware=hardware)
