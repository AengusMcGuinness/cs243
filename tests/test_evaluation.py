import json

from benchmarks.evaluate_hybrid import Case, assess, cases, parity, phase_metrics
from benchmarks.resource_monitor import process_tree, ram_sample


def phase():
    return {"summary": {"requested": 2, "output_tokens_per_s": 10},
            "requests": [{"index": i, "ok": True, "ttft_s": .1,
                          "output_sha256": f"hash{i}"} for i in range(2)]}


def fixture_run(tmp_path):
    case = Case(1, "correctness", "baseline", "llama")
    run = tmp_path / case.name / case.relative_run
    run.mkdir(parents=True)
    data = phase()
    data.update(requests_round1=data["requests"], summary_round1=data["summary"])
    (run / "reuse.json").write_text(json.dumps(data))
    (run / "status.txt").write_text("OK\n")
    (run / "resources.jsonl").write_text(json.dumps({"pss_kib": 1024,
                                                    "gpus": [{"used_mib": 128}]}) + "\n")
    (run / "validation.json").write_text(json.dumps({"matched_geometry_verified": True,
              "matched_gpu_and_store_budgets_verified": True}))
    manifest = {"exit_code": 0, "estimated_host_cost_usd": .01}
    return case, run, manifest


def test_repetition_order_is_reproducible_and_controls_follow_treatment():
    plan = cases(3, 243, "all")
    assert len(plan) == 75
    assert plan == cases(3, 243, "all")
    assert plan != cases(3, 244, "all")
    for i, case in enumerate(plan):
        if case.condition == "idle":
            previous = plan[i - 1]
            assert (previous.trial, previous.mode, previous.condition) == (case.trial, case.mode, "burst")


def test_slo_includes_failures_and_p95_uses_raw_requests():
    data = phase()
    data["requests"][0]["ttft_s"] = .3
    data["requests"].append({"index": 2, "ok": False, "error": "timeout"})
    metrics = phase_metrics(data, slo_ms=150)
    assert metrics["requested"] == 3
    assert metrics["slo_good_requests"] == 1
    assert metrics["slo_misses"] == 2
    assert metrics["ttft_p95_ms"] == 290


def test_hash_parity_does_not_hide_missing_or_failed_requests():
    left, right = phase(), phase()
    assert parity(left, right)
    right["requests"].pop()
    assert not parity(left, right)
    right = phase()
    right["requests"][0] = {"index": 0, "ok": False}
    assert not parity(left, right)


def test_valid_fixture_reports_cost_and_memory(tmp_path):
    case, _, manifest = fixture_run(tmp_path)
    result = assess(case, tmp_path, manifest, slo_ms=150, gpu_limit_mib=256)
    assert result["valid"], result["invalid_reasons"]
    assert result["slo_good_requests_per_dollar"] == 400
    assert result["peak_gpu_mib"] == 128
    assert result["peak_process_tree_pss_mib"] == 1


def test_requested_configuration_does_not_prove_matched_budgets(tmp_path):
    case, run, manifest = fixture_run(tmp_path)
    (run / "validation.json").unlink()
    result = assess(case, tmp_path, manifest, 150, 256)
    assert not result["valid"]
    assert any("geometry" in reason for reason in result["invalid_reasons"])
    assert any("budgets" in reason for reason in result["invalid_reasons"])


def test_over_budget_and_corrupt_results_are_invalid(tmp_path):
    case, run, manifest = fixture_run(tmp_path)
    result = assess(case, tmp_path, manifest, 150, 100)
    assert "measured GPU memory exceeds stated common budget" in result["invalid_reasons"]
    (run / "reuse.json").write_text("interrupted write")
    (run / "resources.jsonl").write_text("interrupted sample\n")
    result = assess(case, tmp_path, manifest, 150, 256)
    assert not result["valid"]
    assert any("unreadable result" in reason for reason in result["invalid_reasons"])
    assert "corrupt process/GPU memory sample" in result["invalid_reasons"]


def test_success_status_is_insufficient_without_output_and_resource_evidence(tmp_path):
    case, run, manifest = fixture_run(tmp_path)
    (run / "resources.jsonl").unlink()
    data = json.loads((run / "reuse.json").read_text())
    data["requests"][0]["output_sha256"] = "changed after restore"
    (run / "reuse.json").write_text(json.dumps(data))
    result = assess(case, tmp_path, manifest, 150, 256)
    assert not result["valid"]
    assert "missing measured GPU memory" in result["invalid_reasons"]
    assert any("cold/restored output mismatch" in reason for reason in result["invalid_reasons"])


def test_process_tree_handles_comm_parentheses_and_changed_child_group(tmp_path):
    for pid, parent, group in [(10, 1, 10), (11, 10, 10), (12, 11, 12), (20, 1, 20)]:
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(f"{pid} (worker (cuda)) S {parent} {group} 0 0")
        (directory / "smaps_rollup").write_text("Rss: 200 kB\nPss: 100 kB\n")
    selected = process_tree({10}, tmp_path)
    assert selected == {10, 11, 12}
    memory = ram_sample(selected, tmp_path)
    assert memory["pss_kib"] == 300
    assert memory["rss_kib"] == 600
    (tmp_path / "12" / "smaps_rollup").unlink()
    assert ram_sample(selected, tmp_path)["pss_kib"] is None


def test_final_snapshot_drain_rejects_unfinished_owned_transfers(tmp_path):
    import pytest
    from benchmarks.hybrid_metrics import wait_until_idle
    from hybrid_cache.core import Catalog
    from hybrid_cache.control import Control
    catalog = Catalog(tmp_path / "drain.sqlite", 1024, "run")
    Control(catalog, 1024, "independent")
    catalog.count("model", staging_bytes=100)
    with pytest.raises(TimeoutError):
        wait_until_idle(catalog.path, timeout_s=.01, stable_s=0)
    catalog.count("model", staging_bytes=-100)
    ticket = catalog.reserve("key", "model", 100)
    with pytest.raises(TimeoutError):
        wait_until_idle(catalog.path, timeout_s=.01, stable_s=0)
    catalog.publish("key", ticket)
    assert wait_until_idle(catalog.path, timeout_s=.1, stable_s=0)["objects_by_state"] == {"ready": 1}


def test_actual_capacity_audit_rejects_unleased_overage_and_pending_reads():
    from benchmarks.validate_campaign import capacity_audit
    good = {'budget_audit': [{'peak_resident_bytes': 100, 'peak_committed_bytes': 100}]}
    assert capacity_audit(good, 100)
    assert not capacity_audit(good, 99)
    assert not capacity_audit(dict(good, active_read_pins=1), 100)
    assert not capacity_audit(dict(good, growth_leases=[['engine', 1]]), 100)
    assert not capacity_audit({}, 100)


def test_prefix_survival_audit_does_not_count_holes_or_pending_writes(tmp_path):
    from hybrid_cache.core import Catalog
    from hybrid_cache.control import Control
    from benchmarks.hybrid_metrics import snapshot
    catalog = Catalog(tmp_path / "prefix.sqlite", 100, "run")
    Control(catalog, 100, "joint")
    catalog.observe_prefix("qwen", "prompt", 65, 16, ["a", "b", "c", "d"])
    for key in ["a", "c", "d"]:
        ticket = catalog.reserve(key, "qwen", 10)
        if key != "d":
            assert catalog.publish(key, ticket)
    row, = snapshot(catalog.path)["prefix_survival"]
    assert row["expected_blocks"] == 4
    assert row["store_ready_blocks"] == 2
    assert row["store_contiguous_prefix_blocks"] == 1
    assert catalog.snapshot()["occupied_and_reserved_bytes"] == 30
