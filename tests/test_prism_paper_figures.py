"""Scientific protocol checks for fixed SLOs and paper-figure reconstruction."""

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from benchmarks.prism.campaign import Case, audit_cases, matrix
from benchmarks.prism.configure import command, configuration
from benchmarks.prism.figure_plots import required_gpus
from benchmarks.prism.figures import PAPER_SHA256, catalog, experiment_cases
from benchmarks.prism.metrics import summarize
from benchmarks.prism.slos import reference_slos, scaled_slos


def test_shared_figure_settings_keep_every_axis_and_numeric_slo(tmp_path):
    from benchmarks.prism.figure_campaign import matrix as l4_matrix
    from benchmarks.prism.equivalent_conditions import plan,expand
    original=[c for c in l4_matrix() if c['figure']==5]
    execution,manifest=plan(original)
    assert len(original)==65 and len(execution)==55 and len(manifest['aliases'])==10
    assert {c['name'] for c in execution}|{a['plot_case']['name'] for a in manifest['aliases']}=={c['name'] for c in original}
    for a in manifest['aliases']:
        tables=[]
        for c in (a['plot_case'],a['source_case']):
            tables.append(scaled_slos(reference_slos(8),c.get('ttft_scale',5),c.get('tpot_scale',5)))
        assert tables[0]==tables[1]
        assert a['source_case']['panel']=='gpu' and a['source_case']['gpus']==2
    (tmp_path/'shared-conditions.json').write_text(json.dumps(manifest))
    source=next(c for c in execution if c['mode']=='prism' and c['panel']=='gpu' and c['gpus']==2)
    description=dataclasses.asdict(Case(source['name'],'prism',8,2,figure=5,panel='gpu',
        model_profile='controlled-pressure',migration_threshold=.01,duration_s=120,trace_start_s=150))
    rows=[{'id':'real-measurement'}]
    measured={'path':tmp_path/source['name'],'case':description,'requests':rows,
              'meta':{'duration_s':120,'start_s':150},
              'audit':{'request_sha256':'real-records','materialized_plan_sha256':'same-input'}}
    expanded,records=expand([measured],[tmp_path])
    assert len(expanded)==3 and sum(r['status']=='supported' for r in records)==2
    assert all(c['requests'] is rows for c in expanded)
    assert all(not c['measurement_reuse']['independent_trial'] for c in expanded[1:])
    manifest['aliases'][0]['plot_case']['ttft_scale']=10
    (tmp_path/'shared-conditions.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='changes the experimental condition'):
        expand([measured],[tmp_path])


def test_report_checks_numeric_slos_even_when_metadata_claims_reference():
    from benchmarks.prism.adapted_report import verify_reference_slos
    case={'models':8,'slo_scale':5,'ttft_scale':1,'tpot_scale':10}
    table=scaled_slos(reference_slos(8),1,10)
    assert verify_reference_slos(case,table)['numeric_thresholds_verified']
    table['model_1']['tpot_s']*=2
    with pytest.raises(ValueError,match='Numeric SLO'):
        verify_reference_slos(case,table)
    local={'models':2,'figure':8,'slo_scale':3}
    table=scaled_slos(reference_slos(8),3,5,{'model_1':{'ttft':8}})
    assert verify_reference_slos(local,table)['applied_scales']['model_1']=={'ttft':8,'tpot':5}
    table['_metadata']['l4_recalibrated']=True
    with pytest.raises(ValueError,match='provenance'):
        verify_reference_slos(local,table)
from benchmarks.prism.trace_figures import Trace, active_switches, analyze
from benchmarks.prism.workload import ROOT, constant_workload, external_plan


def test_reference_targets_preserve_original_absolute_values_and_convert_ms_once():
    slos = reference_slos(8)
    assert slos["model_1"]["ttft_s"] == .04286971092
    assert slos["model_1"]["tpot_s"] == pytest.approx(.01146289839)
    assert slos["model_2"]["ttft_s"] == .04077239752
    assert slos["_metadata"]["l4_recalibrated"] is False
    assert "P99" in reference_slos(18)["_metadata"]["caveat"]


def test_original_slo_profile_preserves_model_mix_precision_and_predeclared_targets(tmp_path, monkeypatch):
    import sys
    from collections import Counter
    from benchmarks.prism.campaign import main
    out = tmp_path / "order.json"
    monkeypatch.setattr(sys, "argv", ["campaign", "matrix", "--profile", "original-slo", "--out", str(out)])
    main()
    cases = json.loads(out.read_text())
    assert [c["slo_scale"] for c in cases] == [1] * 4 + [5] * 4
    for scale in (1, 5):
        assert {c["mode"] for c in cases if c["slo_scale"] == scale} == {"static", "elastic", "local", "prism"}
    for case in cases:
        config = configuration(case["models"], case["gpus"], case["mode"])
        assert Counter(Path(row["model_path"]).name for row in config) == {
            "Llama-3.2-3B-Instruct": 2, "Llama-3.2-1B-Instruct": 6}
        args = command("models.json", case["gpus"], case["mode"])
        assert args[args.index("--dtype") + 1] == "bfloat16"
    monkeypatch.setattr(sys, "argv", ["campaign", "run", "--profile", "original-slo",
                                      "--slo-source", "diagnostic-l4", "--out", str(out)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_reference_targets_reject_modified_source(tmp_path):
    target = tmp_path / "prism/benchmark/multi-model/trace.py"
    target.parent.mkdir(parents=True)
    original = (ROOT / "prism/benchmark/multi-model/trace.py").read_text()
    target.write_text(original.replace("0.04286971092", "0.14286971092"))
    assert target.read_text() != original
    with pytest.raises(ValueError, match="differs from the pinned"):
        reference_slos(8, tmp_path)


def test_conditional_pressure_scaling_identity_across_resident_sets():
    import itertools
    from benchmarks.prism.scaling_proposal import pressure, proposal
    p = proposal()
    slots = [{**row, "token_rate": (i + 1) ** 2 * 7.3} for i, row in enumerate(p["slots"])]
    for count in range(1, 9):
        for chosen in itertools.combinations(slots, count):
            reference_kv = p["reference_capacity_gib"] - sum(r["reference_weights_gib"] for r in chosen)
            assert pressure(chosen, p["alpha"] * reference_kv, proposed=True) == pytest.approx(
                pressure(chosen, reference_kv))
            for row in chosen:
                assert row["actual_proposed_bf16_weights_gib"] + row["required_residency_ballast_gib"] == pytest.approx(
                    p["alpha"] * row["reference_weights_gib"])
    with pytest.raises(ValueError, match="weights exceed"):
        proposal(alpha=.1)


def test_pressure_proposal_preserves_slos_and_is_separate_from_primary_configuration():
    from collections import Counter
    from benchmarks.prism.scaling_proposal import proposal
    p = proposal()
    slos = reference_slos(8)
    for row in p["slots"]:
        assert row["ttft_slo_s"] == slos[row["slot"]]["ttft_s"]
        assert row["tpot_slo_s"] == slos[row["slot"]]["tpot_s"]
    assert p["actual_weights_total_gib"] == pytest.approx(10.548598527908325)
    assert all(g["estimated_total_with_engine_overhead_gib"] < 19 for g in p["illustrative_two_gpu_placement"])
    assert Counter(Path(row["model_path"]).name for row in configuration(8, 2, "static")) == {
        "Llama-3.2-3B-Instruct": 2, "Llama-3.2-1B-Instruct": 6}


def test_metric_and_model_specific_scales_do_not_relax_other_targets():
    base = reference_slos(8)
    effective = scaled_slos(base, ttft_scale=2, tpot_scale=3,
                             per_model={"model_1": {"ttft": 8}})
    assert effective["model_1"]["ttft_s"] == base["model_1"]["ttft_s"] * 8
    assert effective["model_2"]["ttft_s"] == base["model_2"]["ttft_s"] * 2
    assert effective["model_1"]["tpot_s"] == base["model_1"]["tpot_s"] * 3
    assert "applied_scales" not in base["_metadata"]
    with pytest.raises(ValueError):
        scaled_slos(base, float("nan"))
    with pytest.raises(ValueError):
        scaled_slos(base, per_model={"wrong_slot": {"ttft": 8}})


def test_figure8_keeps_model1_scale8_at_every_model2_point():
    cases = [c for c in matrix("figures") if c.figure == 8]
    assert {c.ttft_scale for c in cases} == {1, 2, 3, 4, 5}
    for case in cases:
        table = scaled_slos(reference_slos(8), case.ttft_scale, 5, case.per_model_scales)
        assert table["model_1"]["ttft_s"] == .04286971092 * 8
        assert table["model_2"]["ttft_s"] == .04077239752 * case.ttft_scale
        assert table["model_2"]["tpot_s"] == pytest.approx(.009607242716 * 5)


def test_slow_l4_observations_fail_fixed_reference_slo_instead_of_being_recalibrated():
    row = {"id": "r", "model": "model_1", "ok": True, "ttft_s": .1, "tpot_s": .02,
           "sent_s": 0, "end_s": 1, "output_tokens": 2}
    report = summarize([row], reference_slos(8))
    assert report["ttft_attainment"] == report["tpot_attainment"] == 0
    assert report["slo_provenance"]["kind"] == "authors_reference_absolute"


def test_every_figure_including_appendix_has_explicit_input_requirements():
    book = catalog()
    assert {f["id"] for f in book["figures"]} == set(range(1, 16))
    assert hashlib.sha256((ROOT/"papers/prism.pdf").read_bytes()).hexdigest() == PAPER_SHA256
    assert book["figures"][4]["layout"] == [3, 4]
    assert book["figures"][4]["grids"]["paper_gpu_axis"] == [4, 5, 6, 7, 8]
    assert all(f["inputs"] or f["kind"] == "diagram" for f in book["figures"])
    assert not [c for c in experiment_cases() if c["figure"] == 9]  # absent 58-model SLOs are not invented


def test_global_ablation_has_identical_residency_and_worker_pool():
    configs = [configuration(8, 2, "prism", all_resident=True) for _ in range(2)]
    assert configs[0] == configs[1]
    assert all(p["on"] for c in configs[0] for p in c["init_placements"])
    on = command("config.json", 2, "prism", global_scheduler=True)
    off = command("config.json", 2, "prism", global_scheduler=False)
    expected = on.copy()
    position = expected.index("--enable-controller")
    del expected[position:position+3]
    assert off == expected
    assert "--enable-model-service" in off and "--enable-worker-pool" in off


def test_global_memory_share_counts_outstanding_work_and_arrival_weighting():
    from benchmarks.prism.global_audit import memory_at_arrival
    requests=[{'id':rid,'ok':True,'server_timing':{'finish_timestamp':end}}
              for rid,end in [('a',4),('b',2),('c',5)]]
    events=[{'kind':'controlled_residency','wall_s':-1,'gpu':0,'pid':1,'model':'m','weight_charge_bytes':100},
            {'kind':'gpu_arrival','wall_s':0,'gpu':0,'request_ids':['a']},
            {'kind':'gpu_arrival','wall_s':1,'gpu':0,'request_ids':['b']},
            {'kind':'gpu_arrival','wall_s':3,'gpu':0,'request_ids':['c']},
            {'kind':'controlled_release','wall_s':3.5,'gpu':0,'owner':'1:m'}]
    result=memory_at_arrival(events,requests,0,8,1000,1,bin_s=2)
    assert [r['outstanding_requests'] for r in result['samples']]==[1,2,2]
    assert [r['mean_bytes_per_request'] for r in result['series']['0']]==[675,450,0,0]
    assert result['counts']=={'arrival_ids_included':3}


def test_global_memory_share_uses_timeout_and_retires_old_gpu_on_routing():
    from benchmarks.prism.global_audit import memory_at_arrival
    requests=[{'id':'a','ok':False,'end_s':2},{'id':'b','ok':False,'end_s':4}]
    events=[{'kind':'gpu_arrival','wall_s':10,'gpu':0,'request_ids':['a','warmup']},
            {'kind':'gpu_arrival','wall_s':11,'gpu':1,'request_ids':['a']},
            {'kind':'gpu_arrival','wall_s':13,'gpu':1,'request_ids':['b']}]
    result=memory_at_arrival(events,requests,10,5,1000,2)
    assert [r['outstanding_requests'] for r in result['samples']]==[1,1,1]
    assert result['counts']['unknown_arrival_ids']==1
    assert result['counts']['repeated_or_rerouted_arrival_ids']==1


def test_missing_trace_and_infeasible_catalog_are_explicit_audit_results():
    audit = audit_cases(matrix("figures"))
    assert any(row["status"] == "needs_gpu_validation" and row["figure"] == 14 for row in audit)
    assert all(row["status"] == "blocked_inputs_or_capacity" for row in audit if row["figure"] == 8)
    assert any("cannot all remain resident" in " ".join(row["reasons"]) for row in audit if row["figure"] == 5)


def test_censored_gpu_counts_are_distinct_from_missing_runs():
    assert required_gpus({1: .7, 2: .8, 3: .9, 4: .98}, [1, 2, 3, 4])["label"] == ">4"
    assert required_gpus({1: .7, 4: .98}, [1, 2, 3, 4])["status"] == "unknown"
    assert required_gpus({1: .7, 2: .995}, [1, 2, 3, 4]) == {"status": "measured_minimum", "gpus": 2}
    assert required_gpus({2: .995}, [1, 2, 3, 4])["status"] == "upper_bound"


def test_constant_rate_has_no_stochastic_gaps_or_invented_production_identity():
    rows, meta = constant_workload(duration=2, request_rate=4)
    assert [r["offset_s"] for r in rows] == [i/4 for i in range(8)]
    assert [r["model"] for r in rows] == ["model_1", "model_2"] * 4
    assert meta["requests"] == 8 and "diagnostic" in meta["source_identity"]


def test_figure_arrival_rates_preserve_idle_bins_and_offered_counts():
    from benchmarks.prism.adapted_report import normalized_arrival_rates
    rows=[{'model':'a','offset_s':0},{'model':'a','offset_s':4},
          {'model':'b','offset_s':2},{'model':'b','offset_s':2.5}]
    result=normalized_arrival_rates(rows,6,2,2)
    assert result['a']==[(0,.25),(2,0),(4,.25)]
    assert result['b']==[(0,0),(2,.5),(4,0)]
    assert sum(value*2*2 for points in result.values() for _,value in points)==len(rows)


def test_activity_expiry_and_arrival_at_same_time_do_not_create_false_switches():
    trace = Trace("test", [{"model": "a", "timestamp_s": 0}, {"model": "a", "timestamp_s": 120},
                           {"model": "b", "timestamp_s": 120}], 360, "hash")
    result = active_switches(trace)
    assert result["event_times_s"] == [120, 240]
    assert result["full_hour_counts"] == []  # No extrapolated hour is fabricated.


def test_idle_gap_threshold_is_strict_and_boundary_gaps_are_censored():
    trace = Trace("test", [{"model": "a", "timestamp_s": t} for t in (0, 10, 20.1)], 120, "hash")
    stats = analyze(trace)
    assert stats["idle_intervals"]["a"]["observed_internal_gaps_gt10s"] == 1
    assert stats["idle_intervals"]["a"]["per_hour"] == 30
    assert stats["consecutive_day_correlations"] == []


def test_minute_cv_includes_zero_bins_and_day_correlation_needs_complete_days():
    short = Trace("test", [{"model": "a", "timestamp_s": t} for t in (0, 60)], 240, "hash")
    assert analyze(short)["minute_rate_cv"]["a"] == 1
    events = [{"model": "a", "timestamp_s": d+t} for d in (0, 86400) for t in (0, 60, 180)]
    full = Trace("test", events, 172800, "hash")
    assert analyze(full)["consecutive_day_correlations"][0]["pearson"] == pytest.approx(1)
    assert analyze(dataclasses.replace(full, duration_s=172700))["consecutive_day_correlations"] == []


def test_external_figure_plan_requires_identity_and_records_length_caps(tmp_path):
    path = tmp_path / "figure08-arena-chat-2.jsonl"
    rows = [{"id": "one", "model": "model_1", "offset_s": 0, "prompt": "Hello",
             "input_tokens": 4096, "output_tokens": 1024}]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    path.with_suffix(".meta.json").write_text(json.dumps({"identity": "Arena-Chat", "duration_s": 600, "slot_count": 2}))
    with pytest.raises(ValueError, match="Original trace identity"):
        external_plan(path, 2, 1, 600)
    path.with_suffix(".meta.json").write_text(json.dumps({"identity": "Arena-Chat", "duration_s": 600,
                                                        "slot_count": 2, "original_production": True}))
    result, meta = external_plan(path, 2, 2, 600, input_cap=3072, output_cap=512)
    assert len(result) == 2 and result[0]["input_tokens"] == 3072
    assert result[0]["source_output_tokens"] == 1024 and result[0]["output_tokens"] == 512
    with pytest.raises(ValueError, match="shorter"):
        external_plan(path, 2, 1, 1200)


def test_primary_trace_lengths_are_preserved_and_oversize_requests_fail_explicitly():
    from benchmarks.prism.workload import freeze
    from benchmarks.prism.replay import validate_context
    rows, meta = freeze(ROOT/"prism/benchmark/multi-model/real_trace.pkl")
    validate_context(rows)
    assert meta["input_cap"] is None and meta["output_cap"] is None
    assert max(row["output_tokens"] for row in rows) == 977
    assert all(row["output_tokens"] == row["source_output_tokens"] for row in rows)
    with pytest.raises(ValueError, match="will not silently truncate"):
        validate_context([{**rows[0], "input_tokens": 4096, "output_tokens": 1}])


def test_all_native_instrumentation_patches_compile_and_are_idempotent(tmp_path):
    from benchmarks.prism.patch_runtime import patch_observability
    shutil.copytree(ROOT/"prism/python", tmp_path/"python")
    assert len(patch_observability(tmp_path)) >= 7
    assert patch_observability(tmp_path) == []
    scheduler = tmp_path/"python/sglang/multi_model/scheduling/policy/simple_global.py"
    assert 'PRISM_IDLE_THRESHOLD_SECONDS' in scheduler.read_text()
    assert 'PRISM_HISTORY_WINDOW_SECONDS' in scheduler.read_text()
    # Exercise both branches of the actual upstream controller loop. Baselines
    # may override the poll; Prism retains its original five-second default.
    controller=tmp_path/'python/sglang/multi_model/scheduling/controller_global.py'
    import ast,copy,os,threading,types
    method=next(n for n in ast.walk(ast.parse(controller.read_text()))
                if isinstance(n,ast.FunctionDef) and n.name=='run_scheduling_loop')
    for interval in (None,'1'):
        clock=types.SimpleNamespace(now=0,sleeps=[])
        def sleep(seconds):
            clock.sleeps.append(seconds);clock.now+=seconds
        namespace={'time':types.SimpleNamespace(time=lambda:clock.now,sleep=sleep),
                   'os':types.SimpleNamespace(environ={} if interval is None else {'PRISM_CONTROLLER_INTERVAL_SECONDS':interval}),
                   'copy':copy,'logger':types.SimpleNamespace(info=lambda *a:None)}
        exec(compile(ast.Module(body=[method],type_ignores=[]),'<native-controller>', 'exec'),namespace)
        decisions=iter([[object()],[]])
        def execute(actions):clock.now+=.2
        controller_stub=types.SimpleNamespace(_start_run_policy=types.SimpleNamespace(wait=lambda:None),
            _shutdown_event=types.SimpleNamespace(is_set=lambda:len(clock.sleeps)>=2),
            model_queues_lock=threading.Lock(),model_queues={},model_instance_state_dict={},
            policy=types.SimpleNamespace(gen_actions=lambda *args:next(decisions)),execute_actions=execute)
        namespace['run_scheduling_loop'](controller_stub)
        assert clock.sleeps==pytest.approx([4.8,5] if interval is None else [.8,1])
    # Execute the pinned tokenization path without CUDA: its original version
    # loses the warmup marker before the measured-token accounting hook.
    import ast
    import types
    tree = ast.parse((tmp_path/'python/sglang/srt/managers/scheduler.py').read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_tokenize')
    namespace = {'GenerateReqInput': object,
                 'TokenizedGenerateReqInput': lambda *args: types.SimpleNamespace()}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<native-tokenize>', 'exec'), namespace)
    engine = types.SimpleNamespace(_validate_input_length=lambda ids: None,
                                   _get_sampling_params=lambda data: data)
    request = types.SimpleNamespace(rid='warmup', input_ids=[1], text=None, sampling_params={},
        image_data=None, return_logprob=False, logprob_start_len=-1, top_logprobs_num=0,
        stream=True, lora_path=None, arrival_time=0, slo=1, is_warmup=True)
    assert namespace['_tokenize'](engine, request).is_warmup is True


def test_live_token_counter_charges_successes_and_handles_grouped_static_frees():
    from benchmarks.prism.instrumentation import install_pool_counters
    class Pool:
        enable_elastic_memory = False
        is_not_in_free_group = True
        def clear(self):
            self.capacity = 10
            self.pending = []
        def alloc(self, count):
            if count > self.capacity:
                return None
            self.capacity -= count
            return list(range(count))
        def free(self, indices):
            if self.is_not_in_free_group:
                self.capacity += len(indices)
            else:
                self.pending.extend(indices)
    install_pool_counters(Pool)
    pool = Pool(); pool.clear()
    assert pool.alloc(11) is None and pool._benchmark_live_tokens == 0
    allocated = pool.alloc(5)
    assert pool._benchmark_live_tokens == 5
    pool.is_not_in_free_group = False
    pool.free(allocated)
    assert pool._benchmark_live_tokens == 5
    pool.is_not_in_free_group = True
    pool.free(pool.pending)
    assert pool._benchmark_live_tokens == 0
