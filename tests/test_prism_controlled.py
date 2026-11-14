import concurrent.futures
import itertools
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from benchmarks.prism.controlled import configuration, resample
from benchmarks.prism.memory_budget import BudgetExceeded, Ledger, physical_offsets
from benchmarks.prism.native_policy import TokenWindow
from benchmarks.prism.paper_policy import Model, Request, moore_hodgson, placement
from benchmarks.prism.workload import ROOT, freeze


def test_moore_hodgson_matches_exhaustive_optimum():
    # Independently enumerate all feasible EDD subsets for many small problems.
    for costs in itertools.product((1, 2, 4), repeat=4):
        rows = [Request(str(i), 0, deadline, cost, 1)
                for i, (cost, deadline) in enumerate(zip(costs, (2, 3, 5, 7)))]
        selected, deferred = moore_hodgson(rows, 0)
        feasible = []
        for bits in itertools.product((False, True), repeat=4):
            end = 0
            good = True
            for r, keep in zip(rows, bits):
                if keep:
                    end += r.execution_s
                    good &= end <= r.deadline
            if good:
                feasible.append(sum(bits))
        assert len(selected) == max(feasible)
        assert set(selected).isdisjoint(deferred)
        assert set(selected + deferred) == {r.key for r in rows}


def test_paper_deadline_queue_removes_longest_not_last():
    rows = [Request("long", 0, 5, 4, 1), Request("short", 0, 5, 2, 1)]
    assert moore_hodgson(rows, 0) == (["short"], ["long"])
    assert moore_hodgson(rows, 9) == ([], ["long", "short"])


def test_placement_preserves_current_gpu_until_threshold_exceeded():
    rows = [Model("hot", 20, 10, 100, 1, 0), Model("cold", 10, 10, 1, 1, 0)]
    low, pressures = placement(rows, [100, 100], 0)
    high, _ = placement(rows, [100, 100], 100)
    assert low == {"hot": 0, "cold": 1}
    assert high == {"hot": 0, "cold": 0}
    assert pressures == pytest.approx([1000 / 80, 10 / 90])
    with pytest.raises(ValueError):
        placement(rows, [25], 0)


def _reserve_worker(arguments):
    directory, owner = arguments
    ledger = Ledger(directory, 0, 100)
    try:
        ledger.change(owner, 30)
        return True
    except BudgetExceeded:
        return False


def test_shared_budget_is_atomic_across_processes(tmp_path):
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        successes = list(pool.map(_reserve_worker, [(str(tmp_path), str(i)) for i in range(12)]))
    assert sum(successes) == 3
    assert Ledger(tmp_path, 0, 100).remaining() == 10
    with pytest.raises(ValueError):
        Ledger(tmp_path, 0, 100).change("absent", -1)
    with pytest.raises(ValueError):
        Ledger(tmp_path, 0, 200).remaining()


def test_budget_keeps_charges_after_partial_failure(tmp_path):
    ledger = Ledger(tmp_path, 0, 100)
    with pytest.raises(RuntimeError):
        with ledger.transaction():
            ledger.change("mapped", 70)
            raise RuntimeError("possible partial CUDA allocation")
    assert Ledger(tmp_path, 0, 100).remaining() == 30
    ledger.change("mapped", -70)
    assert ledger.remaining() == 100


def test_admission_honors_both_logical_ballast_budget_and_native_reserve(tmp_path,monkeypatch):
    from benchmarks.prism.native_memory import install_resource_manager
    spec=tmp_path/'spec.json';spec.write_text(json.dumps({'capacity_bytes':100}))
    monkeypatch.setenv('PRISM_CONTROLLED_SPEC',str(spec))
    monkeypatch.setenv('PRISM_MEMORY_LEDGER',str(tmp_path/'ledger'))
    monkeypatch.delenv('PRISM_BENCH_EVENT_FILE',raising=False)
    class Manager:
        gpu_id=0
        native=80
        def get_available_kv_cache_memory(self):return self.native
    ledger=Ledger(tmp_path/'ledger',0,100)
    ledger.change('weights-and-ballast',40);ledger.change('mapped-kv',30)
    install_resource_manager(Manager);install_resource_manager(Manager)
    manager=Manager()
    assert manager.get_available_kv_cache_memory()==30
    manager.native=20
    assert manager.get_available_kv_cache_memory()==20
    ledger.change('mapped-kv',-30)
    manager.native=80
    assert manager.get_available_kv_cache_memory()==60
    manager.native=-5
    assert manager.get_available_kv_cache_memory()==0


def test_smol_slab_expands_to_native_cuda_pages():
    assert 2**21 % (3 * 64 * 2) != 0
    assert (3 * 2**21) % (3 * 64 * 2) == 0
    assert physical_offsets([0, 3 * 2**21], 3) == [i * 2**21 for i in range(6)]
    with pytest.raises(ValueError):
        physical_offsets([2**21], 3)


def test_controlled_fit_keeps_original_lengths_and_times():
    configs, plan = configuration()
    assert len(configs) == 8
    rows, _ = freeze(ROOT / "prism/benchmark/multi-model/real_trace.pkl")
    scaled, meta = resample(rows, plan["slots"])
    assert (scaled, meta) == resample(rows, plan["slots"])
    assert len({r["id"] for r in scaled}) == len(scaled)
    by_id = {r["id"]: r for r in rows}
    for row in scaled:
        original = by_id[row["source_id"]]
        for key in ("offset_s", "input_tokens", "output_tokens", "model"):
            assert row[key] == original[key]
    assert "model_8" in meta["low_sample_slots"]
    with pytest.raises(ValueError):
        configuration(gpus=1)


def test_observed_window_counts_admitted_and_generated_only(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"kind": "paper_tokens", "wall_s": 10, "model": "m",
                                "input_tokens": 100, "decode_tokens": 2}) + "\n")
    window = TokenWindow(path, 60)
    assert window.rates(11) == {"m": 102 / 60}
    assert window.rates(12) == {"m": 102 / 60}  # no recount on repeated reads
    with path.open("a") as sink:
        sink.write(json.dumps({"kind": "paper_tokens", "wall_s": 20, "model": "m",
                               "input_tokens": 0, "decode_tokens": 8}) + "\n")
    assert window.rates(19) == {"m": 102 / 60}
    assert window.rates(20) == {"m": 110 / 60}
    assert window.rates(71) == {"m": 8 / 60}


def test_adapters_apply_to_pinned_source_and_compile(tmp_path, monkeypatch):
    from benchmarks.prism.patch_runtime import patch_paper_adapters
    files = ["srt/mem_cache/memory_pool.py", "srt/managers/scheduler.py", "srt/managers/tp_worker.py",
             "multi_model/request_handler_worker_pool.py", "multi_model/request_handler.py",
             "srt/model_executor/model_runner.py", "srt/model_executor/worker_pool_model_runner.py",
             "multi_model/scheduling/gpu/request_queue.py", "multi_model/scheduling/gpu/resource_manager.py",
             "multi_model/scheduling/policy/simple_global.py"]
    for file in files:
        destination = tmp_path / "python/sglang" / file
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "prism/python/sglang" / file, destination)
    first = patch_paper_adapters(tmp_path)
    assert first == patch_paper_adapters(tmp_path)
    for path in (tmp_path / "python").rglob("*.py"):
        compile(path.read_text(), str(path), "exec")
        # Compilation does not catch adapter calls targeting nonexistent classes.
        import ast
        tree = ast.parse(path.read_text())
        classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        for node in tree.body:
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id.startswith("install_")):
                assert all(isinstance(arg, ast.Name) and arg.id in classes
                           for arg in node.value.args)
    # Worker-pool engines start inactive, before a KV pool exists. Exercise the
    # real patched deactivation method in both initial and resident states.
    import ast
    from benchmarks.prism import native_memory
    tree = ast.parse((tmp_path / 'python/sglang/srt/managers/tp_worker.py').read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == 'deactivate_model_runner')
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<deactivation-hook>', 'exec'), namespace)
    events = []
    monkeypatch.setattr(native_memory, 'after_deactivate', lambda pool: events.append(pool))
    runner = types.SimpleNamespace(deactivate=lambda: events.append('deactivate'))
    worker = types.SimpleNamespace(model_runner=runner)
    namespace['deactivate_model_runner'](worker)
    assert events == ['deactivate', None]
    runner.token_to_kv_pool = object()
    events.clear()
    namespace['deactivate_model_runner'](worker)
    assert events == ['deactivate', runner.token_to_kv_pool]


def test_repeated_deactivation_releases_budget_only_once(tmp_path, monkeypatch):
    from benchmarks.prism import native_memory
    ledger = Ledger(tmp_path, 0, 1024)
    ledger.change('owner:weights', 100)
    ledger.change('owner:kv', 20)
    monkeypatch.setattr(native_memory, '_contexts', {0: {
        'owner': 'owner', 'ledger': ledger, 'weight_bytes': 100,
        'static_bytes': 20, 'ballast': object(),
    }})
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(
        cuda=types.SimpleNamespace(empty_cache=lambda: None)))
    pool = types.SimpleNamespace(_prism_budget_gpu=0)
    native_memory.after_deactivate(pool)
    native_memory.after_deactivate(pool)
    assert ledger.remaining() == 1024
    assert native_memory._contexts == {}


def test_real_native_queue_keeps_deferred_work_and_honors_budget(tmp_path, monkeypatch):
    # Execute the pinned queue itself with only its type-only GPU import stubbed.
    source = ROOT / "prism/python/sglang/multi_model/scheduling/gpu/request_queue.py"
    stub = types.ModuleType("sglang.srt.managers.io_struct")
    stub.GenerateReqInput = object
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    namespace = {}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    profile = tmp_path / "prefill.json"
    profile.write_text(json.dumps({"status": "measured_dedicated_prefill", "tokens_per_s": {"m": 1000}}))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"prefill_profile": str(profile)}))
    monkeypatch.setenv("PRISM_POLICY_SPEC", str(spec))
    from benchmarks.prism.native_policy import install_queue
    install_queue(namespace["RequestQueue"])
    queue = namespace["RequestQueue"]({"m": 10})
    import time
    now = time.time()
    rows = [types.SimpleNamespace(model="m", rid=str(i), prompt_len=100, slo=2, arrival_time=now - .1)
            for i in range(3)]
    queue.add_requests(rows)
    assert not queue.admission_control(1199, {"m": 0}, {"m": "activated"})
    assert len(queue) == 3
    first = queue.admission_control(1200, {"m": 0}, {"m": "activated"})
    assert sum(map(len, first.values())) == 1 and len(queue) == 2
    assert not queue.admission_control(10000, {"m": 1}, {"m": "activated"})
    assert len(queue) == 2
    # Already-late requests are eventually served, never discarded.
    for r in rows:
        r.arrival_time -= 30
    second = queue.admission_control(1200, {"m": 0}, {"m": "activated"})
    assert sum(map(len, second.values())) == 1 and len(queue) == 1
    # The pinned startup request has no prompt length. It must warm the engine
    # before readiness, while still respecting the native memory estimate.
    queue = namespace["RequestQueue"]({"m": 10})
    warmup = types.SimpleNamespace(model="m", rid="warmup", prompt_len=None,
                                   slo=2, arrival_time=now, is_warmup=True)
    queue.add_requests([warmup])
    assert not queue.admission_control(10439, {"m": 0}, {"m": "activated"})
    assert len(queue) == 1
    assert queue.admission_control(10440, {"m": 0}, {"m": "activated"}) == {"m": [warmup]}
    assert len(queue) == 0


def test_full_accepted_set_dispatch_keeps_order_and_shared_budget(tmp_path, monkeypatch):
    source = ROOT / 'prism/python/sglang/multi_model/scheduling/gpu/request_queue.py'
    stub = types.ModuleType('sglang.srt.managers.io_struct')
    stub.GenerateReqInput = object
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    namespace = {}
    exec(compile(source.read_text(), str(source), 'exec'), namespace)
    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps({'status':'measured_dedicated_prefill','tokens_per_s':{'m':1000}}))
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'prefill_profile':str(profile),'local_dispatch_policy':'accepted_set'}))
    monkeypatch.setenv('PRISM_POLICY_SPEC',str(spec))
    monkeypatch.delenv('PRISM_BASELINE_SPEC',raising=False)
    from benchmarks.prism import native_policy
    monkeypatch.setattr(native_policy.time,'time',lambda:100.0)
    observations=[]
    monkeypatch.setattr(native_policy,'emit',lambda kind,**fields:observations.append(fields))
    native_policy.install_queue(namespace['RequestQueue'])
    queue=namespace['RequestQueue']({'m':10})
    requests=[types.SimpleNamespace(model='m',rid=str(i),prompt_len=100,slo=2+i/10,arrival_time=99.9)
              for i in range(3)]
    queue.add_requests(requests[::-1])
    assert not queue.admission_control(10000,{'m':1},{'m':'activated'})
    admitted=queue.admission_control(2400,{'m':0},{'m':'activated'})
    assert admitted=={'m':requests[:2]} and len(queue)==1
    assert observations[-1]['admitted']=={'m':2}
    assert observations[-1]['remaining_resources']==0
    assert queue.admission_control(1200,{'m':0},{'m':'activated'})=={'m':[requests[2]]}
    assert len(queue)==0


def test_engine_observes_each_prompt_once_and_only_actual_generated_tokens(monkeypatch):
    from benchmarks.prism import native_policy
    observed = []
    monkeypatch.setattr(native_policy, "emit", lambda kind, **values: observed.append(values))
    class Engine:
        gpu_id, model_name = 0, "m"
        def run_batch(self, batch):
            pass
        def process_batch_result(self, batch, value):
            for request in batch.reqs:
                request.output_ids.append(value)
    native_policy.install_engine(Engine)
    engine = Engine()
    req = types.SimpleNamespace(origin_input_ids=[1, 2, 3], output_ids=[])
    warmup = types.SimpleNamespace(origin_input_ids=[7] * 100, output_ids=[], is_warmup=True)
    batch = types.SimpleNamespace(reqs=[req, warmup])
    for step in range(4):
        engine.run_batch(batch)
        engine.process_batch_result(batch, step)
    assert sum(r["input_tokens"] for r in observed) == 3
    assert sum(r["decode_tokens"] for r in observed) == 4


def test_launch_intent_blocks_cross_region_duplicates_and_relaunch(tmp_path):
    import hashlib
    from benchmarks.prism.launch_payload import prepare, record
    deployment = {"bundle_verified": True,
                  "bootstrap_sha256": hashlib.sha256((ROOT / "benchmarks/prism/bootstrap.sh").read_bytes()).hexdigest(),
                  "bundle": {"key": "artifacts/prism/test.tar.gz", "sha256": "a" * 64},
                  "regions": {r: {"ami": "ami-test", "security_group": "sg-test",
                                  "subnets": {r + "a": "subnet-test"}} for r in ("us-east-1", "us-west-2")}}
    state = tmp_path / "state.json"
    first = prepare(deployment, "us-east-1", "us-east-1a", state)
    same = prepare(deployment, "us-east-1", "us-east-1a", state)
    assert first == same
    assert first["InstanceMarketOptions"]["SpotOptions"]["MaxPrice"] == "2.50"
    assert first["MaxCount"] == first["MinCount"] == 1
    with pytest.raises(ValueError, match="Reconcile"):
        prepare(deployment, "us-west-2", "us-west-2a", state)
    with pytest.raises(ValueError, match="Ambiguous"):
        record(state, first["ClientToken"], "Timeout")
    record(state, first["ClientToken"], "InsufficientInstanceCapacity")
    second = prepare(deployment, "us-west-2", "us-west-2a", state)
    record(state, second["ClientToken"], "allocated", "i-test")
    with pytest.raises(ValueError, match="already allocated"):
        prepare(deployment, "us-east-1", "us-east-1a", state)


def test_launch_requires_verified_bundle_and_unchanged_bootstrap(tmp_path):
    from benchmarks.prism.launch_payload import prepare
    with pytest.raises(ValueError, match="verify"):
        prepare({"bundle_verified": False}, "r", "z", tmp_path / "state.json")
    with pytest.raises(ValueError, match="Bootstrap differs"):
        prepare({"bundle_verified": True, "regions": {"r": {}}, "bundle": {},
                 "bootstrap_sha256": "bad"}, "r", "z", tmp_path / "state.json")


def test_worker_pool_rpc_waits_for_actual_engine_acknowledgment(monkeypatch, tmp_path):
    import asyncio
    from benchmarks.prism.native_policy import install_handler
    spec = tmp_path / "spec.json"
    spec.write_text("{\"enabled\": true}")
    monkeypatch.setenv("PRISM_POLICY_SPEC", str(spec))
    class State:
        def __init__(self, out, finished, event):
            self.out_list, self.finished, self.event = out, finished, event
    class Handler:
        to_create_loop = False
        def __init__(self):
            self.rid_to_state = {}
        def _send_req_to_gpu_scheduler(self, request):
            # It must already be registered before any fast engine response.
            assert request.rid in self.rid_to_state
    install_handler(Handler, State)
    async def check():
        handler = Handler()
        task = asyncio.create_task(handler.activate(types.SimpleNamespace(rid="request")))
        await asyncio.sleep(0)
        assert not task.done()  # enqueueing is not readiness
        state = handler.rid_to_state["request"]
        state.out_list.append({"model_weights_memory": 1})
        state.finished = True
        state.event.set()
        assert await task == (True, {"model_weights_memory": 1})
        assert handler.rid_to_state == {}
    asyncio.run(check())


def test_observed_kvpr_uses_current_residency_and_both_token_types():
    from benchmarks.prism.pressure_audit import samples
    spec = {"capacity_bytes": 1000, "slots": {"m": {"scaled_kv_bytes_per_token": 10, "tpot_s": .1}}}
    events = [{"kind": "controlled_residency", "wall_s": 0, "pid": 1, "gpu": 0,
               "model": "m", "weight_charge_bytes": 100},
              {"kind": "paper_tokens", "wall_s": 10, "gpu": 0, "model": "m", "input_tokens": 120, "decode_tokens": 0},
              {"kind": "paper_tokens", "wall_s": 20, "gpu": 0, "model": "m", "input_tokens": 0, "decode_tokens": 60},
              {"kind": "controlled_release", "wall_s": 21, "gpu": 0, "owner": "1:m"},
              {"kind": "controlled_residency", "wall_s": 22, "pid": 2, "gpu": 1,
               "model": "m", "weight_charge_bytes": 100}]
    measured = samples(events, spec)
    assert measured[0]["kvpr"] == pytest.approx(200 / 900)
    assert measured[1]["kvpr"] == pytest.approx(300 / 900)
    assert measured[2]["gpu"] == 1
    assert measured[2]["kvpr"] == pytest.approx(300 / 900)
