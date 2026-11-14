import contextlib
import json
from pathlib import Path

from benchmarks.prism import baseline_campaign, qwen_rerun
from benchmarks.prism.equivalent_conditions import condition
from benchmarks.prism.figure_campaign import two_config, two_spec


def test_original_slos_precede_every_sweep_and_aliases_remain_valid():
    cases, aliases = qwen_rerun.plan()
    assert len(cases) == 102
    assert {c['mode'] for c in cases[:5]} == set(qwen_rerun.METHODS)
    assert all(c['stage'] == 'original' and c['slo_scale'] == 1 and c['duration'] == 600 for c in cases[:5])
    assert all(c['stage'] != 'original' for c in cases[5:])
    assert len({c['name'] for c in cases}) == len(cases)
    for alias in aliases['aliases']:
        assert condition(alias['plot_case']) == condition(alias['source_case'])


def test_qwen_two_model_budget_and_kv_geometry(tmp_path):
    model = qwen_rerun.mechanism_model()
    assert model['repo'] == 'Qwen/Qwen2.5-0.5B-Instruct'
    assert model['kv_bytes_per_token'] == 12288
    assert model['ballast_bytes'] > 0
    config = two_config('static', 3.6, model)
    assert all(c['model_path'] == '/models/Qwen2.5-0.5B-Instruct' for c in config)
    assert abs(sum(c['init_placements'][0]['max_memory_pool_size'] for c in config)
               + 2 * model['weight_gib'] - 3.6) < 1e-12
    _, spec = two_spec(tmp_path, {'model_1': {'tpot_s': .01}, 'model_2': {'tpot_s': .01}},
                       'local', 'profile.json', 3.6, model, 'accepted_set')
    assert spec['local_dispatch_policy'] == 'accepted_set'
    assert all(s['ballast_bytes'] == model['ballast_bytes'] for s in spec['slots'].values())
    assert qwen_rerun.mechanism_model(native=True)['ballast_bytes'] == 0


def test_named_baseline_receives_native_limits_and_records_them(tmp_path, monkeypatch):
    observed = {}
    monkeypatch.setattr(baseline_campaign, 'configuration', lambda **kw: ([], {'slots': []}))
    monkeypatch.setattr(baseline_campaign, 'freeze', lambda *a, **kw: ([], {'requests': 1}))
    monkeypatch.setattr(baseline_campaign, 'resample', lambda *a: ([], {}))
    monkeypatch.setattr(baseline_campaign, 'write_plan', lambda *a: None)
    monkeypatch.setattr(baseline_campaign, 'materialize', lambda *a: [])
    monkeypatch.setattr(baseline_campaign, 'environment', lambda *a: {})
    def command(*a, **kw):
        observed['command'] = kw
        return []
    @contextlib.contextmanager
    def server(command, output, **kw):
        (output / 'events.jsonl').write_text('')
        yield
        (output / 'process-cleanup.json').write_text(json.dumps({
            'cleanup_started_monotonic_s': 100, 'parent_returncode_before': None}))
    async def replay(*a, **kw):
        observed['replay'] = kw
        return {'offered': 1}
    monkeypatch.setattr(baseline_campaign, 'command', command)
    monkeypatch.setattr(baseline_campaign, 'server', server)
    monkeypatch.setattr(baseline_campaign, 'replay', replay)
    out = tmp_path / 'case'
    baseline_campaign.run_case('serverless-port', out, 'profile.json',
                               gpus=1, max_running_requests=None, max_inflight=8192)
    assert observed['command']['max_running_requests'] is None
    assert observed['command']['workers_per_gpu'] == 8
    assert observed['replay']['max_inflight'] == 8192
    saved = json.loads((out / 'case.json').read_text())
    assert saved['max_running_requests'] is None and saved['max_inflight'] == 8192
    assert saved['workers_per_gpu'] == 8


def test_five_methods_use_identical_client_and_backend_limits(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(qwen_rerun, 'run_baseline', lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(qwen_rerun, 'run_case', lambda case, *a: calls.append(dataclass_limits(case)))
    monkeypatch.setattr(qwen_rerun, 'freeze', lambda *a, **kw: ([], {}))
    for c in qwen_rerun.plan()[0][:5]:
        qwen_rerun.execute(c, tmp_path / c['name'], tmp_path)
    assert len(calls) == 5
    assert all(c['max_running_requests'] is None and c['max_inflight'] == 8192 for c in calls)


def dataclass_limits(case):
    assert case.local_dispatch_policy == 'accepted_set'
    assert case.slo_scale == 1
    return {'max_running_requests': case.max_running_requests, 'max_inflight': case.max_inflight}


def test_common_runtime_reserve_override_keeps_native_limit_and_logical_budget(monkeypatch):
    from benchmarks.prism.configure import command
    monkeypatch.setenv('PRISM_BENCH_MEM_FRACTION_STATIC', '0.86')
    for mode in ('static', 'elastic', 'local', 'prism'):
        args = command('models.json', 2, mode, max_running_requests=None)
        assert args[args.index('--mem-fraction-static') + 1] == '0.86'
        assert args[args.index('--max-mem-usage') + 1] == '19.0'
        assert '--max-running-requests' not in args
    assert qwen_rerun.protocol()['logical_weights_plus_kv_gib_per_gpu'] == 16
