import json
import math

from benchmarks.prism.activation import memory_environment


def test_activation_geometry_supports_smol_without_weight_ballast(tmp_path):
    models = [('smol', .135, '/models/SmolLM2-135M'),
              ('qwen', .5, '/models/Qwen2.5-0.5B-Instruct'),
              ('qwen15', 1.5, '/models/Qwen2.5-1.5B-Instruct')]
    env = memory_environment(tmp_path, models)
    spec = json.loads((tmp_path / 'controlled-spec.json').read_text())
    assert spec['capacity_bytes'] == 19 * 2**30
    assert spec['logical_slab_pages'] * 2**21 % 384 == 0
    assert spec['logical_slab_pages'] * 2**21 % 2**21 == 0
    assert all(s['ballast_bytes'] == 0 for s in spec['slots'].values())
    assert spec['slots']['model_1']['scaled_kv_bytes_per_token'] == 23040
    assert spec['slots']['model_3']['weight_charge_bytes'] < math.ceil(3 * 2**30)
    assert env['PRISM_MEMORY_LEDGER'] == str(tmp_path / 'memory-ledger')


def test_fresh_engine_geometry_uses_its_actual_model_as_alias_one(tmp_path):
    memory_environment(tmp_path, [('qwen15', 1.5, '/models/Qwen2.5-1.5B-Instruct')])
    spec = json.loads((tmp_path / 'controlled-spec.json').read_text())
    assert set(spec['slots']) == {'model_1'}
    assert spec['slots']['model_1']['scaled_kv_bytes_per_token'] == 28672
