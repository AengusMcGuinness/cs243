import json

import pytest

from benchmarks.calibrate_costs import calibrate
from benchmarks.validate_restore_sweep import validate


@pytest.fixture
def sweep(tmp_path):
    row = {'trial': 0, 'input_tokens_requested': 64, 'exact_output_parity': True,
           'cold': {'ok': True, 'input_tokens': 64, 'output_sha256': 'same', 'ttft_s': 1},
           'local': {'ok': True, 'input_tokens': 64, 'output_sha256': 'same', 'ttft_s': .1},
           'restore': {'ok': True, 'input_tokens': 64, 'output_sha256': 'same', 'ttft_s': .2},
           'demote_reset_s': .1, 'demote_and_drain_s': .6,
           'restore_counters': {'model.blocks_restored_total': 3, 'model.bytes_restored_total': 300},
           'snapshots': {'after': {'native_samples': {'model': {
               'physical_mapping_counters': {'page_bundle_bytes': 100}}}}}}
    path = tmp_path / 'sweep.json'
    path.write_text(json.dumps({'rows': [dict(row, trial=i) for i in range(3)]}))
    (tmp_path / 'geometry-model.json').write_text(json.dumps({'results': [{
        'groups': [{'spec': {'block_size': 16}}], 'dense_bytes_per_bundle': 100}]}))
    return path


def test_full_restoration_is_required_even_with_identical_outputs(sweep):
    assert validate(sweep)['valid']
    assert calibrate(sweep, 64)[0] == 'model'
    data = json.loads(sweep.read_text())
    data['rows'][0]['restore_counters'] = {'model.blocks_restored_total': 2, 'model.bytes_restored_total': 200}
    sweep.write_text(json.dumps(data))
    assert not validate(sweep)['valid']
    with pytest.raises(ValueError, match='every full prefix block'):
        calibrate(sweep, 64)


def test_inspected_geometry_overrides_assumptions_and_checks_payload(sweep):
    with pytest.raises(ValueError, match='disagrees'):
        validate(sweep, block_size=32)
    data = json.loads(sweep.read_text())
    data['rows'][0]['restore_counters']['model.bytes_restored_total'] = 299
    sweep.write_text(json.dumps(data))
    assert not validate(sweep)['valid']


def test_recomputation_cannot_be_hidden_by_a_full_restore_count(sweep):
    data = json.loads(sweep.read_text())
    data['rows'][0]['restore_counters']['model.recomputations_total'] = 1
    sweep.write_text(json.dumps(data))
    assert not validate(sweep)['valid']
