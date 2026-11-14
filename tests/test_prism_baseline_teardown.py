import json

import pytest

from benchmarks.prism.baseline_campaign import control_error_audit


def write_case(root, cleanup, errors):
    (root / 'process-cleanup.json').write_text(json.dumps(cleanup))
    (root / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in errors))


def test_cleanup_race_does_not_invalidate_completed_replay(tmp_path):
    write_case(tmp_path, {'cleanup_started_monotonic_s': 100, 'parent_returncode_before': None}, [
        {'kind': 'baseline_error', 'monotonic_s': 99, 'error': 'measurement failure'},
        {'kind': 'baseline_error', 'monotonic_s': 100.01, 'error': 'intentional shutdown race'},
        {'kind': 'baseline_transition', 'monotonic_s': 90}])
    result = control_error_audit(tmp_path)
    assert [e['error'] for e in result['measurement_errors']] == ['measurement failure']
    assert [e['error'] for e in result['teardown_errors']] == ['intentional shutdown race']
    assert json.loads((tmp_path / 'control-error-audit.json').read_text()) == result


@pytest.mark.parametrize('cleanup,error', [
    ({'parent_returncode_before': None}, {'monotonic_s': 101}),
    ({'cleanup_started_monotonic_s': 100, 'parent_returncode_before': None}, {}),
    ({'cleanup_started_monotonic_s': 100, 'parent_returncode_before': 1}, {'monotonic_s': 101}),
])
def test_missing_timing_or_dead_server_keeps_error_fatal(tmp_path, cleanup, error):
    error = {'kind': 'baseline_error', **error}
    write_case(tmp_path, cleanup, [error])
    result = control_error_audit(tmp_path)
    assert result['measurement_errors'] == [error]
    assert not result['teardown_errors']
