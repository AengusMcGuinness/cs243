import json
import sys

import pytest

from benchmarks.prism import qwen_rerun


def campaign(tmp_path, monkeypatch, *, continuation):
    cases = [{'name': n, 'duration': 1, 'stage': 'figure5'} for n in ('bad', 'good')]
    monkeypatch.setattr(qwen_rerun, 'protocol', lambda: {'cases': cases, 'shared_conditions': {}})
    monkeypatch.setattr(qwen_rerun, 'prepare_runtime', lambda *a, **kw: None)
    monkeypatch.setattr(qwen_rerun, 'read_case', lambda p: {'audit': {'failures': {}}, 'summary': {}})
    archived, ran = [], []
    monkeypatch.setattr(qwen_rerun, 'archive_case', lambda p, *a: archived.append(p.name))
    def execute(case, out, root):
        ran.append(case['name'])
        out.mkdir()
        if case['name'] == 'bad':
            raise RuntimeError('GPU allocation failed')
    monkeypatch.setattr(qwen_rerun, 'execute', execute)
    p = tmp_path / 'cancellation-probe'
    p.mkdir()
    (p / 'validation.json').write_text('{"passed": true}')
    argv = ['qwen', 'run', '--out', str(tmp_path), '--deadline-utc', '2100-01-01T00:00:00Z']
    if continuation:
        argv.append('--continue-on-invalid')
    monkeypatch.setattr(sys, 'argv', argv)
    return ran, archived


def test_continuation_preserves_failure_and_runs_independent_case(tmp_path, monkeypatch):
    ran, archived = campaign(tmp_path, monkeypatch, continuation=True)
    qwen_rerun.main()
    assert ran == archived == ['bad', 'good']
    assert json.loads((tmp_path / 'cases/bad/invalidation.json').read_text())['status'] == 'invalid'
    assert not (tmp_path / 'cases/bad/audit.json').exists()
    assert (tmp_path / 'cases/good/audit.json').exists()
    # Restart does not repeat either a preserved failure or a completed trial.
    qwen_rerun.main()
    assert ran == ['bad', 'good']
    assert archived == ['bad', 'good', 'bad']


def test_default_still_stops_on_failure(tmp_path, monkeypatch):
    ran, archived = campaign(tmp_path, monkeypatch, continuation=False)
    with pytest.raises(RuntimeError, match='GPU allocation failed'):
        qwen_rerun.main()
    assert ran == archived == ['bad']


def test_unexplained_partial_trial_is_never_skipped(tmp_path, monkeypatch):
    ran, archived = campaign(tmp_path, monkeypatch, continuation=True)
    (tmp_path / 'cases/bad').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='Incomplete prior attempt'):
        qwen_rerun.main()
    assert not ran and not archived
