import hashlib
import io
import json
import tarfile

import pytest

from benchmarks.prism.qwen_finalize import completion, preserve
from benchmarks.prism.qwen_watch import extract, PREFIX


def ready(root):
    def write(name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    write('protocol.json', {'cases': [{'name': 'a'}, {'name': 'b'}]})
    write('cases/a/audit.json', {})
    write('cases/b/audit.json', {})
    write('activation/complete.json', {'measurements': 45, 'repeats': 5, 'models': 3})
    write('preflight/prefill-profile.json', {'parity': [{'passed': True, 'common_success_coverage': 1}] * 3})
    write('cancellation-probe/validation.json', {'passed': True})
    (root / 'checkpoints.jsonl').write_text(''.join(json.dumps({'case': n, 'verified_remote': True}) + '\n'
                                                 for n in ('a', 'b', 'activation')))


@pytest.mark.parametrize('missing', ['cases/b/audit.json', 'activation/complete.json'])
def test_incomplete_campaign_never_authorizes_early_stop(tmp_path, missing):
    ready(tmp_path)
    assert completion(tmp_path)['complete']
    (tmp_path / missing).unlink()
    assert not completion(tmp_path)['stop_authorized_by_completion']


def test_local_completion_without_durable_checkpoint_cannot_stop(tmp_path):
    ready(tmp_path)
    (tmp_path / 'checkpoints.jsonl').write_text(json.dumps({'case': 'a', 'verified_remote': True}) + '\n')
    result = completion(tmp_path)
    assert result['completed_trials'] == 2
    assert result['missing_checkpoints'] == ['b']
    assert not result['complete']


def test_final_metadata_must_be_verified_before_returning_stop_permission(tmp_path):
    ready(tmp_path)
    class CorruptStorage:
        def upload_file(self, *args, **kwargs):
            pass
        def head_object(self, **kwargs):
            return {'ContentLength': 0, 'Metadata': {}}
    with pytest.raises(ValueError, match='do not stop'):
        preserve(tmp_path, 'test', CorruptStorage())


def test_changed_trial_archive_is_not_silently_substituted(tmp_path):
    def archive(data):
        path = tmp_path / 'pending.tar.gz'
        with tarfile.open(path, 'w:gz') as tar:
            item = tarfile.TarInfo('qwen-original-static/requests.jsonl')
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        result = tmp_path / f'qwen-original-static-{digest}.tar.gz'
        path.rename(result)
        return result
    root = tmp_path / 'evidence'
    first = archive(b'first measured output')
    extract(first, root, PREFIX + 'cases/' + first.name)
    second = archive(b'different output')
    with pytest.raises(ValueError, match='explicit reconciliation'):
        extract(second, root, PREFIX + 'cases/' + second.name)
    assert (root / 'cases/qwen-original-static/requests.jsonl').read_bytes() == b'first measured output'


def test_failed_preflight_can_be_archived_without_authorizing_stop(tmp_path):
    (tmp_path / 'protocol.json').write_text(json.dumps({'cases': [{'name': 'a'}]}))
    result = completion(tmp_path)
    assert result['missing_trials'] == ['a']
    assert not result['stop_authorized_by_completion']


def test_empty_replacement_report_cannot_display_historical_original_slo_plot(tmp_path):
    from benchmarks.prism.qwen_report import originals
    for suffix in ('png', 'pdf', 'svg'):
        (tmp_path / ('l4-original-slo-diagnostic.' + suffix)).write_text('old trial')
    assert originals({'cases': [], 'output_parity': []}, tmp_path) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ['l4-original-slo-diagnostic.json']
