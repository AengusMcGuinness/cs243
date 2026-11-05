import json
import struct

import pytest

from benchmarks.prepare_hybrid import fingerprint, validate_snapshot


def tensor_file(path, name="weight", body=b"abcdefgh"):
    header = json.dumps({name: {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + body)


@pytest.fixture
def snapshot(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "test"}))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    tensor_file(tmp_path / "model.safetensors")
    return tmp_path


def test_complete_snapshot_has_content_identity(snapshot):
    assert validate_snapshot(snapshot)["tensor_count"] == 1
    first = fingerprint(snapshot)
    tensor_file(snapshot / "model.safetensors", body=b"ijklmnop")
    assert fingerprint(snapshot) != first


def test_truncated_rsync_payload_is_rejected(snapshot):
    tensor_file(snapshot / "model.safetensors", body=b"partial")
    with pytest.raises(ValueError, match="truncated"):
        validate_snapshot(snapshot)


def test_missing_tokenizer_is_rejected(snapshot):
    (snapshot / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer"):
        fingerprint(snapshot)


def test_missing_or_wrong_shard_is_rejected(snapshot):
    index = {"weight_map": {"weight": "first.safetensors", "second": "second.safetensors"}}
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index))
    (snapshot / "model.safetensors").rename(snapshot / "first.safetensors")
    with pytest.raises(ValueError, match="missing weight shard"):
        validate_snapshot(snapshot)
    tensor_file(snapshot / "second.safetensors", name="wrong_name")
    with pytest.raises(ValueError, match="index disagrees"):
        validate_snapshot(snapshot)
    tensor_file(snapshot / "second.safetensors", name="second")
    assert validate_snapshot(snapshot)["tensor_count"] == 2


def test_oversized_header_and_wrong_tensor_geometry_are_rejected(snapshot):
    file = snapshot / "model.safetensors"
    file.write_bytes(struct.pack("<Q", 1000000000) + b"{}")
    with pytest.raises(ValueError, match="header"):
        validate_snapshot(snapshot)
    header = json.dumps({"x": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 4]}}).encode()
    file.write_bytes(struct.pack("<Q", len(header)) + header + b"abcd")
    with pytest.raises(ValueError, match="byte size"):
        validate_snapshot(snapshot)


def test_measured_costs_require_every_model_and_valid_units(tmp_path):
    from benchmarks.prepare_hybrid import measured_costs
    path = tmp_path / 'costs.json'
    row = dict(prefill_ms_per_page=10, restore_ms_per_page=2, demote_ms_per_page=1,
               calibration_trials=3, page_bundle_bytes=1024)
    path.write_text(json.dumps({'model-a': row}))
    assert measured_costs(path, ['model-a'])['model-a'] == row
    with pytest.raises(ValueError):
        measured_costs(path, ['model-a', 'model-b'])
    path.write_text(json.dumps({'model-a': dict(row, restore_ms_per_page=-1)}))
    with pytest.raises(ValueError):
        measured_costs(path, ['model-a'])
