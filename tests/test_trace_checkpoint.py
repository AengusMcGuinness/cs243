import importlib.util
import io
import json
from pathlib import Path
import shutil
import tarfile
import time

import pytest


path = Path(__file__).resolve().parents[1] / "benchmarks/optimization_20261106/checkpoint.py"
spec = importlib.util.spec_from_file_location("trace_checkpoint", path)
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    plans = root / "benchmarks/optimization_20261106/plans/mooncake"
    plans.mkdir(parents=True)
    original = path.parent / "plans/mooncake"
    for file in original.glob("window*.json"):
        shutil.copyfile(file, plans / file.name)
    (root / "hybrid_cache").mkdir()
    (root / "hybrid_cache/core.py").write_text("# frozen runtime\n")
    return root


def test_campaign_order_and_environment_are_fixed_before_cases(repo, tmp_path):
    first = checkpoint.initialize(repo, tmp_path / "first", hourly_cost=1.0573,
                                  deadline_epoch=time.time()+3600)
    second = checkpoint.initialize(repo, tmp_path / "second", hourly_cost=1.0573,
                                   deadline_epoch=time.time()+3600)
    assert len(first) == 12
    assert [c["id"] for c in first] == [c["id"] for c in second]
    assert {c["label"] for c in first} == set(checkpoint.LABELS)
    assert all(c["environment"]["BENCH_GPU_KV_BYTES"] == "4294967296" for c in first)
    pooled = next(c for c in first if c["label"] == "joint-pooled")
    fresh = next(c for c in first if c["label"] == "joint-fresh")
    assert pooled["staging"] == "pooled" and pooled["reclaim_order"] == "global_first"
    assert fresh["staging"] == "fresh" and fresh["reclaim_order"] == "local_first"
    checkpoint.start_case(repo, tmp_path / "first", first[0]["id"])
    with pytest.raises(ValueError, match="already attempted"):
        checkpoint.start_case(repo, tmp_path / "first", first[0]["id"])
    (repo / "hybrid_cache/core.py").write_text("# changed after freeze\n")
    with pytest.raises(ValueError, match="source changed"):
        checkpoint.verify(repo, tmp_path / "first")


class FakeS3:
    def __init__(self):
        self.objects = {}

    def upload_file(self, filename, bucket, key, **kwargs):
        assert kwargs["ExtraArgs"]["ServerSideEncryption"] == "AES256"
        self.objects[(bucket, key)] = (Path(filename).read_bytes(), kwargs["ExtraArgs"]["Metadata"])

    def head_object(self, Bucket, Key):
        body, metadata = self.objects[(Bucket, Key)]
        return {"ContentLength": len(body), "Metadata": metadata, "ETag": "test-etag"}


def test_case_archive_preserves_failed_case_and_verifies_upload_without_real_aws(repo, tmp_path):
    root = tmp_path / "campaign"
    cases = checkpoint.initialize(repo, root, hourly_cost=1,
                                  deadline_epoch=time.time()+3600)
    case = cases[0]
    checkpoint.start_case(repo, root, case["id"])
    (root / "cases" / case["id"] / "partial-request.jsonl").write_text('{"ok": false}\n')
    s3 = FakeS3()
    receipt = checkpoint.checkpoint_case(root, repo, case["id"], 124,
                                         bucket="test", prefix="fixed", client=s3)
    assert receipt["key"] == f"fixed/cases/{case['id']}.tar.gz"
    archive = s3.objects[("test", receipt["key"])][0]
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        manifest = json.load(tar.extractfile("results/CASE.json"))
        assert manifest["status"] == "failed" and manifest["runner_exit_code"] == 124
        assert "results/partial-request.jsonl" in tar.getnames()
    state = json.loads((root / "CAMPAIGN_STATE.json").read_text())
    assert state["attempted_cases"] == 1 and state["failed_runner_cases"] == 1
    assert len(state["never_started_cases"]) == 11
    assert ("test", "fixed/CAMPAIGN_STATE.json") in s3.objects


def test_runtime_archive_excludes_weights_credentials_and_old_results(repo, tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "measurement.json").write_text("{}")
    for name in ["weights", ".aws", "benchmarks/results", "kvcache/build"]:
        (repo / name).mkdir(parents=True)
        (repo / name / "excluded.txt").write_text("not runtime source")
    archive = tmp_path / "full.tar.gz"
    checkpoint.make_archive(archive, results_root=results, runtime_repo=repo)
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert "results/measurement.json" in names
    assert "runtime-source/hybrid_cache/core.py" in names
    assert not any("excluded.txt" in name for name in names)
