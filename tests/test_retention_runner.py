import json
from pathlib import Path
import sys

import pytest

from benchmarks import run_retention_experiments as runner


def arguments(root, action):
    return ["run_retention_experiments.py", action, "--output", str(root), "--costs", "/tmp/costs.json",
            "--return-horizon-s", "600", "--gpu-kv-bytes", "100", "--gpu-total-limit-mib", "1000",
            "--store-bytes", "200", "--hourly-cost", "1"]


def test_retention_runner_requires_physical_validation_before_success(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        if Path(command[1]).name == "evaluate_hybrid.py":
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True, exist_ok=True)
            if command[2] == "run":
                for trial in range(1, 4):
                    (output / f"r{trial}/targeted/baseline").mkdir(parents=True, exist_ok=True)
            if command[2] == "summarize":
                (output / "evaluation.json").write_text(json.dumps({"performance_claim_ready": False}))

    monkeypatch.setattr(sys, "argv", arguments(root, "run"))
    monkeypatch.setattr(runner.subprocess, "run", execute)
    with pytest.raises(RuntimeError, match="invalid comparison"):
        runner.main()
    assert [Path(command[1]).name for command in calls] == [
        "evaluate_hybrid.py", "validate_campaign.py", "evaluate_hybrid.py"]
    assert json.loads((root / "EXPERIMENT.json").read_text())["status"] != "validated"


def test_retention_runner_keeps_shared_baselines_and_validates_every_variant(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    validations = []

    def execute(command, **kwargs):
        if Path(command[1]).name == "validate_campaign.py":
            validations.append(Path(command[2]).name)
            return
        output = Path(command[command.index("--output") + 1])
        output.mkdir(parents=True, exist_ok=True)
        if command[2] == "run" and output.name == "legacy":
            for trial in range(1, 4):
                reference = output / f"r{trial}/targeted/baseline"
                reference.mkdir(parents=True)
                (reference / "evidence.json").write_text(str(trial))
        if command[2] == "summarize":
            (output / "evaluation.json").write_text(json.dumps({"performance_claim_ready": True}))

    monkeypatch.setattr(sys, "argv", arguments(root, "run"))
    monkeypatch.setattr(runner.subprocess, "run", execute)
    runner.main()
    assert validations == [name for name, *_ in runner.VARIANTS]
    for name, *_ in runner.VARIANTS[1:]:
        assert (root / name / "r1/targeted/baseline/evidence.json").read_text() == "1"
        assert not json.loads((root / name / "SHARED_BASELINE.json").read_text())["physically_rerun"]
    assert json.loads((root / "EXPERIMENT.json").read_text())["status"] == "validated"
