import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/engineering_cycle.py"
spec = importlib.util.spec_from_file_location("engineering_cycle", SCRIPT)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_schedule_skips_missed_intervals():
    assert worker.schedule_next(100, 100) == 100 + worker.PERIOD
    assert worker.schedule_next(100, 150 + 3 * worker.PERIOD) == 100 + 4 * worker.PERIOD


def test_retry_evaluates_completed_candidate_before_publishing(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "RUN", tmp_path)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    checkpoint = candidate / "checkpoint.pt"
    checkpoint.write_bytes(b"new")
    latest = tmp_path / "latest.pt"
    latest.write_bytes(b"previous")
    (candidate / "metrics.json").write_text(json.dumps({"steps": 30}))

    def failed_eval(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "evaluate")

    monkeypatch.setattr(worker.subprocess, "check_output", failed_eval)
    with pytest.raises(subprocess.CalledProcessError):
        worker.cycle(1)
    assert latest.read_bytes() == b"previous"
    assert checkpoint.read_bytes() == b"new"
    assert not (tmp_path / "step-30.json").exists()
    evaluation = {"step": 30, "passed": 0, "total": 2}
    monkeypatch.setattr(
        worker.subprocess, "check_output", lambda *a, **kw: json.dumps(evaluation)
    )

    # Simulate abrupt termination between publishing the model and publishing its report.
    report_path = tmp_path / "step-30.json"
    real_replace = os.replace

    def interrupt(source, target):
        if target == report_path:
            raise InterruptedError
        real_replace(source, target)

    monkeypatch.setattr(worker.os, "replace", interrupt)
    with pytest.raises(InterruptedError):
        worker.cycle(1)
    assert latest.read_bytes() == b"new"
    monkeypatch.setattr(worker.os, "replace", real_replace)
    worker.cycle(1)
    assert json.loads(report_path.read_text())["eval"] == evaluation
    assert not (candidate / "evaluated.json").exists()
