import json
from pathlib import Path

from meta_screening.io_utils import retry_transient_io
from meta_screening.pipeline_timing import PipelineTimer


def test_retry_transient_io_retries_timeout(monkeypatch):
    calls = []

    def operation():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError(60, "Operation timed out")
        return "ok"

    monkeypatch.setattr("meta_screening.io_utils.time.sleep", lambda _: None)
    assert retry_transient_io(
        operation, description="test", attempts=3, base_delay_seconds=0
    ) == "ok"
    assert len(calls) == 3


def test_pipeline_timer_records_stage_and_completion(tmp_path: Path):
    path = tmp_path / "pipeline_timing.json"
    timer = PipelineTimer(path, mode="build")
    assert timer.run("builder", lambda: 0) == 0
    assert timer.finish(0) == 0

    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["completed"] is True
    assert report["active_elapsed_seconds"] >= 0
    assert report["wall_clock_elapsed_seconds"] >= 0
    assert report["attempts"][0]["mode"] == "build"
    assert report["attempts"][0]["stages"][0]["stage"] == "builder"
    assert report["attempts"][0]["stages"][0]["status"] == "completed"


def test_pipeline_timer_preserves_attempts_across_resume(tmp_path: Path):
    path = tmp_path / "pipeline_timing.json"
    first = PipelineTimer(path, mode="build")
    first.run("builder", lambda: 2)
    first.finish(2)

    resumed = PipelineTimer(path, mode="resume")
    resumed.skip("builder", "already complete")
    resumed.finish(0)

    report = json.loads(path.read_text(encoding="utf-8"))
    assert len(report["attempts"]) == 2
    assert report["attempts"][0]["status"] == "failed"
    assert report["attempts"][1]["status"] == "completed"
    assert report["attempts"][1]["stages"][0]["status"] == "skipped"
