"""Resume-aware wall-clock and per-stage timing for dataset builds."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PipelineTimer:
    def __init__(self, path: Path, mode: str):
        self.path = path
        if path.exists():
            try:
                self.report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.report = {}
        else:
            self.report = {}

        now = _utc_now()
        self.report.setdefault("first_started_at_utc", now)
        self.report.setdefault("attempts", [])
        for previous in self.report["attempts"]:
            if previous.get("status") == "running":
                previous["status"] = "interrupted_before_resume"
                previous["active_elapsed_seconds"] = None

        self.attempt = {
            "mode": mode,
            "started_at_utc": now,
            "status": "running",
            "stages": [],
        }
        self.report["attempts"].append(self.attempt)
        self._attempt_started = time.perf_counter()
        self._finished = False
        self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.report["last_updated_at_utc"] = _utc_now()
        first = datetime.fromisoformat(self.report["first_started_at_utc"])
        self.report["wall_clock_elapsed_seconds"] = round(
            (datetime.now(timezone.utc) - first).total_seconds(), 3
        )
        completed_attempts = [
            attempt.get("active_elapsed_seconds")
            for attempt in self.report["attempts"]
            if isinstance(attempt.get("active_elapsed_seconds"), (int, float))
        ]
        self.report["active_elapsed_seconds"] = round(sum(completed_attempts), 3)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(
            json.dumps(self.report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def skip(self, stage: str, reason: str) -> None:
        now = _utc_now()
        self.attempt["stages"].append(
            {
                "stage": stage,
                "status": "skipped",
                "reason": reason,
                "started_at_utc": now,
                "finished_at_utc": now,
                "elapsed_seconds": 0.0,
            }
        )
        self._write()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.finish(0 if exc_type is None else 130 if isinstance(exc, KeyboardInterrupt) else 1)

    @contextmanager
    def measure(self, stage: str):
        record = {
            "stage": stage,
            "status": "running",
            "started_at_utc": _utc_now(),
        }
        self.attempt["stages"].append(record)
        self._write()
        started = time.perf_counter()
        try:
            yield record
        except BaseException:
            record["status"] = "exception"
            raise
        finally:
            if record["status"] == "running":
                record["status"] = "completed"
            record.update(
                finished_at_utc=_utc_now(),
                elapsed_seconds=round(time.perf_counter() - started, 3),
            )
            self._write()

    def run(self, stage: str, call: Callable[[], int]) -> int:
        try:
            with self.measure(stage) as record:
                rc = int(call())
                record.update(status="completed" if rc == 0 else "failed", exit_code=rc)
        except BaseException:
            self.finish(1)
            raise
        return rc

    def finish(self, exit_code: int) -> int:
        if self._finished:
            return int(exit_code)
        now = _utc_now()
        self.attempt.update(
            status="completed" if exit_code == 0 else "failed",
            exit_code=int(exit_code),
            finished_at_utc=now,
            active_elapsed_seconds=round(time.perf_counter() - self._attempt_started, 3),
        )
        self.report["completed"] = exit_code == 0
        self.report["completed_at_utc"] = now if exit_code == 0 else None
        self._finished = True
        self._write()
        return int(exit_code)
