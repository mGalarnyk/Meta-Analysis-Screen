"""Per-target-meta-analysis progress checkpoint for resumable builds.

Tracks only terminal outcomes -- a target meta-analysis (identified by its
PubMed ID, which is globally unique across topics because the build loop
already dedupes on it) is either "committed" (rows written to the raw CSV),
"skipped:<reason>" (rejected before any LLM/fetch work, e.g. the topic
title gate), or "dropped:<reason>" (rejected partway through, e.g. too few
usable references). Anything without a terminal record is fair game to
(re)process on the next run -- including a resumed run after a crash, in
which case the LLM cache (see llm_cache.py) ensures any Ollama calls that
already happened are replayed rather than re-asked.

Storage is a flat append-only JSONL file: one line per status change,
written and flushed immediately. Last write per PMID wins on load, and a
truncated final line (from a hard crash mid-write) is skipped rather than
failing the whole load.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional


def _is_terminal_status(status: str) -> bool:
    return status == "committed" or status.startswith("skipped:") or status.startswith("dropped:")


class ProgressLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._state: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._state[str(record["target_pmid"])] = record

    def get(self, target_pmid: str) -> Optional[dict]:
        return self._state.get(str(target_pmid))

    def status(self, target_pmid: str) -> Optional[str]:
        record = self.get(target_pmid)
        return record["status"] if record else None

    def is_terminal(self, target_pmid: str) -> bool:
        status = self.status(target_pmid)
        return status is not None and _is_terminal_status(status)

    def mark(self, target_pmid: str, status: str, **extra) -> None:
        record = {"target_pmid": str(target_pmid), "status": status, **extra}
        self._state[str(target_pmid)] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def seen_target_pmids(self) -> set[str]:
        return set(self._state.keys())

    def committed_records(self):
        return [dict(record) for record in self._state.values() if record.get("status") == "committed"]

    def next_meta_id(self) -> int:
        committed_ids = [
            record["meta_id"]
            for record in self._state.values()
            if "meta_id" in record
        ]
        return (max(committed_ids) + 1) if committed_ids else 1
