"""TDD for ProgressLedger: tracks which target meta-analyses have already
reached a terminal outcome, so a resumed build never reprocesses them (which
would duplicate rows and burn LLM calls a second time)."""
from __future__ import annotations

from meta_screening.progress_ledger import ProgressLedger


def test_unmarked_pmid_has_no_status(tmp_path):
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    assert ledger.status("38243824") is None
    assert ledger.is_terminal("38243824") is False


def test_mark_and_status(tmp_path):
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    ledger.mark("38243824", "committed", meta_id=7, rows=153)
    record = ledger.get("38243824")
    assert record["status"] == "committed"
    assert record["meta_id"] == 7
    assert record["rows"] == 153


def test_committed_is_terminal(tmp_path):
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    ledger.mark("1", "committed", meta_id=1, rows=10)
    assert ledger.is_terminal("1") is True


def test_skipped_and_dropped_are_terminal(tmp_path):
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    ledger.mark("1", "skipped:topic_gate")
    ledger.mark("2", "dropped:insufficient_refs")
    assert ledger.is_terminal("1") is True
    assert ledger.is_terminal("2") is True


def test_persists_across_instances(tmp_path):
    path = tmp_path / "progress.jsonl"
    ledger1 = ProgressLedger(path)
    ledger1.mark("1", "committed", meta_id=1, rows=5)

    # Simulate a process restart: brand new instance, same file.
    ledger2 = ProgressLedger(path)
    assert ledger2.is_terminal("1") is True
    assert ledger2.get("1")["meta_id"] == 1


def test_ignores_corrupted_trailing_line(tmp_path):
    path = tmp_path / "progress.jsonl"
    ledger1 = ProgressLedger(path)
    ledger1.mark("1", "committed", meta_id=1, rows=5)

    with open(path, "a", encoding="utf-8") as f:
        f.write('{"target_pmid": "2", "status": "comm')  # truncated

    ledger2 = ProgressLedger(path)
    assert ledger2.is_terminal("1") is True
    assert ledger2.is_terminal("2") is False


def test_last_write_wins_for_same_pmid(tmp_path):
    path = tmp_path / "progress.jsonl"
    ledger = ProgressLedger(path)
    ledger.mark("1", "dropped:insufficient_nonrefs")
    ledger.mark("1", "committed", meta_id=3, rows=20)

    reloaded = ProgressLedger(path)
    assert reloaded.get("1")["status"] == "committed"
    assert reloaded.get("1")["meta_id"] == 3


def test_seen_target_pmids(tmp_path):
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    ledger.mark("1", "committed", meta_id=1, rows=5)
    ledger.mark("2", "skipped:topic_gate")
    assert ledger.seen_target_pmids() == {"1", "2"}


def test_next_meta_id_starts_at_one_when_empty(tmp_path):
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    assert ledger.next_meta_id() == 1


def test_next_meta_id_continues_from_max_committed(tmp_path):
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    ledger.mark("1", "committed", meta_id=5, rows=10)
    ledger.mark("2", "committed", meta_id=3, rows=8)
    ledger.mark("3", "skipped:topic_gate")  # no meta_id
    assert ledger.next_meta_id() == 6
