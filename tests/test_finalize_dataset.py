from pathlib import Path
from types import SimpleNamespace
import sys

import pandas as pd
from pandas.errors import ParserError

from meta_screening import finalize_dataset
from meta_screening import text_fields


def test_read_csv_retries_transient_timeout_with_same_parser(tmp_path, monkeypatch):
    path = tmp_path / "large.csv"
    path.write_text("a\n1\n", encoding="utf-8")
    expected = pd.DataFrame({"a": ["1"]})
    calls = []

    def fake_read_csv(*args, **kwargs):
        calls.append(kwargs["engine"])
        if len(calls) == 1:
            raise TimeoutError(60, "Operation timed out")
        return expected

    monkeypatch.setattr(finalize_dataset.pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(finalize_dataset.time, "sleep", lambda _: None)

    result = finalize_dataset.read_csv(path, io_retries=2, retry_delay=0)
    assert result is expected
    assert calls == ["c", "c"]


def test_read_csv_only_uses_python_parser_for_parser_error(tmp_path, monkeypatch):
    path = tmp_path / "large.csv"
    path.write_text("a\n1\n", encoding="utf-8")
    expected = pd.DataFrame({"a": ["1"]})
    calls = []

    def fake_read_csv(*args, **kwargs):
        calls.append(kwargs["engine"])
        if kwargs["engine"] == "c":
            raise ParserError("format problem")
        return expected

    monkeypatch.setattr(finalize_dataset.pd, "read_csv", fake_read_csv)

    result = finalize_dataset.read_csv(path)
    assert result is expected
    assert calls == ["c", "python"]


def test_finalize_skip_complete_leaves_existing_file_untouched(tmp_path: Path):
    path = tmp_path / "split.csv"
    token_cols = ["title"]
    columns = [
        "title",
        "title_abstract",
        "title_abstract_no_tables",
        "full_text",
        "full_text_no_tables",
        "title_abstract_chars",
        "title_abstract_no_tables_chars",
        "full_text_chars",
        "full_text_no_tables_chars",
        "title_llama3_tokens",
    ]
    pd.DataFrame([["value"] * len(columns)], columns=columns).to_csv(path, index=False)
    before = path.read_bytes()

    report = finalize_dataset.finalize_file(
        path=path,
        tokenizer="unused",
        batch_size=1,
        token_cols=token_cols,
        overwrite=True,
        suffix="_finalized",
        skip_complete=True,
    )

    assert report["skipped"] is True
    assert report["reason"] == "already_finalized"
    assert path.read_bytes() == before


def test_tokenizer_prefers_cached_snapshot(monkeypatch):
    calls = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))
            return "tokenizer"

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=FakeAutoTokenizer),
    )

    assert text_fields.load_llama3_tokenizer("model") == "tokenizer"
    assert calls[0][1]["local_files_only"] is True
