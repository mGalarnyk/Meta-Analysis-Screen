import csv
import json
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from meta_screening.cli import main
from meta_screening.screening_evidence import candidate_source_columns
from meta_screening import screen_openai_compat as screening


def _write_splits(root):
    root.mkdir()
    for i, split in enumerate(("train", "validation", "test")):
        rows = [
            {
                "meta_id": str(4 * i + group),
                "pmid": str(100 * i + 2 * group + label + 1),
                "target_meta_pmid": str(200 + 4 * i + group),
                "topic_id": "cardio_oncology" if group == 0 else "pharmacology",
                "target_meta_pub_date": "2025-05-01",
                "research_question": "Does the therapy affect the outcome?",
                "target_meta_title": "A systematic review",
                "label": str(label),
                "methods": "Source methods" if group == 0 or label == 0 else "### Methods",
                "title": "Candidate title",
                "abstract": "Candidate abstract",
                "title_abstract": "Candidate title and abstract",
                "full_text": "Candidate full text",
                "doi": None,
            }
            for group in range(2)
            for label in (0, 1)
        ]
        pq.write_table(pa.Table.from_pylist(rows), root / f"{split}_clean.parquet")


def test_common_cohort_preserves_rows_and_reports_attrition(tmp_path):
    source = tmp_path / "source"
    _write_splits(source)
    out = tmp_path / "cohort"
    args = [
        "prepare-inference", "--split-dir", str(source), "--output-dir", str(out),
        "--condition", "methods", "--condition", "title_abstract", "--condition", "full_text",
    ]
    original_bytes = (source / "test_clean.parquet").read_bytes()
    assert main(args) == 0
    rows = pq.read_table(out / "test.parquet").to_pylist()
    assert [row["label"] for row in rows] == ["0", "1"]
    assert all(value is not None for row in rows for value in row.values())
    assert "doi" not in rows[0]
    report = json.loads((out / "inference_cohort.json").read_text())
    test = report["splits"]["test"]
    assert test["original"]["by_label"] == {"0": 2, "1": 2}
    assert test["retained"]["by_topic"]["cardio_oncology"]["reviews"] == 1
    assert test["dropped"]["by_label"] == {"0": 1, "1": 1}
    assert test["drop_reasons"] == {"missing_text": 1, "single_label_review": 1}
    assert (source / "test_clean.parquet").read_bytes() == original_bytes
    assert main(args) != 0
    repeat = tmp_path / "repeat"
    assert main([*args[:4], str(repeat), *args[5:]]) == 0
    assert (repeat / "test.parquet").read_bytes() == (out / "test.parquet").read_bytes()


def test_explicit_topic_coverage_failure_retains_diagnostic_report(tmp_path):
    source = tmp_path / "source"
    _write_splits(source)
    out = tmp_path / "cohort"
    assert main([
        "prepare-inference", "--split-dir", str(source), "--output-dir", str(out),
        "--condition", "methods", "--require-topic", "pharmacology",
    ]) != 0
    report = json.loads((out / "inference_cohort.json").read_text())
    assert report["coverage_passed"] is False
    assert "pharmacology" in report["splits"]["test"]["insufficient_topics"]


@pytest.mark.parametrize("condition", ["label", "pmid", "target_meta_pmid", "search_query"])
def test_prompt_sources_reject_non_text_columns(condition):
    with pytest.raises(ValueError, match="Unknown screening condition"):
        candidate_source_columns(condition)


@pytest.mark.parametrize("payload", ["[]", "true", "null", '{"label": true}', '{"label": 1.0}'])
def test_invalid_screening_response_is_recorded_as_error(payload):
    label, ok, reason = screening.parse_label(payload)
    assert label is None and not ok and reason


def test_screening_rehearsal_preserves_labels_and_reports_backend_failure(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _write_splits(source)
    cohort = tmp_path / "cohort"
    assert main([
        "prepare-inference", "--split-dir", str(source), "--output-dir", str(cohort),
        "--condition", "methods",
    ]) == 0

    class LocalTokenizer:
        def encode(self, text, **kwargs):
            return list(text.encode())

        def decode(self, tokens, **kwargs):
            return bytes(tokens).decode(errors="ignore")

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: LocalTokenizer()),
    ))
    responses = iter(['{"label": 0}', 'null'])

    def backend(**kwargs):
        prompt = kwargs["prompt"]
        assert "Source methods" in prompt
        assert "Candidate full text" not in prompt
        assert "Candidate title and abstract" not in prompt
        return next(responses), "", None, None, None

    monkeypatch.setattr(screening, "call_openai_compat", backend)
    out = tmp_path / "predictions.csv"
    monkeypatch.setattr(sys, "argv", [
        "screen_openai_compat", "--split-csv", str(cohort / "test.parquet"),
        "--split-name", "test", "--candidate-text-col", "methods",
        "--model", "local-fixture", "--api-base", "http://127.0.0.1:8000/v1", "--out", str(out),
    ])
    assert screening.main() == 1
    with out.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["gold_label"] for row in rows] == ["0", "1"]
    assert [row["predicted_label"] for row in rows] == ["0", ""]
    assert rows[1]["error"] == "expected a JSON object"
