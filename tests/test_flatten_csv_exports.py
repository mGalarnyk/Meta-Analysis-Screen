"""Regression tests for Excel-friendly flattened dataset exports."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

def load_flatten_module():
    from meta_screening import excel_exports

    return excel_exports


def test_release_schema_is_the_exact_74_column_contract():
    module = load_flatten_module()
    assert len(module.RELEASE_COLUMNS) == 74
    assert len(set(module.RELEASE_COLUMNS)) == 74
    assert module.RELEASE_COLUMNS[0] == "topic_id"
    assert module.RELEASE_COLUMNS[-1] == "benchmark_usable_strict"


def test_flatten_csv_is_safe_for_excel_direct_open(tmp_path: Path):
    module = load_flatten_module()
    source = tmp_path / "sample.csv"
    output = tmp_path / "sample_flat.csv"

    pd.DataFrame(
        [
            {
                "title": "Effect of β-blockers, dose ±10%",
                "abstract": 'First line\nSecond line with "quotes"',
                "topic_query": "cardiology\r\nAND prevention",
                "label": "1",
            },
            {
                "title": "José's study",
                "abstract": "Contains a stray control:\x00done",
                "topic_query": "heart failure",
                "label": "0",
            },
        ]
    ).to_csv(source, index=False)

    report = module.flatten_csv(source, output)
    payload = output.read_bytes()

    assert payload.startswith(b"\xef\xbb\xbf")
    assert b"\n" not in payload.replace(b"\r\n", b"")
    assert payload.count(b"\r\n") == 3  # header + two records
    assert report["excel_direct_open_compatible"] is True
    assert report["changed_columns"] == ["abstract", "topic_query"]
    assert report["validation"]["passed"] is True

    with output.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert rows[0]["title"] == "Effect of β-blockers, dose ±10%"
    assert "\n" not in rows[0]["abstract"]
    assert "\r" not in rows[0]["topic_query"]
    assert "\x00" not in rows[1]["abstract"]


def test_flatten_text_normalizes_unicode_and_whitespace():
    module = load_flatten_module()

    assert module.flatten_text("Cafe\u0301\r\n\ttrial") == "Café \\n trial"


def test_existing_flat_csv_can_be_rewritten_streaming(tmp_path: Path):
    module = load_flatten_module()
    source = tmp_path / "train_clean_flat.csv"
    output = tmp_path / "train_clean_excel_preview.csv"
    source.write_text(
        'title,abstract,label\n"Dose, response","line one \\n line two",1\n',
        encoding="utf-8",
    )

    report = module.rewrite_existing_csv_for_excel(source, output)

    assert report["streamed"] is True
    assert report["rows"] == 1
    assert report["input_columns"] == 3
    assert report["output_columns"] == 3
    assert report["profile"] == "all_columns"
    assert report["changed_columns"] == []
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")

    with output.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {"title": "Dose, response", "abstract": "line one \\n line two", "label": "1"}
    ]


def test_benchmark_excel_review_keeps_all_columns_and_shortens_only_its_copy(tmp_path: Path):
    module = load_flatten_module()
    source = tmp_path / "validation_clean_flat.csv"
    output = tmp_path / "validation_clean_excel_preview.csv"
    long_text = "method result " * 4_000

    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "topic_id",
                "pmid",
                "label",
                "title",
                "title_abstract",
                "methods",
                "full_text",
                "full_text_no_tables",
                "full_text_chars",
                "benchmark_usable_strict",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "topic_id": "cardio",
                "pmid": "123",
                "label": "1",
                "title": "Trial",
                "title_abstract": "Trial abstract",
                "methods": long_text,
                "full_text": long_text,
                "full_text_no_tables": long_text,
                "full_text_chars": str(len(long_text)),
                "benchmark_usable_strict": "True",
            }
        )

    report = module.rewrite_existing_csv_for_excel(source, output)

    assert report["profile"] == "all_columns_text_preview"
    assert report["input_columns"] == 10
    assert report["output_columns"] == 10
    assert report["headers_identical_to_source"] is True
    assert report["excluded_columns"] == []
    assert report["source_size_unchanged"] is True
    assert report["truncated_cells"] == {}
    assert report["max_output_cell_chars"] <= module.EXCEL_CELL_CHAR_LIMIT

    with output.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["title_abstract"] == "Trial abstract"
    assert len(row["methods"]) == module.EXCEL_TEXT_PREVIEW_CHARS
    assert "EXCEL PREVIEW ONLY" in row["methods"]
    assert len(row["full_text"]) == module.EXCEL_TEXT_PREVIEW_CHARS
    assert len(row["full_text_no_tables"]) == module.EXCEL_TEXT_PREVIEW_CHARS

    with source.open(encoding="utf-8", newline="") as handle:
        source_row = next(csv.DictReader(handle))
    assert source_row["methods"] == long_text
    assert source_row["full_text"] == long_text

    validation = module.validate_excel_preview(source, output)
    assert validation["passed"] is True
    assert validation["blank_position_mismatches"] == 0
    assert validation["scalar_cells_compared"] == 6
    assert validation["mismatch_counts"] == {}


def test_flatten_preserves_all_unaffected_scalar_cells_and_blanks(tmp_path: Path):
    module = load_flatten_module()
    source = tmp_path / "validation_clean.csv"
    output = tmp_path / "validation_clean_flat.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["pmid", "pub_date", "full_text", "full_text_chars", "title_llama3_tokens", "doi"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "pmid": "000123",
                "pub_date": "2024-01-02",
                "full_text": "line one\nline two",
                "full_text_chars": "17",
                "title_llama3_tokens": "9",
                "doi": "",
            }
        )

    report = module.flatten_csv(source, output)
    validation = module.validate_flat_export(source, output)

    assert report["changed_columns"] == ["full_text"]
    assert validation["passed"] is True
    assert validation["blank_position_mismatches"] == 0
    with output.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["pmid"] == "000123"
    assert row["pub_date"] == "2024-01-02"
    assert row["full_text_chars"] == "17"
    assert row["title_llama3_tokens"] == "9"
    assert row["doi"] == ""


def test_manual_review_is_exactly_100_rows_and_deterministic(tmp_path: Path):
    module = load_flatten_module()
    header = ["topic_id", "pmid", "label", "title_abstract", "full_text"]
    for split in ["train", "validation", "test"]:
        path = tmp_path / f"{split}_clean_excel_preview.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
            writer.writerow(header)
            for index in range(50):
                writer.writerow(["topic", f"{split}-{index}", str(index % 2), "abstract", "text"])

    first = tmp_path / "manual_debug_100_rows.csv"
    second = tmp_path / "manual_debug_100_rows_copy.csv"
    first_report = module.create_manual_review(tmp_path, first)
    second_report = module.create_manual_review(tmp_path, second)

    assert first_report["rows"] == 100
    assert first_report["rows_by_split"] == {"train": 34, "validation": 33, "test": 33}
    assert first_report["seed"] == 42
    assert first.read_bytes() == second.read_bytes()
    with first.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 100
    assert rows[0].keys() == {"debug_split", *header}
