"""Tests for canonical Parquet and CSV-only preview artifacts."""
from __future__ import annotations

import csv
from pathlib import Path

import pyarrow.parquet as pq

from meta_screening import release_artifacts as module
from meta_screening.excel_exports import RELEASE_COLUMNS


def _write_release_csv(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RELEASE_COLUMNS)
        writer.writeheader()
        first = {column: f"value-{column}" for column in RELEASE_COLUMNS}
        first.update(
            {
                "pmid": "000123",
                "pub_date": "2024-01-02",
                "abstract": "line one\nline two " + ("long text " * 100),
                "full_text": "full text " * 100,
                "authors": "Consortium Member; " * 2_000,
                "title_llama3_tokens": "17",
                "doi": "",
            }
        )
        second = {column: "" for column in RELEASE_COLUMNS}
        second.update({"topic_id": "topic", "pmid": "456", "label": "0"})
        writer.writerow(first)
        writer.writerow(second)


def test_parquet_round_trip_and_preview_contract(tmp_path: Path):
    source = tmp_path / "train_clean.csv"
    parquet = tmp_path / "train_clean.parquet"
    preview = tmp_path / "train_clean_excel_preview.csv"
    _write_release_csv(source)

    export = module.csv_to_canonical_parquet(source, parquet, batch_rows=1)
    assert export["validation"]["passed"] is True
    assert export["validation"]["null_position_mismatches"] == 0
    assert export["columns"] == 74

    arrow_schema = pq.ParquetFile(parquet).schema_arrow
    assert pq.read_table(parquet, columns=["abstract"])["abstract"][0].as_py().startswith("line one\nline two")
    assert arrow_schema.names == RELEASE_COLUMNS
    assert all(str(field.type) == "string" and field.nullable for field in arrow_schema)

    review = module.parquet_to_excel_preview(parquet, preview)
    assert review["validation"]["passed"] is True
    assert review["validation"]["null_position_mismatches"] == 0
    assert review["validation"]["mismatch_counts"] == {}

    with preview.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["pmid"] == "000123"
    assert rows[0]["pub_date"] == "2024-01-02"
    assert rows[0]["title_llama3_tokens"] == "17"
    assert rows[0]["doi"] == ""
    assert "EXCEL PREVIEW ONLY" in rows[0]["abstract"]
    assert "EXCEL PREVIEW ONLY" in rows[0]["authors"]
    assert review["preview_shortened_cells"]["authors"] == 1
    assert pq.read_table(parquet, columns=["authors"])["authors"][0].as_py() == (
        "Consortium Member; " * 2_000
    )
    assert rows[1]["doi"] == ""


def test_legacy_flat_csv_migrates_to_clean_parquet_name(tmp_path: Path):
    source = tmp_path / "test_clean_flat.csv"
    _write_release_csv(source)
    assert module._parquet_output_path(source).name == "test_clean.parquet"


def test_single_split_report_does_not_replace_combined_report(tmp_path: Path):
    source = tmp_path / "validation_clean.parquet"
    assert (
        module._single_split_report_path(source, "parquet_preview_report").name
        == "validation_parquet_preview_report.json"
    )
