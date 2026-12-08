"""Build canonical Parquet releases and CSV-only Excel review artifacts."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.parquet as pq

from .excel_exports import (
    EXCEL_CELL_CHAR_LIMIT,
    EXCEL_PREVIEW_TEXT_COLS,
    EXCEL_TEXT_PREVIEW_CHARS,
    RELEASE_COLUMNS,
    _needs_flattening,
    create_manual_review,
    flatten_text,
    raise_csv_field_limit,
    shorten_text_for_excel_preview,
)
from .io_utils import retry_transient_io


PARQUET_BATCH_ROWS = 256
PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 6
RELEASE_SCHEMA = pa.schema(
    [pa.field(column, pa.string(), nullable=True) for column in RELEASE_COLUMNS]
)


def _canonical_value(value: str) -> str | None:
    """Map CSV cells into the canonical logical representation.

    Empty CSV cells become Arrow nulls. All non-empty values remain strings;
    actual line breaks and paragraph boundaries remain byte-for-byte intact.
    Spreadsheet-only transformations belong in the derived preview export.
    """
    if value == "":
        return None
    return value


def _write_parquet_batch(
    writer: pq.ParquetWriter,
    columns: list[list[str | None]],
) -> None:
    table = pa.Table.from_arrays(
        [pa.array(values, type=pa.string()) for values in columns],
        schema=RELEASE_SCHEMA,
    )
    writer.write_table(table, row_group_size=len(table))


def iter_parquet_rows(path: Path) -> Iterator[list[str | None]]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=PARQUET_BATCH_ROWS):
        columns = [column.to_pylist() for column in batch.columns]
        for row_index in range(batch.num_rows):
            yield [columns[column_index][row_index] for column_index in range(batch.num_columns)]


def validate_csv_to_parquet(source_path: Path, parquet_path: Path) -> dict:
    """Validate canonical logical values and null positions cell by cell."""
    raise_csv_field_limit()
    parquet_file = pq.ParquetFile(parquet_path)
    parquet_header = parquet_file.schema_arrow.names
    parquet_types_all_string = all(
        pa.types.is_string(field.type) and field.nullable
        for field in parquet_file.schema_arrow
    )
    mismatch_counts: dict[str, int] = {}
    mismatch_examples: list[dict] = []
    null_position_mismatches = 0
    rows = 0
    cells_compared = 0

    with source_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        source_header = next(reader)
        for record_number, pair in enumerate(
            itertools.zip_longest(reader, iter_parquet_rows(parquet_path)), start=2
        ):
            source_row, parquet_row = pair
            if source_row is None or parquet_row is None:
                mismatch_examples.append(
                    {"row": record_number, "column": "<row>", "reason": "row count differs"}
                )
                break
            rows += 1
            if len(source_row) != len(source_header) or len(parquet_row) != len(parquet_header):
                mismatch_examples.append(
                    {"row": record_number, "column": "<row>", "reason": "row width differs"}
                )
                continue
            for index, column in enumerate(source_header):
                expected = _canonical_value(source_row[index])
                actual = parquet_row[index]
                cells_compared += 1
                if (expected is None) != (actual is None):
                    null_position_mismatches += 1
                if actual != expected:
                    mismatch_counts[column] = mismatch_counts.get(column, 0) + 1
                    if len(mismatch_examples) < 20:
                        mismatch_examples.append(
                            {"row": record_number, "column": column, "reason": "value differs"}
                        )

    headers_identical = source_header == parquet_header
    passed = (
        headers_identical
        and parquet_header == RELEASE_COLUMNS
        and parquet_types_all_string
        and not mismatch_counts
        and not mismatch_examples
        and null_position_mismatches == 0
    )
    return {
        "passed": passed,
        "source_csv": str(source_path),
        "parquet": str(parquet_path),
        "rows": rows,
        "columns": len(parquet_header),
        "cells_compared": cells_compared,
        "headers_identical": headers_identical,
        "release_schema_matches": parquet_header == RELEASE_COLUMNS,
        "all_columns_nullable_string": parquet_types_all_string,
        "null_position_mismatches": null_position_mismatches,
        "mismatch_counts": mismatch_counts,
        "mismatch_examples": mismatch_examples,
    }


def csv_to_canonical_parquet(
    source_path: Path,
    output_path: Path,
    *,
    batch_rows: int = PARQUET_BATCH_ROWS,
) -> dict:
    """Stream a finalized clean/flat CSV into canonical all-string Parquet."""
    raise_csv_field_limit()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    rows = 0
    null_cells = 0
    transformed_columns: set[str] = set()

    with source_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV is empty: {source_path}") from exc
        if header != RELEASE_COLUMNS:
            raise ValueError(
                f"Canonical Parquet requires the exact 74-column release schema: {source_path}"
            )

        columns: list[list[str | None]] = [[] for _ in header]
        writer = pq.ParquetWriter(
            temporary_path,
            RELEASE_SCHEMA,
            compression=PARQUET_COMPRESSION,
            compression_level=PARQUET_COMPRESSION_LEVEL,
            use_dictionary=False,
            write_statistics=True,
        )
        try:
            for record_number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise ValueError(
                        f"Malformed record {record_number} in {source_path}: "
                        f"expected {len(header)} columns, found {len(row)}"
                    )
                for index, value in enumerate(row):
                    canonical = _canonical_value(value)
                    if canonical is None:
                        null_cells += 1
                    elif canonical != value:
                        transformed_columns.add(header[index])
                    columns[index].append(canonical)
                rows += 1
                if len(columns[0]) >= batch_rows:
                    _write_parquet_batch(writer, columns)
                    columns = [[] for _ in header]
            if columns[0]:
                _write_parquet_batch(writer, columns)
        finally:
            writer.close()
    temporary_path.replace(output_path)

    validation = validate_csv_to_parquet(source_path, output_path)
    if not validation["passed"]:
        raise ValueError(f"Canonical Parquet validation failed: {validation}")
    return {
        "input": str(source_path),
        "output": str(output_path),
        "rows": rows,
        "columns": len(header),
        "schema": "74 nullable string columns",
        "empty_csv_cells_stored_as_null": True,
        "null_cells": null_cells,
        "transformed_text_columns": sorted(transformed_columns),
        "compression": PARQUET_COMPRESSION,
        "compression_level": PARQUET_COMPRESSION_LEVEL,
        "source_bytes": source_path.stat().st_size,
        "output_bytes": output_path.stat().st_size,
        "validation": validation,
    }


def validate_parquet_preview(source_path: Path, preview_path: Path) -> dict:
    """Validate Parquet -> preview CSV, accepting shortening only in text."""
    raise_csv_field_limit()
    parquet_file = pq.ParquetFile(source_path)
    source_header = parquet_file.schema_arrow.names
    mismatch_counts: dict[str, int] = {}
    mismatch_examples: list[dict] = []
    null_position_mismatches = 0
    scalar_cells_compared = 0
    text_cells_compared = 0
    source_not_flat_cells = 0
    rows = 0

    with preview_path.open("r", encoding="utf-8-sig", newline="") as preview:
        reader = csv.reader(preview)
        preview_header = next(reader)
        for record_number, pair in enumerate(
            itertools.zip_longest(iter_parquet_rows(source_path), reader), start=2
        ):
            source_row, preview_row = pair
            if source_row is None or preview_row is None:
                mismatch_examples.append(
                    {"row": record_number, "column": "<row>", "reason": "row count differs"}
                )
                break
            rows += 1
            if len(preview_row) != len(preview_header):
                mismatch_examples.append(
                    {"row": record_number, "column": "<row>", "reason": "row width differs"}
                )
                continue
            for index, column in enumerate(source_header):
                source_value = source_row[index]
                preview_value = preview_row[index]
                if source_value is None:
                    expected = ""
                else:
                    if _needs_flattening(source_value):
                        source_not_flat_cells += 1
                    expected = flatten_text(source_value) if column in EXCEL_PREVIEW_TEXT_COLS else source_value
                    if column in EXCEL_PREVIEW_TEXT_COLS:
                        expected, _ = shorten_text_for_excel_preview(expected)
                if (source_value is None) != (preview_value == ""):
                    null_position_mismatches += 1
                if column in EXCEL_PREVIEW_TEXT_COLS:
                    text_cells_compared += 1
                else:
                    scalar_cells_compared += 1
                if preview_value != expected:
                    mismatch_counts[column] = mismatch_counts.get(column, 0) + 1
                    if len(mismatch_examples) < 20:
                        mismatch_examples.append(
                            {"row": record_number, "column": column, "reason": "value differs"}
                        )

    headers_identical = source_header == preview_header
    passed = (
        headers_identical
        and source_header == RELEASE_COLUMNS
        and not mismatch_counts
        and not mismatch_examples
        and null_position_mismatches == 0
    )
    return {
        "passed": passed,
        "source_parquet": str(source_path),
        "preview_csv": str(preview_path),
        "rows": rows,
        "columns": len(source_header),
        "headers_identical": headers_identical,
        "release_schema_matches": source_header == RELEASE_COLUMNS,
        "scalar_cells_compared": scalar_cells_compared,
        "text_cells_compared": text_cells_compared,
        "null_position_mismatches": null_position_mismatches,
        "source_not_flat_cells": source_not_flat_cells,
        "mismatch_counts": mismatch_counts,
        "mismatch_examples": mismatch_examples,
    }


def parquet_to_excel_preview(source_path: Path, output_path: Path) -> dict:
    """Stream a canonical Parquet split into an Excel-safe review CSV."""
    parquet_file = pq.ParquetFile(source_path)
    header = parquet_file.schema_arrow.names
    schema_matches = header == RELEASE_COLUMNS and all(
        pa.types.is_string(field.type) and field.nullable
        for field in parquet_file.schema_arrow
    )
    if not schema_matches:
        raise ValueError(f"Parquet does not match the exact release schema: {source_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_size_before = source_path.stat().st_size
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    rows = 0
    preview_shortened_cells: dict[str, int] = {}
    max_output_cell_chars = 0

    with temporary_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
        writer.writerow(header)
        for record_number, source_row in enumerate(iter_parquet_rows(source_path), start=2):
            output_row: list[str] = []
            for column, source_value in zip(header, source_row):
                value = "" if source_value is None else source_value
                if column in EXCEL_PREVIEW_TEXT_COLS:
                    value = flatten_text(value)
                    value, shortened = shorten_text_for_excel_preview(value)
                    if shortened:
                        preview_shortened_cells[column] = (
                            preview_shortened_cells.get(column, 0) + 1
                        )
                if len(value) > EXCEL_CELL_CHAR_LIMIT:
                    raise ValueError(
                        f"Preview cell exceeds Excel's limit at record {record_number}, column {column}"
                    )
                max_output_cell_chars = max(max_output_cell_chars, len(value))
                output_row.append(value)
            writer.writerow(output_row)
            rows += 1
    temporary_path.replace(output_path)

    validation = validate_parquet_preview(source_path, output_path)
    if not validation["passed"]:
        raise ValueError(f"Parquet preview validation failed: {validation}")
    source_size_after = source_path.stat().st_size
    return {
        "input": str(source_path),
        "output": str(output_path),
        "rows": rows,
        "input_columns": len(header),
        "output_columns": len(header),
        "headers_identical_to_source": True,
        "release_schema_matches": header == RELEASE_COLUMNS,
        "missing_release_columns": [],
        "unexpected_columns": [],
        "excluded_columns": [],
        "profile": "all_columns_text_preview",
        "text_preview_chars": EXCEL_TEXT_PREVIEW_CHARS,
        "preview_shortened_cells": preview_shortened_cells,
        "max_output_cell_chars": max_output_cell_chars,
        "truncated_cells": {},
        "source_size_before": source_size_before,
        "source_size_after": source_size_after,
        "source_size_unchanged": source_size_before == source_size_after,
        "encoding": "utf-8-sig",
        "line_terminator": "CRLF",
        "quoting": "all_fields",
        "validation": validation,
    }


def _preview_output_path(source: Path) -> Path:
    return source.with_name(source.stem + "_excel_preview.csv")


def _parquet_output_path(source: Path) -> Path:
    stem = source.stem.removesuffix("_flat")
    return source.with_name(stem + ".parquet")


def _single_split_report_path(source: Path, report_name: str) -> Path:
    """Keep a one-split maintenance run from replacing a combined report."""
    split = source.stem.split("_clean", 1)[0]
    return source.parent / f"{split}_{report_name}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create canonical Parquet releases and CSV-only Excel previews."
    )
    parser.add_argument("--from-clean-dir", type=Path)
    parser.add_argument("--input-csv", type=Path, action="append", default=[])
    parser.add_argument("--preview-input", type=Path, action="append", default=[])
    parser.add_argument("--validate-preview", nargs=2, action="append", default=[])
    parser.add_argument("--manual-review-out", type=Path)
    parser.add_argument("--manual-review-seed", type=int, default=42)
    parser.add_argument("--allow-small-review-splits", action="store_true")
    parser.add_argument("--out-report", type=Path)
    args = parser.parse_args(argv)

    report: list[dict] = []
    if args.from_clean_dir:
        for split in ["train", "validation", "test"]:
            source = args.from_clean_dir / f"{split}_clean.csv"
            item = retry_transient_io(
                lambda source=source, split=split: csv_to_canonical_parquet(
                    source, args.from_clean_dir / f"{split}_clean.parquet"
                ),
                description=f"export and validate {source}",
            )
            report.append(item)
            print(json.dumps(item, indent=2), flush=True)
        report_path = args.out_report or args.from_clean_dir / "parquet_export_report.json"
    elif args.input_csv:
        for source in args.input_csv:
            item = retry_transient_io(
                lambda source=source: csv_to_canonical_parquet(
                    source, _parquet_output_path(source)
                ),
                description=f"export and validate {source}",
            )
            report.append(item)
            print(json.dumps(item, indent=2), flush=True)
        report_path = args.out_report or (
            _single_split_report_path(args.input_csv[0], "parquet_export_report")
            if len(args.input_csv) == 1
            else args.input_csv[0].parent / "parquet_export_report.json"
        )
    elif args.preview_input:
        for source in args.preview_input:
            item = retry_transient_io(
                lambda source=source: parquet_to_excel_preview(
                    source, _preview_output_path(source)
                ),
                description=f"create and validate preview for {source}",
            )
            report.append(item)
            print(json.dumps(item, indent=2), flush=True)
        if args.manual_review_out:
            manual = retry_transient_io(
                lambda: create_manual_review(
                    args.preview_input[0].parent,
                    args.manual_review_out,
                    seed=args.manual_review_seed,
                    allow_small_splits=args.allow_small_review_splits,
                ),
                description="create deterministic manual-review sample",
            )
            args.manual_review_out.with_suffix(".manifest.json").write_text(
                json.dumps(manual, indent=2, sort_keys=True), encoding="utf-8"
            )
            print(json.dumps(manual, indent=2), flush=True)
        report_path = args.out_report or (
            _single_split_report_path(args.preview_input[0], "parquet_preview_report")
            if len(args.preview_input) == 1
            else args.preview_input[0].parent / "excel_preview_report.json"
        )
    elif args.validate_preview:
        for source, preview in args.validate_preview:
            item = retry_transient_io(
                lambda source=source, preview=preview: validate_parquet_preview(
                    Path(source), Path(preview)
                ),
                description=f"validate preview {preview}",
            )
            report.append(item)
            print(json.dumps(item, indent=2), flush=True)
        first_source = Path(args.validate_preview[0][0])
        report_path = args.out_report or (
            _single_split_report_path(first_source, "parquet_preview_validation_report")
            if len(args.validate_preview) == 1
            else Path(args.validate_preview[0][1]).parent
            / "excel_preview_validation_report.json"
        )
    else:
        parser.error("choose --from-clean-dir, --input-csv, --preview-input, or --validate-preview")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
