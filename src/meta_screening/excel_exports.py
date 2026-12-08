"""Create complete flat model files and all-column Excel review exports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import itertools
import json
import re
import sys
import unicodedata
from pathlib import Path


SECTION_COLS = [
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "other",
]

NO_TABLE_SECTION_COLS = [
    "abstract_no_tables",
    "introduction_no_tables",
    "methods_no_tables",
    "results_no_tables",
    "discussion_no_tables",
    "conclusion_no_tables",
    "other_no_tables",
]

TEXT_COLS = SECTION_COLS + NO_TABLE_SECTION_COLS + [
    "discussion_conclusion",
    "discussion_conclusion_no_tables",
    "title_abstract",
    "title_abstract_no_tables",
    "full_text",
    "full_text_no_tables",
]

EXCEL_CELL_CHAR_LIMIT = 32_767
EXCEL_TEXT_PREVIEW_CHARS = 300
# ``authors`` is normally short metadata, but large international consortium
# papers can legitimately contain tens of thousands of characters of names.
# It is therefore preview text for Excel purposes while remaining complete in
# canonical Parquet, just like article-body and generated-query text.
EXCEL_PREVIEW_TEXT_COLS = set(TEXT_COLS + ["topic_query", "authors"])
RELEASE_COLUMNS = """topic_id, topic_name, meta_id, target_meta_pmid, target_meta_title, target_meta_pub_date, pmid, pmcid, label, article_type, title, title_abstract, title_abstract_no_tables, research_question, abstract, introduction, methods, results, discussion, conclusion, discussion_conclusion, other, full_text, full_text_no_tables, title_abstract_chars, title_abstract_no_tables_chars, full_text_chars, full_text_no_tables_chars, title_llama3_tokens, abstract_llama3_tokens, introduction_llama3_tokens, methods_llama3_tokens, results_llama3_tokens, discussion_llama3_tokens, conclusion_llama3_tokens, discussion_conclusion_llama3_tokens, other_llama3_tokens, title_abstract_llama3_tokens, full_text_llama3_tokens, abstract_no_tables_llama3_tokens, introduction_no_tables_llama3_tokens, methods_no_tables_llama3_tokens, results_no_tables_llama3_tokens, discussion_no_tables_llama3_tokens, conclusion_no_tables_llama3_tokens, discussion_conclusion_no_tables_llama3_tokens, other_no_tables_llama3_tokens, title_abstract_no_tables_llama3_tokens, full_text_no_tables_llama3_tokens, topic_research_question, topic_query, llm_model, target_meta_year, target_meta_month, target_meta_article_types, url, doi, journal, authors, year, month, day, pub_date, pub_date_precision, article_type_norm, candidate_is_evidence_synthesis, pub_month_is_placeholder, pub_day_is_placeholder, pub_date_is_exact_day, abstract_no_tables, introduction_no_tables, methods_no_tables, results_no_tables, discussion_no_tables, conclusion_no_tables, discussion_conclusion_no_tables, other_no_tables, abstract_chars, introduction_chars, methods_chars, results_chars, discussion_chars, conclusion_chars, discussion_conclusion_chars, other_chars, has_abstract, has_intro, has_methods, has_results, has_discussion, has_conclusion, has_canonical_body, canonical_body_chars, other_dominant, other_huge, benchmark_usable_strict""".split(", ")

LEGACY_RELEASE_COLUMNS = RELEASE_COLUMNS.copy()
RELEASE_COLUMNS = [c for c in RELEASE_COLUMNS if "no_tables" not in c]
RELEASE_SCHEMA_VERSION = "2"

# XML 1.0/JATS should not contain these characters, but defensive removal keeps
# a stray control byte from confusing spreadsheet applications. Tabs and line
# breaks are handled separately by ``flatten_text``.
UNSAFE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def flatten_text(value: object) -> str:
    if value is None:
        return ""
    # NFC keeps biomedical symbols and accented names intact while avoiding
    # visually identical decomposed Unicode sequences in spreadsheet cells.
    s = unicodedata.normalize("NFC", str(value))
    s = UNSAFE_CONTROL_CHARS.sub(" ", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = s.replace("\n", " \\n ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def shorten_text_for_excel_preview(
    value: str,
    limit: int = EXCEL_TEXT_PREVIEW_CHARS,
) -> tuple[str, bool]:
    if len(value) <= limit:
        return value, False
    marker = f" ... [EXCEL PREVIEW ONLY; FULL VALUE IN SOURCE; ORIGINAL CHARS={len(value)}]"
    return value[: limit - len(marker)] + marker, True


def _needs_flattening(value: str) -> bool:
    return bool(UNSAFE_CONTROL_CHARS.search(value) or "\r" in value or "\n" in value)


def validate_excel_preview(source_path: Path, preview_path: Path) -> dict:
    """Compare a preview to its complete flat source cell by cell.

    Empty strings are compared literally, so blank/NA positions, identifiers,
    dates, counts, token statistics, labels, and flags must be identical. The
    only accepted difference is the documented shortening function in declared
    text columns.
    """
    raise_csv_field_limit()
    mismatches: list[dict] = []
    mismatch_counts: dict[str, int] = {}
    blank_position_mismatches = 0
    scalar_cells_compared = 0
    text_cells_compared = 0
    rows = 0
    source_not_flat_cells = 0

    with source_path.open("r", encoding="utf-8-sig", newline="") as source, preview_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as preview:
        source_reader = csv.reader(source)
        preview_reader = csv.reader(preview)
        try:
            source_header = next(source_reader)
            preview_header = next(preview_reader)
        except StopIteration as exc:
            raise ValueError("Source and preview CSVs must contain a header") from exc

        headers_identical = source_header == preview_header
        if not headers_identical:
            mismatches.append(
                {"row": 1, "column": "<header>", "reason": "headers differ"}
            )

        for record_number, pair in enumerate(
            itertools.zip_longest(source_reader, preview_reader), start=2
        ):
            source_row, preview_row = pair
            if source_row is None or preview_row is None:
                mismatches.append(
                    {
                        "row": record_number,
                        "column": "<row>",
                        "reason": "row count differs",
                    }
                )
                break
            rows += 1
            if len(source_row) != len(source_header) or len(preview_row) != len(preview_header):
                mismatches.append(
                    {
                        "row": record_number,
                        "column": "<row>",
                        "reason": "row width differs from header",
                    }
                )
                continue

            for index, column in enumerate(source_header):
                source_value = source_row[index]
                preview_value = preview_row[index]
                if _needs_flattening(source_value):
                    source_not_flat_cells += 1
                if (source_value == "") != (preview_value == ""):
                    blank_position_mismatches += 1
                if column in EXCEL_PREVIEW_TEXT_COLS:
                    expected, _ = shorten_text_for_excel_preview(source_value)
                    text_cells_compared += 1
                else:
                    expected = source_value
                    scalar_cells_compared += 1
                if preview_value != expected:
                    mismatch_counts[column] = mismatch_counts.get(column, 0) + 1
                    if len(mismatches) < 20:
                        mismatches.append(
                            {
                                "row": record_number,
                                "column": column,
                                "reason": "value differs from declared transformation",
                                "source_chars": len(source_value),
                                "preview_chars": len(preview_value),
                            }
                        )

    passed = (
        headers_identical
        and not mismatches
        and not mismatch_counts
        and blank_position_mismatches == 0
        and source_not_flat_cells == 0
    )
    return {
        "passed": passed,
        "source": str(source_path),
        "preview": str(preview_path),
        "rows": rows,
        "columns": len(source_header),
        "headers_identical": headers_identical,
        "scalar_cells_compared": scalar_cells_compared,
        "text_cells_compared": text_cells_compared,
        "blank_position_mismatches": blank_position_mismatches,
        "source_not_flat_cells": source_not_flat_cells,
        "mismatch_counts": mismatch_counts,
        "mismatch_examples": mismatches,
    }


def rewrite_existing_csv_for_excel(
    input_path: Path,
    output_path: Path,
    *,
    shorten_long_text: bool = True,
) -> dict:
    """Stream an existing CSV into a practical Excel review file.

    This path is intended for already-generated/downloaded ``*_flat.csv``
    files. For benchmark-shaped inputs, the review profile retains every source
    column but shortens long text in this derived GUI-only copy. The lossless
    complete source file is opened read-only and is never modified.
    """
    raise_csv_field_limit()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = 0
    input_columns = 0
    changed_columns: set[str] = set()
    truncated_cells: dict[str, int] = {}
    preview_shortened_cells: dict[str, int] = {}
    max_output_cell_chars = 0
    source_size_before = input_path.stat().st_size
    with input_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV is empty: {input_path}") from exc

        input_columns = len(header)
        header_index = {name: index for index, name in enumerate(header)}
        is_benchmark = "title_abstract" in header_index and "full_text" in header_index
        use_text_preview = shorten_long_text and is_benchmark
        selected_columns = list(header)
        output_header = list(selected_columns)

        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.writer(
                target,
                quoting=csv.QUOTE_ALL,
                lineterminator="\r\n",
            )
            writer.writerow(output_header)
            for record_number, row in enumerate(reader, start=2):
                if len(row) != input_columns:
                    raise ValueError(
                        f"Malformed CSV record {record_number} in {input_path}: "
                        f"expected {input_columns} columns, found {len(row)}"
                    )
                cleaned = []
                for column in selected_columns:
                    value = row[header_index[column]]
                    if _needs_flattening(value):
                        raise ValueError(
                            f"Input is not a flat CSV: record {record_number}, "
                            f"column {column!r} contains a real line break or unsafe "
                            "control character. Generate *_clean_flat.csv first."
                        )
                    cleaned_value = value
                    if use_text_preview and column in EXCEL_PREVIEW_TEXT_COLS:
                        cleaned_value, was_preview_shortened = shorten_text_for_excel_preview(
                            cleaned_value
                        )
                        if was_preview_shortened:
                            changed_columns.add(column)
                            preview_shortened_cells[column] = (
                                preview_shortened_cells.get(column, 0) + 1
                            )
                    if len(cleaned_value) > EXCEL_CELL_CHAR_LIMIT:
                        raise ValueError(
                            f"Preview cell exceeds Excel's {EXCEL_CELL_CHAR_LIMIT}-character "
                            f"limit at record {record_number}, column {column!r}. "
                            "Classify this field as preview text instead of silently truncating it."
                        )
                    cleaned.append(cleaned_value)
                    max_output_cell_chars = max(max_output_cell_chars, len(cleaned_value))
                writer.writerow(cleaned)
                rows += 1
        temporary_path.replace(output_path)

    source_size_after = input_path.stat().st_size

    return {
        "input": str(input_path),
        "output": str(output_path),
        "rows": rows,
        "input_columns": input_columns,
        "output_columns": len(output_header),
        "output_is_flat": True,
        "profile": "all_columns_text_preview" if use_text_preview else "all_columns",
        "headers_identical_to_source": output_header == header,
        "release_schema_matches": header == RELEASE_COLUMNS,
        "missing_release_columns": [column for column in RELEASE_COLUMNS if column not in header],
        "unexpected_columns": [column for column in header if column not in RELEASE_COLUMNS],
        "excluded_columns": [],
        "text_preview_chars": EXCEL_TEXT_PREVIEW_CHARS if use_text_preview else None,
        "changed_columns": sorted(changed_columns),
        "preview_shortened_cells": preview_shortened_cells,
        "truncated_cells": truncated_cells,
        "max_output_cell_chars": max_output_cell_chars,
        "source_size_before": source_size_before,
        "source_size_after": source_size_after,
        "source_size_unchanged": source_size_before == source_size_after,
        "encoding": "utf-8-sig",
        "line_terminator": "CRLF",
        "quoting": "all_fields",
        "excel_direct_open_compatible": True,
        "streamed": True,
    }


def validate_flat_export(source_path: Path, flat_path: Path) -> dict:
    """Verify clean -> flat while requiring every unaffected cell to match."""
    raise_csv_field_limit()
    mismatch_counts: dict[str, int] = {}
    mismatch_examples: list[dict] = []
    blank_position_mismatches = 0
    transformed_cells = 0
    unchanged_cells = 0
    rows = 0

    with source_path.open("r", encoding="utf-8-sig", newline="") as source, flat_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as flat:
        source_reader = csv.reader(source)
        flat_reader = csv.reader(flat)
        source_header = next(source_reader)
        flat_header = next(flat_reader)
        headers_identical = source_header == flat_header

        for record_number, pair in enumerate(
            itertools.zip_longest(source_reader, flat_reader), start=2
        ):
            source_row, flat_row = pair
            if source_row is None or flat_row is None:
                mismatch_examples.append(
                    {"row": record_number, "column": "<row>", "reason": "row count differs"}
                )
                break
            rows += 1
            if len(source_row) != len(source_header) or len(flat_row) != len(flat_header):
                mismatch_examples.append(
                    {"row": record_number, "column": "<row>", "reason": "row width differs"}
                )
                continue
            for index, column in enumerate(source_header):
                source_value = source_row[index]
                flat_value = flat_row[index]
                should_transform = _needs_flattening(source_value)
                expected = flatten_text(source_value) if should_transform else source_value
                if should_transform:
                    transformed_cells += 1
                else:
                    unchanged_cells += 1
                if (source_value == "") != (flat_value == ""):
                    blank_position_mismatches += 1
                if flat_value != expected:
                    mismatch_counts[column] = mismatch_counts.get(column, 0) + 1
                    if len(mismatch_examples) < 20:
                        mismatch_examples.append(
                            {
                                "row": record_number,
                                "column": column,
                                "reason": "value differs from flattening contract",
                            }
                        )

    return {
        "passed": headers_identical and not mismatch_counts and not mismatch_examples,
        "source": str(source_path),
        "flat": str(flat_path),
        "rows": rows,
        "columns": len(source_header),
        "headers_identical": headers_identical,
        "unchanged_cells_compared": unchanged_cells,
        "transformed_text_cells": transformed_cells,
        "blank_position_mismatches": blank_position_mismatches,
        "mismatch_counts": mismatch_counts,
        "mismatch_examples": mismatch_examples,
    }


def flatten_csv(input_path: Path, output_path: Path) -> dict:
    if not input_path.exists():
        return {"input": str(input_path), "exists": False, "skipped": True}

    raise_csv_field_limit()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    changed_columns: set[str] = set()
    rows = 0
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with input_path.open("r", encoding="utf-8-sig", newline="") as source, temporary_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as target:
        reader = csv.reader(source)
        writer = csv.writer(target, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV is empty: {input_path}") from exc
        writer.writerow(header)
        for record_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"Malformed CSV record {record_number} in {input_path}: "
                    f"expected {len(header)} columns, found {len(row)}"
                )
            output_row = []
            for column, value in zip(header, row):
                if _needs_flattening(value):
                    value = flatten_text(value)
                    changed_columns.add(column)
                output_row.append(value)
            writer.writerow(output_row)
            rows += 1
    temporary_path.replace(output_path)

    validation = validate_flat_export(input_path, output_path)
    if not validation["passed"]:
        raise ValueError(f"Flat export validation failed: {validation}")

    return {
        "input": str(input_path),
        "output": str(output_path),
        "rows": rows,
        "columns": len(header),
        "release_schema_matches": header == RELEASE_COLUMNS,
        "missing_release_columns": [column for column in RELEASE_COLUMNS if column not in header],
        "unexpected_columns": [column for column in header if column not in RELEASE_COLUMNS],
        "output_is_flat": True,
        "changed_columns": sorted(changed_columns),
        "all_unaffected_cells_identical": True,
        "validation": validation,
        "encoding": "utf-8-sig",
        "line_terminator": "CRLF",
        "quoting": "all_fields",
        "excel_direct_open_compatible": True,
    }


def create_manual_review(
    split_dir: Path,
    output_path: Path,
    *,
    total_rows: int = 100,
    seed: int = 42,
    allow_small_splits: bool = False,
) -> dict:
    """Sample Excel previews deterministically without replacement."""
    if total_rows != 100:
        raise ValueError("The publication manual-review artifact must contain exactly 100 rows")
    allocations = {"train": 34, "validation": 33, "test": 33}
    sampled_by_split: dict[str, list[tuple[int, list[str]]]] = {}
    common_header: list[str] | None = None

    for split, target_rows in allocations.items():
        path = split_dir / f"{split}_clean_excel_preview.csv"
        heap: list[tuple[int, int, list[str]]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            if common_header is None:
                common_header = header
            elif header != common_header:
                raise ValueError(f"Preview headers differ: {path}")
            for record_number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise ValueError(f"Malformed row {record_number} in {path}")
                key_material = f"{seed}|{split}|{record_number}".encode("utf-8")
                rank = int.from_bytes(hashlib.sha256(key_material).digest(), "big")
                item = (-rank, record_number, row)
                if len(heap) < target_rows:
                    heapq.heappush(heap, item)
                elif rank < -heap[0][0]:
                    heapq.heapreplace(heap, item)
        if not allow_small_splits and len(heap) != target_rows:
            raise ValueError(f"{path} has fewer than {target_rows} rows")
        sampled_by_split[split] = sorted(
            [(-neg_rank, record_number, row) for neg_rank, record_number, row in heap]
        )

    assert common_header is not None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
        writer.writerow(["debug_split", *common_header])
        for split in ["train", "validation", "test"]:
            for _, _, row in sampled_by_split[split]:
                writer.writerow([split, *row])

    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {
        "output": str(output_path),
        "rows": sum(map(len, sampled_by_split.values())),
        "columns": len(common_header) + 1,
        "rows_by_split": {split: len(rows) for split, rows in sampled_by_split.items()},
        "seed": seed,
        "source_profile": "excel_preview",
        "sha256": digest,
        "excel_direct_open_compatible": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create complete flat model CSVs or all-column Excel review copies."
    )
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        default=[],
        help=(
            "Stream an existing/downloaded CSV into an Excel-safe, all-column "
            "*_excel_preview.csv file with shortened text cells. Repeat for "
            "multiple files."
        ),
    )
    parser.add_argument("--out-report", type=Path)
    parser.add_argument(
        "--manual-review-out",
        type=Path,
        help="After creating all three previews, write the deterministic 100-row review CSV.",
    )
    parser.add_argument(
        "--manual-review-seed",
        type=int,
        default=42,
        help="Deterministic seed for the 100-row review sample (default: 42).",
    )
    parser.add_argument(
        "--validate-preview",
        nargs=2,
        action="append",
        metavar=("SOURCE_FLAT", "PREVIEW"),
        default=[],
        help="Validate an existing source/preview pair without rewriting it; repeatable.",
    )
    parser.add_argument(
        "--manual-review-only",
        action="store_true",
        help="Create the deterministic 100-row review CSV from existing previews.",
    )
    args = parser.parse_args()

    report = []
    if args.manual_review_only:
        if args.split_dir is None or args.manual_review_out is None:
            parser.error("--manual-review-only requires --split-dir and --manual-review-out")
        item = create_manual_review(
            args.split_dir,
            args.manual_review_out,
            seed=args.manual_review_seed,
        )
        report.append(item)
        report_path = args.out_report or args.manual_review_out.with_suffix(".manifest.json")
        print(json.dumps(item, indent=2), flush=True)
    elif args.validate_preview and not args.input:
        for source, preview in args.validate_preview:
            item = validate_excel_preview(Path(source), Path(preview))
            report.append(item)
            print(json.dumps(item, indent=2), flush=True)
        report_path = args.out_report or Path(args.validate_preview[0][1]).parent / "excel_preview_validation_report.json"
    elif args.input:
        for path in args.input:
            stem = path.stem.removesuffix("_flat")
            out = path.with_name(stem + "_excel_preview.csv")
            item = rewrite_existing_csv_for_excel(path, out)
            item["validation"] = validate_excel_preview(path, out)
            if not item["validation"]["passed"]:
                raise ValueError(f"Excel preview validation failed: {item['validation']}")
            report.append(item)
            print(json.dumps(item, indent=2), flush=True)
        if args.manual_review_out:
            manual_report = create_manual_review(
                args.input[0].parent,
                args.manual_review_out,
                seed=args.manual_review_seed,
            )
            manual_report_path = args.manual_review_out.with_suffix(".manifest.json")
            manual_report_path.write_text(
                json.dumps(manual_report, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            print(json.dumps(manual_report, indent=2), flush=True)
        report_path = args.out_report or args.input[0].parent / "excel_preview_report.json"
    else:
        if args.raw is None or args.split_dir is None:
            parser.error("standard flattening requires --raw and --split-dir")
        paths = []
        for name in [
            "train_clean.csv",
            "validation_clean.csv",
            "test_clean.csv",
        ]:
            paths.append(args.split_dir / name)

        for path in paths:
            out = path.with_name(path.stem + "_flat.csv")
            item = flatten_csv(path, out)
            if not item.get("skipped") and not item["release_schema_matches"]:
                raise ValueError(
                    f"Release schema mismatch in {path}: missing="
                    f"{item['missing_release_columns']}, unexpected={item['unexpected_columns']}"
                )
            report.append(item)
            print(json.dumps(item, indent=2), flush=True)
        report_path = args.out_report or args.split_dir / "flat_export_report.json"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload: object = report[0] if args.manual_review_only else report
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
