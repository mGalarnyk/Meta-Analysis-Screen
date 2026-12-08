from __future__ import annotations

import argparse
import csv
import errno
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from pandas.errors import ParserError

from .excel_exports import RELEASE_COLUMNS
from .text_fields import DEFAULT_TOKEN_TEXT_COLS, add_llama3_token_counts, add_merged_text_fields


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


TRANSIENT_IO_ERRNOS = {errno.EAGAIN, errno.EBUSY, errno.ETIMEDOUT}


def _is_transient_io_error(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, OSError) and exc.errno in TRANSIENT_IO_ERRNOS
    )


def read_csv(path: Path, io_retries: int = 5, retry_delay: float = 2.0) -> pd.DataFrame:
    """Read a large split without misclassifying transient filesystem errors.

    macOS File Provider/APFS can occasionally return ETIMEDOUT for a large local
    read under heavy disk pressure. Retrying the same C parser is safe; switching
    parsers after an I/O error is not, because it can turn the real failure into
    a misleading EmptyDataError.
    """
    for attempt in range(1, io_retries + 1):
        try:
            return pd.read_csv(path, dtype=str, engine="c", keep_default_na=False)
        except ParserError:
            raise_csv_field_limit()
            return pd.read_csv(path, dtype=str, engine="python", keep_default_na=False)
        except OSError as exc:
            if not _is_transient_io_error(exc) or attempt == io_retries:
                raise
            delay = retry_delay * attempt
            print(
                f"[finalize] transient read error for {path} "
                f"({type(exc).__name__}: {exc}); retrying in {delay:.1f}s "
                f"({attempt}/{io_retries})",
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def read_header(path: Path, io_retries: int = 5, retry_delay: float = 2.0) -> list[str]:
    for attempt in range(1, io_retries + 1):
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                return next(csv.reader(handle))
        except OSError as exc:
            if not _is_transient_io_error(exc) or attempt == io_retries:
                raise
            time.sleep(retry_delay * attempt)
    raise AssertionError("unreachable")


def is_finalization_complete(
    path: Path,
    token_cols: list[str],
    skip_token_counts: bool,
) -> bool:
    ordered_header = read_header(path)
    header = set(ordered_header)
    if header == set(RELEASE_COLUMNS) and ordered_header != RELEASE_COLUMNS:
        return False
    required = {
        "title_abstract",
        "full_text",
        "title_abstract_chars",
        "full_text_chars",
    }
    if not skip_token_counts:
        required.update(f"{column}_llama3_tokens" for column in token_cols)
    return required.issubset(header)


def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    if set(df.columns) == set(RELEASE_COLUMNS):
        return df[RELEASE_COLUMNS]
    preferred = [
        "debug_split",
        "topic_id",
        "topic_name",
        "meta_id",
        "target_meta_pmid",
        "target_meta_title",
        "target_meta_pub_date",
        "pmid",
        "pmcid",
        "label",
        "article_type",
        "title",
        "title_abstract",
        "research_question",
        "abstract",
        "introduction",
        "methods",
        "results",
        "discussion",
        "conclusion",
        "discussion_conclusion",
        "other",
        "full_text",
        "title_abstract_chars",
        "full_text_chars",
    ]

    token_cols = [c for c in df.columns if c.endswith("_llama3_tokens")]
    front = [c for c in preferred + token_cols if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    return df[front + rest]


def finalize_file(
    path: Path,
    tokenizer: str,
    batch_size: int,
    token_cols: list[str],
    overwrite: bool,
    suffix: str,
    skip_token_counts: bool = False,
    skip_complete: bool = False,
) -> dict:
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "skipped": True,
        }

    out_path = path if overwrite else path.with_name(path.stem + suffix + path.suffix)

    if skip_complete and overwrite and is_finalization_complete(
        path, token_cols, skip_token_counts
    ):
        print(f"[finalize] already complete; skipping {path}", flush=True)
        return {
            "input": str(path),
            "output": str(out_path),
            "overwrite": overwrite,
            "exists": True,
            "skipped": True,
            "reason": "already_finalized",
            "columns_after": len(read_header(path)),
        }

    print(f"[finalize] {path} -> {out_path}", flush=True)
    df = read_csv(path)
    before_cols = list(df.columns)

    df = add_merged_text_fields(df)

    if not skip_token_counts:
        df = add_llama3_token_counts(
            df,
            tokenizer_name_or_path=tokenizer,
            batch_size=batch_size,
            text_cols=token_cols,
        )
    else:
        print("  skipping Llama 3 token counts", flush=True)

    df = reorder_columns(df)

    if overwrite:
        temporary_path = out_path.with_name(out_path.name + ".finalize-tmp")
        try:
            df.to_csv(temporary_path, index=False)
            os.replace(temporary_path, out_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
    else:
        df.to_csv(out_path, index=False)

    return {
        "input": str(path),
        "output": str(out_path),
        "overwrite": overwrite,
        "rows": int(len(df)),
        "columns_before": int(len(before_cols)),
        "columns_after": int(len(df.columns)),
        "added_columns": [c for c in df.columns if c not in before_cols],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Finalize existing dataset splits with merged text fields and Llama 3 token counts."
    )
    parser.add_argument("--split-dir", type=Path, default=Path("data/cardiology_two_topic_splits"))
    parser.add_argument("--tokenizer", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--include-clean", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--suffix", type=str, default="_finalized")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--token-cols", nargs="+", default=DEFAULT_TOKEN_TEXT_COLS)
    parser.add_argument("--skip-token-counts", action="store_true")
    parser.add_argument(
        "--skip-complete",
        action="store_true",
        help="With --overwrite, leave files that already contain the complete final schema untouched.",
    )
    args = parser.parse_args(argv)

    files = []
    for split in args.splits:
        files.append(args.split_dir / f"{split}.csv")
        if args.include_clean:
            files.append(args.split_dir / f"{split}_clean.csv")

    report = {
        "split_dir": str(args.split_dir),
        "tokenizer": args.tokenizer,
        "batch_size": args.batch_size,
        "overwrite": bool(args.overwrite),
        "token_cols": args.token_cols,
        "skip_token_counts": bool(args.skip_token_counts),
        "skip_complete": bool(args.skip_complete),
        "files": [],
    }

    for path in files:
        report["files"].append(
            finalize_file(
                path=path,
                tokenizer=args.tokenizer,
                batch_size=args.batch_size,
                token_cols=args.token_cols,
                overwrite=args.overwrite,
                suffix=args.suffix,
                skip_token_counts=args.skip_token_counts,
                skip_complete=args.skip_complete,
            )
        )

    report_path = args.report or (args.split_dir / "finalize_dataset_report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "files": len(report["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
