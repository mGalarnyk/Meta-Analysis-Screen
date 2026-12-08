from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
from pandas.errors import ParserError

from .io_utils import retry_transient_io


BASE_COLS = [
    "meta_id",
    "pmid",
    "label",
    "topic_id",
    "article_type",
    "article_type_norm",
    "title",
    "benchmark_usable_strict",
    "candidate_is_evidence_synthesis",
    "pub_date_precision",
    "pub_month_is_placeholder",
    "pub_day_is_placeholder",
    "pub_date_is_exact_day",
]

LENGTH_COLS = [
    "abstract_chars",
    "introduction_chars",
    "methods_chars",
    "results_chars",
    "discussion_chars",
    "conclusion_chars",
    "discussion_conclusion_chars",
    "other_chars",
    "title_abstract_chars",
    "title_abstract_no_tables_chars",
    "full_text_chars",
    "full_text_no_tables_chars",
    "title_abstract_llama3_tokens",
    "abstract_llama3_tokens",
    "introduction_llama3_tokens",
    "methods_llama3_tokens",
    "results_llama3_tokens",
    "discussion_llama3_tokens",
    "conclusion_llama3_tokens",
    "discussion_conclusion_llama3_tokens",
    "full_text_llama3_tokens",
    "full_text_no_tables_llama3_tokens",
]

BOOL_COLS = [
    "has_abstract",
    "has_intro",
    "has_methods",
    "has_results",
    "has_discussion",
    "has_conclusion",
    "has_canonical_body",
    "other_dominant",
    "other_huge",
]


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def read_header(path: Path) -> list[str]:
    def operation() -> list[str]:
        with path.open("r", encoding="utf-8", newline="") as f:
            return next(csv.reader(f))

    return retry_transient_io(operation, description=f"read CSV header {path}")


def load(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    header = read_header(path)
    usecols = [c for c in BASE_COLS + LENGTH_COLS + BOOL_COLS if c in header]

    def read_with(engine: str) -> pd.DataFrame:
        return retry_transient_io(
            lambda: pd.read_csv(
                path,
                dtype=str,
                usecols=usecols,
                engine=engine,
                keep_default_na=False,
            ),
            description=f"read statistics columns from {path}",
        )

    try:
        return read_with("c")
    except ParserError:
        raise_csv_field_limit()
        return read_with("python")


def counts(df: pd.DataFrame, col: str) -> dict:
    if col not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df[col].value_counts(dropna=False).to_dict().items()}


def numeric_summary(df: pd.DataFrame, col: str) -> dict | None:
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if s.empty:
        return None
    return {
        "filled": int(s.shape[0]),
        "median": float(s.median()),
        "max": float(s.max()),
    }


def summarize(path: Path) -> dict:
    if not path.exists():
        return {"path": str(path), "exists": False, "skipped": True, "reason": "missing"}

    if path.stat().st_size == 0:
        return {"path": str(path), "exists": True, "rows": 0, "columns": 0, "skipped": True, "reason": "empty"}

    df = load(path)

    if df.empty:
        return {"path": str(path), "exists": True, "rows": 0, "columns": 0, "skipped": True}

    out = {
        "path": str(path),
        "rows": int(len(df)),
        "columns_loaded_for_stats": int(len(df.columns)),
        "labels": counts(df, "label"),
        "topics": counts(df, "topic_id"),
        "article_types": counts(df, "article_type"),
        "article_type_norm": counts(df, "article_type_norm"),
        "pub_date_precision": counts(df, "pub_date_precision"),
        "benchmark_usable_strict": counts(df, "benchmark_usable_strict"),
        "candidate_is_evidence_synthesis": counts(df, "candidate_is_evidence_synthesis"),
        "meta_ids": int(df["meta_id"].nunique()) if "meta_id" in df else None,
        "unique_pmids": int(df["pmid"].nunique()) if "pmid" in df else None,
        "missing_pmid_rows": int(df["pmid"].fillna("").eq("").sum()) if "pmid" in df else None,
        "empty_title_rows": int(df["title"].fillna("").str.strip().eq("").sum()) if "title" in df else None,
        "duplicate_meta_pmid_label_rows": (
            int(df.duplicated(["meta_id", "pmid", "label"]).sum())
            if all(c in df.columns for c in ["meta_id", "pmid", "label"])
            else None
        ),
    }

    for col in LENGTH_COLS:
        s = numeric_summary(df, col)
        if s is not None:
            out[col] = s

    for col in BOOL_COLS:
        if col in df.columns:
            out[col] = counts(df, col)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.csv:
        print(json.dumps(summarize(args.csv), indent=2, sort_keys=True))
        return

    if not args.raw or not args.split_dir or not args.out:
        raise SystemExit("Use either: dataset_stats.py FILE.csv OR --raw RAW --split-dir DIR --out OUT")

    paths = [
        args.raw,
        args.split_dir / "meta_split_manifest.csv",
        args.split_dir / "train.csv",
        args.split_dir / "validation.csv",
        args.split_dir / "test.csv",
        args.split_dir / "train_clean.csv",
        args.split_dir / "validation_clean.csv",
        args.split_dir / "test_clean.csv",
    ]

    report = {str(path): summarize(path) for path in paths}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
