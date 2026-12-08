"""Split integrity and leakage audit (used by `meta-screening audit`)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
from pandas.errors import ParserError

from .io_utils import retry_transient_io
from .prepare_dataset import _candidate_temporal_integrity


NEEDED_COLS = [
    "meta_id",
    "target_meta_pmid",
    "pmid",
    "label",
    "topic_id",
    "research_question",
    "target_meta_title",
    "title",
    "article_type",
    "article_type_norm",
    "target_meta_pub_date",
    "target_meta_month",
    "pub_date",
    "pub_date_precision",
    "candidate_is_evidence_synthesis",
    "benchmark_usable_strict",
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


def load_csv(path: Path, needed_cols: list[str] = NEEDED_COLS) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    header = read_header(path)
    usecols = [c for c in needed_cols if c in header]

    def read_with(engine: str) -> pd.DataFrame:
        return retry_transient_io(
            lambda: pd.read_csv(
                path,
                dtype=str,
                usecols=usecols,
                engine=engine,
                keep_default_na=False,
            ),
            description=f"read audit columns from {path}",
        )

    try:
        return read_with("c")
    except ParserError:
        raise_csv_field_limit()
        return read_with("python")


def value_counts(df: pd.DataFrame, col: str) -> dict:
    if col not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df[col].value_counts(dropna=False).to_dict().items()}


def split_summary(name: str, df: pd.DataFrame, cutoff: str) -> dict:
    if df.empty:
        return {
            "name": name,
            "rows": 0,
            "empty_or_missing_split": True,
            "missing_required_columns": [],
        }

    required = [
        "meta_id", "target_meta_pmid", "pmid", "label", "topic_id",
        "research_question", "target_meta_title", "title",
        "target_meta_pub_date", "pub_date", "pub_date_precision",
    ]
    missing_required = [c for c in required if c not in df.columns]

    labels_by_meta = (
        df.groupby("meta_id")["label"].agg(lambda values: set(values.astype(str)))
        if all(c in df.columns for c in ["meta_id", "label"])
        else pd.Series(dtype=object)
    )
    pool_sizes = df.groupby("meta_id").size() if "meta_id" in df.columns else pd.Series(dtype=int)

    out = {
        "name": name,
        "rows": int(len(df)),
        "missing_required_columns": missing_required,
        "meta_ids": int(df["meta_id"].nunique()) if "meta_id" in df else None,
        "unique_pmids": int(df["pmid"].nunique()) if "pmid" in df else None,
        "label_counts": value_counts(df, "label"),
        "topics": value_counts(df, "topic_id"),
        "article_type_counts": value_counts(df, "article_type"),
        "missing_pmid_rows": int(df["pmid"].fillna("").eq("").sum()) if "pmid" in df else None,
        "missing_target_pmid_rows": (
            int(df["target_meta_pmid"].fillna("").astype(str).str.strip().eq("").sum())
            if "target_meta_pmid" in df else None
        ),
        "empty_title_rows": int(df["title"].fillna("").str.strip().eq("").sum()) if "title" in df else None,
        "duplicate_meta_pmid_label_rows": (
            int(df.duplicated(["meta_id", "pmid", "label"]).sum())
            if all(c in df.columns for c in ["meta_id", "pmid", "label"])
            else None
        ),
        "duplicate_meta_pmid_rows": (
            int(df.duplicated(["meta_id", "pmid"]).sum())
            if all(c in df.columns for c in ["meta_id", "pmid"])
            else None
        ),
        "invalid_label_rows": (
            int((~df["label"].astype(str).isin(["0", "1"])).sum())
            if "label" in df else None
        ),
        "candidate_equals_target_rows": (
            int(
                (
                    df["pmid"].fillna("").astype(str).str.strip()
                    == df["target_meta_pmid"].fillna("").astype(str).str.strip()
                ).sum()
            )
            if all(c in df.columns for c in ["pmid", "target_meta_pmid"])
            else None
        ),
        "empty_research_question_rows": (
            int(df["research_question"].fillna("").astype(str).str.strip().eq("").sum())
            if "research_question" in df else None
        ),
        "empty_target_title_rows": (
            int(df["target_meta_title"].fillna("").astype(str).str.strip().eq("").sum())
            if "target_meta_title" in df else None
        ),
        "candidate_evidence_synthesis_counts": value_counts(
            df, "candidate_is_evidence_synthesis"
        ),
        "meta_ids_without_positive": sorted(
            str(meta_id) for meta_id, labels in labels_by_meta.items() if "1" not in labels
        ),
        "meta_ids_without_negative": sorted(
            str(meta_id) for meta_id, labels in labels_by_meta.items() if "0" not in labels
        ),
        "candidate_pool_rows_per_meta": {
            "min": int(pool_sizes.min()) if len(pool_sizes) else None,
            "median": float(pool_sizes.median()) if len(pool_sizes) else None,
            "max": int(pool_sizes.max()) if len(pool_sizes) else None,
        },
        "positive_rate": (
            float((df["label"].astype(str) == "1").mean()) if "label" in df else None
        ),
        "strict_unusable_rows": (
            int((df["benchmark_usable_strict"].astype(str).str.lower() != "true").sum())
            if "benchmark_usable_strict" in df
            else None
        ),
    }

    if "target_meta_pub_date" in df.columns:
        dates = pd.to_datetime(df["target_meta_pub_date"], errors="coerce")
        out["target_meta_dates_before_cutoff_or_missing"] = int(
            dates.isna().sum() + (dates.dropna() < pd.Timestamp(cutoff)).sum()
        )
    else:
        out["target_meta_dates_before_cutoff_or_missing"] = None

    temporal_required = {
        "label", "target_meta_pub_date", "pub_date", "pub_date_precision"
    }
    if temporal_required.issubset(df.columns):
        temporal_df = df.copy()
        temporal_df["label"] = pd.to_numeric(temporal_df["label"], errors="coerce").fillna(-1).astype(int)
        out["candidate_temporal_integrity"] = _candidate_temporal_integrity(temporal_df)
    else:
        out["candidate_temporal_integrity"] = None

    return out


def pmid_set(df: pd.DataFrame) -> set[str]:
    if "pmid" not in df.columns:
        return set()
    return set(x for x in df["pmid"].fillna("").astype(str) if x)


def meta_set(df: pd.DataFrame) -> set[str]:
    if "meta_id" not in df.columns:
        return set()
    return set(x for x in df["meta_id"].fillna("").astype(str) if x)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--cutoff", default="2024-01-01")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Allow header-only validation/test splits for a pipeline smoke run; never release approval.")
    args = parser.parse_args(argv)

    raw = load_csv(args.raw)
    train = load_csv(args.split_dir / "train.csv")
    validation = load_csv(args.split_dir / "validation.csv")
    test = load_csv(args.split_dir / "test.csv")
    train_clean = load_csv(args.split_dir / "train_clean.csv")
    validation_clean = load_csv(args.split_dir / "validation_clean.csv")
    test_clean = load_csv(args.split_dir / "test_clean.csv")

    train_meta = meta_set(train)
    val_meta = meta_set(validation)
    test_meta = meta_set(test)

    train_pmids = pmid_set(train)
    val_pmids = pmid_set(validation)
    test_pmids = pmid_set(test)

    failures = []

    meta_overlap = {
        "train_validation": sorted(train_meta & val_meta),
        "train_test": sorted(train_meta & test_meta),
        "validation_test": sorted(val_meta & test_meta),
    }

    pmid_overlap = {
        "train_validation": len(train_pmids & val_pmids),
        "train_test": len(train_pmids & test_pmids),
        "validation_test": len(val_pmids & test_pmids),
    }

    if any(meta_overlap[k] for k in meta_overlap):
        failures.append("meta_id_overlap_across_splits")

    if any(pmid_overlap[k] for k in pmid_overlap):
        failures.append("candidate_pmid_overlap_across_splits")

    summaries = {
        "raw": split_summary("raw", raw, args.cutoff),
        "train": split_summary("train", train, args.cutoff),
        "validation": split_summary("validation", validation, args.cutoff),
        "test": split_summary("test", test, args.cutoff),
        "train_clean": split_summary("train_clean", train_clean, args.cutoff),
        "validation_clean": split_summary("validation_clean", validation_clean, args.cutoff),
        "test_clean": split_summary("test_clean", test_clean, args.cutoff),
    }

    for name, summary in summaries.items():
        if summary.get("empty_or_missing_split", False):
            held_out = name in {"validation", "test", "validation_clean", "test_clean"}
            path = args.split_dir / f"{name}.csv"
            reference = train_clean if name.endswith("_clean") else train
            empty_frame = {"validation": validation, "test": test,
                           "validation_clean": validation_clean, "test_clean": test_clean}.get(name)
            valid_empty = (args.smoke and held_out and path.is_file()
                           and empty_frame is not None and set(reference.columns).issubset(empty_frame.columns))
            if not valid_empty:
                failures.append(f"{name}_empty_or_missing_split")
        if summary.get("missing_required_columns"):
            failures.append(f"{name}_missing_required_columns")
        if summary.get("missing_pmid_rows") not in (None, 0):
            failures.append(f"{name}_missing_pmids")
        if summary.get("missing_target_pmid_rows") not in (None, 0):
            failures.append(f"{name}_missing_target_pmids")
        if summary.get("empty_title_rows") not in (None, 0):
            failures.append(f"{name}_empty_titles")
        if summary.get("duplicate_meta_pmid_label_rows") not in (None, 0):
            failures.append(f"{name}_duplicate_meta_pmid_label_rows")
        if summary.get("duplicate_meta_pmid_rows") not in (None, 0):
            failures.append(f"{name}_duplicate_meta_pmid_rows")
        if summary.get("invalid_label_rows") not in (None, 0):
            failures.append(f"{name}_invalid_labels")
        if summary.get("candidate_equals_target_rows") not in (None, 0):
            failures.append(f"{name}_candidate_equals_target")
        if summary.get("empty_research_question_rows") not in (None, 0):
            failures.append(f"{name}_empty_research_questions")
        if summary.get("empty_target_title_rows") not in (None, 0):
            failures.append(f"{name}_empty_target_titles")
        temporal = summary.get("candidate_temporal_integrity")
        if temporal is not None and not temporal.get("passed", False):
            failures.append(f"{name}_candidate_temporal_integrity")
        if name.endswith("_clean") and summary.get("strict_unusable_rows") not in (None, 0):
            failures.append(f"{name}_strict_unusable_rows")
        if summary.get("meta_ids_without_positive"):
            failures.append(f"{name}_meta_ids_without_positive")
        if summary.get("meta_ids_without_negative"):
            failures.append(f"{name}_meta_ids_without_negative")

    clean_article_ok = {"research-article", "review-article"}
    for name, df in [
        ("train_clean", train_clean),
        ("validation_clean", validation_clean),
        ("test_clean", test_clean),
    ]:
        if "article_type" in df.columns:
            observed = set(df["article_type"].dropna().astype(str))
            bad = sorted(observed - clean_article_ok)
            if bad:
                failures.append(f"{name}_unexpected_article_types:{bad}")

    report = {
        "passed": len(failures) == 0,
        "validation_profile": "smoke" if args.smoke else "release",
        "release_eligible": not args.smoke and not failures,
        "failures": failures,
        "cutoff": args.cutoff,
        "cutoff_applies_to": "target_meta_pub_date",
        "candidate_paper_dates_are_filtered_per_target": True,
        "task_definition": "citation_conditioned_relevance_prioritization",
        "positive_label_definition": "successfully resolved paper cited by the target review",
        "negative_label_definition": "temporally eligible PubMed hard negative not cited by the target review",
        "target_meta_before_cutoff_skipped": True,
        "meta_id_overlap": meta_overlap,
        "candidate_pmid_overlap_counts": pmid_overlap,
        "summaries": summaries,
        "manifest_topics_by_split": {
            "train": value_counts(train, "topic_id"),
            "validation": value_counts(validation, "topic_id"),
            "test": value_counts(test, "topic_id"),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "failures": failures}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
