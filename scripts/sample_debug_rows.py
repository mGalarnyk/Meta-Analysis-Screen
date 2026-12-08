#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import pandas as pd


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=str, engine="c")
    except Exception:
        raise_csv_field_limit()
        return pd.read_csv(path, dtype=str, engine="python")


def sample_split(
    df: pd.DataFrame,
    n: int,
    seed: int,
    stratify_cols: list[str],
) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    if len(df) <= n:
        return df.copy()

    usable_cols = [c for c in stratify_cols if c in df.columns]
    if not usable_cols:
        return df.sample(n=n, random_state=seed).copy()

    # Proportional stratified sample by available columns.
    grouped = df.groupby(usable_cols, dropna=False, sort=False)
    sizes = grouped.size().reset_index(name="_count")
    sizes["_target"] = sizes["_count"] / sizes["_count"].sum() * n
    sizes["_floor"] = sizes["_target"].apply(math.floor).astype(int)
    sizes["_remainder"] = sizes["_target"] - sizes["_floor"]

    # Ensure non-empty strata get at least one row if possible.
    sizes["_sample_n"] = sizes["_floor"]
    remaining = n - int(sizes["_sample_n"].sum())

    # First allocate to largest remainders.
    sizes = sizes.sort_values(["_remainder", "_count"], ascending=False).reset_index(drop=True)
    i = 0
    while remaining > 0 and len(sizes) > 0:
        if sizes.loc[i, "_sample_n"] < sizes.loc[i, "_count"]:
            sizes.loc[i, "_sample_n"] += 1
            remaining -= 1
        i = (i + 1) % len(sizes)

    # If rounding somehow overshoots, trim from largest sampled strata.
    while int(sizes["_sample_n"].sum()) > n:
        idx = sizes.sort_values("_sample_n", ascending=False).index[0]
        sizes.loc[idx, "_sample_n"] -= 1

    out_parts = []
    for _, row in sizes.iterrows():
        sample_n = int(row["_sample_n"])
        if sample_n <= 0:
            continue

        mask = pd.Series(True, index=df.index)
        for col in usable_cols:
            val = row[col]
            if pd.isna(val):
                mask &= df[col].isna()
            else:
                mask &= df[col].fillna("").astype(str).eq(str(val))

        part = df[mask]
        if part.empty:
            continue

        out_parts.append(
            part.sample(
                n=min(sample_n, len(part)),
                random_state=seed + len(out_parts),
            )
        )

    if not out_parts:
        return df.sample(n=n, random_state=seed).copy()

    out = pd.concat(out_parts, ignore_index=False)

    # Top up if some strata were too small.
    if len(out) < n:
        remaining_df = df.drop(index=out.index, errors="ignore")
        if not remaining_df.empty:
            topup = remaining_df.sample(
                n=min(n - len(out), len(remaining_df)),
                random_state=seed + 999,
            )
            out = pd.concat([out, topup], ignore_index=False)

    # Trim if needed.
    if len(out) > n:
        out = out.sample(n=n, random_state=seed + 1000)

    return out.copy()


def _join_sections(row: pd.Series, cols: list[str]) -> str:
    parts = []
    for col in cols:
        value = row.get(col, "")
        value = "" if pd.isna(value) else str(value).strip()
        if value:
            parts.append(f"## {col}\n{value}")
    return "\n\n".join(parts)


def add_full_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "full_text" in out.columns:
        # New ordered-source exports must never be rebuilt from section buckets.
        out["full_text_chars"] = out["full_text"].fillna("").astype(str).str.len()
        return out

    section_cols = [
        "abstract", "introduction", "methods", "results",
        "discussion", "conclusion", "other",
    ]
    section_cols = [c for c in section_cols if c in out.columns]

    no_table_cols = [
        "abstract_no_tables", "introduction_no_tables", "methods_no_tables",
        "results_no_tables", "discussion_no_tables", "conclusion_no_tables",
        "other_no_tables",
    ]
    no_table_cols = [c for c in no_table_cols if c in out.columns]

    out["full_text"] = out.apply(lambda row: _join_sections(row, section_cols), axis=1)

    if no_table_cols:
        out["full_text_no_tables"] = out.apply(lambda row: _join_sections(row, no_table_cols), axis=1)
    else:
        out["full_text_no_tables"] = out["full_text"]

    out["full_text_chars"] = out["full_text"].fillna("").astype(str).str.len()
    out["full_text_no_tables_chars"] = out["full_text_no_tables"].fillna("").astype(str).str.len()

    return out


def add_debug_columns(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "debug_split", split_name)

    preferred_cols = [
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
        "full_text_no_tables",
        "full_text_chars",
        "full_text_no_tables_chars",
        "url",
        "doi",
        "journal",
        "year",
        "month",
        "day",
        "pub_date",
        "pub_date_precision",
        "pub_month_is_placeholder",
        "pub_day_is_placeholder",
        "pub_date_is_exact_day",
        "authors",
    ]

    cols = [c for c in preferred_cols if c in out.columns]
    rest = [c for c in out.columns if c not in cols]
    return out[cols + rest]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a small manual-debug sample from train/validation/test splits."
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/cardiology_two_topic_splits"),
        help="Directory containing train/validation/test split CSVs.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Sample from train_clean/validation_clean/test_clean instead of raw split files.",
    )
    parser.add_argument(
        "--rows-per-split",
        type=int,
        default=34,
        help="Rows to sample from each split. Default: 34.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/debug_samples/manual_debug_100_rows.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Optional JSON summary path. Defaults to OUT with .manifest.json suffix.",
    )
    args = parser.parse_args()

    split_names = ["train", "validation", "test"]
    parts = []
    summary = {
        "split_dir": str(args.split_dir),
        "clean": bool(args.clean),
        "rows_per_split": int(args.rows_per_split),
        "seed": int(args.seed),
        "inputs": {},
        "outputs": {},
    }

    for split_name in split_names:
        filename = f"{split_name}_clean.csv" if args.clean else f"{split_name}.csv"
        path = args.split_dir / filename
        if not path.exists():
            raise SystemExit(f"Missing split file: {path}")

        df = read_csv(path)
        sampled = sample_split(
            df=df,
            n=args.rows_per_split,
            seed=args.seed + split_names.index(split_name),
            stratify_cols=["topic_id", "label"],
        )
        sampled = add_full_text_columns(sampled)
        sampled = add_debug_columns(sampled, split_name)
        parts.append(sampled)

        summary["inputs"][split_name] = {
            "path": str(path),
            "rows": int(len(df)),
            "sampled_rows": int(len(sampled)),
            "topics": df["topic_id"].value_counts(dropna=False).to_dict() if "topic_id" in df.columns else {},
            "labels": df["label"].value_counts(dropna=False).to_dict() if "label" in df.columns else {},
            "sampled_topics": sampled["topic_id"].value_counts(dropna=False).to_dict() if "topic_id" in sampled.columns else {},
            "sampled_labels": sampled["label"].value_counts(dropna=False).to_dict() if "label" in sampled.columns else {},
        }

    out = pd.concat(parts, ignore_index=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    manifest_out = args.manifest_out or args.out.with_suffix(".manifest.json")
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    summary["outputs"] = {
        "csv": str(args.out),
        "manifest": str(manifest_out),
        "rows": int(len(out)),
        "topics": out["topic_id"].value_counts(dropna=False).to_dict() if "topic_id" in out.columns else {},
        "labels": out["label"].value_counts(dropna=False).to_dict() if "label" in out.columns else {},
        "splits": out["debug_split"].value_counts(dropna=False).to_dict(),
    }

    manifest_out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(summary["outputs"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
