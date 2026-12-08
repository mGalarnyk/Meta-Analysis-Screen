"""Audit split text for possible truncation without changing dataset rows."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
from pandas.errors import ParserError

from .io_utils import retry_transient_io
from .prepare_dataset import _strip_citation_markers


SECTION_COLS = [
    "abstract", "introduction", "methods", "results",
    "discussion", "conclusion", "other",
]
_CLEAN_END_CHARS = set('.!?)]}"\'’”')


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def read_csv(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    selected = usecols
    if usecols is not None:
        def read_header() -> list[str]:
            with path.open("r", encoding="utf-8-sig", newline="") as source:
                return next(csv.reader(source))

        header = retry_transient_io(
            read_header, description=f"read CSV header {path}"
        )
        selected = [column for column in usecols if column in header]

    def read_with(engine: str) -> pd.DataFrame:
        return retry_transient_io(
            lambda: pd.read_csv(
                path,
                dtype=str,
                engine=engine,
                keep_default_na=False,
                usecols=selected,
            ),
            description=f"read truncation-audit columns from {path}",
        )

    try:
        return read_with("c")
    except ParserError:
        raise_csv_field_limit()
        return read_with("python")


def _ends_cleanly(text: str) -> bool:
    value = (text or "").rstrip()
    if not value or value.endswith("[TABLE_END]"):
        return True
    return value[-1] in _CLEAN_END_CHARS


def _row_char_total(row: pd.Series, cols: list[str]) -> int:
    total = 0
    for col in cols:
        value = row.get(col, "")
        if isinstance(value, str):
            total += len(value)
    return total


def _cleaned_raw_char_total(row: pd.Series, cols: list[str]) -> int:
    """Measure raw sections after the same documented citation cleanup as splits."""
    return sum(len(_strip_citation_markers(row.get(col, ""))) for col in cols)


def flag_heuristic_endings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    check_cols = [
        col
        for col in ["full_text_no_tables", "full_text", "conclusion", "abstract"]
        if col in out.columns
    ]
    flags = []
    reasons = []
    for _, row in out.iterrows():
        row_reasons = [
            f"{col}_ends_without_terminal_punctuation"
            for col in check_cols
            if isinstance(row.get(col, ""), str)
            and row[col].strip()
            and not _ends_cleanly(row[col])
        ]
        flags.append(bool(row_reasons))
        reasons.append(";".join(row_reasons))
    out["possible_truncation_heuristic"] = flags
    out["possible_truncation_heuristic_reasons"] = reasons
    return out


def cross_check_against_raw(
    df: pd.DataFrame,
    raw_df: pd.DataFrame,
    min_ratio: float,
) -> pd.DataFrame:
    out = df.copy()
    raw_lookup: dict[tuple[str, str], int] = {}
    ordered_lookup = {}
    for _, row in raw_df.iterrows():
        key = (str(row.get("meta_id", "")), str(row.get("pmid", "")))
        raw_lookup[key] = _cleaned_raw_char_total(row, SECTION_COLS)
        if isinstance(row.get("full_text"), str) and row["full_text"]:
            ordered_lookup[key] = row["full_text"]

    ratios = []
    flags = []
    for _, row in out.iterrows():
        key = (str(row.get("meta_id", "")), str(row.get("pmid", "")))
        raw_total = raw_lookup.get(key)
        split_total = _row_char_total(row, SECTION_COLS)
        if not raw_total:
            ratios.append(None)
            flags.append(False)
            continue
        if key in ordered_lookup:
            source = ordered_lookup[key]
            candidate = row.get("full_text", "")
            ratio = len(candidate) / len(source)
            flags.append(candidate != source)
        else:
            ratio = split_total / raw_total
            flags.append(ratio < min_ratio)
        ratios.append(round(ratio, 4))
    out["raw_char_ratio"] = ratios
    out["possible_truncation_vs_raw"] = flags
    return out


def _combined_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    if "possible_truncation_heuristic" in df.columns:
        mask = mask | df["possible_truncation_heuristic"]
    if "possible_truncation_vs_raw" in df.columns:
        mask = mask | df["possible_truncation_vs_raw"]
    return mask


def summarize(df: pd.DataFrame, name: str) -> dict:
    if df.empty:
        return {"name": name, "rows": 0}
    mask = _combined_mask(df)
    return {
        "name": name,
        "rows": int(len(df)),
        "flagged_heuristic": (
            int(df["possible_truncation_heuristic"].sum())
            if "possible_truncation_heuristic" in df.columns else None
        ),
        "flagged_vs_raw": (
            int(df["possible_truncation_vs_raw"].sum())
            if "possible_truncation_vs_raw" in df.columns else None
        ),
        "flagged_total": int(mask.sum()),
        "flagged_pct": round(100 * mask.sum() / len(df), 2),
    }


def build_report(
    *,
    split_dir: Path,
    raw: Path | None,
    splits: list[str],
    min_ratio: float,
    flagged_out_dir: Path | None = None,
) -> dict:
    raw_df = None
    if raw:
        if raw.exists():
            raw_df = read_csv(raw, ["meta_id", "pmid", *SECTION_COLS, "full_text"])
        else:
            print(f"[warn] --raw given but not found: {raw}; skipping raw cross-check.")

    report = {
        "split_dir": str(split_dir),
        "raw": str(raw) if raw else None,
        "min_ratio": min_ratio,
        "splits": [],
    }
    for split in splits:
        path = split_dir / f"{split}.csv"
        if not path.exists():
            report["splits"].append({"name": split, "rows": 0, "exists": False})
            continue
        audit_columns = [
            "meta_id", "pmid", *SECTION_COLS,
            "full_text_no_tables", "full_text",
        ]
        df = read_csv(path, None if flagged_out_dir else audit_columns)
        if df.empty:
            report["splits"].append({"name": split, "rows": 0})
            continue
        df = flag_heuristic_endings(df)
        if raw_df is not None:
            df = cross_check_against_raw(df, raw_df, min_ratio=min_ratio)
        summary = summarize(df, split)
        report["splits"].append(summary)
        print(json.dumps(summary, indent=2))
        if flagged_out_dir:
            flagged = df[_combined_mask(df)]
            if not flagged.empty:
                flagged_out_dir.mkdir(parents=True, exist_ok=True)
                out_path = flagged_out_dir / f"{split}_possible_truncation.csv"
                flagged.to_csv(out_path, index=False)
                print(f"[flagged] wrote {len(flagged)} rows -> {out_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=None)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument(
        "--splits", nargs="+",
        default=[
            "train", "validation", "test",
            "train_clean", "validation_clean", "test_clean",
        ],
    )
    parser.add_argument("--min-ratio", type=float, default=0.90)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--flagged-out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    report = build_report(
        split_dir=args.split_dir,
        raw=args.raw,
        splits=args.splits,
        min_ratio=args.min_ratio,
        flagged_out_dir=args.flagged_out_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"report": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
