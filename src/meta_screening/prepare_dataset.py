#!/usr/bin/env python3
"""Topic-aware grouped train/validation/test split and benchmark cleaning."""

from __future__ import annotations

import argparse
import calendar
import csv
import json
import os
import random
import sys
import re
from pathlib import Path

import pandas as pd

from .io_utils import retry_transient_io

def raise_csv_field_limit() -> None:
    """Allow pandas/python CSV engine to read large full-text fields."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


EVIDENCE_SYNTHESIS_TYPES = {
    "meta-analysis",
    "systematic-review",
    "review-article",
    "research-article; meta-analysis",
    "research-article; systematic-review",
    "review-article; meta-analysis",
    "review-article; systematic-review",
}



MAIN_BENCHMARK_ARTICLE_TYPES = {
    "research-article",
    "review-article",
}

def _text_or_empty(value: object) -> str:
    """Return scalar text without turning pandas missing values into ``"nan"``."""
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _norm_article_type(x: object) -> str:
    return _text_or_empty(x).strip().lower().replace("_", "-")

def _candidate_is_evidence_synthesis(row: pd.Series) -> bool:
    atype = row.get("article_type_norm", "")
    title = _text_or_empty(row.get("title", "")).lower()

    if atype in EVIDENCE_SYNTHESIS_TYPES:
        return True

    # Keep this deliberately conservative. Do not scan the whole abstract/body,
    # because many ordinary research articles mention systematic reviews.
    return ("systematic review" in title) or ("meta-analysis" in title) or ("meta analysis" in title)


def _strip_table_blocks(value: object) -> str:
    """Remove table blocks emitted by retrieval_core while preserving surrounding text."""
    s = _text_or_empty(value)

    # Full rendered table blocks.
    s = re.sub(
        r"\[TABLE_START:[^\]]*\].*?\[TABLE_END\]",
        " ",
        s,
        flags=re.S | re.I,
    )

    # Compact one-line table placeholders.
    s = re.sub(
        r"\[TABLE:[^\]]*\]",
        " ",
        s,
        flags=re.I,
    )

    # Normalize whitespace but keep paragraph-ish readability.
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# Vancouver-style numeric reference markers, e.g. "[12]", "[12,13]", "[12-15]".
# Requires the bracket to start with a digit, so it never matches non-numeric
# bracketed content such as "[TABLE_START: ...]" or "[Figure: ...]".
_CITATION_MARKER_RE = re.compile(
    r"\s*\[\s*\d+(?:\s*[,;]\s*\d+|\s*[-‒–]\s*\d+)*\s*\]"
)


def _strip_citation_markers(value: object) -> str:
    """Remove inline numeric citation markers left over from reference lists.

    Conservative on purpose: only strips brackets containing a purely numeric
    reference list (optionally comma/semicolon/dash separated), so it cannot
    touch table/figure placeholders or non-numeric bracketed text such as a
    bracketed confidence interval.
    """
    s = _text_or_empty(value)
    s = _CITATION_MARKER_RE.sub("", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _normalize_candidate_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize candidate publication date columns after parsing.

    If pub_date is YYYY-MM-DD, always populate year/month/day from it.
    When precision is year or month, month/day are placeholders and are flagged.
    """
    out = df.copy()

    for col in ["year", "month", "day", "pub_date", "pub_date_precision"]:
        if col not in out.columns:
            out[col] = ""

    out["pub_date"] = out["pub_date"].fillna("").astype(str).str.strip()
    out["pub_date_precision"] = out["pub_date_precision"].fillna("").astype(str).str.strip().str.lower()

    # If pub_date is missing but year exists, create a placeholder date.
    y = out["year"].fillna("").astype(str).str.extract(r"((?:19|20)\d{2})", expand=False).fillna("")
    m = out["month"].fillna("").astype(str).str.extract(r"(\d{1,2})", expand=False).fillna("")
    d = out["day"].fillna("").astype(str).str.extract(r"(\d{1,2})", expand=False).fillna("")

    m = m.apply(lambda x: f"{int(x):02d}" if str(x).isdigit() and 1 <= int(x) <= 12 else "")
    d = d.apply(lambda x: f"{int(x):02d}" if str(x).isdigit() and 1 <= int(x) <= 31 else "")

    missing_pub_date = out["pub_date"].eq("") & y.ne("")
    out.loc[missing_pub_date, "pub_date"] = (
        y[missing_pub_date] + "-"
        + m[missing_pub_date].where(m[missing_pub_date].ne(""), "01") + "-"
        + d[missing_pub_date].where(d[missing_pub_date].ne(""), "01")
    )

    missing_precision = out["pub_date_precision"].eq("")
    out.loc[missing_precision & y.ne("") & m.ne("") & d.ne(""), "pub_date_precision"] = "day"
    out.loc[missing_precision & y.ne("") & m.ne("") & d.eq(""), "pub_date_precision"] = "month"
    out.loc[missing_precision & y.ne("") & m.eq(""), "pub_date_precision"] = "year"

    parsed = out["pub_date"].str.extract(r"^((?:19|20)\d{2})-(\d{2})-(\d{2})$")
    valid = parsed[0].notna()

    out.loc[valid, "year"] = parsed.loc[valid, 0]
    out.loc[valid, "month"] = parsed.loc[valid, 1]
    out.loc[valid, "day"] = parsed.loc[valid, 2]

    # Flags so downstream code does not mistake placeholder 01/01 for exact dates.
    out["pub_month_is_placeholder"] = out["pub_date_precision"].eq("year")
    out["pub_day_is_placeholder"] = out["pub_date_precision"].isin(["year", "month"])
    out["pub_date_is_exact_day"] = out["pub_date_precision"].eq("day")

    return out


def _strip_citation_markers_from_sections(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    section_cols = [
        "abstract", "introduction", "methods", "results",
        "discussion", "conclusion", "discussion_conclusion", "other",
    ]
    for col in section_cols:
        if col in out.columns:
            out[col] = out[col].map(_strip_citation_markers)
    return out


def _add_no_table_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    section_cols = [
        "abstract", "introduction", "methods", "results",
        "discussion", "conclusion", "discussion_conclusion", "other",
    ]
    for col in section_cols:
        if col in out.columns:
            out[f"{col}_no_tables"] = out[col].map(_strip_table_blocks)
    return out

def _join_sections(row: pd.Series, cols: list[str]) -> str:
    parts = []
    for col in cols:
        value = row.get(col, "")
        value = "" if pd.isna(value) else str(value).strip()
        if value:
            parts.append(f"## {col}\n{value}")
    return "\n\n".join(parts)


def _add_full_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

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


def _label_counts(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {}
    return {str(k): int(v) for k, v in frame["label"].value_counts(dropna=False).to_dict().items()}

def _article_type_counts(frame: pd.DataFrame) -> dict:
    if frame.empty or "article_type_norm" not in frame.columns:
        return {}
    return {
        str(k): int(v)
        for k, v in frame["article_type_norm"].fillna("").value_counts(dropna=False).to_dict().items()
    }



def _balanced_group_split(meta_df: pd.DataFrame, val_frac: float, test_frac: float, seed: int):
    """Split meta-analysis groups while roughly balancing positive counts.

    The unit is meta_id. For n >= 3, validation and test are non-empty.
    """
    rng = random.Random(seed)

    records = meta_df[["meta_id", "positives", "rows"]].to_dict("records")
    rng.shuffle(records)
    records = sorted(records, key=lambda r: (int(r["positives"]), int(r["rows"])), reverse=True)

    n = len(records)
    if n == 0:
        return set(), set(), set()
    if n == 1:
        return {records[0]["meta_id"]}, set(), set()
    if n == 2:
        return {records[0]["meta_id"]}, set(), {records[1]["meta_id"]}

    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1
    n_train = n - n_val - n_test

    splits = {
        "train": {"capacity": n_train, "ids": [], "pos": 0, "rows": 0},
        "validation": {"capacity": n_val, "ids": [], "pos": 0, "rows": 0},
        "test": {"capacity": n_test, "ids": [], "pos": 0, "rows": 0},
    }

    # Greedy balancing: assign high-positive groups to the split with room and lowest positive load.
    for rec in records:
        candidates = [
            name for name, s in splits.items()
            if len(s["ids"]) < s["capacity"]
        ]
        chosen = min(
            candidates,
            key=lambda name: (
                splits[name]["pos"] / max(1, splits[name]["capacity"]),
                splits[name]["rows"] / max(1, splits[name]["capacity"]),
            ),
        )
        splits[chosen]["ids"].append(rec["meta_id"])
        splits[chosen]["pos"] += int(rec["positives"])
        splits[chosen]["rows"] += int(rec["rows"])

    return (
        set(splits["train"]["ids"]),
        set(splits["validation"]["ids"]),
        set(splits["test"]["ids"]),
    )


def _candidate_year_range(df: pd.DataFrame) -> dict:
    if df.empty or "year" not in df.columns:
        return {"min": None, "max": None}
    years = pd.to_numeric(df["year"], errors="coerce")
    if years.dropna().empty:
        return {"min": None, "max": None}
    return {"min": int(years.min()), "max": int(years.max())}


def _target_publication_bounds(
    value: object, target_month: object = ""
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Return earliest/latest target dates consistent with the public schema.

    Target MEDLINE month/year dates are stored with first-day placeholders.
    Exact non-first days remain exact; a first day is conservatively treated as
    month precision here. Retrieval itself retains the exact internal precision
    and applies the stricter ceiling before rows are written.
    """
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None, None
    stamp = pd.Timestamp(parsed)
    if stamp.day != 1:
        return stamp, stamp
    if not _text_or_empty(target_month).strip():
        return pd.Timestamp(stamp.year, 1, 1), pd.Timestamp(stamp.year, 12, 31)
    return (
        pd.Timestamp(stamp.year, stamp.month, 1),
        pd.Timestamp(stamp.year, stamp.month, calendar.monthrange(stamp.year, stamp.month)[1]),
    )


def _target_publication_ceiling(
    value: object, target_month: object = ""
) -> pd.Timestamp | None:
    """Backward-compatible helper returning the latest possible target date."""
    return _target_publication_bounds(value, target_month)[1]


def _candidate_publication_interval(row: pd.Series) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    parsed = pd.to_datetime(row.get("pub_date", ""), errors="coerce")
    precision = _text_or_empty(row.get("pub_date_precision", "")).strip().lower()
    if pd.isna(parsed) or precision not in {"day", "month", "year"}:
        return None, None

    stamp = pd.Timestamp(parsed)
    if precision == "day":
        return stamp, stamp
    if precision == "month":
        return (
            pd.Timestamp(stamp.year, stamp.month, 1),
            pd.Timestamp(
                stamp.year,
                stamp.month,
                calendar.monthrange(stamp.year, stamp.month)[1],
            ),
        )
    return pd.Timestamp(stamp.year, 1, 1), pd.Timestamp(stamp.year, 12, 31)


def _candidate_temporal_integrity(df: pd.DataFrame) -> dict:
    """Audit citation-aware candidate timing without changing any rows."""
    counts = {
        "rows_checked": int(len(df)),
        "missing_or_invalid_target_dates": 0,
        "missing_or_invalid_candidate_dates": 0,
        "positive_candidates_not_certainly_available_by_target": 0,
        "negative_candidates_not_certainly_available_by_target": 0,
    }
    examples: list[dict] = []

    for _, row in df.iterrows():
        target_floor, target_ceiling = _target_publication_bounds(
            row.get("target_meta_pub_date", ""), row.get("target_meta_month", "")
        )
        candidate_earliest, candidate_latest = _candidate_publication_interval(row)
        reason = ""
        if target_floor is None or target_ceiling is None:
            counts["missing_or_invalid_target_dates"] += 1
            reason = "missing_or_invalid_target_date"
        elif candidate_earliest is None or candidate_latest is None:
            counts["missing_or_invalid_candidate_dates"] += 1
            reason = "missing_or_invalid_candidate_date"
        elif int(row.get("label", 0)) == 1 and candidate_latest > target_floor:
            counts["positive_candidates_not_certainly_available_by_target"] += 1
            reason = "positive_not_certainly_available_by_target"
        elif int(row.get("label", 0)) == 0 and candidate_latest > target_floor:
            counts["negative_candidates_not_certainly_available_by_target"] += 1
            reason = "negative_not_certainly_available_by_target"

        if reason and len(examples) < 20:
            examples.append(
                {
                    "reason": reason,
                    "meta_id": _text_or_empty(row.get("meta_id", "")),
                    "target_meta_pmid": _text_or_empty(row.get("target_meta_pmid", "")),
                    "target_meta_pub_date": _text_or_empty(row.get("target_meta_pub_date", "")),
                    "pmid": _text_or_empty(row.get("pmid", "")),
                    "pub_date": _text_or_empty(row.get("pub_date", "")),
                    "pub_date_precision": _text_or_empty(row.get("pub_date_precision", "")),
                    "label": str(int(row.get("label", 0))),
                }
            )

    failures = {key: value for key, value in counts.items() if key != "rows_checked" and value}
    return {
        **counts,
        "passed": not failures,
        "failures": failures,
        "examples": examples,
        "policy": {
            "positive": "candidate latest possible publication must be on or before target floor",
            "negative": "candidate latest possible publication must be on or before target floor",
        },
    }


SECTION_COLS = [
    "abstract", "introduction", "methods", "results",
    "discussion", "conclusion", "discussion_conclusion", "other",
]


def _join_text_sections(row: pd.Series, cols: list[str], labels: list[str] | None = None) -> str:
    parts = []
    labels = labels or cols
    for col, label in zip(cols, labels):
        value = row.get(col, "")
        value = "" if pd.isna(value) else str(value).strip()
        if value:
            parts.append(f"## {label}\n{value}")
    return "\n\n".join(parts)


def _add_merged_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    from .text_fields import add_merged_text_fields
    return add_merged_text_fields(df)


def _add_benchmark_usable_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in SECTION_COLS:
        if col not in out.columns:
            out[col] = ""
        out[f"{col}_chars"] = out[col].fillna("").astype(str).str.len()

    out["has_abstract"] = out["abstract_chars"] >= 100
    out["has_intro"] = out["introduction_chars"] >= 300
    out["has_methods"] = out["methods_chars"] >= 300
    out["has_results"] = out["results_chars"] >= 300
    out["has_discussion"] = out["discussion_chars"] >= 300
    out["has_conclusion"] = out["conclusion_chars"] >= 300
    out["has_canonical_body"] = (
        out["has_intro"]
        | out["has_methods"]
        | out["has_results"]
        | out["has_discussion"]
        | out["has_conclusion"]
    )
    out["canonical_body_chars"] = (
        out["introduction_chars"]
        + out["methods_chars"]
        + out["results_chars"]
        + out["discussion_chars"]
        + out["conclusion_chars"]
    )
    out["other_dominant"] = out["other_chars"] > out["canonical_body_chars"]
    out["other_huge"] = out["other_chars"] >= 25000
    out["benchmark_usable_strict"] = (
        out["has_abstract"]
        & ((out["full_text"].fillna("").str.len() - out["abstract_chars"]) >= 500)
    )
    return out


def _make_leakage_safe_meta_components(topic_df: pd.DataFrame) -> dict:
    """Map each meta_id to a connected component.

    Two target meta-analyses are placed in the same component if they share at
    least one candidate PMID. Splitting components rather than individual
    meta_ids prevents the same candidate paper text from appearing across
    train/validation/test.
    """
    meta_ids = [str(x) for x in topic_df["meta_id"].dropna().unique()]
    parent = {m: m for m in meta_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pmid_col = topic_df["pmid"].fillna("").astype(str).str.strip()
    tmp = topic_df.assign(_pmid_for_component=pmid_col)
    tmp = tmp[tmp["_pmid_for_component"].ne("")]

    for _, g in tmp.groupby("_pmid_for_component"):
        mids = [str(x) for x in g["meta_id"].dropna().unique()]
        if len(mids) > 1:
            first = mids[0]
            for other in mids[1:]:
                union(first, other)

    root_to_component = {}
    meta_to_component = {}
    for m in sorted(meta_ids):
        root = find(m)
        if root not in root_to_component:
            root_to_component[root] = f"component_{len(root_to_component) + 1}"
        meta_to_component[m] = root_to_component[root]

    return meta_to_component


def prepare_dataset(
    input_csv: Path,
    out_dir: Path,
    cutoff: str,
    group_col: str = "meta_id",
    topic_col: str = "topic_id",
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    min_meta_analyses_per_topic: int = 3,
    benchmark_profile: str = "biomed",
    split_manifest: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    raise_csv_field_limit()
    # Preserve empty CSV cells as empty strings. With pandas' default NA
    # inference, later scalar cleaners can accidentally serialize missing
    # sections as the literal text "nan" and inject that token into merged
    # full-text fields.
    df = retry_transient_io(
        lambda: pd.read_csv(
            input_csv, dtype=str, engine="python", keep_default_na=False
        ),
        description=f"read raw dataset {input_csv}",
    )

    required = {
        group_col,
        topic_col,
        "topic_name",
        "topic_research_question",
        "topic_query",
        "llm_model",
        "label",
        "article_type",
        "target_meta_pmid",
        "target_meta_title",
        "target_meta_pub_date",
        "pmid",
        "research_question",
        "title",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")

    if group_col != "meta_id":
        df["meta_id"] = df[group_col]
    if topic_col != "topic_id":
        df["topic_id"] = df[topic_col]

    label_text = df["label"].fillna("").astype(str).str.strip()
    invalid_labels = ~label_text.isin(["0", "1"])
    if invalid_labels.any():
        examples = label_text[invalid_labels].value_counts(dropna=False).head(10).to_dict()
        raise ValueError(
            "Labels must be explicitly encoded as 0 or 1; refusing to coerce "
            f"invalid values to negatives. Invalid rows={int(invalid_labels.sum())}, "
            f"examples={examples}"
        )
    df["label"] = label_text.astype(int)

    for field in [
        "meta_id", "topic_id", "target_meta_pmid", "pmid", "research_question",
        "target_meta_title", "title",
    ]:
        missing_values = df[field].fillna("").astype(str).str.strip().eq("")
        if missing_values.any():
            raise ValueError(
                f"Required field {field!r} is empty in {int(missing_values.sum())} rows."
            )

    duplicate_pairs = df.duplicated(["meta_id", "pmid"], keep=False)
    if duplicate_pairs.any():
        examples = (
            df.loc[duplicate_pairs, ["meta_id", "pmid"]]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            "Duplicate (meta_id, pmid) candidate pairs violate the benchmark grain. "
            f"Affected rows={int(duplicate_pairs.sum())}, examples={examples}"
        )

    candidate_is_target = (
        df["pmid"].astype(str).str.strip()
        == df["target_meta_pmid"].astype(str).str.strip()
    )
    if candidate_is_target.any():
        raise ValueError(
            "A target review cannot also be one of its own candidate papers. "
            f"Affected rows={int(candidate_is_target.sum())}"
        )

    stable_target_fields = [
        "topic_id", "target_meta_pmid", "target_meta_title",
        "target_meta_pub_date", "research_question",
    ]
    inconsistent = {}
    for field in stable_target_fields:
        counts = df.groupby("meta_id")[field].nunique(dropna=False)
        bad_ids = [str(value) for value in counts[counts != 1].index[:10]]
        if bad_ids:
            inconsistent[field] = bad_ids
    if inconsistent:
        raise ValueError(
            "Target-level fields must be constant within each meta_id. "
            f"Inconsistent groups={inconsistent}"
        )

    df["target_meta_pub_date"] = pd.to_datetime(df["target_meta_pub_date"], errors="coerce")
    cutoff_dt = pd.Timestamp(cutoff)

    before_cutoff = df[
        df["target_meta_pub_date"].isna() | (df["target_meta_pub_date"] < cutoff_dt)
    ].copy()

    df = df[
        df["target_meta_pub_date"].notna() & (df["target_meta_pub_date"] >= cutoff_dt)
    ].copy()

    if df.empty:
        raise ValueError("No rows remain after target-meta cutoff.")

    df["article_type_norm"] = df["article_type"].map(_norm_article_type)
    df["candidate_is_evidence_synthesis"] = df.apply(_candidate_is_evidence_synthesis, axis=1)

    if "discussion_conclusion" not in df.columns:
        discussion = df["discussion"] if "discussion" in df.columns else pd.Series("", index=df.index)
        conclusion = df["conclusion"] if "conclusion" in df.columns else pd.Series("", index=df.index)
        df["discussion_conclusion"] = (
            discussion.fillna("").astype(str)
            + "\n\n"
            + conclusion.fillna("").astype(str)
        ).str.strip()

    # Keep original numeric brackets and source-ordered full text.
    df = _normalize_candidate_dates(df)
    df = _add_merged_text_columns(df)
    df = _add_benchmark_usable_columns(df)

    profile = (benchmark_profile or "biomed").strip().lower()
    if profile != "biomed":
        raise ValueError("Only the biomed benchmark profile is supported")
    clean_article_types = MAIN_BENCHMARK_ARTICLE_TYPES
    temporal_integrity = _candidate_temporal_integrity(df)
    temporal_integrity["enforced"] = True
    if not temporal_integrity["passed"]:
        raise ValueError(
            "Candidate temporal-integrity gate failed; rebuild retrieval with "
            f"the per-target date ceiling. Counts: {temporal_integrity['failures']}"
        )

    frozen = None
    manifest_sha = None
    if split_manifest is not None:
        import hashlib
        manifest_path = Path(split_manifest)
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        frozen = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        keys = [group_col, topic_col, "target_meta_pmid"]
        if not set([*keys, "split"]).issubset(frozen.columns):
            raise ValueError("Frozen split manifest is missing identity/split columns")
        if frozen[group_col].duplicated().any() or not frozen["split"].isin(["train", "validation", "test"]).all():
            raise ValueError("Frozen split manifest has duplicate groups or invalid splits")
        identities = df[keys].drop_duplicates().astype(str)
        if set(map(tuple, identities.values)) != set(map(tuple, frozen[keys].values)):
            raise ValueError("Frozen split manifest identities differ from the input cohort")

    train_ids = set()
    val_ids = set()
    test_ids = set()
    topic_split_rows = []
    underpowered_topics = {}

    for topic_id, topic_df in df.groupby("topic_id"):
        meta_df = (
            topic_df.groupby("meta_id")
            .agg(
                topic_name=("topic_name", "first"),
                rows=("label", "size"),
                positives=("label", "sum"),
                negatives=("label", lambda s: int((s == 0).sum())),
                target_meta_pmid=("target_meta_pmid", "first"),
                target_meta_title=("target_meta_title", "first"),
                target_meta_pub_date=("target_meta_pub_date", "first"),
            )
            .reset_index()
        )

        if len(meta_df) < min_meta_analyses_per_topic:
            underpowered_topics[str(topic_id)] = {
                "accepted_meta_analyses": int(len(meta_df)),
                "required_meta_analyses": int(min_meta_analyses_per_topic),
                "reason": "Too few accepted target meta-analysis groups for per-topic train/validation/test split.",
            }

        if frozen is None:
            t_train, t_val, t_test = _balanced_group_split(
                meta_df=meta_df,
                val_frac=val_frac,
                test_frac=test_frac,
                seed=seed,
            )
        else:
            assignments = frozen[frozen[topic_col] == str(topic_id)]
            t_train, t_val, t_test = (
                set(assignments.loc[assignments["split"] == name, group_col])
                for name in ("train", "validation", "test")
            )

        train_ids |= t_train
        val_ids |= t_val
        test_ids |= t_test

        for _, row in meta_df.iterrows():
            mid = row["meta_id"]
            split = "train" if mid in t_train else ("validation" if mid in t_val else "test")
            d = row.to_dict()
            d["topic_id"] = topic_id
            d["split"] = split
            topic_split_rows.append(d)

    train_all = df[df["meta_id"].isin(train_ids)].copy()
    validation = df[df["meta_id"].isin(val_ids)].copy()
    test = df[df["meta_id"].isin(test_ids)].copy()

    assert set(train_all["meta_id"]).isdisjoint(set(validation["meta_id"]))
    assert set(train_all["meta_id"]).isdisjoint(set(test["meta_id"]))
    assert set(validation["meta_id"]).isdisjoint(set(test["meta_id"]))

    # Candidate-paper leakage control:
    # Preserve the target-meta split, then remove rows from validation/test if
    # the same candidate PMID already appears in an earlier split.
    # Raw CSV remains unchanged; pruning affects benchmark split files only.
    def _pmid_set(frame: pd.DataFrame) -> set:
        if frame.empty or "pmid" not in frame.columns:
            return set()
        return set(frame["pmid"].dropna().astype(str).str.strip()) - {""}

    leakage_pruning_report = {
        "policy": "post_meta_split_prune_validation_and_test_candidate_pmids",
        "train_rows_before": int(len(train_all)),
        "validation_rows_before": int(len(validation)),
        "test_rows_before": int(len(test)),
    }

    train_pmids = _pmid_set(train_all)

    validation_before = len(validation)
    validation = validation[
        ~validation["pmid"].fillna("").astype(str).str.strip().isin(train_pmids)
    ].copy()
    validation_removed = validation_before - len(validation)

    validation_pmids = _pmid_set(validation)

    test_before = len(test)
    test = test[
        ~test["pmid"].fillna("").astype(str).str.strip().isin(train_pmids | validation_pmids)
    ].copy()
    test_removed = test_before - len(test)

    leakage_pruning_report.update({
        "validation_rows_removed_due_to_train_pmid_overlap": int(validation_removed),
        "test_rows_removed_due_to_train_or_validation_pmid_overlap": int(test_removed),
        "train_rows_after": int(len(train_all)),
        "validation_rows_after": int(len(validation)),
        "test_rows_after": int(len(test)),
    })

    def drop_single_class_targets(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        if frame.empty:
            return frame.copy(), {
                "meta_ids_removed": [], "meta_ids_removed_count": 0, "rows_removed": 0
            }
        labels_by_meta = frame.groupby("meta_id")["label"].agg(lambda values: set(values))
        invalid_ids = sorted(
            str(meta_id)
            for meta_id, labels in labels_by_meta.items()
            if not {0, 1}.issubset(labels)
        )
        before = len(frame)
        kept = frame[~frame["meta_id"].astype(str).isin(invalid_ids)].copy()
        return kept, {
            "meta_ids_removed": invalid_ids,
            "meta_ids_removed_count": len(invalid_ids),
            "rows_removed": int(before - len(kept)),
            "reason": "A ranking group must retain at least one cited positive and one hard negative.",
        }

    train_all, train_single_class = drop_single_class_targets(train_all)
    validation, validation_single_class = drop_single_class_targets(validation)
    test, test_single_class = drop_single_class_targets(test)
    single_class_pruning_report = {
        "train": train_single_class,
        "validation": validation_single_class,
        "test": test_single_class,
    }

    # Citation-conditioned relevance is the same task in every split. Candidate
    # evidence syntheses are retained and flagged uniformly; configured clean
    # article types and usability rules below are also applied identically.
    train = train_all.copy()

    if clean_article_types is None:
        train_clean = train[train["benchmark_usable_strict"]].copy()
        validation_clean = validation[validation["benchmark_usable_strict"]].copy()
        test_clean = test[test["benchmark_usable_strict"]].copy()
    else:
        train_clean = train[
            train["article_type_norm"].isin(clean_article_types)
            & train["benchmark_usable_strict"]
        ].copy()
        validation_clean = validation[
            validation["article_type_norm"].isin(clean_article_types)
            & validation["benchmark_usable_strict"]
        ].copy()
        test_clean = test[
            test["article_type_norm"].isin(clean_article_types)
            & test["benchmark_usable_strict"]
        ].copy()

    train_clean, train_clean_single_class = drop_single_class_targets(train_clean)
    validation_clean, validation_clean_single_class = drop_single_class_targets(validation_clean)
    test_clean, test_clean_single_class = drop_single_class_targets(test_clean)
    clean_single_class_pruning_report = {
        "train": train_clean_single_class,
        "validation": validation_clean_single_class,
        "test": test_clean_single_class,
    }

    paths = {
        "train_csv": out_dir / "train.csv",
        "validation_csv": out_dir / "validation.csv",
        "test_csv": out_dir / "test.csv",
        "train_clean_csv": out_dir / "train_clean.csv",
        "validation_clean_csv": out_dir / "validation_clean.csv",
        "test_clean_csv": out_dir / "test_clean.csv",
        "before_cutoff_target_metas_csv": out_dir / "before_cutoff_target_metas.csv",
        "meta_split_manifest_csv": out_dir / "meta_split_manifest.csv",
        "report_json": out_dir / "split_report.json",
    }

    def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
        temporary = path.with_name(path.name + ".split-tmp")
        try:
            retry_transient_io(
                lambda: frame.to_csv(temporary, index=False),
                description=f"write split {path}",
            )
            retry_transient_io(
                lambda: os.replace(temporary, path),
                description=f"commit split {path}",
            )
        finally:
            if temporary.exists():
                temporary.unlink()

    write_csv_atomic(train, paths["train_csv"])
    write_csv_atomic(validation, paths["validation_csv"])
    write_csv_atomic(test, paths["test_csv"])
    write_csv_atomic(train_clean, paths["train_clean_csv"])
    write_csv_atomic(validation_clean, paths["validation_clean_csv"])
    write_csv_atomic(test_clean, paths["test_clean_csv"])
    write_csv_atomic(before_cutoff, paths["before_cutoff_target_metas_csv"])

    manifest = pd.DataFrame(topic_split_rows)
    released_meta_ids = {
        str(value)
        for frame in [train_clean, validation_clean, test_clean]
        for value in frame["meta_id"].dropna().astype(str)
    }
    if not manifest.empty:
        manifest = manifest[manifest["meta_id"].astype(str).isin(released_meta_ids)].copy()
    write_csv_atomic(manifest, paths["meta_split_manifest_csv"])

    def topic_counts(frame: pd.DataFrame) -> dict:
        if frame.empty:
            return {}
        return {
            str(k): int(v)
            for k, v in frame["topic_id"].value_counts(dropna=False).to_dict().items()
        }

    report = {
        "input_csv": str(input_csv),
        "cutoff": cutoff,
        "cutoff_applies_to": "target_meta_pub_date",
        "split_unit": "meta_id",
        "topic_split_unit": "topic_id",
        "candidate_pmid_leakage_policy": "post_split_pruning",
        "seed": seed,
        "fractions": {
            "train": 1.0 - val_frac - test_frac,
            "validation": val_frac,
            "test": test_frac,
        },
        "underpowered_topics": underpowered_topics,
        "leakage_pruning_report": leakage_pruning_report,
        "single_class_target_pruning_report": single_class_pruning_report,
        "clean_single_class_target_pruning_report": clean_single_class_pruning_report,
        "min_meta_analyses_per_topic": int(min_meta_analyses_per_topic),
        "rules": {
            "candidate_paper_dates_are_filtered_per_target": True,
            "candidate_temporal_policy": temporal_integrity.get("policy", {}),
            "target_meta_before_cutoff_skipped": True,
            "split_per_topic": True,
            "candidate_article_type_preserved": True,
            "candidate_evidence_synthesis_flagged": True,
            "candidate_evidence_synthesis_policy": "retained_and_flagged_uniformly",
            "positive_label_definition": "successfully resolved paper cited by the target review",
            "negative_label_definition": "temporally eligible PubMed hard negative not cited by the target review",
            "task_definition": "citation_conditioned_relevance_prioritization",
            "clean_benchmark_article_types": (
                sorted(clean_article_types) if clean_article_types is not None else ["*"]
            ),
            "benchmark_profile": profile,
            "clean_benchmark_files_created": True,
            "no_meta_id_overlap_across_train_validation_test": True,
            "every_released_meta_id_has_both_labels": True,
        },
        "candidate_temporal_integrity": temporal_integrity,
        "benchmark_usability": {
            "raw_strict_usable": int(df["benchmark_usable_strict"].sum()),
            "raw_strict_unusable": int((~df["benchmark_usable_strict"]).sum()),
            "train_strict_unusable": int((~train["benchmark_usable_strict"]).sum()),
            "validation_strict_unusable": int((~validation["benchmark_usable_strict"]).sum()),
            "test_strict_unusable": int((~test["benchmark_usable_strict"]).sum()),
            "train_clean_strict_unusable": int((~train_clean["benchmark_usable_strict"]).sum()) if len(train_clean) else 0,
            "validation_clean_strict_unusable": int((~validation_clean["benchmark_usable_strict"]).sum()) if len(validation_clean) else 0,
            "test_clean_strict_unusable": int((~test_clean["benchmark_usable_strict"]).sum()) if len(test_clean) else 0,
        },
        "rows": {
            "eligible_after_target_meta_cutoff": int(len(df)),
            "before_cutoff_target_meta_rows_skipped": int(len(before_cutoff)),
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
            "train_clean": int(len(train_clean)),
            "validation_clean": int(len(validation_clean)),
            "test_clean": int(len(test_clean)),
        },
        "meta_ids": {
            "eligible_after_target_meta_cutoff": int(df["meta_id"].nunique()),
            "before_cutoff_target_metas_skipped": int(before_cutoff["meta_id"].nunique()),
            "train": int(train_all["meta_id"].nunique()),
            "validation": int(validation["meta_id"].nunique()),
            "test": int(test["meta_id"].nunique()),
            "train_clean": int(train_clean["meta_id"].nunique()),
            "validation_clean": int(validation_clean["meta_id"].nunique()),
            "test_clean": int(test_clean["meta_id"].nunique()),
        },
        "topic_counts": {
            "raw": topic_counts(df),
            "train": topic_counts(train),
            "validation": topic_counts(validation),
            "test": topic_counts(test),
            "train_clean": topic_counts(train_clean),
            "validation_clean": topic_counts(validation_clean),
            "test_clean": topic_counts(test_clean),
        },
        "label_counts": {
            "train": _label_counts(train),
            "validation": _label_counts(validation),
            "test": _label_counts(test),
            "train_clean": _label_counts(train_clean),
            "validation_clean": _label_counts(validation_clean),
            "test_clean": _label_counts(test_clean),
        },
        "article_type_counts": {
            "train": _article_type_counts(train),
            "validation": _article_type_counts(validation),
            "test": _article_type_counts(test),
        },
        "candidate_year_ranges": {
            "train": _candidate_year_range(train),
            "validation": _candidate_year_range(validation),
            "test": _candidate_year_range(test),
        },
        "paths": {k: str(v) for k, v in paths.items()},
    }

    paths["report_json"].write_text(json.dumps(report, indent=2, sort_keys=True))
    if manifest_sha is not None:
        report["split_manifest_sha256"] = manifest_sha
        (out_dir / "split_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cutoff", default="2024-01-01")
    parser.add_argument("--group-col", default="meta_id")
    parser.add_argument("--topic-col", default="topic_id")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-meta-analyses-per-topic", type=int, default=3)
    parser.add_argument(
        "--benchmark-profile",
        default="biomed",
        choices=["biomed"],
    )
    args = parser.parse_args()

    report = prepare_dataset(
        input_csv=args.input,
        out_dir=args.out_dir,
        cutoff=args.cutoff,
        group_col=args.group_col,
        topic_col=args.topic_col,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        min_meta_analyses_per_topic=args.min_meta_analyses_per_topic,
        benchmark_profile=args.benchmark_profile,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
