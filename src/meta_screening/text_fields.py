from __future__ import annotations

import math
from typing import Iterable

import pandas as pd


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

DEFAULT_TOKEN_TEXT_COLS = ["title", *SECTION_COLS, "discussion_conclusion", "title_abstract", "full_text"]
MISSING_TEXT = r"(?i)\s*(?:nan|<na>|none|null|na|n/a)?\s*"
HEADING_ONLY = r"(?:\s*#{1,6}[ \t]+[^\r\n]+)+\s*"


def section_is_missing(column: pd.Series) -> pd.Series:
    """Heading markers alone provide no evidence for a section ablation."""
    values = column.astype("string")
    return values.str.fullmatch(MISSING_TEXT, na=True) | values.str.fullmatch(HEADING_ONLY, na=False)


def clean_value(value: object) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def join_sections(row: pd.Series, cols: list[str], labels: list[str] | None = None) -> str:
    parts = []
    labels = labels or cols
    for col, label in zip(cols, labels):
        value = clean_value(row.get(col, ""))
        if value:
            parts.append(f"## {label}\n{value}")
    return "\n\n".join(parts)


def add_merged_text_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = drop_no_tables(df.copy())
    for col in SECTION_COLS + ["title"]:
        if col not in out.columns:
            out[col] = ""
    title = out["title"].fillna("").astype(str).str.strip()
    abstract = out["abstract"].fillna("").astype(str).str.strip()
    out["title_abstract"] = ("## title\n" + title + "\n\n## abstract\n" + abstract).str.strip()
    if "full_text" not in out.columns:
        raise ValueError("Source-ordered full_text is missing. Reparse source XML; section buckets cannot recover order.")
    out["full_text"] = out["full_text"].fillna("").astype(str)
    for col in ["title_abstract", "full_text"]:
        out[f"{col}_chars"] = out[col].str.len()
    return out


def load_llama3_tokenizer(tokenizer_name_or_path: str):
    try:
        from transformers import AutoTokenizer
    except Exception as e:
        raise RuntimeError(
            "transformers is required for Llama 3 token counts. "
            "Install from environment.yml, then rerun."
        ) from e

    common = {
        "use_fast": True,
        "trust_remote_code": False,
    }
    try:
        # `doctor` resolves/downloads the tokenizer before a long build starts.
        # Prefer that cached snapshot here so finalization cannot fail hours later
        # because Hugging Face is temporarily unavailable.
        return AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            local_files_only=True,
            **common,
        )
    except OSError:
        return AutoTokenizer.from_pretrained(tokenizer_name_or_path, **common)


def token_lengths(texts: Iterable[str], tokenizer, batch_size: int = 64) -> list[int]:
    output: list[int] = []
    batch: list[str] = []

    def flush() -> None:
        nonlocal batch
        if not batch:
            return
        encoded = tokenizer(
            batch,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )
        output.extend(len(ids) for ids in encoded["input_ids"])
        batch = []

    for value in texts:
        batch.append(clean_value(value))
        if len(batch) >= batch_size:
            flush()

    flush()
    return output


def add_llama3_token_counts(
    df: pd.DataFrame,
    tokenizer_name_or_path: str,
    batch_size: int = 64,
    text_cols: list[str] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    tokenizer = load_llama3_tokenizer(tokenizer_name_or_path)
    text_cols = text_cols or DEFAULT_TOKEN_TEXT_COLS

    for col in text_cols:
        if col not in out.columns:
            continue
        token_col = f"{col}_llama3_tokens"
        print(f"  tokenizing {col} -> {token_col}", flush=True)
        out[token_col] = token_lengths(
            out[col].fillna("").astype(str).tolist(),
            tokenizer=tokenizer,
            batch_size=batch_size,
        )

    return out


def drop_no_tables(df):
    return df.drop(columns=[c for c in df.columns if "no_tables" in c])
