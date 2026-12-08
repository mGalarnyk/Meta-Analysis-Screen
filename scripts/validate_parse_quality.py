#!/usr/bin/env python3
"""LLM parse-quality check using the repo prompt in meta_screening/parse/prompts.py.

Default data source: Hugging Face roymgabriel/meta-analysis-screen-dataset
(validation_clean.parquet under data/hf/meta-screening-benchmark/).

Example:
  python scripts/fetch_benchmark.py
  python scripts/validate_parse_quality.py \\
    --csv data/hf/meta-screening-benchmark/validation_clean.parquet \\
    --n 50 \\
    --model llama3.1:8b \\
    --out outputs/parse_validation_50.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import ollama
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

from meta_screening.parse.prompts import PARSE_QUALITY_PROMPT

PARSED_FIELD_COLS = [
    "title",
    "abstract",
    "introduction",
    "methods",
    "results",
    "discussion_conclusion",
]


def raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit // 10)


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        raise_csv_field_limit()
        return pd.read_csv(path, dtype=str, keep_default_na=False, engine="python")


def truncate(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n\n[...truncated...]\n\n" + text[-half:]


def build_parsed_sections_json(row: pd.Series, max_chars_per_field: int) -> str:
    payload = {}
    for col in PARSED_FIELD_COLS:
        value = str(row.get(col, "") or "").strip()
        payload[col] = truncate(value, max_chars_per_field) if max_chars_per_field else value
    return json.dumps(payload, ensure_ascii=False, indent=2)


def extract_json(text: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def call_model(model: str, prompt: str, temperature: float, retries: int) -> str:
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": temperature,
                    # Cap context for throughput on local 8B runs.
                    "num_ctx": 16384,
                },
            )
            return (response.get("message") or {}).get("content", "").strip()
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            print(f"  Ollama error (attempt {attempt}/{retries}): {exc}", flush=True)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Ollama failed after {retries} attempts: {last_err}")


def select_papers(df: pd.DataFrame, n: int, unique_by: str) -> pd.DataFrame:
    work = df.copy()
    if unique_by in work.columns:
        work = work.drop_duplicates(subset=[unique_by], keep="first")
    return work.head(n).reset_index(drop=True)


def normalize_answer(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"yes", "y", "true"}:
        return "Yes"
    if text in {"no", "n", "false"}:
        return "No"
    return str(value).strip() or None


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate parse quality with parse/prompts.py via Ollama.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "data/hf/meta-screening-benchmark/validation_clean.parquet",
        help="Canonical validation_clean.parquet (or a CSV with the same columns).",
    )
    parser.add_argument("--n", type=int, default=50, help="Number of papers to check (default 50).")
    parser.add_argument("--model", default="llama3.1:8b", help="Ollama model tag.")
    parser.add_argument("--unique-by", default="pmid", help="Dedup key before taking first N.")
    parser.add_argument(
        "--full-text-col",
        default="full_text",
        help="Column used as full_paper_text (default: full_text from HF export).",
    )
    parser.add_argument("--max-full-text-chars", type=int, default=60000)
    parser.add_argument("--max-chars-per-field", type=int, default=8000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/parse_validation_50.jsonl")
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip PMIDs already present in --out and append new results.",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"Split not found: {args.csv}", file=sys.stderr)
        print(
            "Download the gated release first:\n"
            "  python scripts/fetch_benchmark.py\n"
            "https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset",
            file=sys.stderr,
        )
        return 1

    df = read_table(args.csv)
    required = PARSED_FIELD_COLS + [args.full_text_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"CSV missing required columns: {missing}", file=sys.stderr)
        return 1

    sample = select_papers(df, args.n, args.unique_by)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")

    rows_out: list[dict] = []
    done_pmids: set[str] = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rows_out.append(rec)
            if rec.get("pmid"):
                done_pmids.add(str(rec["pmid"]))

    print(f"Prompt  : meta_screening/parse/prompts.py (PARSE_QUALITY_PROMPT)")
    print(f"Model   : {args.model}")
    print(f"CSV     : {args.csv}")
    print(f"Dataset : Hugging Face roymgabriel/meta-analysis-screen-dataset (local export)")
    print(f"Papers  : {len(sample)} (requested {args.n})")
    print(f"Resume  : {args.resume} (already done: {len(done_pmids)})")
    print(f"Output  : {args.out}")

    mode = "a" if args.resume and args.out.exists() else "w"
    with args.out.open(mode, encoding="utf-8") as fh:
        for i, row in sample.iterrows():
            pmid = str(row.get("pmid", "") or "")
            if pmid and pmid in done_pmids:
                print(f"[{i + 1}/{len(sample)}] pmid={pmid} SKIP (resume)", flush=True)
                continue
            title = str(row.get("title", "") or "")
            full_raw = str(row.get(args.full_text_col, "") or "")
            full_paper_text = truncate(full_raw, args.max_full_text_chars)
            parsed_sections_json = build_parsed_sections_json(row, args.max_chars_per_field)
            # Audit-only truncation. Never write truncated text back into the dataset.
            truncation_applied = {
                "full_text": bool(args.max_full_text_chars and len(full_raw) > args.max_full_text_chars),
                "max_full_text_chars": args.max_full_text_chars,
                "max_chars_per_field": args.max_chars_per_field,
            }
            prompt = PARSE_QUALITY_PROMPT.format(
                full_paper_text=full_paper_text or "[EMPTY]",
                parsed_sections_json=parsed_sections_json,
            )
            print(f"[{i + 1}/{len(sample)}] pmid={pmid or 'NA'}", flush=True)
            try:
                raw = call_model(args.model, prompt, args.temperature, args.retries)
            except Exception as exc:  # noqa: BLE001
                record = {
                    "row_index": int(i),
                    "pmid": pmid,
                    "pmcid": str(row.get("pmcid", "") or ""),
                    "title": title,
                    "model": args.model,
                    "prompt_source": "meta_screening/parse/prompts.py",
                    "dataset_csv": str(args.csv),
                    "full_text_col": args.full_text_col,
                    "truncation_applied": truncation_applied,
                    "raw_response": "",
                    "parsed_ok": False,
                    "Answer": None,
                    "Incorrect Sections": None,
                    "Justification": None,
                    "error": str(exc),
                }
                rows_out.append(record)
                if pmid:
                    done_pmids.add(pmid)
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                _write_summary(summary_path, rows_out, args)
                print(f"  FAILED pmid={pmid}: {exc}", flush=True)
                continue

            parsed = extract_json(raw) or {}
            answer = normalize_answer(parsed.get("Answer"))
            record = {
                "row_index": int(i),
                "pmid": pmid,
                "pmcid": str(row.get("pmcid", "") or ""),
                "title": title,
                "model": args.model,
                "prompt_source": "meta_screening/parse/prompts.py",
                "dataset_csv": str(args.csv),
                "full_text_col": args.full_text_col,
                "truncation_applied": truncation_applied,
                "raw_response": raw,
                "parsed_ok": bool(parsed),
                "Answer": answer,
                "Incorrect Sections": parsed.get("Incorrect Sections"),
                "Justification": parsed.get("Justification"),
            }
            rows_out.append(record)
            if pmid:
                done_pmids.add(pmid)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            if len(rows_out) % 10 == 0:
                _write_summary(summary_path, rows_out, args)

    summary = _write_summary(summary_path, rows_out, args)
    print(json.dumps(summary, indent=2))
    return 0


def _write_summary(summary_path: Path, rows_out: list[dict], args: argparse.Namespace) -> dict:
    yes = sum(1 for r in rows_out if r.get("Answer") == "Yes")
    no = sum(1 for r in rows_out if r.get("Answer") == "No")
    flagged = sum(1 for r in rows_out if r.get("Incorrect Sections"))
    errors = sum(1 for r in rows_out if r.get("error"))
    summary = {
        "prompt_source": "meta_screening/parse/prompts.py",
        "dataset": "roymgabriel/meta-analysis-screen-dataset",
        "csv": str(args.csv),
        "model": args.model,
        "n_requested": args.n,
        "n_evaluated": len(rows_out),
        "json_parsed_ok": sum(1 for r in rows_out if r.get("parsed_ok")),
        "Answer_Yes": yes,
        "Answer_No": no,
        "with_incorrect_sections_nonempty": flagged,
        "errors": errors,
        "output": str(args.out),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
