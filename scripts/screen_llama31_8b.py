"""Zero-shot screening with Llama 3.1 8B via Ollama.

Reads a split CSV/Parquet, applies a knowledge-cutoff filter on
target_meta_pub_date, formats the shared screening prompt with a chosen
candidate-text column, calls Ollama, and writes one prediction row per input.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import re
import sys
import time
from pathlib import Path

import ollama
import pandas as pd

from meta_screening.screening_prompt import CANDIDATE_LABELS, PROMPT_HASH, PROMPT_TEMPLATE, render_prompt

OUTPUT_COLS = [
    "split",
    "row_index",
    "meta_id",
    "pmid",
    "model_name",
    "prompt_condition",
    "prompt_hash",
    "predicted_label",
    "confidence",
    "gold_label",
    "raw_response",
    "parsed_ok",
    "error",
    "elapsed_s",
]


def _process_one_row(
    i: int,
    row: dict,
    *,
    split_name: str,
    candidate_text_col: str,
    model: str,
    temperature: float,
    retries: int,
) -> tuple[dict, bool, int]:
    prompt = render_prompt(
        research_question=row.get("research_question", "") or "",
        target_meta_title=row.get("target_meta_title", "") or "",
        candidate_text_col=candidate_text_col,
        candidate_text=row.get(candidate_text_col) or "",
    )
    t_call = time.time()
    raw, err = call_ollama(model, prompt, temperature, retries)
    elapsed = time.time() - t_call
    pred, conf, ok, parse_err = parse_label(raw)
    err = err or parse_err
    rec = {
        "split": split_name,
        "row_index": int(i),
        "meta_id": row.get("meta_id", ""),
        "pmid": row.get("pmid", ""),
        "model_name": model,
        "prompt_condition": candidate_text_col,
        "prompt_hash": PROMPT_HASH,
        "predicted_label": "" if pred is None else int(pred),
        "confidence": "" if conf is None else f"{conf:.4f}",
        "gold_label": int(row["label"]),
        "raw_response": raw.replace("\n", " "),
        "parsed_ok": 1 if ok else 0,
        "error": err.replace("\n", " "),
        "elapsed_s": f"{elapsed:.2f}",
    }
    return rec, bool(ok), (int(pred) if pred is not None else -1)


def parse_label(raw: str) -> tuple[int | None, float | None, bool, str]:
    if not raw:
        return None, None, False, "empty response"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{[^{}]*\}", raw, flags=re.DOTALL)
        if not m:
            return None, None, False, "no JSON found"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return None, None, False, f"JSON decode: {e}"
    if not isinstance(obj, dict):
        return None, None, False, "expected a JSON object"
    label = obj.get("label")
    conf_raw = obj.get("confidence")
    conf: float | None
    try:
        conf = float(conf_raw) if conf_raw is not None and str(conf_raw).strip() != "" else None
        if conf is not None:
            conf = min(1.0, max(0.0, conf))
    except (TypeError, ValueError):
        conf = None
    if type(label) is int and label in (0, 1):
        return label, conf, True, ""
    if isinstance(label, str) and label.strip() in ("0", "1"):
        return int(label.strip()), conf, True, ""
    return None, conf, False, f"bad label value: {label!r}"


def call_ollama(model: str, prompt: str, temperature: float, retries: int) -> tuple[str, str]:
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            r = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": temperature},
                format="json",
            )
            return (r.get("message") or {}).get("content", "").strip(), ""
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(2 * attempt)
    return "", last_err


def read_split(path: Path, columns: list[str]) -> pd.DataFrame:
    """Load a canonical Parquet split or a CSV export."""
    if not path.exists():
        raise FileNotFoundError(
            f"Split not found: {path}\n"
            "Download the release first:\n"
            "  python scripts/fetch_benchmark.py\n"
            "Source: https://huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset"
        )
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path, columns=columns)
        return df.astype({c: str for c in columns})
    return pd.read_csv(path, usecols=columns, dtype=str)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--split-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data/hf/meta-screening-benchmark/validation_clean.parquet",
        help="Canonical validation_clean.parquet (or a CSV with the same columns).",
    )
    ap.add_argument("--split-name", default="validation")
    ap.add_argument(
        "--candidate-text-col",
        default="title_abstract",
        choices=[column for column in CANDIDATE_LABELS if not column.startswith("screening_evidence_")],
    )
    ap.add_argument("--cutoff", default="2024-01-01",
                    help="Keep rows where target_meta_pub_date >= this ISO date")
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel requests per model/column.")
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    try:
        df = read_split(
            args.split_csv,
            [
                "meta_id", "pmid", "label", "target_meta_pub_date",
                "research_question", "target_meta_title", args.candidate_text_col,
            ],
        )
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    df["label"] = df["label"].astype(int)
    df["pub"] = pd.to_datetime(df["target_meta_pub_date"], errors="coerce")
    n_before = len(df)
    df = df[df["pub"] >= pd.Timestamp(args.cutoff)].reset_index(drop=True)
    n_after = len(df)
    if args.limit > 0:
        df = df.head(args.limit).reset_index(drop=True)

    print(f"[data] {args.split_csv} rows={n_before:,} -> after cutoff {args.cutoff}: {n_after:,} -> running {len(df):,}", flush=True)
    print(f"[model] {args.model} temperature={args.temperature}", flush=True)
    print(f"[cand] {args.candidate_text_col}", flush=True)
    print(f"[prompt_hash] {PROMPT_HASH}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(out_f, fieldnames=OUTPUT_COLS, quoting=csv.QUOTE_MINIMAL)
    writer.writeheader()

    n_ok = n_bad = n_pos = 0
    t0 = time.time()
    rows = df.to_dict(orient="records")
    max_workers = max(1, int(args.concurrency))
    print(f"[run] concurrency={max_workers}", flush=True)

    done_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(
                _process_one_row,
                i,
                row,
                split_name=args.split_name,
                candidate_text_col=args.candidate_text_col,
                model=args.model,
                temperature=args.temperature,
                retries=args.retries,
            ): i
            for i, row in enumerate(rows)
        }
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                rec, ok, pred = fut.result()
            except Exception as exc:  # noqa: BLE001
                row = rows[i]
                rec = {
                    "split": args.split_name,
                    "row_index": int(i),
                    "meta_id": row.get("meta_id", ""),
                    "pmid": row.get("pmid", ""),
                    "model_name": args.model,
                    "prompt_condition": args.candidate_text_col,
                    "prompt_hash": PROMPT_HASH,
                    "predicted_label": "",
                    "confidence": "",
                    "gold_label": int(row["label"]),
                    "raw_response": "",
                    "parsed_ok": 0,
                    "error": f"worker_error: {exc}",
                    "elapsed_s": "0.00",
                }
                ok = False
                pred = -1

            if ok:
                n_ok += 1
                if pred == 1:
                    n_pos += 1
            else:
                n_bad += 1

            writer.writerow(rec)
            out_f.flush()
            done_count += 1

            if done_count % 25 == 0 or done_count == len(rows):
                dt = time.time() - t0
                rate = done_count / max(dt, 1e-6)
                eta = (len(rows) - done_count) / max(rate, 1e-6)
                print(
                    f"[{done_count}/{len(rows)}] ok={n_ok} bad={n_bad} pos_pred={n_pos} "
                    f"rate={rate:.2f}/s eta={eta/60:.1f}min",
                    flush=True,
                )

    out_f.close()

    print("\n=== summary ===", flush=True)
    preds = pd.read_csv(args.out)
    ok = preds[preds["parsed_ok"] == 1]
    print(f"parsed_ok rate: {len(ok)}/{len(preds)} = {len(ok)/max(1,len(preds)):.3f}")
    n_err = int(preds["error"].fillna("").astype(str).str.strip().ne("").sum())
    print(f"rows_with_error: {n_err}/{len(preds)}")
    elapsed = pd.to_numeric(preds["elapsed_s"], errors="coerce")
    print(f"elapsed_s filled: {elapsed.notna().sum()}/{len(preds)}; mean={elapsed.mean():.2f}s")
    if len(ok):
        y_true = ok["gold_label"].astype(int)
        y_pred = ok["predicted_label"].astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        retention = (tp + fp) / max(len(ok), 1)
        print(f"tp={tp} fp={fp} fn={fn} tn={tn}")
        print(f"precision={prec:.3f} recall={rec:.3f} f1={f1:.3f} retention={retention:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
