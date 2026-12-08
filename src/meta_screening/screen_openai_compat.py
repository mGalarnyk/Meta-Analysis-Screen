#!/usr/bin/env python3
"""Zero-shot screening via OpenAI-compatible chat completions API.

Used as a backend fallback for models not available via Ollama tags.
Works with a local vLLM OpenAI-compatible server.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from meta_screening.screening_evidence import (
    PreparedPrompt,
    SCREENING_EVIDENCE_COLUMN,
    candidate_source_columns,
    prepare_screening_prompt,
)
from meta_screening.screening_prompt import CANDIDATE_LABELS, PROMPT_HASH, render_prompt

OUTPUT_COLS = [
    "split",
    "row_index",
    "meta_id",
    "pmid",
    "model_name",
    "prompt_condition",
    "prompt_hash",
    "predicted_label",
    "score",
    "label_logprob_0",
    "label_logprob_1",
    "gold_label",
    "raw_response",
    "parsed_ok",
    "error",
    "elapsed_s",
    "input_tokens",
    "candidate_tokens",
    "candidate_truncated",
]

STRICT_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "screening_decision",
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "integer", "enum": [0, 1]},
            },
            "required": ["label"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}



def _process_one_row(
    i: int,
    row: dict,
    prepared: PreparedPrompt,
    *,
    split_name: str,
    candidate_text_col: str,
    model: str,
    api_base: str,
    api_key: str,
    temperature: float,
    max_output_tokens: int,
    retries: int,
) -> tuple[dict, bool, int]:
    t_call = time.time()
    raw, err, score, logprob_0, logprob_1 = call_openai_compat(
        api_base=api_base,
        api_key=api_key,
        model=model,
        prompt=prepared.text,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        retries=retries,
    )
    elapsed = time.time() - t_call
    pred, ok, parse_err = parse_label(raw)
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
        "score": "" if score is None else f"{score:.6f}",
        "label_logprob_0": "" if logprob_0 is None else f"{logprob_0:.6f}",
        "label_logprob_1": "" if logprob_1 is None else f"{logprob_1:.6f}",
        "gold_label": int(row["label"]),
        "raw_response": raw.replace("\n", " "),
        "parsed_ok": 1 if ok else 0,
        "error": err.replace("\n", " "),
        "elapsed_s": f"{elapsed:.2f}",
        "input_tokens": prepared.input_tokens,
        "candidate_tokens": prepared.candidate_tokens,
        "candidate_truncated": int(prepared.candidate_truncated),
    }
    return rec, bool(ok), (int(pred) if pred is not None else -1)


def parse_label(raw: str) -> tuple[int | None, bool, str]:
    if not raw:
        return None, False, "empty response"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{[^{}]*\}", raw, flags=re.DOTALL)
        if not m:
            return None, False, "no JSON found"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return None, False, f"JSON decode: {e}"
    if not isinstance(obj, dict):
        return None, False, "expected a JSON object"
    label = obj.get("label")
    if type(label) is int and label in (0, 1):
        return label, True, ""
    if isinstance(label, str) and label.strip() in ("0", "1"):
        return int(label.strip()), True, ""
    return None, False, f"bad label value: {label!r}"


def extract_label_logprobs(
    choice: dict,
    content: str,
) -> tuple[float | None, float | None, float | None]:
    """Return normalized P(label=1) and raw label log-probabilities."""
    match = re.search(r'"label"\s*:\s*([01])', content)
    entries = ((choice.get("logprobs") or {}).get("content") or [])
    if not match or not entries:
        return None, None, None

    label_offset = match.start(1)
    cursor = 0
    target: dict | None = None
    label_position_in_token: int | None = None
    for entry in entries:
        token = str(entry.get("token", ""))
        next_cursor = cursor + len(token)
        if cursor <= label_offset < next_cursor:
            target = entry
            label_position_in_token = label_offset - cursor
            break
        cursor = next_cursor
    if target is None:
        return None, None, None

    candidates = [target, *((target.get("top_logprobs") or []))]
    by_label: dict[int, float] = {}
    for candidate in candidates:
        token = str(candidate.get("token", ""))
        label_text = ""
        if (
            label_position_in_token is not None
            and label_position_in_token < len(token)
            and token[label_position_in_token] in "01"
        ):
            label_text = token[label_position_in_token]
        else:
            token_match = re.match(r"^([01])(?:\s|[,}\"]|$)", token.strip())
            if token_match:
                label_text = token_match.group(1)
        if not label_text:
            continue
        try:
            logprob = float(candidate["logprob"])
        except (KeyError, TypeError, ValueError):
            continue
        label = int(label_text)
        by_label[label] = max(logprob, by_label.get(label, float("-inf")))

    if 0 not in by_label or 1 not in by_label:
        return None, by_label.get(0), by_label.get(1)
    maximum = max(by_label.values())
    prob_0 = math.exp(by_label[0] - maximum)
    prob_1 = math.exp(by_label[1] - maximum)
    score = prob_1 / (prob_0 + prob_1)
    return score, by_label[0], by_label[1]


def call_openai_compat(
    api_base: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_output_tokens: int,
    retries: int,
) -> tuple[str, str, float | None, float | None, float | None]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_output_tokens,
        "response_format": STRICT_RESPONSE_FORMAT,
        "logprobs": True,
        "top_logprobs": 5,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_err = ""
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                text = resp.read().decode("utf-8", errors="replace")
                obj = json.loads(text)
                choice = (obj.get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content", "")
                raw = str(content).strip()
                score, logprob_0, logprob_1 = extract_label_logprobs(choice, raw)
                return raw, "", score, logprob_0, logprob_1
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = str(exc)
            if attempt < retries:
                time.sleep(2 * attempt)
    return "", last_err, None, None, None


def call_openai_compat_batch(
    api_base: str,
    api_key: str,
    model: str,
    prompts: list[str],
    temperature: float,
    max_output_tokens: int,
    retries: int,
) -> tuple[
    list[str],
    list[tuple[float | None, float | None, float | None]],
    str,
    float,
]:
    """Send one batched request to /v1/chat/completions/batch.

    Returns one raw completion per input prompt, aligned by index, plus wall time.
    Requires a recent vLLM OpenAI server (batch route is missing on older builds
    such as 0.15).
    """
    url = api_base.rstrip("/") + "/chat/completions/batch"
    conversations = [[{"role": "user", "content": p}] for p in prompts]
    payload = {
        "model": model,
        "messages": conversations,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
        "n": 1,
        "response_format": STRICT_RESPONSE_FORMAT,
        "logprobs": True,
        "top_logprobs": 5,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_err = ""
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=1200) as resp:
                text = resp.read().decode("utf-8", errors="replace")
                obj = json.loads(text)
                choices = obj.get("choices") or []
                out = [""] * len(prompts)
                scores: list[tuple[float | None, float | None, float | None]] = [
                    (None, None, None)
                ] * len(prompts)
                for c in choices:
                    idx = int(c.get("index", -1))
                    if 0 <= idx < len(out):
                        content = (c.get("message") or {}).get("content", "")
                        out[idx] = str(content).strip()
                        scores[idx] = extract_label_logprobs(c, out[idx])
                return out, scores, "", time.time() - t0
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:  # noqa: BLE001
                detail = ""
            last_err = f"HTTP Error {exc.code}: {exc.reason}"
            if detail:
                last_err = f"{last_err} ({detail})"
            # Do not retry missing routes; caller should fall back.
            if exc.code in (404, 405):
                return (
                    [""] * len(prompts),
                    [(None, None, None)] * len(prompts),
                    last_err,
                    0.0,
                )
            if attempt < retries:
                time.sleep(2 * attempt)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = str(exc)
            if attempt < retries:
                time.sleep(2 * attempt)
    return (
        [""] * len(prompts),
        [(None, None, None)] * len(prompts),
        last_err,
        0.0,
    )


def batch_endpoint_unsupported(err: str) -> bool:
    e = (err or "").lower()
    return ("http error 404" in e) or ("http error 405" in e) or ("not found" in e)


def call_batch_with_isolation(
    *,
    api_base: str,
    api_key: str,
    model: str,
    prompts: list[str],
    temperature: float,
    max_output_tokens: int,
    retries: int,
) -> tuple[
    list[str],
    list[str],
    list[float],
    list[tuple[float | None, float | None, float | None]],
    str,
]:
    """Split failed batches so one invalid prompt cannot poison its neighbors."""
    raw_list, scores, batch_err, elapsed = call_openai_compat_batch(
        api_base=api_base,
        api_key=api_key,
        model=model,
        prompts=prompts,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        retries=retries,
    )
    if batch_endpoint_unsupported(batch_err):
        return (
            [""] * len(prompts),
            [batch_err] * len(prompts),
            [0.0] * len(prompts),
            [(None, None, None)] * len(prompts),
            batch_err,
        )
    if not batch_err:
        per_row = elapsed / max(len(prompts), 1)
        return raw_list, [""] * len(prompts), [per_row] * len(prompts), scores, ""
    if len(prompts) == 1:
        return [""], [batch_err], [elapsed], [(None, None, None)], ""

    midpoint = len(prompts) // 2
    left = call_batch_with_isolation(
        api_base=api_base,
        api_key=api_key,
        model=model,
        prompts=prompts[:midpoint],
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        retries=retries,
    )
    if left[4]:
        return (
            [""] * len(prompts),
            [left[4]] * len(prompts),
            [0.0] * len(prompts),
            [(None, None, None)] * len(prompts),
            left[4],
        )
    right = call_batch_with_isolation(
        api_base=api_base,
        api_key=api_key,
        model=model,
        prompts=prompts[midpoint:],
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        retries=retries,
    )
    if right[4]:
        return (
            [""] * len(prompts),
            [right[4]] * len(prompts),
            [0.0] * len(prompts),
            [(None, None, None)] * len(prompts),
            right[4],
        )
    return (
        left[0] + right[0],
        left[1] + right[1],
        left[2] + right[2],
        left[3] + right[3],
        "",
    )


def read_split(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split not found: {path}")
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path, columns=columns)
        return df.fillna("").astype({c: str for c in columns})
    return pd.read_csv(path, usecols=columns, dtype=str).fillna("")


def add_arguments(ap):
    ap.add_argument("--split-file", "--split-csv", dest="split_csv", required=True, type=Path,
                    help="Prepared Parquet split or a compatible CSV")
    ap.add_argument("--split-name", default="validation")
    ap.add_argument("--candidate-text-col", default="title_abstract", choices=CANDIDATE_LABELS)
    ap.add_argument("--cutoff", default="2024-01-01")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--tokenizer",
        default="",
        help="Tokenizer path or HF id; defaults to --model.",
    )
    ap.add_argument("--api-base", required=True, help="Example: http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-output-tokens", type=int, default=64, help="Max completion tokens per row.")
    ap.add_argument(
        "--max-candidate-tokens",
        type=int,
        default=7200,
        help="Maximum candidate evidence tokens before prompt formatting.",
    )
    ap.add_argument(
        "--max-context-tokens",
        type=int,
        default=8192,
        help="Smallest served context used for safe prompt validation.",
    )
    ap.add_argument(
        "--context-safety-tokens",
        type=int,
        default=128,
        help="Unused context reserve after input and requested output.",
    )
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel requests per model/column.")
    ap.add_argument(
        "--use-batch-endpoint",
        action="store_true",
        help="Prefer /v1/chat/completions/batch (falls back to concurrent singles if missing).",
    )
    ap.add_argument(
        "--no-batch-endpoint",
        action="store_true",
        help="Force concurrent /v1/chat/completions only (no batch).",
    )
    ap.add_argument("--batch-size", type=int, default=64, help="Rows per batch request.")
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--out", required=True, type=Path)


def run_command(args) -> int:
    if args.out.exists():
        print(f"[error] Use a new prediction output path: {args.out}", file=sys.stderr)
        return 2
    source_columns = list(candidate_source_columns(args.candidate_text_col))
    input_columns = list(
        dict.fromkeys(
            [
                "meta_id",
                "pmid",
                "label",
                "target_meta_pub_date",
                "research_question",
                "target_meta_title",
                *source_columns,
            ]
        )
    )
    try:
        df = read_split(args.split_csv, input_columns)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    if not df["label"].isin(["0", "1"]).all():
        print("[error] The split contains a missing or invalid citation label.", file=sys.stderr)
        return 2
    df["label"] = df["label"].astype(int)
    df["pub"] = pd.to_datetime(df["target_meta_pub_date"], errors="coerce")
    n_before = len(df)
    df = df[df["pub"] >= pd.Timestamp(args.cutoff)].reset_index(drop=True)
    n_after = len(df)
    if args.limit > 0:
        df = df.head(args.limit).reset_index(drop=True)
    if df.empty:
        print("[error] No input rows remain after the date cutoff.", file=sys.stderr)
        return 2

    print(
        f"[data] {args.split_csv} rows={n_before:,} -> after cutoff {args.cutoff}: {n_after:,} -> running {len(df):,}",
        flush=True,
    )
    print(f"[model] {args.model} api_base={args.api_base} temperature={args.temperature}", flush=True)
    print(f"[cand] {args.candidate_text_col}", flush=True)
    print(f"[prompt_hash] {PROMPT_HASH}", flush=True)
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Context-safe screening requires transformers. "
            "Install the tokenizer extra or vLLM environment."
        ) from exc
    tokenizer_name = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    print(
        f"[tokens] tokenizer={tokenizer_name} candidate_cap={args.max_candidate_tokens} "
        f"context={args.max_context_tokens} output={args.max_output_tokens} "
        f"safety={args.context_safety_tokens}",
        flush=True,
    )

    n_ok = n_bad = n_pos = 0
    t0 = time.time()
    rows = df.to_dict(orient="records")
    prepared_prompts = [
        prepare_screening_prompt(
            row,
            candidate_text_col=args.candidate_text_col,
            tokenizer=tokenizer,
            max_candidate_tokens=args.max_candidate_tokens,
            max_context_tokens=args.max_context_tokens,
            max_output_tokens=args.max_output_tokens,
            context_safety_tokens=args.context_safety_tokens,
        )
        for row in rows
    ]
    n_truncated = sum(int(prepared.candidate_truncated) for prepared in prepared_prompts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_f = args.out.open("x", encoding="utf-8", newline="")
    writer = csv.DictWriter(out_f, fieldnames=OUTPUT_COLS, quoting=csv.QUOTE_MINIMAL)
    writer.writeheader()
    max_input_tokens = max((prepared.input_tokens for prepared in prepared_prompts), default=0)
    print(
        f"[tokens] truncated={n_truncated}/{len(prepared_prompts)} "
        f"max_input_tokens={max_input_tokens}",
        flush=True,
    )
    max_workers = max(1, int(args.concurrency))
    print(f"[run] concurrency={max_workers}", flush=True)

    def progress(done_count: int) -> None:
        if done_count % 25 == 0 or done_count == len(rows):
            dt = time.time() - t0
            rate = done_count / max(dt, 1e-6)
            eta = (len(rows) - done_count) / max(rate, 1e-6)
            print(
                f"[{done_count}/{len(rows)}] ok={n_ok} bad={n_bad} pos_pred={n_pos} "
                f"rate={rate:.2f}/s eta={eta/60:.1f}min",
                flush=True,
            )

    def write_one(
        i: int,
        row: dict,
        prepared: PreparedPrompt,
        raw: str,
        err: str,
        elapsed_s: float,
        label_scores: tuple[float | None, float | None, float | None],
    ) -> None:
        nonlocal n_ok, n_bad, n_pos
        pred, ok, parse_err = parse_label(raw)
        score, logprob_0, logprob_1 = label_scores
        err_out = err or parse_err
        if ok:
            n_ok += 1
            if pred == 1:
                n_pos += 1
        else:
            n_bad += 1
        writer.writerow(
            {
                "split": args.split_name,
                "row_index": int(i),
                "meta_id": row.get("meta_id", ""),
                "pmid": row.get("pmid", ""),
                "model_name": args.model,
                "prompt_condition": args.candidate_text_col,
                "prompt_hash": PROMPT_HASH,
                "predicted_label": "" if pred is None else int(pred),
                "score": "" if score is None else f"{score:.6f}",
                "label_logprob_0": (
                    "" if logprob_0 is None else f"{logprob_0:.6f}"
                ),
                "label_logprob_1": (
                    "" if logprob_1 is None else f"{logprob_1:.6f}"
                ),
                "gold_label": int(row["label"]),
                "raw_response": str(raw).replace("\n", " "),
                "parsed_ok": 1 if ok else 0,
                "error": str(err_out).replace("\n", " "),
                "elapsed_s": f"{elapsed_s:.2f}",
                "input_tokens": prepared.input_tokens,
                "candidate_tokens": prepared.candidate_tokens,
                "candidate_truncated": int(prepared.candidate_truncated),
            }
        )
        out_f.flush()

    def run_concurrent(start_at: int = 0) -> None:
        nonlocal n_ok, n_bad, n_pos
        subset = list(enumerate(rows))[start_at:]
        done_count = start_at
        print(
            f"[run] concurrent_singles=true workers={max_workers} remaining={len(subset)}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(
                    _process_one_row,
                    i,
                    row,
                    prepared_prompts[i],
                    split_name=args.split_name,
                    candidate_text_col=args.candidate_text_col,
                    model=args.model,
                    api_base=args.api_base,
                    api_key=args.api_key,
                    temperature=args.temperature,
                    max_output_tokens=args.max_output_tokens,
                    retries=args.retries,
                ): i
                for i, row in subset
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
                        "score": "",
                        "label_logprob_0": "",
                        "label_logprob_1": "",
                        "gold_label": int(row["label"]),
                        "raw_response": "",
                        "parsed_ok": 0,
                        "error": f"worker_error: {exc}",
                        "elapsed_s": "0.00",
                        "input_tokens": prepared_prompts[i].input_tokens,
                        "candidate_tokens": prepared_prompts[i].candidate_tokens,
                        "candidate_truncated": int(
                            prepared_prompts[i].candidate_truncated
                        ),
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
                progress(done_count)

    prefer_batch = bool(args.use_batch_endpoint) and not bool(args.no_batch_endpoint)
    if prefer_batch:
        batch_size = max(1, int(args.batch_size))
        print(f"[run] batch_endpoint=true batch_size={batch_size}", flush=True)
        done_count = 0
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            prepared_chunk = prepared_prompts[start : start + batch_size]
            prompts = [prepared.text for prepared in prepared_chunk]
            (
                raw_list,
                row_errors,
                row_elapsed,
                row_scores,
                unsupported_err,
            ) = call_batch_with_isolation(
                api_base=args.api_base,
                api_key=args.api_key,
                model=args.model,
                prompts=prompts,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
                retries=args.retries,
            )
            if unsupported_err:
                print(
                    "[run] /v1/chat/completions/batch not available on this vLLM "
                    f"({unsupported_err}). Falling back to concurrent singles. "
                    "Upgrade vLLM (>=0.22) for true batch speed.",
                    flush=True,
                )
                run_concurrent(start_at=start)
                break

            for j, row in enumerate(chunk):
                i = start + j
                raw = raw_list[j] if j < len(raw_list) else ""
                err = row_errors[j] if j < len(row_errors) else "missing batch error"
                elapsed = row_elapsed[j] if j < len(row_elapsed) else 0.0
                scores = (
                    row_scores[j]
                    if j < len(row_scores)
                    else (None, None, None)
                )
                write_one(i, row, prepared_chunk[j], raw, err, elapsed, scores)
                done_count += 1
            progress(done_count)
    else:
        run_concurrent(start_at=0)

    out_f.close()
    preds = pd.read_csv(args.out)
    n_err = int(preds["error"].fillna("").astype(str).str.strip().ne("").sum())
    elapsed = pd.to_numeric(preds["elapsed_s"], errors="coerce")
    print(
        f"[done] rows={len(preds)} parsed_ok={(preds['parsed_ok']==1).sum()} "
        f"errors={n_err} elapsed_filled={elapsed.notna().sum()} mean_elapsed_s={elapsed.mean():.2f}",
        flush=True,
    )
    return 0 if len(preds) == len(rows) and n_err == 0 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
