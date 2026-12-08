"""Metrics for screening predictions.

Kept in the package so CLI scripts and Flyte tasks use identical calculations.
"""
from __future__ import annotations

import pandas as pd


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _score_series(df: pd.DataFrame) -> pd.Series:
    if "score" in df.columns:
        return pd.to_numeric(df["score"], errors="coerce")
    if "confidence" in df.columns and df["confidence"].notna().any():
        conf = pd.to_numeric(df["confidence"], errors="coerce")
        pred = pd.to_numeric(df["predicted_label"], errors="coerce")
        # Some models use confidence=0.0 as a placeholder on excludes.
        conf = conf.mask(conf.isna() | (conf <= 0.01), 0.5)
        return pred.fillna(0) * conf + (1 - pred.fillna(0)) * (1 - conf)
    return pd.to_numeric(df["predicted_label"], errors="coerce").fillna(0)


def summarize_frame(df: pd.DataFrame) -> dict:
    """Compute classification, retention, timing, and WSS@95 metrics."""
    n_rows = int(len(df))
    n_parsed_ok = (
        int((pd.to_numeric(df["parsed_ok"], errors="coerce").fillna(0) == 1).sum())
        if "parsed_ok" in df
        else None
    )
    n_error_nonempty = (
        int(df["error"].fillna("").astype(str).str.strip().ne("").sum())
        if "error" in df
        else None
    )
    n_parse_failures = n_rows - n_parsed_ok if n_parsed_ok is not None else None
    out: dict = {
        "n_rows": n_rows,
        "n_parsed_ok": n_parsed_ok,
        "n_parse_failures": n_parse_failures,
        "n_error_nonempty": n_error_nonempty,
        "parsed_coverage": _safe_div(n_parsed_ok, n_rows)
        if n_parsed_ok is not None
        else None,
        "parse_failure_rate": _safe_div(n_parse_failures, n_rows)
        if n_parse_failures is not None
        else None,
        "error_rate": _safe_div(n_error_nonempty, n_rows)
        if n_error_nonempty is not None
        else None,
        "metrics_scope": "parsed_rows_only",
        "n_metric_rows": None,
        "n_scored_rows": None,
        "score_coverage": None,
        "elapsed_s_filled": None,
        "elapsed_s_mean": None,
        "elapsed_s_sum": None,
        "prevalence": None,
        "retention_rate": None,
        "workload_removed": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "specificity": None,
        "wss_at_95": None,
        "false_omit_rate_among_excludes": None,
        "tp": None,
        "fp": None,
        "fn": None,
        "tn": None,
    }

    if "elapsed_s" in df.columns:
        elapsed = pd.to_numeric(df["elapsed_s"], errors="coerce")
        filled = elapsed.notna() & (df["elapsed_s"].astype(str).str.strip() != "")
        out["elapsed_s_filled"] = int(filled.sum())
        if filled.any():
            out["elapsed_s_mean"] = float(elapsed[filled].mean())
            out["elapsed_s_sum"] = float(elapsed[filled].sum())

    ok = df
    if "parsed_ok" in df.columns:
        ok = df[pd.to_numeric(df["parsed_ok"], errors="coerce").fillna(0).astype(int) == 1].copy()
    if ok.empty or "gold_label" not in ok.columns or "predicted_label" not in ok.columns:
        return out

    y_true = pd.to_numeric(ok["gold_label"], errors="coerce").fillna(0).astype(int)
    y_pred = pd.to_numeric(ok["predicted_label"], errors="coerce")
    usable = y_pred.notna()
    y_true = y_true[usable]
    y_pred = y_pred[usable].astype(int)
    if y_true.empty:
        return out

    out["n_metric_rows"] = int(len(y_true))
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    n = tp + fp + fn + tn
    retained = tp + fp
    excluded = tn + fn
    out.update(
        {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "prevalence": _safe_div(tp + fn, n),
            "retention_rate": _safe_div(retained, n),
            "workload_removed": _safe_div(excluded, n),
            "precision": _safe_div(tp, tp + fp),
            "recall": _safe_div(tp, tp + fn),
            "specificity": _safe_div(tn, tn + fp),
            "false_omit_rate_among_excludes": _safe_div(fn, excluded),
        }
    )
    precision, recall = out["precision"], out["recall"]
    out["f1"] = _safe_div(2 * precision * recall, precision + recall)

    scored = ok.loc[usable].copy()
    scored["_score"] = _score_series(scored)
    score_usable = scored["_score"].notna()
    out["n_scored_rows"] = int(score_usable.sum())
    out["score_coverage"] = _safe_div(int(score_usable.sum()), len(scored))
    if not score_usable.all():
        return out
    scored = scored.sort_values("_score", ascending=False, kind="mergesort")
    gold = pd.to_numeric(scored["gold_label"], errors="coerce").fillna(0).astype(int).to_numpy()
    total_pos = int(gold.sum())
    if total_pos > 0:
        hits = (gold.cumsum() >= 0.95 * total_pos).nonzero()[0]
        if len(hits):
            k = int(hits[0]) + 1
            out["screened_to_reach_95_recall"] = k
            out["wss_at_95"] = _safe_div(len(scored) - k, len(scored)) - 0.05
    return out
