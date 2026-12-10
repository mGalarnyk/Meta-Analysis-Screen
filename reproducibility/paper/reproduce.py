#!/usr/bin/env python3
"""Reproduce paper Tables 3, 4, 6 and paired bootstrap intervals on CPU."""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

COHORTS = ("nemotron", "qwen")
MODELS: list[tuple[str, str, bool]] = [
    ("BioMistral-7B", "BioMistral/BioMistral-7B", False),
    ("Gemma-4-26B-A4B", "google/gemma-4-26B-A4B-it", True),
    ("Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", True),
    ("Llama-3.1-70B", "nvidia/Llama-3.1-70B-Instruct-FP8", True),
    ("MedGemma-2-26B-A4B", "google/medgemma-2-26B-A4B-it", True),
    ("Meditron3-8B", "EPFLiGHT/Meditron3-8B", True),
    ("Meditron3-70B", "EPFLiGHT/Meditron3-70B", True),
    ("Mistral-7B", "mistralai/Mistral-7B-Instruct-v0.1", False),
    ("Mixtral-8x7B", "mistralai/Mixtral-8x7B-Instruct-v0.1", False),
    ("Nemotron-3.5-Lightning-30B-A3B", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", True),
    ("Nemotron-3.5-Super-VL-120B-A12B", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", True),
]

NEWER_MODELS = {
    "Gemma-4-26B-A4B",
    "MedGemma-2-26B-A4B",
    "Nemotron-3.5-Lightning-30B-A3B",
    "Nemotron-3.5-Super-VL-120B-A12B",
}

TABLE3_CONDS: list[tuple[str, str]] = [
    ("T+A", "title_abstract"),
    ("INT", "introduction"),
    ("MET", "methods"),
    ("RES", "results"),
    ("DIS", "discussion"),
    ("CON", "conclusion"),
    ("+INT", "title_abstract_introduction"),
    ("+MET", "title_abstract_methods"),
    ("+RES", "title_abstract_results"),
    ("+DIS", "title_abstract_discussion"),
    ("+CON", "title_abstract_conclusion"),
    ("Full", "full_text"),
]

TABLE4_CONDS: list[tuple[str, str]] = [
    ("T+A", "title_abstract"),
    ("+Intro", "title_abstract_introduction"),
    ("+Methods", "prefix_through_methods"),
    ("+Results", "prefix_through_results"),
    ("+Discussion", "prefix_through_discussion"),
    ("+Conclusion", "prefix_through_conclusion"),
    ("Full", "full_text"),
]

WORKLOAD_CONDS: list[tuple[str, str]] = [
    ("T+A", "title_abstract"),
    ("INT", "title_abstract_introduction"),
    ("MET", "title_abstract_methods"),
    ("RES", "title_abstract_results"),
    ("DIS", "title_abstract_discussion"),
    ("CON", "title_abstract_conclusion"),
    ("Full", "full_text"),
]


def r2(x: float) -> str:
    return f"{Decimal(str(x)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):.2f}"


def load_predictions(root: Path, split: str) -> dict[tuple[str, str, str], list[tuple[str, float, int, int]]]:
    predictions = defaultdict(list)
    for cohort in COHORTS:
        with (root / cohort / f"{split}.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    raise ValueError(f"Unexpected split in {cohort}/{split}.csv: {row['split']}")
                raw_score = row["score"].strip()
                if raw_score:
                    score = float(raw_score)
                else:
                    lp0 = row["label_logprob_0"].strip()
                    lp1 = row["label_logprob_1"].strip()
                    if not lp0 or not lp1:
                        continue
                    e0, e1 = math.exp(float(lp0)), math.exp(float(lp1))
                    score = e1 / (e0 + e1)
                key = cohort, row["model_name"], row["prompt_condition"]
                predictions[key].append((row["meta_id"], score, int(row["gold_label"]), int(row["row_index"])))
    return dict(predictions)


def per_review_pr_auc(rows: list[tuple[str, float, int, int]]) -> dict[str, float]:
    by_review: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for meta_id, score, gold, row_idx in rows:
        by_review[meta_id].append((score, row_idx, gold))
    out: dict[str, float] = {}
    for meta_id, items in by_review.items():
        items.sort(key=lambda t: (-t[0], t[1]))
        ys = [y for _, _, y in items]
        if sum(ys) == 0:
            continue
        hits = 0
        precs: list[float] = []
        for rank, y in enumerate(ys, 1):
            if y == 1:
                hits += 1
                precs.append(hits / rank)
        out[meta_id] = sum(precs) / len(precs)
    return out


def per_review_s95(rows: list[tuple[str, float, int, int]]) -> dict[str, float]:
    by_review: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for meta_id, score, gold, row_idx in rows:
        by_review[meta_id].append((score, row_idx, gold))
    out: dict[str, float] = {}
    for meta_id, items in by_review.items():
        items.sort(key=lambda t: (-t[0], t[1]))
        pos = sum(y for _, _, y in items)
        if pos == 0:
            continue
        need = math.ceil(0.95 * pos)
        got = 0
        s95 = 1.0
        for rank, (_, _, y) in enumerate(items, 1):
            got += y
            if got >= need:
                s95 = rank / len(items)
                break
        out[meta_id] = s95
    return out


def macro_mean(per_review: dict[str, float]) -> float:
    return sum(per_review.values()) / len(per_review)


def bootstrap_mean_diff(
    diffs: list[float], n_boot: int = 10000, seed: int = 0
) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        samp = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(samp) / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return sum(diffs) / n, lo, hi


def print_table(
    title: str,
    metrics: dict[tuple[str, str, str], dict[str, float]],
    split: str,
    conds: list[tuple[str, str]],
    *,
    workload_saved: bool = False,
) -> None:
    print(f"\n{'=' * 92}\n{title}\n{'=' * 92}")
    for cohort in COHORTS:
        print(f"\n--- {cohort.upper()} ({split}) ---")
        header = f"{'Model':32s}  " + "  ".join(f"{label:>6s}" for label, _ in conds)
        print(header)
        print("-" * len(header))
        for name, model, has_full in MODELS:
            cells: list[str] = []
            for _, cond in conds:
                if cond == "full_text" and not has_full:
                    cells.append(f"{'-':>6s}")
                    continue
                val = macro_mean(metrics[cohort, model, cond])
                if workload_saved:
                    val = 0.95 - val
                cells.append(f"{r2(val):>6s}")
            print(f"{name:32s}  " + "  ".join(cells))


def print_bootstrap_summary(pr_auc: dict[tuple[str, str, str], dict[str, float]]) -> None:
    print(f"\n{'=' * 92}\nPAIRED BOOTSTRAP SUMMARY (Section 4.3 & 4.4)\n{'=' * 92}")
    full_diffs: list[float] = []
    newer_diffs: list[float] = []
    newer_w = newer_t = newer_l = 0
    selective_conds = [c for _, c in TABLE3_CONDS if c not in ("title_abstract", "full_text")]

    for cohort in COHORTS:
        for name, model, has_full in MODELS:
            pr_ta = pr_auc[cohort, model, "title_abstract"]
            if has_full:
                pr_full = pr_auc[cohort, model, "full_text"]
                for mid in sorted(set(pr_ta) & set(pr_full)):
                    full_diffs.append(pr_full[mid] - pr_ta[mid])
            if name in NEWER_MODELS:
                best_pr = None
                best_m = -1.0
                for c in selective_conds:
                    pr = pr_auc[cohort, model, c]
                    m = macro_mean(pr)
                    if m > best_m + 1e-15:
                        best_m = m
                        best_pr = pr
                assert best_pr is not None
                for mid in sorted(set(pr_ta) & set(best_pr)):
                    d = best_pr[mid] - pr_ta[mid]
                    newer_diffs.append(d)
                    if d > 1e-12:
                        newer_w += 1
                    elif d < -1e-12:
                        newer_l += 1
                    else:
                        newer_t += 1

    mean_f, lo_f, hi_f = bootstrap_mean_diff(full_diffs, seed=2)
    mean_n, lo_n, hi_n = bootstrap_mean_diff(newer_diffs, seed=3)
    print(
        f"Full vs T+A (pooled cohort/model/review pairs, n={len(full_diffs)}): "
        f"mean delta = {mean_f:+.4f}, 95% CI [{lo_f:+.4f}, {hi_f:+.4f}]"
    )
    print(
        f"Newer 4 models best selective vs T+A (pooled cohort/model/review pairs, n={len(newer_diffs)}): "
        f"mean delta = {mean_n:+.4f}, 95% CI [{lo_n:+.4f}, {hi_n:+.4f}], "
        f"review W/T/L = {newer_w}/{newer_t}/{newer_l}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "predictions",
        help="Directory containing nemotron/ and qwen/ prediction CSVs.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("test", "validation"),
        help="Dataset split to evaluate (default: test).",
    )
    args = parser.parse_args()
    if not args.predictions_dir.exists():
        raise SystemExit(f"Predictions directory not found: {args.predictions_dir}")

    predictions = load_predictions(args.predictions_dir, args.split)
    conditions = {condition for _, condition in TABLE3_CONDS + TABLE4_CONDS}
    expected = {(cohort, model, condition)
                for cohort in COHORTS for _, model, has_full in MODELS for condition in conditions
                if has_full or condition != "full_text"}
    if missing := expected - predictions.keys():
        raise SystemExit(f"Missing prediction groups for {args.split}: {sorted(missing)}")

    pr_auc = {key: per_review_pr_auc(rows) for key, rows in predictions.items()}
    s95 = {key: per_review_s95(rows) for key, rows in predictions.items()}
    print_table("TABLE 3: Section-level PR-AUC", pr_auc, args.split, TABLE3_CONDS)
    print_table("TABLE 4: Cumulative sections PR-AUC", pr_auc, args.split, TABLE4_CONDS)
    print_table("APPENDIX TABLE 6: Screening workload S@95%", s95, args.split, WORKLOAD_CONDS)
    print_table("WSS@95% (0.95 minus S@95%)", s95, args.split, WORKLOAD_CONDS, workload_saved=True)
    print_bootstrap_summary(pr_auc)


if __name__ == "__main__":
    main()
