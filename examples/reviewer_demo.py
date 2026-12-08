"""Inspect two benchmark candidates on CPU and optionally join a saved screening CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

CONDITIONS = (
    "title", "abstract", "title_abstract", "introduction", "methods", "results",
    "discussion", "conclusion", "discussion_conclusion", "other", "full_text",
)
PAIR = ["meta_id", "pmid"]
METADATA = [
    "target_meta_pmid", "target_meta_title", "research_question", "meta_id",
    "pmid", "pmcid", "url", "title", "label",
]
PREDICTION_FIELDS = [
    "model_name", "prompt_hash", "gold_label", "predicted_label", "score",
    "parsed_ok", "candidate_truncated", "error",
]


def select_pairs(split: pd.DataFrame, target_pmid: str | None) -> pd.DataFrame:
    if target_pmid:
        split = split[split["target_meta_pmid"].eq(target_pmid)]
    for _, review in split.groupby("target_meta_pmid", sort=False):
        eligible = review[review["label"].isin(["0", "1"])]
        if eligible["label"].nunique() == 2:
            pairs = eligible.drop_duplicates("label")
            if pairs["pmid"].nunique() != 2:
                raise ValueError("The selected review has conflicting labels for the same PMID.")
            return pairs
    raise ValueError("Select a target review with both a cited and an uncited candidate.")


def attach_predictions(pairs: pd.DataFrame, path: Path, condition: str) -> pd.DataFrame:
    columns = [*PAIR, "prompt_condition", *PREDICTION_FIELDS]
    saved = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
    saved = saved.loc[saved["prompt_condition"].eq(condition), [*PAIR, *PREDICTION_FIELDS]]
    matched = pairs.merge(saved, on=PAIR, how="inner")
    if len(matched) != len(pairs) or matched.duplicated(PAIR).any():
        raise ValueError(f"Expected exactly one saved prediction per candidate for {condition}.")
    if not matched["label"].eq(matched["gold_label"]).all():
        raise ValueError("The prediction file's citation labels differ from the selected dataset rows.")
    return matched.drop(columns="gold_label")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path, help="Downloaded benchmark Parquet split")
    parser.add_argument("--target-pmid", help="Choose a review by its PubMed ID")
    parser.add_argument("--condition", choices=CONDITIONS, default="title_abstract")
    parser.add_argument("--predictions", type=Path, help="Saved CSV from the same cohort and split")
    parser.add_argument("--export-dir", type=Path, help="New directory for candidate CSV and sample Parquet")
    args = parser.parse_args(argv)

    try:
        split = pd.read_parquet(args.split)
        required = set(METADATA) | {args.condition}
        if missing := sorted(required - set(split.columns)):
            raise ValueError(f"Missing dataset fields: {', '.join(missing)}")
        pairs = select_pairs(split, args.target_pmid)
        summary = pairs[METADATA].copy()
        summary["condition"] = args.condition
        token_field = f"{args.condition}_llama3_tokens"
        if token_field in pairs:
            summary["llama3_tokens"] = pairs[token_field]
        summary["prediction_source"] = "none"
        if args.predictions:
            summary = attach_predictions(summary, args.predictions, args.condition)
            summary["prediction_source"] = "saved CSV"
        if args.export_dir:
            args.export_dir.mkdir(parents=True, exist_ok=False)
            summary.to_csv(args.export_dir / "candidates.csv", index=False)
            pairs.to_parquet(args.export_dir / "review.parquet", index=False)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"[reviewer] {exc}\n")

    first = pairs.iloc[0]
    print(f"Review PMID {first['target_meta_pmid']} | {first['target_meta_title']}")
    print(f"Research question: {first['research_question']}")
    print(f"Candidate input: {args.condition}")
    print("Citation labels: 1 = cited, 0 = no match in the checked references")
    if args.predictions:
        print(f"Precomputed screening output from {args.predictions.name}")
    else:
        print("Dataset inspection | no predictions loaded")
    for record in summary.to_dict("records"):
        pmid = record["pmid"]
        print(f"\nPMID {pmid} | Citation label {record['label']} | {record['title']}")
        print(f"Source: {record['url']} | PMCID {record['pmcid']}")
        if tokens := record.get("llama3_tokens"):
            print(f"Released Llama 3 token count: {tokens}")
        if args.predictions:
            print(
                f"Saved {record['model_name']}: label={record['predicted_label'] or 'missing'} "
                f"score={record['score'] or 'unavailable'} parsed_ok={record['parsed_ok']} "
                f"candidate_truncated={record['candidate_truncated']}"
            )
            if record["error"]:
                print(f"Saved error: {record['error']}")
        body = pairs.loc[pairs["pmid"].eq(pmid), args.condition].iloc[0]
        if pd.notna(body) and str(body).strip():
            excerpt = " ".join(str(body).split())
            print(excerpt[:350] + ("…" if len(excerpt) > 350 else ""))
        else:
            print("Section unavailable in this row.")
    if args.export_dir:
        print(f"\nExported candidates.csv and review.parquet to {args.export_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
