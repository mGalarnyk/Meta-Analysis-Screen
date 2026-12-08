"""Summarize screening prediction CSVs with ranking/workload metrics.

Primary claims for this benchmark are ranking and workload reduction, not
autonomous eligibility classification. Positives are citation proxies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from meta_screening.screening_metrics import summarize_frame


def add_arguments(ap):
    ap.add_argument("paths", nargs="+", type=Path, help="Prediction CSV path(s)")
    ap.add_argument("--out-json", type=Path, default=None)


def run_command(args) -> int:
    reports = []
    for path in args.paths:
        df = pd.read_csv(path)
        summary = summarize_frame(df)
        summary["path"] = str(path)
        if "model_name" in df.columns and len(df):
            summary["model_name"] = str(df["model_name"].iloc[0])
        if "prompt_condition" in df.columns and len(df):
            summary["prompt_condition"] = str(df["prompt_condition"].iloc[0])
        if "prompt_hash" in df.columns and df["prompt_hash"].notna().any():
            summary["prompt_hash"] = str(df["prompt_hash"].dropna().iloc[0])
        reports.append(summary)
        print(json.dumps(summary, indent=2))

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run_command(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
