"""Verify v2 release files, exclusion identities, and preserved historical data."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from meta_screening.excel_exports import RELEASE_COLUMNS
from meta_screening.provenance import _package_code_sha256


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(run):
    run = Path(run)
    splits = run / "splits"
    ready = json.loads((splits / "dataset_ready_report.json").read_text())
    if not ready["passed"]:
        raise ValueError(ready["failures"])
    preparation_path = run / "preparation_manifest.json"
    preparation = (
        json.loads(preparation_path.read_text()) if preparation_path.is_file() else {}
    )
    if not all(
        (sha(p) == h for p, h in preparation.get("historical_files", {}).items())
    ):
        raise ValueError("Historical file changed")
    cfg = yaml.safe_load((splits / "config_snapshot.yaml").read_text())
    from .config_inputs import manifest_bytes

    exclusions = [
        json.loads(manifest_bytes(str(p)))
        for p in cfg["generation_quality"]["development_manifests"]
    ]
    targets = {str(x) for e in exclusions for x in e["development_target_pmids"]}
    candidates = {str(x) for e in exclusions for x in e["development_candidate_pmids"]}
    raw = pd.read_csv(run / "raw.csv", dtype=str, keep_default_na=False)
    if set(raw.target_meta_pmid) & targets:
        raise ValueError("Verification failed: not set(raw.target_meta_pmid) & targets")
    if set(raw.pmid) & candidates:
        raise ValueError("Verification failed: not set(raw.pmid) & candidates")
    keys = ["meta_id", "target_meta_pmid", "pmid", "pmcid", "label"]
    raw_index = raw.set_index(keys, verify_integrity=True)
    source_hash = json.loads((splits / "run_provenance.json").read_text())["package"][
        "package_code_sha256"
    ]
    if not source_hash == _package_code_sha256()[1]:
        raise ValueError("Source changed during build")
    summaries, frames, hashes = ({}, {}, {})
    for split in ["train", "validation", "test"]:
        p = splits / f"{split}_clean.parquet"
        schema = pq.read_schema(p)
        if not schema.names == RELEASE_COLUMNS:
            raise ValueError("Verification failed: schema.names == RELEASE_COLUMNS")
        if not all((pa.types.is_string(f.type) and f.nullable for f in schema)):
            raise ValueError(
                "Verification failed: all((pa.types.is_string(f.type) and f.nullable for f in schema))"
            )
        frame = pd.read_parquet(p).fillna("").astype(str)
        if set(frame.target_meta_pmid) & targets:
            raise ValueError(
                "Verification failed: not set(frame.target_meta_pmid) & targets"
            )
        if set(frame.pmid) & candidates:
            raise ValueError("Verification failed: not set(frame.pmid) & candidates")
        if not set(frame.label) == {"0", "1"}:
            raise ValueError("Verification failed: set(frame.label) == {'0', '1'}")
        if frame.duplicated(keys).any():
            raise ValueError("Verification failed: not frame.duplicated(keys).any()")
        for _, row in frame.iterrows():
            original = raw_index.loc[tuple((row[k] for k in keys))]
            for col in [
                "full_text",
                "abstract",
                "introduction",
                "methods",
                "results",
                "discussion",
                "conclusion",
                "other",
            ]:
                if not row[col] == original[col]:
                    raise ValueError(f"{split}: source text changed in {col}")
            if not int(row.full_text_chars) == len(row.full_text):
                raise ValueError(
                    "Verification failed: int(row.full_text_chars) == len(row.full_text)"
                )
        if not all(
            (set(g.label) == {"0", "1"} for _, g in frame.groupby("target_meta_pmid"))
        ):
            raise ValueError(
                "Verification failed: all((set(g.label) == {'0', '1'} for _, g in frame.groupby('target_meta_pmid')))"
            )
        summaries[split] = {
            "rows": len(frame),
            "reviews": frame.target_meta_pmid.nunique(),
            "label_counts": frame.label.value_counts().to_dict(),
            "topic_counts": frame.topic_id.value_counts().to_dict(),
        }
        frames[split] = frame
        hashes[p.name] = {"sha256": sha(p), "bytes": p.stat().st_size}
        preview = splits / f"{split}_clean_excel_preview.csv"
        hashes[preview.name] = {"sha256": sha(preview), "bytes": preview.stat().st_size}
    for left, right in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        for key in ["target_meta_pmid", "pmid"]:
            if set(frames[left][key]) & set(frames[right][key]):
                raise ValueError(f"Cross-split {key} overlap")
    debug = pd.read_csv(
        splits / "manual_debug_100_rows.csv", dtype=str, keep_default_na=False
    )
    review = pd.read_csv(
        run / "manual_review/review_100_full.csv", dtype=str, keep_default_na=False
    )
    judgments = pd.read_csv(
        run / "manual_review/adjudication.csv", dtype=str, keep_default_na=False
    )
    if not len(debug) == len(review) == len(judgments) == 100:
        raise ValueError(
            "Verification failed: len(debug) == len(review) == len(judgments) == 100"
        )
    if not debug[["debug_split", *keys]].equals(review[["debug_split", *keys]]):
        raise ValueError(
            "Verification failed: debug[['debug_split', *keys]].equals(review[['debug_split', *keys]])"
        )
    if not review[keys].equals(judgments[keys]):
        raise ValueError("Verification failed: review[keys].equals(judgments[keys])")
    from meta_screening.quality_pilot import REVIEW_FIELDS

    if not judgments[REVIEW_FIELDS].eq("").all().all():
        raise ValueError("Judgments were populated automatically")
    balanced = pd.read_csv(
        run / "manual_review/balanced/review_full.csv", dtype=str, keep_default_na=False
    )
    balanced_judgments = pd.read_csv(
        run / "manual_review/balanced/adjudication.csv",
        dtype=str,
        keep_default_na=False,
    )
    if not balanced.label.value_counts().get("0") == balanced.label.value_counts().get(
        "1"
    ):
        raise ValueError(
            "Verification failed: balanced.label.value_counts().get('0') == balanced.label.value_counts().get('1')"
        )
    if not balanced.pmid.nunique() == len(balanced):
        raise ValueError(
            "Verification failed: balanced.pmid.nunique() == len(balanced)"
        )
    if not balanced[keys].equals(balanced_judgments[keys]):
        raise ValueError(
            "Verification failed: balanced[keys].equals(balanced_judgments[keys])"
        )
    if not balanced_judgments[REVIEW_FIELDS].eq("").all().all():
        raise ValueError(
            "Verification failed: balanced_judgments[REVIEW_FIELDS].eq('').all().all()"
        )
    canonical = pd.concat(frames.values()).set_index(keys, verify_integrity=True)
    for _, row in balanced.iterrows():
        original = canonical.loc[tuple((row[k] for k in keys))]
        if not all(
            (row[col] == original[col] for col in RELEASE_COLUMNS if col not in keys)
        ):
            raise ValueError(
                "Verification failed: all((row[col] == original[col] for col in RELEASE_COLUMNS if col not in keys))"
            )
    hashes["manual_debug_100_rows.csv"] = {
        "sha256": sha(splits / "manual_debug_100_rows.csv")
    }
    report = {
        "passed": True,
        "raw_rows": len(raw),
        "raw_reviews": raw.target_meta_pmid.nunique(),
        "source_sha256": source_hash,
        "split_summaries": summaries,
        "files": hashes,
        "exclusion_overlap": {"targets": 0, "candidates": 0},
        "cross_split_overlap": 0,
        "historical_files_preserved": True
        if preparation.get("historical_files")
        else None,
        "untruncated_text_matches_raw": True,
        "manual_review_rows": 100,
        "manual_label_counts": review.label.value_counts().to_dict(),
        "balanced_review_rows": len(balanced),
        "balanced_label_counts": balanced.label.value_counts().to_dict(),
        "human_adjudication_status": "pending; human judgments remain blank",
    }
    (run / "independent_verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        verify(args.run)
    except (ValueError, OSError, KeyError) as exc:
        report = {"passed": False, "failure": str(exc)}
        (args.run / "independent_verification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
