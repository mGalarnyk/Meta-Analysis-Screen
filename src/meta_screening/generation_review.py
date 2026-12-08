#!/usr/bin/env python3
"""Expand the release review identities into complete text and human judgments."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import pandas as pd

from meta_screening.generation_quality import BuildAudit
from meta_screening.quality_pilot import write_review_materials


def balanced_review(source, per_label=50, seed=42):
    """Balance citation labels and rotate topics/reviews without repeated papers."""
    source = source.reset_index(drop=True)
    available = source.groupby("label").pmid.nunique()
    quota = min(per_label, int(available.get("0", 0)), int(available.get("1", 0)))
    if quota < 1:
        raise ValueError("Both citation labels are required for balanced adjudication")
    selected, used = [], set()
    # Sample the scarcer positive class first to preserve uncited alternatives.
    for label in ["1", "0"]:
        pools = {}
        for topic, part in source[source.label == label].groupby("topic_id", sort=True):
            targets = deque()
            for _, group in part.groupby("target_meta_pmid", sort=True):
                indices = sorted(
                    group.index,
                    key=lambda idx: hashlib.sha256(
                        f"{seed}|{label}|{source.loc[idx, 'target_meta_pmid']}|{source.loc[idx, 'pmid']}".encode()
                    ).digest(),
                )
                targets.append(deque(indices))
            pools[topic] = targets
        chosen = []
        while len(chosen) < quota:
            progress = False
            for targets in pools.values():
                while targets:
                    candidates = targets.popleft()
                    while candidates and source.loc[candidates[0], "pmid"] in used:
                        candidates.popleft()
                    if not candidates:
                        continue
                    idx = candidates.popleft()
                    if candidates:
                        targets.append(candidates)
                    chosen.append(idx)
                    used.add(source.loc[idx, "pmid"])
                    progress = True
                    break
                if len(chosen) == quota:
                    break
            if not progress:
                raise ValueError(
                    "Insufficient distinct candidate papers for balanced adjudication"
                )
        selected.extend(chosen)
    return source.loc[selected].reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-small-sample", action="store_true")
    args = parser.parse_args(argv)
    if args.out.exists():
        manifest_path = args.out / "review_manifest.json"
        if manifest_path.is_file():
            saved = json.loads(manifest_path.read_text())
            sources_match = all(
                hashlib.sha256((args.split_dir / name).read_bytes()).hexdigest()
                == value
                for name, value in saved["source_hashes"].items()
            )
            files_match = all(
                hashlib.sha256((args.out / name).read_bytes()).hexdigest() == value
                for name, value in saved["files"].items()
            )
            balanced = args.out / "balanced/review_manifest.json"
            if sources_match and files_match and balanced.is_file():
                companion = json.loads(balanced.read_text())
                if all(
                    hashlib.sha256(
                        (args.out / "balanced" / name).read_bytes()
                    ).hexdigest()
                    == value
                    for name, value in companion["files"].items()
                ):
                    print(
                        "[review] Verified existing review companions; preserving judgments."
                    )
                    return 0
        raise ValueError(
            "Review files or sources changed; preserve judgments and choose a new review directory"
        )
    identities = pd.read_csv(
        args.split_dir / "manual_debug_100_rows.csv", dtype=str, keep_default_na=False
    )
    keys = ["meta_id", "target_meta_pmid", "pmid", "pmcid", "label"]
    parts = []
    source_hashes = {}
    for split in ["train", "validation", "test"]:
        path = args.split_dir / f"{split}_clean.parquet"
        frame = pd.read_parquet(path).fillna("").astype(str)
        frame.insert(0, "debug_split", split)
        parts.append(frame)
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    source = pd.concat(parts, ignore_index=True)
    columns = ["debug_split", *keys]
    selected = identities[columns].merge(
        source, on=columns, how="left", validate="one_to_one", indicator=True
    )
    valid_size = 0 < len(selected) <= 100 if args.allow_small_sample else len(selected) == 100
    if not selected["_merge"].eq("both").all() or not valid_size:
        raise ValueError("The review sample size or canonical row identities are invalid")
    selected = selected.drop(columns="_merge")
    selected = selected[["debug_split", *parts[0].columns.drop("debug_split")]]
    args.out.mkdir(parents=True)
    selected.to_csv(args.out / "review_100_full.csv", index=False)
    write_review_materials(selected, args.out, BuildAudit(args.split_dir / "quality"))
    manifest = {
        "rows": len(selected),
        "status": "awaiting_manual_review",
        "source_profile": "canonical_parquet_same_identities_as_public_manual_debug",
        "label_counts": selected.label.value_counts().to_dict(),
        "topic_counts": selected.topic_id.value_counts().to_dict(),
        "split_counts": selected.debug_split.value_counts().to_dict(),
        "source_hashes": source_hashes,
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.out.iterdir()
            if p.is_file()
        },
        "evaluation_policy": "Dataset integrity QA only. No screening-prompt or threshold tuning on test.",
    }
    balanced = balanced_review(source)
    balanced_out = args.out / "balanced"
    balanced_out.mkdir()
    balanced.to_csv(balanced_out / "review_full.csv", index=False)
    write_review_materials(
        balanced, balanced_out, BuildAudit(args.split_dir / "quality")
    )
    balanced_manifest = {
        "rows": len(balanced),
        "label_counts": balanced.label.value_counts().to_dict(),
        "topic_counts": balanced.topic_id.value_counts().to_dict(),
        "split_counts": balanced.debug_split.value_counts().to_dict(),
        "unique_candidate_pmids": balanced.pmid.nunique(),
        "seed": 42,
        "source_hashes": source_hashes,
        "status": "awaiting_manual_review",
        "sampling": "Equal labels, up to 50 each; round-robin topics and target reviews; distinct candidate papers.",
        "interpretation": "Purposive adjudication sample, not a population accuracy estimate.",
        "evaluation_policy": manifest["evaluation_policy"],
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in balanced_out.iterdir()
            if p.is_file()
        },
    }
    (balanced_out / "review_manifest.json").write_text(
        json.dumps(balanced_manifest, indent=2) + "\n"
    )
    manifest["files"]["balanced/review_manifest.json"] = hashlib.sha256(
        (balanced_out / "review_manifest.json").read_bytes()
    ).hexdigest()
    # Write the completion marker only after both companions exist.
    (args.out / "review_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))
    print(json.dumps(balanced_manifest, indent=2))
    return 0


if __name__ == "__main__":
    main()
