#!/usr/bin/env python3
"""Curate a completed generation run offline into new dataset bundles."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import partial
from inspect import getfile
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow.parquet as pq

from meta_screening.clean_sections import load_tokenizer, run_command as clean_sections
from meta_screening.replay_dataset import sha
from meta_screening.release_text import clean_display_table

if __package__:
    from .export_hf_release import SPLITS, export, load_checked_rights, publication_is_valid, qualifying_urls
    from .release_citations import (
        candidate_publication_exclusion,
        check_label,
        load_review,
        normalize_doi,
        normalize_pmcid,
        normalize_pmid,
    )
    from .validate_licenses import validate
else:
    from export_hf_release import SPLITS, export, load_checked_rights, publication_is_valid, qualifying_urls
    from release_citations import (
        candidate_publication_exclusion,
        check_label,
        load_review,
        normalize_doi,
        normalize_pmcid,
        normalize_pmid,
    )
    from validate_licenses import validate

ARMS = ("nemotron", "qwen")
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("target_meta_pmid", "target_meta_pub_date", "pmid", "pmcid", "doi", "title", "label")


def pair(row):
    return row["target_meta_pmid"], row["pmid"]


def article_ids(pmid, pmcid, doi):
    return {(kind, value) for kind, value in (
        ("pmid", normalize_pmid(pmid)), ("pmcid", normalize_pmcid(pmcid)), ("doi", normalize_doi(doi))
    ) if value}


def candidate_ids(row):
    return article_ids(row["pmid"], row.get("pmcid"), row.get("doi"))


def identity_exclusions(cohorts, target_ids):
    """Preserve split assignment and prioritize holdouts when identities collide."""
    eligible = {}
    reasons = {}
    for arm, splits in cohorts.items():
        reasons[arm] = exclusions = {}
        eligible[arm] = retained = {}
        target_splits = {}
        for split in reversed(SPLITS):
            for review in sorted({pair(row)[0] for row in splits[split]}):
                identities = target_ids[arm](review)
                if any(target_splits.get(key, split) != split for key in identities):
                    for row in splits[split]:
                        if pair(row)[0] == review:
                            exclusions[pair(row)] = "cross_split_target_identity"
                else:
                    target_splits.update(dict.fromkeys(identities, split))
        candidate_splits = {}
        for split in reversed(SPLITS):
            retained[split] = []
            for row in splits[split]:
                key = pair(row)
                identities = candidate_ids(row)
                if key in exclusions:
                    continue
                if any(target_splits.get(item, split) != split for item in identities):
                    exclusions[key] = "cross_split_candidate_target_identity"
                elif any(candidate_splits.get(item, split) != split for item in identities):
                    exclusions[key] = "cross_split_candidate_identity"
                else:
                    retained[split].append(row)
                    candidate_splits.update(dict.fromkeys(identities, split))

    heldout_ids = {
        arm: {
            identity for split in ("validation", "test") for row in paired_groups(splits[split])
            for identity in (candidate_ids(row) | target_ids[arm](pair(row)[0]))
        }
        for arm, splits in eligible.items()
    }
    for arm, splits in eligible.items():
        other_ids = set().union(*(ids for other, ids in heldout_ids.items() if other != arm))
        for row in splits["train"]:
            if (candidate_ids(row) | target_ids[arm](pair(row)[0])) & other_ids:
                reasons[arm][pair(row)] = "other_arm_heldout_identity"
    return reasons


def paired_groups(rows):
    labels = defaultdict(set)
    for row in rows:
        labels[pair(row)[0]].add(row["label"])
    return [row for row in rows if labels[pair(row)[0]] == {"0", "1"}]


def load_dispositions(path):
    ledger = json.loads(path.read_text(encoding="utf-8"))
    targets = ledger["targets"]
    pairs = {pair(item): item["reason"] for item in ledger["pairs"]}
    if len(pairs) != len(ledger["pairs"]):
        raise ValueError("Duplicate reviewed pair in release exclusions")
    entries = [((review,), reason) for review, reason in targets.items()]
    entries.extend(pairs.items())
    for identifiers, reason in entries:
        if not all(isinstance(pmid, str) and pmid.isdecimal() for pmid in identifiers) or not reason.strip():
            raise ValueError("Release exclusions require exact PMID identities and a reason")
    return targets, pairs


def read_identity_splits(path):
    return {
        split: pq.ParquetFile(path / f"{split}_clean.parquet").read(columns=FIELDS).to_pylist()
        for split in SPLITS
    }


def review_inputs(run, splits, targets, pairs):
    sources = run / "splits/quality/sources"
    reviews = {}
    candidates = {}
    checks = {}
    for rows in splits.values():
        for row in rows:
            review, pmid = pair(row)
            if review not in reviews:
                reviews[review] = load_review(sources, review)
            reason = check_label(row, reviews[review])
            if pmid not in candidates:
                candidates[pmid] = candidate_publication_exclusion(sources, pmid)
            reason = reason or candidates[pmid]
            if review in targets:
                reason = "reviewed_target_scope_error"
            elif (review, pmid) in pairs:
                reason = "reviewed_candidate_scope_error"
            if reason:
                checks[(review, pmid)] = reason
    return reviews, checks


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def curate(run, output, dispositions, *, section_cleaned=None):
    started = monotonic()
    run, output = run.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(run):
        raise ValueError("Choose a new output directory outside the generation run")
    standalone = (run / "splits").is_dir()
    arms = {"run": run} if standalone else {arm: run / arm for arm in ARMS}
    if any(not (path / "splits").is_dir() for path in arms.values()):
        raise ValueError("Expected a completed standalone build or paired Nemotron and Qwen run")
    targets, pairs = load_dispositions(dispositions)
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".curate-release-", dir=output.parent) as scratch:
        root = Path(scratch)
        if section_cleaned is None:
            section_cleaned = root / "sections"
            if clean_sections(argparse.Namespace(run=run, output_dir=section_cleaned)):
                raise ValueError("Source section recovery failed")

        work = root / "release"
        if not standalone:
            work.mkdir()
        checked, rights, identity_functions, reviews_by_arm, reasons = {}, {}, {}, {}, {}
        sections = json.loads((section_cleaned / "section_cleaning_report.json").read_text())
        for arm, arm_run in arms.items():
            print(f"[curate] Checking {arm} citation and rights evidence", flush=True)
            cleaned_splits = section_cleaned / "splits" if standalone else section_cleaned / arm / "splits"
            splits = read_identity_splits(cleaned_splits)
            original = read_identity_splits(arm_run / "splits")
            reviews, reasons[arm] = review_inputs(arm_run, original, targets, pairs)
            reviews_by_arm[arm] = reviews

            def target_identity(pmid, reviews=reviews):
                review = reviews[pmid]
                return article_ids(pmid, review.target_pmcid, review.target_doi)

            identity_functions[arm] = target_identity
            locators = arm_run / "license_validation/papers.json"
            if not locators.is_file():
                locators = root / "license_validation" / arm / "papers.json"
                report = validate(arm_run, locators.parent, all_papers=True)
                if report["source_checks_passed"] is not True:
                    raise ValueError(f"Saved license source check failed for {arm}")
            rights[arm] = load_checked_rights(
                arm_run, {row["pmid"] for rows in splits.values() for row in rows}, locator_path=locators
            )
            allowed = {pmid for pmid, paper in rights[arm].items() if qualifying_urls(paper)}
            checked[arm] = {}
            for split, rows in splits.items():
                checked[arm][split] = paired_groups([
                    row for row in rows if pair(row) not in reasons[arm] and row["pmid"] in allowed
                    and publication_is_valid(rights[arm][row["pmid"]], row["target_meta_pub_date"])
                ])

        for arm, exclusions in identity_exclusions(checked, identity_functions).items():
            reasons[arm].update(exclusions)

        manifests, final_cohorts = {}, {}
        for arm, arm_run in arms.items():
            reviews = reviews_by_arm[arm]
            tokenizer, tokenizer_name = load_tokenizer(arm_run)
            bundle = work if standalone else work / arm
            manifests[arm] = export(
                arm_run / "splits", section_cleaned, bundle, rights[arm], arm=arm,
                format_text=partial(clean_display_table, tokenizer=tokenizer),
                exclusions=reasons[arm], curation={
                    "adjudications_sha256": sha(dispositions),
                    "display_tokenizer": tokenizer_name,
                    "target_bibliographies": dict(Counter(item.status for item in reviews.values())),
                    "bibliography_entries": sum(item.bibliography_entries for item in reviews.values()),
                    "bibliography_entries_with_usable_identifiers_or_titles": sum(
                        item.identified_references for item in reviews.values()
                    ),
                    "incoming_rows": sections["models"][arm]["input"]["rows"],
                    "complete_section_rows": sections["models"][arm]["kept"]["rows"],
                    "sections_recovered": sections["models"][arm]["blank_cells_recovered_by_section"],
                    "holdout_policy": "Isolate document identities across splits within the cohort."
                    if standalone else "Isolate document identities within each arm and both arms' holdouts from all training.",
                },
            )
            final_cohorts[arm] = read_identity_splits(bundle)
            print(f"[curate] {arm}: {manifests[arm]['rows']:,} pairs", flush=True)

        if any(identity_exclusions(final_cohorts, identity_functions).values()):
            raise ValueError("Release contains unresolved document identity leakage")
        for arm, splits in final_cohorts.items():
            if any(pair(row) in reasons[arm] for rows in splits.values() for row in rows):
                raise ValueError(f"{arm} release contains excluded pairs")
        report = {
            "source_run": str(run),
            "seconds": round(monotonic() - started, 3),
            "section_cleaning_report_sha256": sha(section_cleaned / "section_cleaning_report.json"),
            "adjudications_sha256": sha(dispositions),
            "implementation_sha256": {
                filename: sha(ROOT / filename) for filename in (
                    "scripts/curate_release.py",
                    "scripts/export_hf_release.py",
                    "scripts/release_citations.py",
                    "scripts/validate_licenses.py",
                )
            } | {
                "src/meta_screening/clean_sections.py": sha(Path(getfile(clean_sections))),
                "src/meta_screening/release_text.py": sha(Path(getfile(clean_display_table))),
            },
            "arms": {
                arm: {
                    "manifest_sha256": sha((work if standalone else work / arm) / "release_manifest.json"),
                    "exclusions": [
                        {
                            "target_meta_pmid": review,
                            "pmid": pmid,
                            "reason": reason,
                            "reviewed_detail": targets.get(review) or pairs.get((review, pmid)),
                        }
                        for (review, pmid), reason in sorted(reasons[arm].items())
                    ],
                }
                for arm in arms
            },
        }
        write_json(work / "curation_report.json", report)
        if output.exists():
            raise ValueError(f"Curated output appeared during export: {output}")
        work.rename(output)
    return manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed standalone or paired generation run")
    parser.add_argument("--output-dir", required=True, type=Path, help="New output directory for curated bundles")
    dispositions = ROOT / "configs/release_exclusions.json"
    if not dispositions.is_file():
        dispositions = ROOT / "configs/curation/release_exclusions.json"
    parser.add_argument("--adjudications", type=Path, default=dispositions)
    parser.add_argument("--section-cleaned", type=Path, help="Reuse checksum-matched section recovery")
    args = parser.parse_args(argv)
    try:
        curate(args.run, args.output_dir, args.adjudications, section_cleaned=args.section_cleaned)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"[error] Release curation failed: {exc}\n")
    print(f"[curate] Bundles and audit report: {args.output_dir.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
