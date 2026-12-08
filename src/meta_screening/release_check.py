"""Fail-closed publication gate for a completed dataset build."""
from __future__ import annotations

import argparse
import calendar
from collections import Counter, defaultdict
import json
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from .excel_exports import RELEASE_COLUMNS, TEXT_COLS
from .io_utils import retry_transient_io


SPLITS = ["train", "validation", "test"]
NULL_TEXT_SENTINELS = pa.array(["nan", "none", "<na>"])
TASK_DEFINITION = "citation_conditioned_relevance_prioritization"
LABEL_DEFINITIONS = {
    "1": "successfully resolved paper cited by the target review",
    "0": "temporally eligible PubMed hard negative not cited by the target review",
}


def _read_json(path: Path, failures: list[str], default):
    if not path.exists():
        failures.append(f"missing expected report: {path}")
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(f"invalid JSON report {path}: {type(exc).__name__}")
        return default


def _count_null_text_sentinels(path: Path) -> dict[str, int]:
    parquet = pq.ParquetFile(path)
    columns = [column for column in TEXT_COLS if column in parquet.schema_arrow.names]
    counts = {column: 0 for column in columns}
    for batch in parquet.iter_batches(batch_size=256, columns=columns):
        for column, values in zip(columns, batch.columns):
            normalized = pc.utf8_lower(pc.utf8_trim_whitespace(values))
            matches = pc.fill_null(
                pc.is_in(normalized, value_set=NULL_TEXT_SENTINELS),
                False,
            )
            counts[column] += int(pc.sum(matches).as_py() or 0)
    return {column: count for column, count in counts.items() if count}


def clean_topic_coverage(
    split_dir: Path,
    topics: list[str],
    *,
    parquet: bool,
    minimum_reviews_per_topic: int,
    require_each_split: bool,
) -> dict:
    """Count actual clean review groups that have both citation labels."""
    columns = ["topic_id", "target_meta_pmid", "label"]
    by_split = {}
    retained_reviews = {topic: set() for topic in topics}
    missing = {}
    for split in SPLITS:
        if parquet:
            path = split_dir / f"{split}_clean.parquet"
            rows = pq.ParquetFile(path).read(columns=columns).to_pylist()
        else:
            import pandas as pd

            path = split_dir / f"{split}_clean.csv"
            rows = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False).to_dict("records")
        review_labels = defaultdict(set)
        counts = {topic: Counter() for topic in topics}
        for row in rows:
            topic, review, label = (row[column] for column in columns)
            if topic in counts and review and str(label) in {"0", "1"}:
                counts[topic][str(label)] += 1
                review_labels[(topic, str(review))].add(str(label))
        both_labels = {topic: set() for topic in topics}
        for (topic, review), labels in review_labels.items():
            if labels == {"0", "1"}:
                both_labels[topic].add(review)
        by_split[split] = {
            topic: {
                "both_label_reviews": len(both_labels[topic]),
                "label_counts": {label: counts[topic][label] for label in ("0", "1")},
            }
            for topic in topics
        }
        missing_topics = [topic for topic in topics if not both_labels[topic]]
        if missing_topics:
            missing[split] = missing_topics
        for topic in topics:
            retained_reviews[topic].update(both_labels[topic])

    total = {topic: len(reviews) for topic, reviews in retained_reviews.items()}
    underpowered = {
        topic: count for topic, count in total.items() if count < minimum_reviews_per_topic
    }
    return {
        "passed": not underpowered and (not require_each_split or not missing),
        "minimum_reviews_per_topic": minimum_reviews_per_topic,
        "require_each_split": require_each_split,
        "retained_reviews_by_topic": total,
        "missing_topics_by_split": missing,
        "underpowered_topics": underpowered,
        "splits": by_split,
    }


def _publication_bounds(pub_date: object, precision: object) -> tuple[date | None, date | None]:
    try:
        parsed = date.fromisoformat(str(pub_date).strip())
    except (TypeError, ValueError):
        return None, None
    precision_text = str(precision or "").strip().lower()
    if precision_text == "day":
        return parsed, parsed
    if precision_text == "month":
        return (
            date(parsed.year, parsed.month, 1),
            date(parsed.year, parsed.month, calendar.monthrange(parsed.year, parsed.month)[1]),
        )
    if precision_text == "year":
        return date(parsed.year, 1, 1), date(parsed.year, 12, 31)
    return None, None


def _validate_parquet_against_target_provenance(
    path: Path,
    target_date_provenance: list[dict],
) -> dict:
    """Independently recheck every released row against exact target bounds."""
    by_meta_id = {str(entry.get("meta_id", "")): entry for entry in target_date_provenance}
    counts = {
        "rows_checked": 0,
        "missing_target_provenance": 0,
        "target_metadata_mismatches": 0,
        "missing_or_invalid_candidate_dates": 0,
        "positive_candidates_not_certainly_available_by_target": 0,
        "negative_candidates_not_certainly_available_by_target": 0,
    }
    examples: list[dict] = []
    columns = [
        "meta_id", "target_meta_pmid", "target_meta_pub_date", "pmid", "label",
        "pub_date", "pub_date_precision",
    ]
    parquet = pq.ParquetFile(path)
    missing_columns = [column for column in columns if column not in parquet.schema_arrow.names]
    if missing_columns:
        return {
            **counts,
            "passed": False,
            "missing_columns": missing_columns,
            "failures": {"missing_columns": len(missing_columns)},
            "examples": [],
        }

    for batch in parquet.iter_batches(batch_size=4096, columns=columns):
        values = batch.to_pydict()
        for index in range(batch.num_rows):
            counts["rows_checked"] += 1
            meta_id = str(values["meta_id"][index] or "").strip()
            target_pmid = str(values["target_meta_pmid"][index] or "").strip()
            target_date = str(values["target_meta_pub_date"][index] or "").strip()
            candidate_pmid = str(values["pmid"][index] or "").strip()
            provenance = by_meta_id.get(meta_id)
            reason = ""
            if provenance is None:
                counts["missing_target_provenance"] += 1
                reason = "missing_target_provenance"
            elif (
                target_pmid != str(provenance.get("target_meta_pmid", "")).strip()
                or target_date != str(provenance.get("normalized_date", "")).strip()
            ):
                counts["target_metadata_mismatches"] += 1
                reason = "target_metadata_mismatch"
            else:
                try:
                    ceiling = date.fromisoformat(str(provenance.get("ceiling", "")).strip())
                    floor = date.fromisoformat(str(provenance.get("floor", "")).strip())
                except (TypeError, ValueError):
                    ceiling = None
                    floor = None
                earliest, latest = _publication_bounds(
                    values["pub_date"][index], values["pub_date_precision"][index]
                )
                if ceiling is None or floor is None or earliest is None or latest is None:
                    counts["missing_or_invalid_candidate_dates"] += 1
                    reason = "missing_or_invalid_candidate_date_or_target_bounds"
                elif str(values["label"][index] or "").strip() == "1" and latest > floor:
                    counts["positive_candidates_not_certainly_available_by_target"] += 1
                    reason = "positive_not_certainly_available_by_target"
                elif str(values["label"][index] or "").strip() == "0" and latest > floor:
                    counts["negative_candidates_not_certainly_available_by_target"] += 1
                    reason = "negative_not_certainly_available_by_target"

            if reason and len(examples) < 20:
                examples.append(
                    {
                        "reason": reason,
                        "meta_id": meta_id,
                        "target_meta_pmid": target_pmid,
                        "target_meta_pub_date": target_date,
                        "pmid": candidate_pmid,
                        "label": str(values["label"][index] or ""),
                        "pub_date": str(values["pub_date"][index] or ""),
                        "pub_date_precision": str(values["pub_date_precision"][index] or ""),
                    }
                )

    failures = {
        key: value
        for key, value in counts.items()
        if key != "rows_checked" and value
    }
    return {
        **counts,
        "passed": not failures,
        "missing_columns": [],
        "failures": failures,
        "examples": examples,
    }


def validate_release(
    *,
    config: Path,
    raw: Path,
    split_dir: Path,
    require_release_artifacts: bool,
    demo: bool = False,
) -> dict:
    failures: list[str] = []
    try:
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        cfg = {}
        failures.append(f"could not read config {config}: {type(exc).__name__}")

    if cfg.get("dataset", {}).get("validation_profile") == "smoke":
        failures.append("smoke_profile_not_release_eligible")

    required = [
        raw,
        split_dir / "build_report.json",
        split_dir / "split_report.json",
        split_dir / "finalize_dataset_report.json",
        split_dir / "audit_report.json",
        split_dir / "dataset_stats.json",
        split_dir / "truncation_report.json",
    ]
    for split in SPLITS:
        required.extend([split_dir / f"{split}.csv", split_dir / f"{split}_clean.csv"])
    if require_release_artifacts:
        required.extend(
            [
                split_dir / "parquet_export_report.json",
                split_dir / "excel_preview_report.json",
                split_dir / "manual_debug_100_rows.csv",
                split_dir / "manual_debug_100_rows.manifest.json",
            ]
        )
        for split in SPLITS:
            required.extend(
                [
                    split_dir / f"{split}_clean.parquet",
                    split_dir / f"{split}_clean_excel_preview.csv",
                ]
            )
    for path in required:
        if not path.exists():
            failures.append(f"missing expected output: {path}")

    build = _read_json(split_dir / "build_report.json", failures, {})
    audit = _read_json(split_dir / "audit_report.json", failures, {})
    if audit.get("validation_profile") == "smoke":
        failures.append("smoke audit is not release eligible")
    truncation = _read_json(split_dir / "truncation_report.json", failures, {})

    expected_generation = {
        "provider": str(cfg.get("llm", {}).get("provider", "ollama")),
        "model": str(cfg.get("llm", {}).get("model", "llama3")),
        "temperature": float(cfg.get("llm", {}).get("temperature", 0.0)),
        "seed": int(cfg.get("llm", {}).get("seed", 42)),
    }
    think = cfg.get("llm", {}).get("think")
    if think is not None:
        expected_generation["think"] = think
    if {k: build.get("llm_generation", {}).get(k) for k in expected_generation} != expected_generation:
        failures.append(
            "build_report llm_generation does not match config: "
            f"{build.get('llm_generation')} != {expected_generation}"
        )
    if cfg.get("generation_quality", {}).get("enabled"):
        quality = _read_json(split_dir / "quality" / "quality_report.json", failures, {})
        if not quality.get("passed"):
            failures.append("generation source-order/scope audit did not pass")
        if not build.get("llm_generation", {}).get("model_digest"):
            failures.append("generation model digest is missing")
        if require_release_artifacts:
            licenses = _read_json(split_dir / "quality" / "license_manifest.json", failures, {})
            if not licenses.get("papers") or any(p.get("publication_disposition") != "allowlisted" for p in licenses.get("papers", [])):
                failures.append("article license review is required before publication")

    if build.get("task_definition") != TASK_DEFINITION:
        failures.append(
            "build_report task definition is missing or incorrect: "
            f"{build.get('task_definition')!r}"
        )
    if build.get("label_definitions") != LABEL_DEFINITIONS:
        failures.append(
            "build_report label definitions are missing or incorrect: "
            f"{build.get('label_definitions')!r}"
        )
    target_date_provenance = build.get("target_date_provenance", [])
    expected_targets = int(build.get("successful_target_meta_analyses", -1))
    if len(target_date_provenance) != expected_targets:
        failures.append(
            "target date provenance count does not match successful targets: "
            f"{len(target_date_provenance)} != {expected_targets}"
        )
    provenance_pmids = []
    provenance_meta_ids = []
    for entry in target_date_provenance:
        provenance_pmids.append(str(entry.get("target_meta_pmid", "")))
        provenance_meta_ids.append(str(entry.get("meta_id", "")))
        missing = [
            key for key in [
                "meta_id", "target_meta_pmid", "normalized_date", "precision",
                "floor", "ceiling", "source", "raw",
            ]
            if not str(entry.get(key, "")).strip()
        ]
        if missing:
            failures.append(
                f"target date provenance is incomplete for {entry.get('target_meta_pmid')}: {missing}"
            )
    if len(set(provenance_pmids)) != len(provenance_pmids):
        failures.append("target date provenance contains duplicate target PMIDs")
    if len(set(provenance_meta_ids)) != len(provenance_meta_ids):
        failures.append("target date provenance contains duplicate meta IDs")
    if not audit.get("passed", False):
        failures.append(f"split audit failed: {audit.get('failures', [])}")
    if audit.get("task_definition") != TASK_DEFINITION:
        failures.append("split audit did not verify the citation-relevance task definition")
    split_report = build.get("split_report", {})
    rules = split_report.get("rules", {})
    if rules.get("candidate_evidence_synthesis_policy") != "retained_and_flagged_uniformly":
        failures.append("candidate evidence-synthesis policy is not uniform across splits")
    if not rules.get("candidate_paper_dates_are_filtered_per_target", False):
        failures.append("per-target candidate publication-date filtering was not recorded")
    if not rules.get("every_released_meta_id_has_both_labels", False):
        failures.append("released target groups were not guaranteed to contain both labels")
    temporal = split_report.get("candidate_temporal_integrity", {})
    if not temporal.get("enforced", False) or not temporal.get("passed", False):
        failures.append(
            "candidate temporal-integrity gate was not enforced or did not pass: "
            f"{temporal.get('failures', {})}"
        )

    truncation_entries = truncation.get("splits", [])
    if len(truncation_entries) != 6:
        failures.append(
            f"truncation report must contain six split files; found {len(truncation_entries)}"
        )
    for entry in truncation_entries:
        if entry.get("flagged_vs_raw") not in (0, None):
            failures.append(
                f"raw-to-split text loss flagged in {entry.get('name')}: "
                f"{entry.get('flagged_vs_raw')} rows"
            )

    parquet_rows: dict[str, int] = {}
    null_text_sentinels: dict[str, dict[str, int]] = {}
    provenance_temporal_validation: dict[str, dict] = {}
    if require_release_artifacts:
        parquet_report = _read_json(
            split_dir / "parquet_export_report.json", failures, []
        )
        preview_report = _read_json(
            split_dir / "excel_preview_report.json", failures, []
        )
        manual = _read_json(
            split_dir / "manual_debug_100_rows.manifest.json", failures, {}
        )

        if len(parquet_report) != 3:
            failures.append(
                f"Parquet export report must contain three splits; found {len(parquet_report)}"
            )
        for split, entry in zip(SPLITS, parquet_report):
            validation = entry.get("validation", {})
            parquet_rows[split] = int(entry.get("rows", 0))
            if int(entry.get("columns", 0)) != len(RELEASE_COLUMNS):
                failures.append(f"{split} Parquet does not have 74 columns")
            if not validation.get("passed", False):
                failures.append(f"{split} CSV-to-Parquet cell validation failed")
            if validation.get("null_position_mismatches"):
                failures.append(f"{split} Parquet null positions changed")
            path = split_dir / f"{split}_clean.parquet"
            if path.exists():
                sentinels = _count_null_text_sentinels(path)
                null_text_sentinels[split] = sentinels
                if sentinels:
                    failures.append(
                        f"{split} contains literal missing-value text in text fields: {sentinels}"
                    )
                provenance_validation = _validate_parquet_against_target_provenance(
                    path, target_date_provenance
                )
                provenance_temporal_validation[split] = provenance_validation
                if not provenance_validation.get("passed", False):
                    failures.append(
                        f"{split} failed exact target-date provenance validation: "
                        f"{provenance_validation.get('failures', {})}"
                    )

        if len(preview_report) != 3:
            failures.append(
                f"Excel preview report must contain three splits; found {len(preview_report)}"
            )
        for split, entry in zip(SPLITS, preview_report):
            validation = entry.get("validation", {})
            if not entry.get("headers_identical_to_source", False):
                failures.append(f"{split} preview header differs from source")
            if entry.get("excluded_columns"):
                failures.append(f"{split} preview omitted columns: {entry['excluded_columns']}")
            if entry.get("input_columns") != len(RELEASE_COLUMNS) or entry.get(
                "output_columns"
            ) != len(RELEASE_COLUMNS):
                failures.append(f"{split} preview does not have 74 columns")
            if not entry.get("source_size_unchanged", False):
                failures.append(f"{split} preview generation changed its Parquet source")
            if entry.get("truncated_cells"):
                failures.append(f"{split} preview hit Excel hard-limit truncation")
            if not validation.get("passed", False):
                failures.append(f"{split} preview cell validation failed")
            if validation.get("null_position_mismatches"):
                failures.append(f"{split} preview null positions changed")

        expected_seed = int(cfg.get("split", {}).get("seed", 42))
        allocation = {"train": 34, "validation": 33, "test": 33}
        if demo:
            allocation = {split: min(quota, parquet_rows.get(split, 0))
                          for split, quota in allocation.items()}
        expected_review_rows = sum(allocation.values())
        if manual.get("rows") != expected_review_rows:
            failures.append(
                f"manual review must contain {expected_review_rows} rows; found {manual.get('rows')}"
            )
        if manual.get("seed") != expected_seed:
            failures.append(
                f"manual review seed differs from config: {manual.get('seed')} != {expected_seed}"
            )
        if manual.get("rows_by_split") != allocation:
            failures.append(
                f"manual review split allocation must be {allocation}; found {manual.get('rows_by_split')}"
            )
        if manual.get("source_profile") != "excel_preview":
            failures.append("manual review must be sampled from the public Excel previews")
        if int(manual.get("columns", 0)) != len(RELEASE_COLUMNS) + 1:
            failures.append("manual review must contain 74 release columns plus debug_split")
        if not manual.get("sha256"):
            failures.append("manual review manifest is missing its SHA-256 checksum")

        split_rows = build.get("split_report", {}).get("rows", {})
        for split in SPLITS:
            expected_rows = int(split_rows.get(f"{split}_clean", -1))
            if parquet_rows.get(split) != expected_rows:
                failures.append(
                    f"{split} clean row count differs between build and Parquet reports: "
                    f"{expected_rows} != {parquet_rows.get(split)}"
                )

    expected_topics = [str(topic["topic_id"]) for topic in cfg.get("topics", [])]
    missing_topics_by_split = {}
    coverage = None
    try:
        coverage = clean_topic_coverage(
            split_dir, expected_topics, parquet=require_release_artifacts,
            minimum_reviews_per_topic=int(cfg.get("split", {}).get("min_meta_analyses_per_topic", 1)),
            require_each_split=True,
        )
    except (OSError, ValueError, KeyError) as exc:
        failures.append(f"could not validate clean topic coverage: {exc}")
    if coverage is not None:
        missing_topics_by_split = coverage["missing_topics_by_split"]
        if not demo:
            for split, missing_topics in missing_topics_by_split.items():
                failures.append(f"{split} is missing configured topics: {missing_topics}")
            if coverage["underpowered_topics"]:
                failures.append(f"clean topic review counts below configured minimum: {coverage['underpowered_topics']}")

    return {
        "passed": not failures,
        "failures": failures,
        "config": str(config),
        "raw": str(raw),
        "split_dir": str(split_dir),
        "release_artifacts_required": require_release_artifacts,
        "missing_topics_by_split": missing_topics_by_split,
        "scientific_coverage": coverage,
        "llm_generation_expected": expected_generation,
        "parquet_rows": parquet_rows,
        "clean_rows": sum(parquet_rows.values()) if parquet_rows else None,
        "null_text_sentinels": null_text_sentinels,
        "provenance_temporal_validation": provenance_temporal_validation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--require-release-artifacts", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = retry_transient_io(
        lambda: validate_release(
            config=args.config,
            raw=args.raw,
            split_dir=args.split_dir,
            require_release_artifacts=args.require_release_artifacts,
        ),
        description=f"validate completed release {args.split_dir}",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "failures": report["failures"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
