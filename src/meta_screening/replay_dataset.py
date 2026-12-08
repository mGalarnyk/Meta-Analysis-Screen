"""Offline re-parsing and split reconstruction of the frozen Hugging Face cohort.

Generation decisions, questions and citation labels are recorded inputs. This
does not repeat live search or inference. Every candidate is re-parsed from its
checksum-matched XML; only the source-backed journal correction is permitted.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import pandas as pd
import pyarrow.parquet as pq
import yaml

from .config_inputs import package_fingerprint
from .excel_exports import RELEASE_COLUMNS
from .prepare_dataset import prepare_dataset
from .release_artifacts import csv_to_canonical_parquet, parquet_to_excel_preview
from .text_fields import add_merged_text_fields

HF_REVISION = "fcb6e626ce595b0ae7dd4b2f90064cdbaa042600"
HF_HASHES = {
    "train": "778c9f7c37702cbe4a290b920fd06824078c00660a656b3e9a4d017cab823c1a",
    "validation": "76ba0a17c84b0fcc9052c823c15508222e0fdaee6d3f068fccf2c5cbb8759ba3",
    "test": "449c6df652987927068044757c05b3c8c11fc9d81b3ca6e6caaa6c7c9b809dbe",
}
KEYS = ["target_meta_pmid", "pmid", "label"]


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_generation_source(snapshot: Path, expected_sha: str) -> None:
    """Require a source-only package and match its recorded executable bytes."""
    package = snapshot / "meta_screening"
    if snapshot.is_symlink() or {path.name for path in snapshot.iterdir()} != {"meta_screening"}:
        raise ValueError("Unexpected entry in generation source snapshot")
    if package.is_symlink() or not package.is_dir():
        raise ValueError("Unexpected entry in generation source snapshot: meta_screening")
    for path in package.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and path.suffix not in {".py", ".txt", ".json"}):
            raise ValueError(f"Unexpected entry in generation source snapshot: {path.name}")
    if package_fingerprint(package) != expected_sha:
        raise ValueError("Recorded generation source fingerprint mismatch")


def capture_generation_source(run: Path, expected_sha: str) -> Path:
    """Store only the package code and resources covered by the run hash."""
    destination = run / "src"
    if destination.exists():
        verify_generation_source(destination, expected_sha)
        return destination
    package = Path(__file__).parent
    with TemporaryDirectory(prefix=".generation-source-", dir=run) as temp:
        staging = Path(temp) / "src"
        for path in package.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".txt", ".json"}:
                target = staging / "meta_screening" / path.relative_to(package)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        verify_generation_source(staging, expected_sha)
        staging.rename(destination)
    return destination


def complete_manifest(raw, manifest, report):
    """Recover assignments of subsequently pruned groups from recorded evidence."""
    keys = ["meta_id", "topic_id", "target_meta_pmid"]
    additions = []
    present = set(manifest.meta_id)
    for _, row in raw[keys].drop_duplicates().iterrows():
        if row.meta_id in present:
            continue
        matches = [name for name, item in report.get("single_class_target_pruning_report", {}).items()
                   if row.meta_id in item.get("meta_ids_removed", [])]
        if len(matches) != 1:
            raise ValueError(f"Missing original split assignment for review {row.meta_id}")
        additions.append({**row.to_dict(), "split": matches[0]})
    return pd.concat([manifest, pd.DataFrame(additions)], ignore_index=True)


def reparse_sources(raw, quality):
    """Reconstruct candidate fields from exact saved XML; never fetch replacements."""
    from . import retrieval_core as core
    from .ordered_article import LEGACY_PARSER_VERSION

    fields = ["title", *core.SECTION_KEYS, "full_text", *core.META_KEYS]
    expected = {}
    for _, row in raw.iterrows():
        values = {key: str(row.get(key, "")) for key in fields}
        pmid = values["pmid"]
        if pmid in expected and expected[pmid] != values:
            raise ValueError(f"Conflicting candidate source values for PMID {pmid}")
        expected[pmid] = values
    receipts = {}
    with (quality / "generation_audit.jsonl").open() as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("event") == "parsed_article" and str(event.get("pmid")) in expected:
                receipts.setdefault(str(event["pmid"]), set()).add(event["parse"]["source_sha256"])
    parsed = {}
    pending = set(expected)
    for path in sorted((quality / "sources").glob("pmc-*.data")):
        if not pending:
            break
        content = path.read_bytes()
        if path.name != f"pmc-{hashlib.sha256(content).hexdigest()}.data":
            raise ValueError(f"Source checksum mismatch: {path.name}")
        for article in core._split_articles(content):
            from .ordered_article import child
            article_meta = child(child(article, "front"), "article-meta")
            pmid = next(("".join(x.itertext()).strip() for x in article_meta
                         if core._strip_ns(x.tag) == "article-id" and x.get("pub-id-type") == "pmid"), "") if article_meta is not None else ""
            if pmid not in pending:
                continue
            article_sha = hashlib.sha256(ET.tostring(article)).hexdigest()
            if article_sha not in receipts.get(pmid, set()):
                continue
            values = core._parse_article_element(article, parser_version=LEGACY_PARSER_VERSION)
            changed = [key for key in fields if key != "journal"
                       and str(values.get(key, "")) != expected[pmid][key]]
            if changed:
                raise ValueError(f"Source text differs for PMID {pmid}: {changed}")
            parsed[pmid] = {key: str(values.get(key, "")) for key in fields}
            pending.remove(pmid)
    if pending:
        raise ValueError(f"Missing checksum-matched XML for {len(pending)} candidates")
    output = raw.copy()
    changed = Counter()
    for key in fields:
        values = output.pmid.map(lambda pmid: parsed[pmid][key])
        count = int((values != output.get(key, "")).sum())
        if count:
            changed[key] = count
        output[key] = values
    return output, {"parsed_candidates": len(parsed), "rows": len(raw), "changed_fields": dict(changed),
                    "journals_filled": int(output.journal.ne("").sum())}


def compare_frames(expected, actual):
    """Measure missing AND added identity/label keys; allow journal metadata only."""
    expected, actual = (x.fillna("").astype(str) for x in (expected, actual))
    if expected.duplicated(KEYS).any() or actual.duplicated(KEYS).any():
        raise ValueError("Replay contains duplicate identity/label keys")
    left, right = (set(map(tuple, x[KEYS].values)) for x in (expected, actual))
    common = sorted(left & right)
    a, b = (x.set_index(KEYS).reindex(pd.MultiIndex.from_tuples(common, names=KEYS))
            for x in (expected, actual))
    differences = {key: int((a[key] != b[key]).sum())
                   for key in a.columns if key in b and (a[key] != b[key]).any()}
    schema_equal = list(expected.columns) == list(actual.columns)
    return {"rows": len(actual), "shared_pairs": len(common), "missing_pairs": len(left - right),
            "added_pairs": len(right - left), "identity_label_jaccard": len(common) / len(left | right) if left | right else 1.0,
            "schema_equal": schema_equal,
            "row_order_equal": list(map(tuple, expected[KEYS].values)) == list(map(tuple, actual[KEYS].values)),
            "changed_cells_by_column": differences,
            "passed": left == right and schema_equal and not (set(differences) - {"journal"})}


def reuse_token_counts(actual, expected):
    """Reuse recorded counts only for identical candidate text and cohort keys."""
    actual, expected = (x.fillna("").astype(str) for x in (actual, expected))
    tokens = [key for key in RELEASE_COLUMNS if key.endswith("_llama3_tokens")]
    if (actual.duplicated(KEYS).any() or
            set(map(tuple, actual[KEYS].values)) != set(map(tuple, expected[KEYS].values))):
        raise ValueError("Frozen cohort identities or labels differ")
    ordered = expected.set_index(KEYS).reindex(pd.MultiIndex.from_frame(actual[KEYS]))
    for key in actual:
        if key not in {"journal", *KEYS, *tokens} and key in expected:
            if actual[key].tolist() != ordered[key].tolist():
                raise ValueError(f"Frozen split reconstruction differs: {key}")
    for key in tokens:
        actual[key] = ordered[key].tolist()
    actual = actual[RELEASE_COLUMNS]
    return actual


def verify_reference(reference):
    """Verify every exported payload and pin the published Parquet bytes."""
    manifest = json.loads((reference / "FILE_MANIFEST.json").read_text())
    for name, info in manifest.items():
        path = (reference / name).resolve()
        if not path.is_relative_to(reference.resolve()):
            raise ValueError("Unsafe reference manifest path")
        if path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]:
            raise ValueError(f"Reference checksum mismatch: {name}")
    run = reference / "run"
    for name, expected in HF_HASHES.items():
        if sha(run / f"splits/{name}_clean.parquet") != expected:
            raise ValueError(f"Reference is not the pinned HF release: {name}")
    return run, len(manifest)


def replay(reference, output):
    reference, output = Path(reference).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Replay requires a new output directory; existing runs are preserved")
    print("[replay] Verifying frozen inputs; no network or model calls.", flush=True)
    run, verified_files = verify_reference(reference)
    print(f"[replay] Verified {verified_files:,} files. Re-parsing saved XML.", flush=True)
    raw = pd.read_csv(run / "raw.csv", dtype=str, keep_default_na=False)
    corrected, source_report = reparse_sources(raw, run / "splits/quality")
    print(f"[replay] Re-parsed {source_report['parsed_candidates']:,} candidates; reconstructing splits.", flush=True)
    output.mkdir(parents=True)
    corrected.to_csv(output / "raw.csv", index=False)
    manifest = complete_manifest(
        raw, pd.read_csv(run / "splits/meta_split_manifest.csv", dtype=str, keep_default_na=False),
        json.loads((run / "splits/split_report.json").read_text()))
    manifest.to_csv(output / "frozen_split_manifest.csv", index=False)
    prepare_dataset(output / "raw.csv", output / "splits", "2024-01-01",
                    split_manifest=output / "frozen_split_manifest.csv")
    comparisons = {}
    for name in ("train", "validation", "test"):
        path = output / f"splits/{name}_clean.csv"
        actual = add_merged_text_fields(pd.read_csv(path, dtype=str, keep_default_na=False))
        expected = pd.read_parquet(run / f"splits/{name}_clean.parquet").fillna("").astype(str)
        # Recorded token counts are reused only after exact equality of every
        # source/derived field except journal; never generate replacement counts.
        actual = reuse_token_counts(actual, expected)
        comparisons[name] = compare_frames(expected, actual)
        if not comparisons[name]["passed"]:
            raise ValueError(f"Frozen cohort comparison failed: {name}")
        actual.to_csv(path, index=False)
        csv_to_canonical_parquet(path, path.with_suffix(".parquet"))
        parquet_to_excel_preview(path.with_suffix(".parquet"), path.with_name(f"{name}_clean_excel_preview.csv"))
        print(f"[replay] {name}: {len(actual):,} pairs; identity/label match 100%.", flush=True)
    files = {p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*") if p.is_file()}
    report = {"passed": all(x["passed"] for x in comparisons.values()),
              "validation_scope": "frozen_cohort_source_reparse_and_split_reconstruction",
              "hf_revision": HF_REVISION, "reference_files_verified": verified_files,
              "generation_rerun": False, "network_used": False,
              "token_counts": "recorded counts reused after exact text equality",
              "source_reparse": source_report, "splits": comparisons,
              "package_sha256": package_fingerprint(), "files": files,
              "limitations": "Recorded cohort, questions and labels are inputs; this does not measure fresh inference reproducibility."}
    (output / "replay_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay_generation(run, output):
    """Re-run the builder with this run's recorded inputs and verify its output."""
    from .dataset_builder import build_dataset

    original_splits = run / "splits"
    config = yaml.safe_load((original_splits / "config_snapshot.yaml").read_text())
    original_raw = run / "raw.csv"
    raw = output / "raw.csv"
    splits = output / "splits"
    checkpoint = json.loads((original_splits / "checkpoint/run_config.json").read_text())
    build_dataset(config, raw, splits, int(checkpoint["num_meta_analyses_per_topic"]),
                  overwrite=False, recorded_split_dir=original_splits)
    raw_hash = sha(raw)
    if raw_hash != sha(original_raw):
        raise ValueError(f"Recorded generation replay produced different raw rows: {run.name}")

    report = {}
    for name in ("train", "validation", "test"):
        csv_path = splits / f"{name}_clean.csv"
        original_path = original_splits / f"{name}_clean.parquet"
        expected = pq.read_table(original_path)
        actual = add_merged_text_fields(pd.read_csv(csv_path, dtype=str, keep_default_na=False))
        # Counts are carried over only after the regenerated text and identities
        # agree. The final Arrow comparison also checks order and null positions.
        finalized = reuse_token_counts(actual, expected.to_pandas())
        finalized.to_csv(csv_path, index=False)
        parquet_path = csv_path.with_suffix(".parquet")
        csv_to_canonical_parquet(csv_path, parquet_path)
        rebuilt = pq.read_table(parquet_path)
        if not rebuilt.equals(expected, check_metadata=True):
            raise ValueError(f"Recorded generation replay differs from the original {run.name} {name} split")
        report[name] = {"rows": rebuilt.num_rows, "exact_cells_and_order": True,
                        "sha256": sha(parquet_path), "original_sha256": sha(original_path)}
        report[name]["byte_identical"] = report[name]["sha256"] == report[name]["original_sha256"]
    return {"raw_sha256": raw_hash, "raw_byte_identical": True, "splits": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Extracted generation-quality-hf-replay directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = replay(args.reference, args.output_dir)
    except (OSError, ValueError, KeyError, ET.ParseError) as exc:
        print(f"[error] Frozen replay failed: {exc}")
        return 2
    print(f"[replay] Passed. Report: {args.output_dir / 'replay_report.json'}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
