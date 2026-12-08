#!/usr/bin/env python3
"""Shared Qwen/Nemotron demo completion with per-article source rights metadata."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from meta_screening.release_check import validate_release
from meta_screening.release_artifacts import main as export_main, validate_csv_to_parquet

SPEC = importlib.util.spec_from_file_location("demo_license_tools", Path(__file__).with_name("validate_licenses.py"))
licensing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(licensing)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def demo_check(report):
    failures = [x for x in report.get("failures", []) if x != licensing.LICENSE_FAILURE]
    return {**report, "passed": not failures, "failures": failures,
            "validation_scope": "demo_integrity", "license_handling": "per_article_metadata"}


def license_record(paper):
    evidence = paper.get("evidence", [])
    links = licensing.link_fields(paper)
    urls = paper.get("license_urls")
    if urls is None:
        urls = "; ".join(sorted({x.get("url", "") for x in evidence if x.get("url")}))
    rights = paper.get("rights_statement") or " ".join(dict.fromkeys(
        x.get("text", "") for x in evidence if x.get("kind") == "copyright-statement"
    ))
    status = "recorded" if urls else "publisher_terms" if rights else "not_stated"
    return {"pmid": str(paper["pmid"]), "pmcid": str(paper["pmcid"]),
            "title": paper["title"], **links, "license_urls": urls,
            "license_status": status, "rights_statement": rights,
            "source_sha256": paper.get("source_sha256", "")}


def enrich_identifiers(papers, *, fetch=None):
    """Fill missing DOI metadata from NCBI; never guess from title similarity."""
    if fetch is None:
        import requests
        def fetch(ids):
            params = {"ids": ",".join(ids), "idtype": "pmid", "format": "json", "tool": "meta-analysis-screen"}
            if os.environ.get("NCBI_EMAIL"):
                params["email"] = os.environ["NCBI_EMAIL"]
            response = requests.get("https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/", params=params, timeout=15)
            response.raise_for_status()
            return response.json()
    result = copy.deepcopy(papers)
    needed = {str(p["pmid"]): p for p in result if not p.get("doi") and p.get("pmid")}
    report = {"source": "NCBI PMC ID Converter API", "requested": len(needed), "recovered_dois": 0,
              "status": "complete", "identity_conflicts": []}
    ids = sorted(needed)
    for offset in range(0, len(ids), 200):
        try:
            payload = fetch(ids[offset:offset + 200])
            for record in payload.get("records", []):
                pmid = str(record.get("pmid", ""))
                if pmid not in needed:
                    continue
                paper = needed[pmid]
                if str(record.get("pmcid", "")).removeprefix("PMC") != str(paper["pmcid"]).removeprefix("PMC"):
                    report["identity_conflicts"].append(pmid)
                    continue
                doi = str(record.get("doi") or "")
                if re.fullmatch(r"10\.\d{4,9}/\S+", doi):
                    paper["doi"] = doi
                    report["recovered_dois"] += 1
        except (OSError, ValueError) as exc:
            report.update(status="unavailable", error_type=type(exc).__name__)
    return result, report


def completeness(split_dir):
    """Check required fields and describe genuine source missingness separately."""
    required = ["pmid", "pmcid", "label", "title", "abstract", "full_text", "url"]
    optional = ["journal", "doi", "introduction", "methods", "results", "discussion", "conclusion"]
    missing = {key: 0 for key in required + optional}
    rows = 0
    for name in ("train", "validation", "test"):
        path = split_dir / f"{name}_clean.parquet"
        for batch in pq.ParquetFile(path).iter_batches(columns=required + optional):
            for row in batch.to_pylist():
                rows += 1
                for key in missing:
                    missing[key] += not str(row.get(key) or "").strip()
    return {"passed": rows > 0 and not any(missing[key] for key in required), "rows": rows,
            "required_missing": {key: missing[key] for key in required},
            "optional_missing": {key: missing[key] for key in optional},
            "interpretation": "Optional fields may be absent in source XML; no values are invented."}


def finalize(run):
    run = Path(run).resolve()
    splits = run / "splits"
    cfg_path = splits / "config_snapshot.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    for relative in ("audit_report.json", "quality/quality_report.json"):
        if json.loads((splits / relative).read_text()).get("passed") is not True:
            raise ValueError(f"Integrity check has not passed: {relative}")
    protected = [run / "raw.csv", *[splits / f"{s}_clean.parquet" for s in ("train", "validation", "test")]]
    before = {str(p.relative_to(run)): sha(p) for p in protected if p.exists()}
    if not all((splits / f"{s}_clean.parquet").is_file() for s in ("train", "validation", "test")):
        if export_main(["--from-clean-dir", str(splits)]) != 0:
            raise ValueError("Canonical Parquet export failed")
    if not (splits / "excel_preview_report.json").is_file():
        args = []
        for name in ("train", "validation", "test"):
            args += ["--preview-input", str(splits / f"{name}_clean.parquet")]
        args += ["--out-report", str(splits / "excel_preview_report.json"),
                 "--manual-review-out", str(splits / "manual_debug_100_rows.csv"),
                 "--manual-review-seed", str(cfg.get("split", {}).get("seed", 42)),
                 "--allow-small-review-splits"]
        if export_main(args) != 0:
            raise ValueError("Review preview export failed")
    cell_checks = {}
    for split in ("train", "validation", "test"):
        item = validate_csv_to_parquet(splits / f"{split}_clean.csv", splits / f"{split}_clean.parquet")
        if not item["passed"]:
            raise ValueError(f"CSV/Parquet content differs: {split}")
        cell_checks[split] = item
    quality = completeness(splits)
    (splits / "parsing_completeness_report.json").write_text(json.dumps(quality, indent=2) + "\n")
    if not quality["passed"]:
        raise ValueError("Required model input fields are missing; inspect parsing_completeness_report.json")
    full = validate_release(config=cfg_path, raw=run / "raw.csv", split_dir=splits, require_release_artifacts=True, demo=True)
    ready = demo_check(full)
    if not ready["passed"]:
        raise ValueError(f"Demo integrity checks failed: {ready['failures']}")
    from meta_screening.generation_review import main as review_main
    if review_main(["--split-dir", str(splits), "--out", str(run / "manual_review"), "--allow-small-sample"]) != 0:
        raise ValueError("Demo review companion generation failed")
    output = run / "license_validation"
    cached = output / "report.json"
    manifest = splits / "quality/license_manifest.json"
    validator_sha = sha(Path(__file__).with_name("validate_licenses.py"))
    previous = json.loads(cached.read_text()) if cached.is_file() else {}
    if not (previous.get("source_checks_passed") is True and previous.get("all_papers_checked") is True
            and previous.get("parser_replayed") is True and previous.get("validator_sha256") == validator_sha
            and previous.get("manifest_sha256") == sha(manifest)):
        print("[demo] Replaying parser and extracting source rights from saved XML...", flush=True)
        previous = licensing.validate(run, output, all_papers=True, reparse=True)
    if previous.get("source_checks_passed") is not True:
        raise ValueError("Saved-XML/source-text replay failed; inspect license_validation/report.json")
    papers = json.loads((output / "papers.json").read_text())
    lookup_path = output / "identifier_lookup.json"
    lookup = json.loads(lookup_path.read_text()) if lookup_path.is_file() else {}
    if lookup.get("source_manifest_sha256") == sha(manifest) and lookup.get("status") == "complete":
        by_pmid = lookup.get("doi_by_pmid", {})
        papers = [{**p, "doi": p.get("doi") or by_pmid.get(p["pmid"], "")} for p in papers]
    else:
        papers, lookup = enrich_identifiers(papers)
        lookup.update(source_manifest_sha256=sha(manifest), doi_by_pmid={p["pmid"]: p["doi"] for p in papers if p.get("doi")})
        lookup_path.write_text(json.dumps(lookup, indent=2) + "\n")
    rows = [license_record(p) for p in papers]
    if len(rows) != len({r["pmid"] for r in rows}) or any(not r["article_url"] for r in rows):
        raise ValueError("Article metadata contains duplicate identities or missing article links")
    metadata = splits / "article_licenses.parquet"
    pq.write_table(pa.Table.from_pylist(rows), metadata, compression="zstd")
    with (splits / "article_licenses.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, original in before.items():
        if sha(run / name) != original:
            raise ValueError(f"Protected data changed during demo finalization: {name}")
    ready.update({"parsing_completeness": quality, "parser_replay_candidates": previous["parser_replay_candidates"],
                  "parser_replay_failures": [], "csv_parquet_validation": cell_checks,
                  "article_license_metadata": str(metadata.relative_to(run)),
                  "license_metadata_rows": len(rows), "existing_data_preserved": True,
                  "online_identifier_lookup": {key: value for key, value in lookup.items() if key != "doi_by_pmid"},
                  "files": {str(p.relative_to(run)): sha(p) for p in protected},
                  "finalizer_sha256": sha(__file__)})
    (run / "demo_ready_report.json").write_text(json.dumps(ready, indent=2) + "\n")
    (run / "generation_complete_report.json").write_text(json.dumps({
        "generation_complete": True, "demo_ready": True, "validation_scope": "demo_integrity"
    }, indent=2) + "\n")
    print(f"[demo] Complete: {sum(x['rows'] for x in cell_checks.values()):,} rows; "
          f"parser replay and all CSV/Parquet checks passed. Report: {run / 'demo_ready_report.json'}", flush=True)
    return ready


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    finalize(args.run)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"[error] {exc}")
