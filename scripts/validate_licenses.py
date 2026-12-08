#!/usr/bin/env python3
"""Offline license-policy triage against checksum-matched saved article XML.

This writes companion reports, never permissions, canonical rows, source receipts
or a passing release certificate. No network, model calls or license-policy expansion.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

LICENSE_FAILURE = "article license review is required before publication"
CONSTRUCTION_STAGES = (
    "dataset_builder", "finalize_dataset", "parquet_export",
    "excel_previews_and_manual_review", "audit_splits", "dataset_stats", "truncation_audit",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def construction_status(root):
    """Permit a new experiment after sound construction, separately from release."""
    root = Path(root)
    splits = root / "splits"
    demo_path = root / "demo_ready_report.json"
    if demo_path.is_file():
        demo = read_json(demo_path)
        expected = {"raw.csv", *{f"splits/{s}_clean.parquet" for s in ("train", "validation", "test")}}
        if (demo.get("passed") is True and demo.get("validation_scope") == "demo_integrity"
                and not demo.get("failures") and expected <= demo.get("files", {}).keys()
                and all(file_sha(root / p) == h for p, h in demo["files"].items())):
            return {"generation_complete": True, "demo_ready": True,
                    "validation_scope": "demo_integrity", "license_handling": "per_article_metadata"}
        raise ValueError("Demo artifact verification failed; do not reuse changed outputs.")
    ready = read_json(splits / "dataset_ready_report.json")
    if ready.get("passed") is True:
        if read_json(root / "independent_verification.json").get("passed") is not True:
            raise ValueError("Independent verification has not passed.")
        return {"generation_complete": True, "publication_ready": True, "publication_failures": []}
    if ready.get("failures") != [LICENSE_FAILURE]:
        raise ValueError(f"Run has unresolved integrity/release failures: {ready.get('failures')}")
    for relative in ("audit_report.json", "quality/quality_report.json"):
        report = read_json(splits / relative)
        if report.get("passed") is not True or report.get("failures"):
            raise ValueError(f"Generation integrity check did not pass: {relative}")
    completed = {}
    for attempt in read_json(splits / "pipeline_timing.json").get("attempts", []):
        for stage in attempt.get("stages", []):
            if stage.get("status") == "skipped":
                continue  # Preserve evidence of a preceding successful attempt.
            completed[stage["stage"]] = stage.get("status") == "completed" and stage.get("exit_code") == 0
    missing = [name for name in CONSTRUCTION_STAGES if not completed.get(name)]
    if missing:
        raise ValueError(f"Incomplete construction stages: {missing}")
    return {"generation_complete": True, "publication_ready": False,
            "publication_failures": [LICENSE_FAILURE]}


def classify(evidence):
    """Classify explicit terms under the existing CC0/CC BY publication policy."""
    allow, outside = set(), set()
    urls = set()
    for item in evidence:
        url = item.get("url", "").strip()
        if url:
            urls.add(url)
        parsed = urlsplit(url)
        valid_host = (parsed.scheme in {"http", "https"}
                      and parsed.netloc.lower() in {"creativecommons.org", "www.creativecommons.org"})
        if valid_host:
            cc = re.fullmatch(r"/licenses/(by(?:-nc)?(?:-nd|-sa)?)/(1\.0|2\.0|2\.5|3\.0|4\.0)/?", parsed.path)
            if parsed.path in {"/publicdomain/zero/1.0", "/publicdomain/zero/1.0/"}:
                allow.add("CC0-1.0")
            elif cc:
                kind, version = cc.groups()
                (allow if kind == "by" else outside).add(f"CC-{kind.upper()}-{version}")
        # A restrictive designation is useful triage even when a URL is absent.
        # Unrestricted CC BY prose alone cannot satisfy the explicit-URL allowlist.
        declared = str(item.get("text", "")) + " " + str(item.get("type", ""))
        if item.get("kind") == "copyright-statement" and re.search(
            r"exclusive licen[cs]e|exclusive rights|all rights reserved", declared, re.I
        ):
            outside.add("publisher-reserved-rights")
        for match in re.finditer(r"\b(?:CC[\s-]*)?BY[\s-]+(?:NC|ND|SA)(?:[\s-]+(?:NC|ND|SA))*\b", declared, re.I):
            outside.add(re.sub(r"[\s-]+", "-", match.group().upper()))
    if allow and outside:
        status = "conflicting_evidence"
    elif allow:
        status = "allowlisted"
    elif outside:
        status = "outside_release_policy"
    else:
        status = "needs_review"
    return {"status": status, "recognized_terms": sorted(allow | outside), "urls": sorted(urls)}


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def metadata(article):
    front = next((x for x in article if tag(x) == "front"), None)
    return next((x for x in front if tag(x) == "article-meta"), None) if front is not None else None


def identity(meta):
    ids = {}
    for node in meta if meta is not None else []:
        if tag(node) == "article-id":
            ids[node.get("pub-id-type", "").lower()] = "".join(node.itertext()).strip()
    return ids.get("pmid"), (ids.get("pmcid") or ids.get("pmc") or "").removeprefix("PMC")


def extract_evidence(meta):
    evidence = []
    for node in meta.iter() if meta is not None else []:
        if tag(node) not in {"license", "license_ref", "copyright-statement"}:
            continue
        text = " ".join(" ".join(node.itertext()).split())
        urls = set(re.findall(r"https?://[^\s<>\"']+", text))
        for el in node.iter():
            url = el.get("{http://www.w3.org/1999/xlink}href", el.get("href", ""))
            if url:
                urls.add(url.strip())
        for url in sorted(urls) or [""]:
            evidence.append({"url": url, "text": text, "type": node.get("license-type", ""), "kind": tag(node)})
    return evidence


def link_fields(paper):
    pmid, pmcid, doi = (str(paper.get(key, "")).strip() for key in ("pmid", "pmcid", "doi"))
    pmcid = pmcid.removeprefix("PMC")
    pubmed = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
    doi_url = f"https://doi.org/{doi}" if doi else ""
    article = f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/" if pmcid else paper.get("source_url") or doi_url or pubmed
    return {"article_url": article, "pubmed_url": pubmed, "doi_url": doi_url}


def validate(root, output, *, all_papers=False, reparse=False):
    root, output = Path(root), Path(output)
    quality = root / "splits/quality"
    manifest_path = quality / "license_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    protected = {path: digest(path.read_bytes()) for path in (
        manifest_path, quality / "quality_report.json", root / "splits/dataset_ready_report.json"
    ) if path.is_file()}
    papers = json.loads(manifest_bytes)["papers"]
    flagged = {str(x["pmid"]): x for x in papers if all_papers or x.get("publication_disposition") != "allowlisted"}
    expected = {}
    fields = ["title", "abstract", "introduction", "methods", "results", "discussion",
              "conclusion", "other", "discussion_conclusion", "full_text", "url", "journal",
              "authors", "doi"]
    if reparse:
        import pyarrow.parquet as pq
        for split in ("train", "validation", "test"):
            for batch in pq.ParquetFile(root / f"splits/{split}_clean.parquet").iter_batches(columns=["pmid", *fields]):
                for row in batch.to_pylist():
                    values = {key: digest((row[key] or "").encode()) for key in fields}
                    if row["pmid"] in expected and expected[row["pmid"]] != values:
                        raise ValueError(f"Conflicting source text for candidate PMID {row['pmid']}")
                    expected[row["pmid"]] = values
    replay_failures = []
    receipts = {}
    audit_path = quality / "generation_audit.jsonl"
    with audit_path.open() as handle:
        for line in handle:
            event = json.loads(line)
            pmid = str(event.get("pmid", ""))
            if event.get("event") == "parsed_article" and pmid in flagged:
                receipts[pmid] = {"pmcid": str(event["pmcid"]),
                                  "sha256": event["parse"]["source_sha256"],
                                  "parser_version": event["parse"].get("parser_version")}
    pending = set(flagged)
    by_pmcid = {str(x["pmcid"]).removeprefix("PMC"): pmid for pmid, x in flagged.items()}
    verified = {}
    invalid_cache_files = []
    for path in sorted((quality / "sources").glob("pmc-*.data")):
        if not pending:
            break
        content = path.read_bytes()
        if path.name != f"pmc-{digest(content)}.data":
            invalid_cache_files.append(path.name)
            continue
        try:
            node = ET.fromstring(content)
        except ET.ParseError:
            invalid_cache_files.append(path.name)
            continue
        articles = [node] if tag(node) == "article" else [x for x in node if tag(x) == "article"]
        for article in articles:
            meta = metadata(article)
            source_pmid, pmcid = identity(meta)
            pmid = by_pmcid.get(pmcid)
            if pmid not in pending or source_pmid != pmid:
                continue
            article_sha = digest(ET.tostring(article))
            receipt = receipts.get(pmid, {})
            if receipt.get("sha256") != article_sha or receipt.get("pmcid") != pmcid:
                continue
            evidence = extract_evidence(meta)
            verified[pmid] = {"source_file": path.name, "source_sha256": article_sha,
                              "evidence": evidence, **classify(evidence)}
            if reparse and pmid in expected:
                from meta_screening.retrieval_core import _parse_article_element
                from meta_screening.ordered_article import LEGACY_PARSER_VERSION
                parsed = _parse_article_element(
                    article, parser_version=receipt.get("parser_version") or LEGACY_PARSER_VERSION,
                )
                differences = [key for key in fields if digest((parsed.get(key) or "").encode()) != expected[pmid][key]]
                missing = [key for key in ("title", "abstract", "full_text", "url") if not parsed.get(key)]
                if differences or missing:
                    replay_failures.append({"pmid": pmid, "different_fields": differences, "missing_required_fields": missing})
            pending.remove(pmid)
    rows = []
    for pmid, paper in flagged.items():
        result = verified.get(pmid, {"status": "source_unverified", "recognized_terms": [],
                                     "urls": [], "evidence": [], "source_file": "", "source_sha256": ""})
        rows.append({"pmid": pmid, "pmcid": paper["pmcid"], "doi": paper.get("doi", ""),
                     "title": paper["title"], **link_fields(paper), **result,
                     "license_urls": "; ".join(result["urls"]),
                     "rights_statement": " ".join(dict.fromkeys(e.get("text", "") for e in result["evidence"] if e.get("kind") == "copyright-statement"))})
    counts = Counter(x["status"] for x in rows)
    report = {"validation_completed": True, "source_checks_passed": not pending and not replay_failures,
              "validator_sha256": digest(Path(__file__).read_bytes()),
              "all_papers_checked": all_papers, "parser_replayed": reparse,
              "parser_replay_candidates": len(expected), "parser_replay_failures": replay_failures,
              "policy": "CC0 or CC BY explicit license URL; all other terms are outside automatic approval",
              "flagged_papers": len(flagged), "previously_allowlisted_not_rechecked": len(papers) - len(flagged),
              "status_counts": dict(counts), "newly_allowlisted": sum(x["status"] == "allowlisted" and flagged[x["pmid"]].get("publication_disposition") != "allowlisted" for x in rows),
              "remaining_manual_review": sum(counts[x] for x in ("needs_review", "conflicting_evidence", "source_unverified")),
              "outside_release_policy": counts["outside_release_policy"],
              "publication_approved": False,
              "original_release_report_unchanged": all(digest(p.read_bytes()) == h for p, h in protected.items()),
              "manifest_sha256": digest(manifest_bytes), "invalid_cache_files": invalid_cache_files,
              "note": "Automated policy triage only. Original rows, receipts, permissions and release reports are unchanged."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "papers.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    with (output / "papers.csv").open("w", newline="") as handle:
        fields = ["pmid", "pmcid", "title", "article_url", "pubmed_url", "doi_url", "status", "recognized_terms", "license_urls", "rights_statement", "source_file", "source_sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**x, "recognized_terms": "; ".join(x["recognized_terms"]), "urls": "; ".join(x["urls"])} for x in rows)
    with (output / "needs_review.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**x, "recognized_terms": "; ".join(x["recognized_terms"]), "urls": "; ".join(x["urls"])}
                         for x in rows if x["status"] in {"needs_review", "conflicting_evidence", "source_unverified"})
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--all-papers", action="store_true")
    parser.add_argument("--reparse", action="store_true")
    args = parser.parse_args(argv)
    report = validate(args.run, args.output_dir or args.run / "license_validation", all_papers=args.all_papers, reparse=args.reparse)
    print(json.dumps(report, indent=2))
    return 0 if report["source_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
