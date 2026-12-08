#!/usr/bin/env python3
"""Prepare an offline, rights-filtered Hugging Face upload bundle."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from meta_screening.release_artifacts import (
    PARQUET_COMPRESSION,
    PARQUET_COMPRESSION_LEVEL,
    RELEASE_SCHEMA,
)
from meta_screening.replay_dataset import sha
from meta_screening.retrieval_core import _candidate_publication_bounds, _extract_metadata

if __package__:
    from .validate_licenses import classify, identity, metadata, tag
else:
    from validate_licenses import classify, identity, metadata, tag

SPLITS = ("train", "validation", "test")
IDENTITY_FIELDS = ["topic_id", "target_meta_pmid", "pmid", "pmcid", "label"]
REQUIRED_TEXT = (
    "title", "abstract", "title_abstract", "introduction", "methods", "results",
    "discussion", "conclusion", "discussion_conclusion", "full_text", "research_question",
    "target_meta_title", "url",
)
ATTRIBUTION_FIELDS = (
    "pmid", "pmcid", "title", "authors", "journal", "article_url", "pubmed_url",
    "doi_url", "license_urls", "rights_statement", "license_notice", "source_sha256",
)
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
MINING_ONLY = re.compile(r"(?:text[\s_-]*(?:and[\s_-]*data[\s_-]*)?mining|\btdm\b)", re.I)


def qualifying_urls(paper):
    """Use URLs present in normalized license declarations without conflicting terms."""
    evidence = paper["evidence"]
    if paper["status"] != "allowlisted" or classify(evidence)["status"] != "allowlisted":
        return []
    return sorted({
        item["url"].strip() for item in evidence
        if item.get("kind") in {"license", "license_ref"}
        and classify([item])["status"] == "allowlisted"
    })


def publication_is_valid(paper, target_boundary):
    try:
        return date.fromisoformat(paper.get("publication_latest")) <= date.fromisoformat(target_boundary)
    except (TypeError, ValueError):
        return False


def _license_scope(node, as_of):
    attrs = {key.rsplit("}", 1)[-1].replace("-", "_"): value for key, value in node.attrib.items()}
    starts = attrs.get("start_date")
    if starts:
        try:
            if date.fromisoformat(starts) > as_of:
                return False
        except ValueError:
            return False
    return (attrs.get("applies_to", "").strip().lower() in {"", "vor", "version-of-record"}
            and not any(MINING_ONLY.search(attrs.get(field, "")) for field in
                        ("license_type", "specific_use", "content_type")))


def jats_permissions(meta, as_of):
    """Read license declarations from article permissions, never incidental mentions."""
    records = []

    def visit(node, license_container=False):
        kind = tag(node)
        text = " ".join(" ".join(node.itertext()).split())
        if kind == "copyright-statement":
            records.append({"kind": kind, "url": "", "text": text})
            return
        if not _license_scope(node, as_of):
            return
        if kind == "license" or (license_container and kind == "ext-link"):
            url = node.get(XLINK_HREF, node.get("href", "")).strip()
        elif kind == "license_ref":
            url = node.get(XLINK_HREF, node.get("href", text)).strip()
            if not re.fullmatch(r"https?://[^\s]+", url):
                url = ""
        else:
            url = ""
        if url or kind in {"license", "license_ref"}:
            records.append({"kind": "license" if kind == "ext-link" else kind,
                            "url": url, "text": text, "type": node.get("license-type", "")})
        for child in node:
            visit(child, license_container or kind == "license")

    for permissions in meta:
        if tag(permissions) == "permissions":
            for node in permissions:
                if tag(node) in {"license", "license_ref", "copyright-statement"}:
                    visit(node)
    return records


def load_checked_rights(run, candidates, *, locator_path=None):
    """Use recorded source paths as locators and recheck the XML and parse receipts."""
    splits = run / "splits"
    quality = splits / "quality"
    locator_path = locator_path or run / "license_validation/papers.json"
    papers = json.loads(locator_path.read_text())
    locators = {paper["pmid"]: paper for paper in papers if paper["pmid"] in candidates}
    if set(locators) != candidates or len(locators) != sum(paper["pmid"] in candidates for paper in papers):
        raise ValueError("Missing or duplicate candidate rights evidence")
    receipts = set()
    with (quality / "generation_audit.jsonl").open("rb") as stream:
        for line in stream:
            if b'"parsed_article"' in line:
                event = json.loads(line)
                pmid = str(event.get("pmid", ""))
                if event.get("event") == "parsed_article" and pmid in candidates:
                    receipts.add((pmid, str(event["pmcid"]).removeprefix("PMC"), event["parse"]["source_sha256"]))
    as_of = date.fromisoformat(json.loads((splits / "run_provenance.json").read_text())["created_at_utc"][:10])
    files = defaultdict(set)
    for pmid, paper in locators.items():
        filename = paper.get("source_file", "")
        if not re.fullmatch(r"pmc-[0-9a-f]{64}\.data", filename):
            raise ValueError(f"Missing saved PMC source for PMID {pmid}")
        files[filename].add(pmid)
    for filename, pending in sorted(files.items()):
        content = (quality / "sources" / filename).read_bytes()
        if f"pmc-{hashlib.sha256(content).hexdigest()}.data" != filename:
            raise ValueError(f"Saved PMC source checksum mismatch: {filename}")
        root = ET.fromstring(content)
        articles = [root] if tag(root) == "article" else [node for node in root if tag(node) == "article"]
        for article in articles:
            meta = metadata(article)
            pmid, pmcid = identity(meta)
            if pmid not in pending:
                continue
            paper = locators[pmid]
            receipt = (pmid, pmcid, hashlib.sha256(ET.tostring(article)).hexdigest())
            if (receipt not in receipts or receipt[2] != paper["source_sha256"]
                    or pmcid != str(paper["pmcid"]).removeprefix("PMC")):
                continue
            evidence = jats_permissions(meta, as_of)
            if paper["status"] == "allowlisted":
                paper["status"] = classify(evidence)["status"]
            paper["rights_statement"] = " ".join(dict.fromkeys(
                item["text"] for item in evidence if item["kind"] == "copyright-statement"
            ))
            paper["evidence"] = evidence
            if paper["status"] == "allowlisted":
                paper["publication_latest"] = _candidate_publication_bounds(_extract_metadata(article))["latest"]
            pending.remove(pmid)
        if pending:
            raise ValueError(f"Missing checksum-matched article rights evidence: {sorted(pending)[0]}")
    return locators


def render_card(report):
    metadata = {
        "language": ["en"],
        "license": "other",
        "license_name": "article-level-licenses",
        "configs": [{"config_name": "default", "data_files": [
            {"split": split, "path": f"{split}_clean.parquet"} for split in SPLITS
        ]}],
    }
    model = report["generation_model"]
    table = "\n".join(
        f"| {split} | {item['rows']:,} | {item['label_counts']['0']:,} | {item['label_counts']['1']:,} |"
        for split, item in report["splits"].items()
    )
    citation_policy = (
        "The release reconciles citation labels with the saved PubMed links and "
        "checks uncited candidates against identifiable references in saved target JATS. "
        "An uncited label means no match in those records. References without usable "
        "identifiers or titles can escape reconciliation. The release applies documented "
        "scope exclusions and isolates article identities across splits. Each generation "
        "arm has its own cohort, so scores on different arms are descriptive. Independent "
        "live generation can produce different cohorts as sources and model outputs vary. "
        "Recorded source evidence supports offline curation. Model-generated research "
        "questions and topical relevance retain uncertainty.\n"
        if report.get("curation") else ""
    )
    return f"""---
{yaml.safe_dump(metadata, sort_keys=False).rstrip()}
---

# Meta-Analysis Screening Dataset · {model}

This English-language dataset pairs candidate articles with systematic reviews
for section-aware screening. Label 1 identifies articles cited by the target
review. Label 0 identifies temporally eligible uncited candidates. These labels
support evaluation of citation relevance and screening prioritization. Final
study eligibility and clinical decisions require human judgment.

| Split | Pairs | Uncited (0) | Cited (1) |
|---|---:|---:|---:|
{table}

The same rows support title, abstract, title plus abstract, Introduction,
Methods, Results, Discussion, Conclusion, and source-order full-text conditions.
Use the validation split during setup, and freeze prompts and thresholds before
scoring the test split. Keep citation labels, identifiers, and search queries
out of model prompts.

The bundle retains pairs with complete section evidence, an explicit CC BY
or CC0 article license from the saved source XML, and verified candidate
publication on or before the recorded target boundary. Reviews retain both labels
after filtering. Small review counts can limit per-topic comparisons. Complete
sections are an inclusion criterion, which favors papers that report all of
them. See `release_manifest.json` for counts and provenance checks.

{citation_policy}

Original authors retain attribution. `article_attribution.csv` records their
names, source links, license URLs and notices. Article text was extracted from
JATS XML and organized into section fields, with headings and other markup
rendered as plain text. Consult article notices for any separately credited
third-party material. See [LICENSE](LICENSE) and use the individual article
license when reusing text.

## Load the data

Download the three canonical Parquet files. Use the repository's
[inference guide](https://github.com/mGalarnyk/Meta-Analysis-Screen/blob/main/docs/INFERENCE.md)
to run the screening demo and compare text conditions on the same cohort.
Record the exact Hub revision and the file checksums from `SHA256SUMS`.
"""


def export(original_splits, section_cleaning_root, target, rights, *, arm="qwen",
           exclusions=None, curation=None, format_text=None):
    """Retain verified, source-licensed rows and assert exact data on reload."""
    target = Path(target).resolve()
    original_splits, section_cleaning_root = Path(original_splits), Path(section_cleaning_root)
    if target.exists():
        raise ValueError(f"Choose a fresh upload output directory: {target}")
    recovery = json.loads((section_cleaning_root / "section_cleaning_report.json").read_text())["models"][arm]
    config = yaml.safe_load((original_splits / "config_snapshot.yaml").read_text())
    topics = [item["topic_id"] for item in config["topics"]]
    source = section_cleaning_root / "splits" if arm == "run" else section_cleaning_root / arm / "splits"
    report = {"splits": {}, "policy_checks_passed": True, "columns": RELEASE_SCHEMA.names,
              "article_license_policy": "explicit CC BY or CC0 article-level JATS permissions without conflicting terms",
              "temporal_policy": "verified candidate latest publication <= recorded target earliest publication",
              "generation_model": None}
    exclusions = exclusions or {}
    if curation is not None:
        report["curation"] = curation
    authorship, seen_reviews, seen_pmids = {}, set(), set()

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hf-release-", dir=target.parent) as temporary:
        staging = Path(temporary) / "upload"
        staging.mkdir()
        for split in SPLITS:
            name = f"{split}_clean.parquet"
            path = source / name
            expected = recovery["output_sha256"][split]
            if sha(path) != expected or sha(original_splits / name) != recovery["input_sha256"][split]:
                raise ValueError(f"Section-cleaning checksum mismatch for {split}")
            table = pq.ParquetFile(path).read()
            if not table.schema.equals(RELEASE_SCHEMA):
                raise ValueError(f"{split} does not use the canonical release schema")
            models = set(table["llm_model"].unique().to_pylist())
            if len(models) != 1 or None in models:
                raise ValueError(f"{split} does not have exactly one named generation model")
            model = next(iter(models))
            if report["generation_model"] not in {None, model}:
                raise ValueError("Generation model varies between splits")
            report["generation_model"] = model
            identities = table.select(IDENTITY_FIELDS).to_pylist()
            pairs, labels, licensed = set(), defaultdict(set), []
            rights_exclusions = 0
            temporal_exclusions = []
            selection_exclusions = Counter()
            boundaries = table["target_meta_pub_date"].to_pylist()
            for index, row in enumerate(identities):
                topic, review, pmid, pmcid, label = (
                    row[field] for field in IDENTITY_FIELDS
                )
                if topic not in topics or not review or not pmid or not pmcid or label not in {"0", "1"}:
                    raise ValueError(f"Invalid identity, topic or label in {split}")
                if (review, pmid) in pairs or review in seen_reviews or pmid in seen_pmids:
                    raise ValueError(f"Duplicate pair or split leakage in {split}")
                pairs.add((review, pmid))
                if reason := exclusions.get((review, pmid)):
                    selection_exclusions[reason] += 1
                    continue
                paper = rights.get(pmid)
                if (paper is None or str(paper["pmcid"]).removeprefix("PMC") != pmcid.removeprefix("PMC")
                        or not re.fullmatch("[0-9a-f]{64}", paper.get("source_sha256", ""))):
                    raise ValueError(f"Missing checksum-matched rights evidence for PMID {pmid}")
                urls = qualifying_urls(paper)
                if not urls:
                    rights_exclusions += 1
                    continue
                target_boundary = boundaries[index]
                if not publication_is_valid(paper, target_boundary):
                    temporal_exclusions.append({
                        "target_meta_pmid": review, "pmid": pmid, "label": label,
                        "candidate_latest": paper.get("publication_latest"), "target_boundary": target_boundary,
                    })
                    continue
                licensed.append((index, row, paper, urls))
                labels[review].add(label)
            seen_reviews.update(row["target_meta_pmid"] for row in identities)
            seen_pmids.update(row["pmid"] for row in identities)
            selected = [item for item in licensed if labels[item[1]["target_meta_pmid"]] == {"0", "1"}]
            reviews_by_topic = defaultdict(set)
            for _, row, _, _ in selected:
                reviews_by_topic[row["topic_id"]].add(row["target_meta_pmid"])
            if missing := set(topics) - reviews_by_topic.keys():
                raise ValueError(f"Release coverage failure in {split}: {', '.join(sorted(missing))}")
            retained = table.take(pa.array([item[0] for item in selected], type=pa.int64()))
            formatting = {}
            if format_text is not None:
                retained, formatting = format_text(retained)
            if any(retained[field].null_count or pc.any(pc.equal(pc.utf8_trim_whitespace(
                    retained[field]), "")).as_py() for field in REQUIRED_TEXT):
                raise ValueError(f"Missing required evidence in {split}")
            if not retained.select(IDENTITY_FIELDS).equals(
                table.select(IDENTITY_FIELDS).take(pa.array([item[0] for item in selected], type=pa.int64()))
            ):
                raise ValueError(f"Display formatting changed pair identities in {split}")
            for metadata, (_, row, paper, urls) in zip(
                retained.select(["title", "authors", "journal"]).to_pylist(), selected, strict=True
            ):
                pmid = row["pmid"]
                attribution = {
                    **row, **metadata, **{field: paper.get(field, "") for field in
                                         ("article_url", "pubmed_url", "doi_url", "rights_statement", "source_sha256")},
                    "license_urls": "; ".join(urls),
                    "license_notice": "\n".join(dict.fromkeys(
                        item["text"] for item in paper["evidence"] if item.get("text")
                    )),
                }
                credit = {field: attribution[field] for field in ATTRIBUTION_FIELDS}
                if pmid in authorship and authorship[pmid] != credit:
                    raise ValueError(f"Conflicting attribution for PMID {pmid}")
                authorship[pmid] = credit
            output = staging / name
            pq.write_table(retained, output, compression=PARQUET_COMPRESSION,
                           compression_level=PARQUET_COMPRESSION_LEVEL, use_dictionary=False)
            if not pq.ParquetFile(output).read().equals(retained, check_metadata=True):
                raise ValueError(f"Parquet round-trip changed values in {split}")
            if sha(path) != expected:
                raise ValueError(f"Source split changed while exporting {split}")
            topic_labels = {topic: Counter() for topic in topics}
            for _, row, _, _ in selected:
                topic_labels[row["topic_id"]][row["label"]] += 1
            report["splits"][split] = {
                "file": name,
                "sha256": sha(output),
                "source_sha256": expected,
                "rows": retained.num_rows,
                "reviews": sum(map(len, reviews_by_topic.values())),
                "unique_candidates": len(set(retained["pmid"].to_pylist())),
                "label_counts": dict(Counter(retained["label"].to_pylist())),
                "labels_by_topic": {topic: dict(counts) for topic, counts in topic_labels.items()},
                "reviews_by_topic": {topic: len(reviews_by_topic[topic]) for topic in topics},
                "rows_by_topic": dict(Counter(retained["topic_id"].to_pylist())),
                "journals": len(set(retained["journal"].drop_null().to_pylist())),
                "null_counts": {field: retained[field].null_count for field in retained.schema.names
                                if retained[field].null_count},
                "removed_for_rights": rights_exclusions,
                "removed_for_temporal_evidence": len(temporal_exclusions),
                "temporal_exclusions": temporal_exclusions,
                "removed_one_label_review": len(licensed) - len(selected),
                "removed_by_curation": dict(selection_exclusions),
                "text_formatting": formatting,
            }
        report["rows"] = sum(item["rows"] for item in report["splits"].values())
        report["reviews"] = sum(item["reviews"] for item in report["splits"].values())
        report["unique_candidates"] = len(authorship)
        with (staging / "article_attribution.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=ATTRIBUTION_FIELDS)
            writer.writeheader()
            writer.writerows(authorship[pmid] for pmid in sorted(authorship))
        license_urls = sorted({url for record in authorship.values() for url in record["license_urls"].split("; ")})
        (staging / "LICENSE").write_text(
            "Article-level licensing\n\nEach article retains the Creative Commons license"
            " documented for its PMID in article_attribution.csv, together with attribution,"
            " the exact license URI, and source notices. The linked terms apply to the"
            " corresponding article. This bundle does not apply a single license to all"
            " article text.\n\nSource license links\n"
            + "".join(f"  {url}\n" for url in license_urls),
            encoding="utf-8",
        )
        (staging / "README.md").write_text(render_card(report), encoding="utf-8")
        (staging / "release_manifest.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "SHA256SUMS").write_text(
            "".join(f"{sha(path)}  {path.name}\n" for path in sorted(staging.iterdir())), encoding="utf-8"
        )
        if target.exists():
            raise ValueError(f"Upload directory appeared during export: {target}")
        staging.rename(target)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="One completed Qwen or Nemotron arm")
    parser.add_argument("--section-cleaned", required=True, type=Path, help="Paired section-cleaning output")
    parser.add_argument("--output-dir", required=True, type=Path, help="New upload directory")
    parser.add_argument("--arm", choices=("qwen", "nemotron"), default="qwen")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("Choose a fresh upload output directory")
    print("[hf-release] Checking exact saved JATS permissions", flush=True)
    source = args.section_cleaned / args.arm / "splits"
    candidates = {pmid for split in SPLITS for pmid in pq.ParquetFile(
        source / f"{split}_clean.parquet").read(columns=["pmid"])["pmid"].to_pylist()}
    rights = load_checked_rights(args.run, candidates)
    report = export(args.run / "splits", args.section_cleaned, args.output_dir, rights, arm=args.arm)
    print(f"[hf-release] Prepared {report['rows']:,} pairs and "
          f"{report['unique_candidates']:,} candidate attributions in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
