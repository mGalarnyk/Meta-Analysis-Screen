"""Hugging Face release integrity tests with tiny open-access fixtures."""
from collections import Counter
import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from meta_screening.release_artifacts import RELEASE_SCHEMA
from meta_screening.replay_dataset import sha


def article(pmid, pmcid, topic, review, label):
    row = {name: None for name in RELEASE_SCHEMA.names}
    row.update(
        pmid=pmid, pmcid=pmcid, topic_id=topic, target_meta_pmid=review,
        meta_id=review, label=label, title=f"Title {pmid}",
        url=f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/",
        authors="A. Author", journal="Journal", target_meta_title="Target review",
        target_meta_pub_date="2026-03-04",
        research_question="Does the therapy affect the outcome?", llm_model="qwen2.5:14b",
    )
    for name in ("title_abstract", "abstract", "full_text", "introduction",
                 "methods", "results", "discussion", "conclusion", "discussion_conclusion"):
        row[name] = "Retained source text"
    return row


def rights(pmid, pmcid, allowed=True):
    url = "https://creativecommons.org/licenses/by/4.0/" if allowed else "https://creativecommons.org/licenses/by-nc/4.0/"
    return {
        "pmid": pmid, "pmcid": pmcid, "status": "allowlisted" if allowed else "outside_release_policy",
        "article_url": f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/",
        "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        "doi_url": "", "rights_statement": "Copyright notice",
        "source_sha256": "b" * 64,
        "publication_latest": "2026-03-01",
        "evidence": [{"url": url, "kind": "license", "text": "Publisher's license", "type": ""}],
    }


def fixture(tmp_path):
    source = tmp_path / "run" / "splits"
    cleaned = tmp_path / "cleaned"
    retained = cleaned / "qwen" / "splits"
    source.mkdir(parents=True)
    retained.mkdir(parents=True)
    hashes, candidates = {}, {}
    for i, split in enumerate(("train", "validation", "test"), 1):
        a, b, c, d = (str(1000 + 4 * i + j) for j in range(4))
        rows = [
            article(a, a, "cardio_oncology", str(i), "0"),
            article(b, b, "cardio_oncology", str(i), "1"),
            article(c, c, "cardio_oncology", str(10 + i), "0"),
            article(d, d, "cardio_oncology", str(10 + i), "1"),
        ]
        for j, paper in enumerate(rows):
            candidates[paper["pmid"]] = rights(paper["pmid"], paper["pmcid"], allowed=(j != 3))
        for directory in source, retained:
            pq.write_table(pa.Table.from_pylist(rows, schema=RELEASE_SCHEMA), directory / f"{split}_clean.parquet")
        hashes[split] = sha(source / f"{split}_clean.parquet")
    (source / "config_snapshot.yaml").write_text(yaml.safe_dump({
        "topics": [{"topic_id": "cardio_oncology"}],
    }))
    (cleaned / "section_cleaning_report.json").write_text(json.dumps({
        "models": {"qwen": {"input_sha256": hashes, "output_sha256": hashes}},
    }))
    return source, cleaned, candidates


def test_export_retains_both_labels_and_exact_cells(tmp_path):
    from scripts.export_hf_release import export

    source, cleaned, candidates = fixture(tmp_path)
    result = tmp_path / "release"
    report = export(source, cleaned, result, candidates)
    assert report["policy_checks_passed"]
    assert report["rows"] == 6
    assert report["splits"]["test"]["label_counts"] == {"0": 1, "1": 1}
    assert report["splits"]["test"]["removed_for_rights"] == 1
    assert report["splits"]["test"]["removed_one_label_review"] == 1
    expected = pq.ParquetFile(source / "test_clean.parquet").read().slice(0, 2)
    assert pq.ParquetFile(result / "test_clean.parquet").read().equals(expected)
    with (result / "article_attribution.csv").open() as stream:
        attributions = list(csv.DictReader(stream))
    assert len(attributions) == 6
    assert all(row["authors"] == "A. Author" and row["license_urls"] for row in attributions)
    metadata = yaml.safe_load((result / "README.md").read_text().split("---")[1])
    assert metadata["license"] == "other"
    assert metadata["license_name"] == "article-level-licenses"
    assert "license_link" not in metadata
    assert "[LICENSE](LICENSE)" in (result / "README.md").read_text()
    assert metadata["configs"][0]["data_files"][2] == {"split": "test", "path": "test_clean.parquet"}
    assert Counter(item.name for item in result.iterdir()) == Counter([
        "README.md", "LICENSE", "article_attribution.csv", "release_manifest.json", "SHA256SUMS",
        "train_clean.parquet", "validation_clean.parquet", "test_clean.parquet",
    ])


def test_curate_standalone_exports_audited_splits(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import curate_release

    source, cleaned, candidates = fixture(tmp_path)
    run = source.parent
    (cleaned / "qwen" / "splits").rename(cleaned / "splits")
    summary = cleaned / "section_cleaning_report.json"
    model = json.loads(summary.read_text())["models"]["qwen"]
    model.update(input={"rows": 12}, kept={"rows": 12}, blank_cells_recovered_by_section={})
    summary.write_text(json.dumps({"models": {"run": model}}))
    dispositions = tmp_path / "exclusions.json"
    dispositions.write_text('{"targets": {}, "pairs": []}')
    receipt = run / "license_validation/papers.json"
    receipt.parent.mkdir()
    receipt.write_text("{}")
    reviews = {
        str(i): SimpleNamespace(target_pmcid=None, target_doi=None, status="verified",
                                bibliography_entries=2, identified_references=1)
        for i in (1, 2, 3, 11, 12, 13)
    }
    monkeypatch.setattr(curate_release, "review_inputs", lambda *_: (reviews, {}))
    monkeypatch.setattr(curate_release, "load_checked_rights", lambda *args, **kw: candidates)
    monkeypatch.setattr(curate_release, "load_tokenizer", lambda _: (None, "fixture"))
    monkeypatch.setattr(curate_release, "clean_display_table", lambda table, **kw: (table, {}))

    bundle = tmp_path / "curated"
    report = curate_release.curate(run, bundle, dispositions, section_cleaned=cleaned)

    assert report["run"]["rows"] == 6
    assert pq.read_table(bundle / "test_clean.parquet").num_rows == 2
    assert json.loads((bundle / "curation_report.json").read_text())["arms"]["run"]["manifest_sha256"] == sha(
        bundle / "release_manifest.json"
    )
    assert pq.read_table(source / "test_clean.parquet").num_rows == 4


def test_late_source_publication_drops_pair_and_one_label_review(tmp_path):
    from scripts.export_hf_release import export

    source, cleaned, candidates = fixture(tmp_path)
    candidates["1004"]["publication_latest"] = "2026-03-06"
    candidates["1007"] = rights("1007", "1007")
    target = tmp_path / "release"
    manifest = export(source, cleaned, target, candidates)
    assert manifest["splits"]["train"]["removed_for_temporal_evidence"] == 1
    assert manifest["splits"]["train"]["removed_one_label_review"] == 1
    assert pq.read_table(target / "train_clean.parquet", columns=["pmid"])["pmid"].to_pylist() == ["1006", "1007"]


@pytest.mark.parametrize("failure", ["missing_evidence", "no_topic_coverage", "changed_file", "mismatched_pmc"])
def test_export_fails_without_writing_upload_artifacts(tmp_path, failure):
    from scripts.export_hf_release import export

    source, cleaned, candidates = fixture(tmp_path)
    first = next(iter(candidates))
    target = tmp_path / "release"
    if failure == "missing_evidence":
        del candidates[first]
        match = "rights evidence"
    elif failure == "no_topic_coverage":
        p = candidates[first]
        candidates[first] = rights(p["pmid"], p["pmcid"], allowed=False)
        match = "coverage"
    elif failure == "changed_file":
        (cleaned / "qwen" / "splits" / "train_clean.parquet").write_bytes(b"changed")
        match = "checksum"
    else:
        candidates[first]["pmcid"] = "999999"
        match = "rights evidence"
    with pytest.raises(ValueError, match=match):
        export(source, cleaned, target, candidates)
    assert not target.exists()


def test_license_url_outside_a_license_declaration_cannot_grant_release_rights():
    from scripts.export_hf_release import qualifying_urls

    p = rights("1", "1")
    p["evidence"][0]["kind"] = "copyright-statement"
    assert not qualifying_urls(p)


@pytest.mark.parametrize(("permissions", "allowed"), [
    ('<license xlink:href="https://creativecommons.org/licenses/by/4.0/"/>', True),
    ('<license><license-p><ext-link xlink:href="https://creativecommons.org/licenses/by/4.0/">Article license</ext-link></license-p></license>', True),
    ('<ali:license_ref applies_to="vor">https://creativecommons.org/licenses/by/4.0/</ali:license_ref>', True),
    ('<ali:license_ref applies_to="tdm">https://creativecommons.org/licenses/by/4.0/</ali:license_ref>', False),
    ('<ali:license_ref start_date="2027-01-01">https://creativecommons.org/licenses/by/4.0/</ali:license_ref>', False),
    ('<license license-type="text-mining" xlink:href="https://creativecommons.org/licenses/by/4.0/"/>', False),
    ('<license><license-p><ext-link specific-use="textmining" xlink:href="https://creativecommons.org/licenses/by/4.0/"/></license-p></license>', False),
    ('<license><license-p>About https://creativecommons.org/licenses/by/4.0/</license-p></license>', False),
    ('<copyright-statement>https://creativecommons.org/licenses/by/4.0/</copyright-statement>', False),
    ('<license xlink:href="https://creativecommons.org/licenses/by/4.0/"/><license xlink:href="https://creativecommons.org/licenses/by-nc/4.0/"/>', False),
])
def test_jats_permission_grants_must_cover_article_redistribution(permissions, allowed):
    from datetime import date
    from xml.etree import ElementTree as ET

    from scripts.export_hf_release import jats_permissions, qualifying_urls

    meta = ET.fromstring(
        '<article-meta xmlns:xlink="http://www.w3.org/1999/xlink" '
        'xmlns:ali="http://www.niso.org/schemas/ali/1.0/">'
        '<abstract><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></abstract>'
        f'<permissions>{permissions}</permissions></article-meta>'
    )
    evidence = jats_permissions(meta, date(2026, 11, 27))
    assert bool(qualifying_urls({"status": "allowlisted", "evidence": evidence})) is allowed


def test_source_recheck_does_not_trust_the_cached_allowlisted_status(tmp_path):
    import hashlib
    from xml.etree import ElementTree as ET

    from scripts.export_hf_release import load_checked_rights, qualifying_urls

    run = tmp_path / "qwen"
    sources = run / "splits/quality/sources"
    sources.mkdir(parents=True)
    reports = run / "license_validation"
    reports.mkdir()
    (run / "splits/run_provenance.json").write_text(json.dumps({"created_at_utc": "2026-11-27T00:00:00+00:00"}))
    xml = b"""<article xmlns:ali="http://www.niso.org/schemas/ali/1.0/"><front><article-meta>
    <article-id pub-id-type="pmid">101</article-id><article-id pub-id-type="pmc">PMC201</article-id>
    <permissions><ali:license_ref applies_to="tdm">https://creativecommons.org/licenses/by/4.0/</ali:license_ref></permissions>
    </article-meta></front></article>"""
    source_hash = hashlib.sha256(xml).hexdigest()
    article_hash = hashlib.sha256(ET.tostring(ET.fromstring(xml))).hexdigest()
    source = sources / f"pmc-{source_hash}.data"
    source.write_bytes(xml)
    paper = rights("101", "201")
    paper.update(source_file=source.name, source_sha256=article_hash)
    (reports / "papers.json").write_text(json.dumps([paper]))
    receipt = {"event": "parsed_article", "pmid": "101", "pmcid": "201", "parse": {"source_sha256": article_hash}}
    (sources.parent / "generation_audit.jsonl").write_text(json.dumps(receipt) + "\n")
    verified = load_checked_rights(run, {"101"})
    assert not qualifying_urls(verified["101"])
    source.write_bytes(b"<article>Changed source</article>")
    with pytest.raises(ValueError, match="source checksum"):
        load_checked_rights(run, {"101"})
