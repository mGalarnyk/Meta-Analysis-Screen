"""Demo completion preserves data and records source rights without license guessing."""
import importlib.util
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest


def demo():
    path = Path(__file__).resolve().parents[1] / "scripts/finalize_demo.py"
    assert path.exists(), "Shared demo finalizer is missing"
    spec = importlib.util.spec_from_file_location("finalize_demo_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_demo_completion_records_license_policy_without_failure():
    original = {"passed": False, "failures": ["article license review is required before publication"]}
    result = demo().demo_check(original)
    assert result["passed"] is True
    assert result["validation_scope"] == "demo_integrity"
    assert result["license_handling"] == "per_article_metadata"
    assert original["passed"] is False


def test_demo_completion_never_hides_scientific_errors():
    result = demo().demo_check({"passed": False, "failures": [
        "article license review is required before publication", "text mismatch"
    ]})
    assert result["passed"] is False
    assert result["failures"] == ["text mismatch"]


def test_article_and_license_links_are_separate_and_copyright_is_preserved():
    from scripts.validate_licenses import extract_evidence
    meta = ET.fromstring('<article-meta><permissions><copyright-statement>Exclusive licence to publisher.</copyright-statement></permissions></article-meta>')
    evidence = extract_evidence(meta)
    result = demo().license_record({"pmid": "36091624", "pmcid": "9451111", "doi": "10.1007/s13193-022-01641-4",
                                    "title": "Paper", "source_url": "", "evidence": evidence})
    assert result["article_url"] == "https://pmc.ncbi.nlm.nih.gov/articles/PMC9451111/"
    assert result["pubmed_url"] == "https://pubmed.ncbi.nlm.nih.gov/36091624/"
    assert result["doi_url"] == "https://doi.org/10.1007/s13193-022-01641-4"
    assert result["license_urls"] == ""
    assert result["rights_statement"] == "Exclusive licence to publisher."
    assert result["license_status"] == "publisher_terms"


def test_no_open_license_is_invented_for_missing_evidence():
    result = demo().license_record({"pmid": "1", "pmcid": "2", "doi": "", "title": "Paper", "evidence": []})
    assert result["article_url"]
    assert result["license_status"] == "not_stated"
    assert result["license_urls"] == ""


def test_online_lookup_fills_metadata_only_for_matching_identity():
    original = [{"pmid": "1", "pmcid": "2", "doi": "", "title": "Paper"}]
    fetch = lambda ids: {"records": [{"pmid": "1", "pmcid": "PMC2", "doi": "10.1234/example"}]}
    rows, report = demo().enrich_identifiers(original, fetch=fetch)
    assert rows[0]["doi"] == "10.1234/example"
    assert original[0]["doi"] == ""
    assert report["recovered_dois"] == 1
    wrong = lambda ids: {"records": [{"pmid": "1", "pmcid": "PMC999", "doi": "10.1234/wrong"}]}
    rows, report = demo().enrich_identifiers(original, fetch=wrong)
    assert rows[0]["doi"] == ""


def test_lookup_outage_never_discards_paper_or_its_existing_links():
    original = [{"pmid": "1", "pmcid": "2", "doi": "", "title": "Paper"}]
    def unavailable(ids):
        raise OSError("Offline")
    rows, report = demo().enrich_identifiers(original, fetch=unavailable)
    assert rows == original
    assert demo().license_record(rows[0])["article_url"]
    assert report["status"] == "unavailable"


def test_completeness_requires_model_inputs_but_does_not_invent_optional_metadata(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    row={key:'source' for key in ['pmid','pmcid','label','title','abstract','full_text','url']}
    row.update(journal=None,doi=None,introduction=None,methods=None,results=None,discussion=None,conclusion=None)
    for name in ['train','validation','test']:
        pq.write_table(pa.Table.from_pylist([row]),tmp_path/f'{name}_clean.parquet')
    report=demo().completeness(tmp_path)
    assert report['passed'] is True
    assert report['optional_missing']['journal']==3
    row['full_text']=None
    pq.write_table(pa.Table.from_pylist([row]),tmp_path/'test_clean.parquet')
    assert demo().completeness(tmp_path)['passed'] is False


def test_small_demo_samples_each_split_without_padding(tmp_path):
    import csv
    from meta_screening.excel_exports import create_manual_review

    for split, rows in {"train": 40, "validation": 25, "test": 15}.items():
        with (tmp_path / f"{split}_clean_excel_preview.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["pmid"])
            writer.writerows([[str(i)] for i in range(rows)])
    out = tmp_path / "review.csv"
    with pytest.raises(ValueError, match="fewer than 33"):
        create_manual_review(tmp_path, out)
    report = create_manual_review(tmp_path, out, allow_small_splits=True)
    assert report["rows_by_split"] == {"train": 34, "validation": 25, "test": 15}
    assert report["rows"] == 74
    with out.open(encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    assert len({(row["debug_split"], row["pmid"]) for row in records}) == 74
