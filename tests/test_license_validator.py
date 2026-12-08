"""Offline license-policy triage and construction status; no legal inference."""
import hashlib
import importlib.util
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/validate_licenses.py"
    assert path.is_file(), "Offline license validator has not been implemented"
    spec = importlib.util.spec_from_file_location("validate_licenses", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.mark.parametrize("url,status", [
    ("https://creativecommons.org/licenses/by/4.0/", "allowlisted"),
    ("http://www.creativecommons.org/publicdomain/zero/1.0/", "allowlisted"),
    ("https://creativecommons.org/licenses/by-nc-nd/4.0/", "outside_release_policy"),
    ("https://creativecommons.org/licenses/by-sa/4.0/", "outside_release_policy"),
    ("https://creativecommons.org.fake.example/licenses/by/4.0/", "needs_review"),
    ("https://creativecommons.org/licenses/by/40.0/", "needs_review"),
])
def test_license_urls_are_classified_against_existing_policy(url, status):
    assert module().classify([{"url": url, "text": ""}])["status"] == status


def test_ambiguous_permissions_are_not_automatically_allowed():
    result = module().classify([
        {"url": "https://creativecommons.org/licenses/by/4.0/"},
        {"url": "https://creativecommons.org/licenses/by-nc/4.0/"},
    ])
    assert result["status"] == "conflicting_evidence"
    assert module().classify([])["status"] == "needs_review"
    assert module().classify([{"text": "open access"}])["status"] == "needs_review"
    assert module().classify([{"text": "Creative Commons CC-BY-NC 3.0 License"}])["status"] == "outside_release_policy"


def source_run(tmp_path):
    quality = tmp_path / "splits/quality"
    sources = quality / "sources"
    sources.mkdir(parents=True)
    xml = b'<article><front><article-meta><article-id pub-id-type="pmid">123</article-id><article-id pub-id-type="pmcid">PMC456</article-id><permissions><license><license-p>Reuse under <ext-link href="https://creativecommons.org/licenses/by/4.0/">CC BY</ext-link></license-p></license></permissions></article-meta></front><body><p>Frozen source text.</p></body></article>'
    node = ET.fromstring(xml)
    receipt = {"event": "parsed_article", "pmid": "123", "pmcid": "456",
               "parse": {"source_sha256": hashlib.sha256(ET.tostring(node)).hexdigest()}}
    (quality / "generation_audit.jsonl").write_text(json.dumps(receipt) + "\n")
    digest = hashlib.sha256(xml).hexdigest()
    source = sources / f"pmc-{digest}.data"
    source.write_bytes(xml)
    manifest = quality / "license_manifest.json"
    manifest.write_text(json.dumps({"papers": [{"pmid": "123", "pmcid": "456", "title": "Frozen title",
                        "publication_disposition": "review_required", "evidence": []}]}))
    return quality, source, manifest


def test_validator_recovers_explicit_license_without_changing_inputs(tmp_path):
    quality, source, manifest = source_run(tmp_path)
    protected = {p: p.read_bytes() for p in [source, manifest, quality / "generation_audit.jsonl"]}
    result = module().validate(tmp_path, tmp_path / "license_validation")
    assert result["source_checks_passed"] is True
    assert result["status_counts"] == {"allowlisted": 1}
    assert result["remaining_manual_review"] == 0
    assert result["newly_allowlisted"] == 1
    assert result["original_release_report_unchanged"] is True
    assert all(p.read_bytes() == content for p, content in protected.items())
    import csv
    with (tmp_path / "license_validation/needs_review.csv").open() as handle:
        assert list(csv.DictReader(handle)) == []


@pytest.mark.parametrize("change", ["corrupt", "missing", "wrong_receipt"])
def test_invalid_source_is_not_silently_validated(tmp_path, change):
    quality, source, _ = source_run(tmp_path)
    if change == "corrupt":
        source.write_bytes(source.read_bytes() + b" changed")
    elif change == "missing":
        source.unlink()
    else:
        receipt = json.loads((quality / "generation_audit.jsonl").read_text())
        receipt["parse"]["source_sha256"] = "0" * 64
        (quality / "generation_audit.jsonl").write_text(json.dumps(receipt) + "\n")
    result = module().validate(tmp_path, tmp_path / "license_validation")
    assert result["source_checks_passed"] is False
    assert result["remaining_manual_review"] == 1
    assert result["newly_allowlisted"] == 0


def construction(tmp_path, failure="article license review is required before publication"):
    splits = tmp_path / "splits"
    (splits / "quality").mkdir(parents=True)
    (splits / "dataset_ready_report.json").write_text(json.dumps({"passed": False, "failures": [failure]}))
    (splits / "audit_report.json").write_text('{"passed":true,"failures":[]}')
    (splits / "quality/quality_report.json").write_text('{"passed":true,"failures":[]}')
    stages = [{"stage": name, "status": "completed", "exit_code": 0} for name in module().CONSTRUCTION_STAGES]
    stages += [{"stage": "release_check", "status": "failed", "exit_code": 1}]
    (splits / "pipeline_timing.json").write_text(json.dumps({"attempts": [{"stages": stages}]}))
    return splits


def test_license_only_failure_does_not_block_next_model_generation(tmp_path):
    construction(tmp_path)
    status = module().construction_status(tmp_path)
    assert status["generation_complete"] is True
    assert status["publication_ready"] is False
    assert status["publication_failures"] == ["article license review is required before publication"]


@pytest.mark.parametrize("failure", ["source audit failed", "missing artifact", ""])
def test_other_release_failures_still_block(tmp_path, failure):
    construction(tmp_path, failure)
    with pytest.raises(ValueError):
        module().construction_status(tmp_path)


def test_missing_integrity_stage_blocks_even_with_license_only_message(tmp_path):
    splits = construction(tmp_path)
    timing = json.loads((splits / "pipeline_timing.json").read_text())
    timing["attempts"][0]["stages"].pop(0)
    (splits / "pipeline_timing.json").write_text(json.dumps(timing))
    with pytest.raises(ValueError, match="construction"):
        module().construction_status(tmp_path)
