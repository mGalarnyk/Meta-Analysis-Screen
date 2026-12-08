"""Frozen replay must verify evidence and preserve identities and source text."""
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
import pytest

from meta_screening import retrieval_core as core
from meta_screening.generation_quality import BuildAudit
from meta_screening.llm_cache import LLMCache
from meta_screening.replay_dataset import complete_manifest, reparse_sources, compare_frames, reuse_token_counts


def test_future_source_snapshot_captures_exact_pinned_bytes(tmp_path):
    from meta_screening.config_inputs import package_fingerprint
    from meta_screening import replay_dataset as replay

    pin = package_fingerprint()
    snapshot = replay.capture_generation_source(tmp_path, pin)
    assert (snapshot / "meta_screening" / "replay_dataset.py").is_file()
    assert (snapshot / "meta_screening" / "resources" / "development_exclusions_v2.json").is_file()
    assert replay.capture_generation_source(tmp_path, pin) == snapshot
    (snapshot / "meta_screening" / "replay_dataset.py").write_text("other code")
    with pytest.raises(ValueError, match="fingerprint"):
        replay.verify_generation_source(snapshot, pin)


@pytest.mark.parametrize("bad_entry", ["foreign.pyc", "symlink"])
def test_snapshot_verifier_rejects_unpinned_execution_paths(tmp_path, bad_entry):
    from meta_screening.config_inputs import package_fingerprint
    from meta_screening.replay_dataset import capture_generation_source, verify_generation_source

    pin = package_fingerprint()
    snapshot = capture_generation_source(tmp_path, pin)
    package = snapshot / "meta_screening"
    if bad_entry == "symlink":
        (package / "redirect").symlink_to(Path(__file__).parent, target_is_directory=True)
    else:
        (package / bad_entry).touch()
    with pytest.raises(ValueError, match="Unexpected entry"):
        verify_generation_source(snapshot, pin)


def test_pruned_manifest_assignments_come_only_from_saved_report(tmp_path):
    keys = {"meta_id": "1", "topic_id": "topic", "target_meta_pmid": "100"}
    other = {**keys, "meta_id": "2", "target_meta_pmid": "200"}
    raw = pd.DataFrame([keys, other])
    manifest = pd.DataFrame([{**keys, "split": "train"}])
    report = {"single_class_target_pruning_report": {"test": {"meta_ids_removed": ["2"]}}}
    result = complete_manifest(raw, manifest, report)
    assert list(result["split"]) == ["train", "test"]
    with pytest.raises(ValueError, match="Missing original split assignment"):
        complete_manifest(raw, manifest, {})


def test_reparse_reads_hash_matched_xml_and_fills_only_journal(tmp_path):
    xml = b'<article><front><journal-meta><journal-title-group><journal-title>Source Journal</journal-title></journal-title-group></journal-meta><article-meta><article-id pub-id-type="pmid">123</article-id><article-id pub-id-type="pmc">456</article-id><title-group><article-title>Real title</article-title></title-group><abstract><p>Real abstract</p></abstract></article-meta></front><body><p>Real body</p></body></article>'
    article = ET.fromstring(xml)
    row = {k: v for k, v in core._parse_article_element(article).items() if not k.startswith("_")}
    row["journal"] = ""
    root = tmp_path / "quality"
    sources = root / "sources"
    sources.mkdir(parents=True)
    path = sources / f"pmc-{hashlib.sha256(xml).hexdigest()}.data"
    path.write_bytes(xml)
    receipt = {"event": "parsed_article", "pmid": "123", "pmcid": "456", "parse": {"source_sha256": hashlib.sha256(ET.tostring(article)).hexdigest()}}
    (root / "generation_audit.jsonl").write_text(json.dumps(receipt) + "\n")
    result, report = reparse_sources(pd.DataFrame([row]), root)
    assert result["journal"].tolist() == ["Source Journal"]
    assert report["parsed_candidates"] == 1
    assert report["changed_fields"] == {"journal": 1}
    for key in row:
        if key != "journal": assert result.iloc[0][key] == row[key]
    broken = dict(row, full_text="Different paper")
    with pytest.raises(ValueError, match="Source text differs"):
        reparse_sources(pd.DataFrame([broken]), root)
    path.write_bytes(b"corrupt source")
    with pytest.raises(ValueError, match="checksum"):
        reparse_sources(pd.DataFrame([row]), root)


def test_comparison_counts_added_missing_and_relabelled_pairs():
    old = pd.DataFrame([{"target_meta_pmid": "1", "pmid": "2", "label": "1", "journal": ""}])
    improved = old.assign(journal="Source Journal")
    assert compare_frames(old, improved)["identity_label_jaccard"] == 1.0
    changed = old.assign(label="0")
    assert compare_frames(old, changed)["identity_label_jaccard"] == 0.0
    with pytest.raises(ValueError, match="duplicate"):
        compare_frames(old, pd.concat([old, old]))


def test_generation_replay_uses_saved_sources_and_fails_on_missing_inputs(tmp_path):
    recorded = BuildAudit(tmp_path / "recorded")
    recorded.save_source("candidate_search", ["query", 0, 2], b"page")
    audit = BuildAudit(tmp_path / "new", [recorded.directory], replay=True)
    assert audit.load_source("candidate_search", ["query", 0, 2]) == b"page"
    with pytest.raises(ValueError, match="Missing recorded candidate_search"):
        audit.load_source("candidate_search", ["query", 2, 2])


def test_model_replay_uses_saved_empty_response_and_fails_on_cache_miss(tmp_path):
    recorded = LLMCache(tmp_path / "recorded.jsonl", record_empty=True)
    assert recorded.get_or_call("known", "prompt", "model", lambda: "") == ""
    replay = LLMCache(tmp_path / "new.jsonl", [recorded.path], replay=True)

    def unexpected_llm_call():
        pytest.fail("The replay attempted to invoke the model")

    assert replay.get_or_call("known", "prompt", "model", unexpected_llm_call) == ""
    with pytest.raises(ValueError, match="Missing recorded model response"):
        replay.get_or_call("missing", "prompt", "model", unexpected_llm_call)


@pytest.mark.parametrize("model_name", ["qwen2.5:14b", "nemotron-3-nano:30b"])
def test_recorded_build_replays_raw_rows_and_canonical_splits(tmp_path, monkeypatch, model_name):
    from unittest.mock import Mock
    from pathlib import Path
    import yaml

    from meta_screening import dataset_builder as builder
    from meta_screening.excel_exports import RELEASE_COLUMNS
    from meta_screening.release_artifacts import csv_to_canonical_parquet
    from meta_screening.replay_dataset import replay_generation
    from meta_screening.text_fields import add_merged_text_fields

    cfg = yaml.safe_load(Path("configs/cardiology_three_topic.yaml").read_text())
    cfg["topics"] = cfg["topics"][:1]
    cfg["topics"][0]["required_concept_groups"] = [["clinical"]]
    cfg["llm"]["model"] = model_name
    cfg["paths"]["oa_file_list"] = str(tmp_path / "test-oa.csv")
    monkeypatch.setenv("NCBI_EMAIL", "test@example.invalid")
    monkeypatch.setattr(core.Entrez, "email", "")
    monkeypatch.setattr(core, "BUILD_AUDIT", None)
    for setting in ("VERIFICATION_WORKERS", "OLLAMA_MODEL", "OLLAMA_SEED", "OLLAMA_TEMPERATURE"):
        monkeypatch.setattr(core, setting, getattr(core, setting))
    monkeypatch.setattr(core, "_make_rate_limiter", Mock)
    monkeypatch.setattr(core, "load_oa_index", lambda **kwargs: None)
    monkeypatch.setattr(core, "_oa_index_loaded", True)
    monkeypatch.setattr(core, "search_meta_analyses", lambda **kwargs: ["900", "901", "902"])
    monkeypatch.setattr(core.Entrez, "efetch", lambda **kwargs: Mock())
    monkeypatch.setattr(core.Medline, "parse", lambda handle: iter([{"TI": "Clinical review", "DP": "2024 Jun 15"}]))
    monkeypatch.setattr(core.Entrez, "elink", lambda **kwargs: Mock())
    monkeypatch.setattr(core.Entrez, "esearch", lambda **kwargs: Mock(kind="candidate"))
    monkeypatch.setattr(core.Entrez, "read", lambda handle: (
        {"Count": "1", "IdList": ["1"]} if handle.kind == "candidate" else [{"LinkSetDb": []}]
    ))
    monkeypatch.setattr(core.ollama, "list", lambda: {"models": [
        {"model": cfg["llm"]["model"], "digest": cfg["llm"]["expected_digest"]},
    ]})

    verifier = Mock()
    verifier.target.return_value = {"decision": "accept"}
    monkeypatch.setattr(builder, "ScopeVerifier", lambda *args: verifier)
    monkeypatch.setattr("meta_screening.quality_audit.audit_rows", lambda *args: {"passed": True})

    def fetch_xml(url, *, data, timeout):
        articles = []
        for pmid in data["id"].split(","):
            articles.append(f'<article article-type="research-article"><front><article-meta>'
                            f'<article-id pub-id-type="pmid">{pmid}</article-id>'
                            f'<article-id pub-id-type="pmc">{pmid}</article-id>'
                            f'<title-group><article-title>Relevant study</article-title></title-group>'
                            f'<abstract><p>{"Study abstract. " * 20}</p></abstract>'
                            f'<pub-date pub-type="epub" iso-8601-date="2023-01-01"/>'
                            f'</article-meta></front><body><sec><title>Introduction</title>'
                            f'<p>{"Study body. " * 60}</p></sec></body></article>')
        return Mock(content=("<pmc-articleset>" + "".join(articles) + "</pmc-articleset>").encode())

    monkeypatch.setattr(core.requests, "post", fetch_xml)
    model = Mock(return_value="Which studies address the question?")

    def process(meta_id, pmid, details, cache, **kwargs):
        question = cache.get_or_call(pmid, "prompt", cfg["llm"]["model"], model)
        target = {"target_meta_pmid": pmid, "target_meta_title": details["title"],
                  "target_meta_pub_date": details["target_meta_pub_date"]}
        page, = core.iter_similar_paper_pages(f"clinical {pmid}", set(), target["target_meta_pub_date"])
        pmcids = [f"{pmid}0", f"{pmid}{page['pmids'][0]}"]
        articles = core._split_articles(core._efetch_pmc_batch(pmcids))
        return [core.sections_to_row(meta_id, target, question, core._parse_article_element(article), label)
                for label, article in enumerate(articles)]

    monkeypatch.setattr(core, "process_meta_analysis", process)
    original = tmp_path / "original"
    splits = original / "splits"
    builder.build_dataset(cfg, original / "raw.csv", splits, 3, overwrite=False)
    (splits / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg))
    for name in ("train", "validation", "test"):
        csv_path = splits / f"{name}_clean.csv"
        frame = add_merged_text_fields(pd.read_csv(csv_path, dtype=str, keep_default_na=False))
        for key in RELEASE_COLUMNS:
            if key.endswith("_llama3_tokens"):
                frame[key] = "2"
        frame[RELEASE_COLUMNS].to_csv(csv_path, index=False)
        csv_to_canonical_parquet(csv_path, csv_path.with_suffix(".parquet"))

    remote = Mock(side_effect=AssertionError("Offline replay called a provider"))
    for obj, name in [(core, "search_meta_analyses"), (core.Entrez, "efetch"),
                      (core.Entrez, "elink"), (core.Entrez, "esearch"),
                      (core.requests, "post"), (core.ollama, "list")]:
        monkeypatch.setattr(obj, name, remote)
    model.side_effect = remote.side_effect
    monkeypatch.delenv("NCBI_EMAIL")
    core.Entrez.email = ""
    replay = replay_generation(original, tmp_path / "replay")
    assert replay["raw_byte_identical"]
    assert all(split["byte_identical"] for split in replay["splits"].values())
    remote.assert_not_called()
    assert model.call_count == 3


def test_recorded_token_counts_require_exact_text_and_preserve_string_schema():
    from meta_screening.excel_exports import RELEASE_COLUMNS
    expected = pd.DataFrame([{key: "" for key in RELEASE_COLUMNS}])
    expected.loc[0, ["target_meta_pmid", "pmid", "label", "full_text", "title_abstract_chars", "full_text_llama3_tokens"]] = ["1", "2", "1", "Exact source text", "12", "3"]
    actual = expected.drop(columns=[key for key in expected if key.endswith("_llama3_tokens")]).copy()
    actual["title_abstract_chars"] = 12
    actual["journal"] = "Source Journal"
    result = reuse_token_counts(actual, expected)
    assert result["full_text_llama3_tokens"].tolist() == ["3"]
    assert result["title_abstract_chars"].tolist() == ["12"]
    assert result["journal"].tolist() == ["Source Journal"]
    with pytest.raises(ValueError, match="reconstruction differs"):
        reuse_token_counts(actual.assign(full_text="Altered text"), expected)
    with pytest.raises(ValueError, match="identities or labels"):
        reuse_token_counts(actual.assign(label="0"), expected)
