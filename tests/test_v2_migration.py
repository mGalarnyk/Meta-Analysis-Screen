"""Offline parity against recovered rc5 settings, prompts and recovery semantics."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from meta_screening.generation_quality import ScopeVerifier
from meta_screening.config_inputs import manifest_bytes, EXCLUSIONS_SHA256
from meta_screening.build_identity import (
    checkpoint_identity,
    verify_checkpoint,
    recover_raw,
)
from meta_screening.progress_ledger import ProgressLedger

ROOT = Path(__file__).parents[1]


def test_stage_prompts_and_response_schemas_keep_the_pinned_contract():
    fixture = json.loads((ROOT / "tests/fixtures/rc5_prompt_parity.json").read_text())
    calls, responses = [], []

    def provider(prompt, **kwargs):
        calls.append(
            {
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "kwargs": kwargs,
            }
        )
        return json.dumps(responses.pop(0)) if responses else '{"decision":"uncertain"}'

    gate = ScopeVerifier(
        fixture["topic"],
        provider,
        None,
        "qwen2.5:14b",
        Mock(),
        {"temperature": 0, "seed": 42},
    )
    gate.target(fixture["source"])
    responses.append(fixture["profile"])
    gate.profile(fixture["source"])
    gate.candidate(fixture["source"], fixture["profile"], fixture["candidate"])
    # The fidelity prompt explicitly permits grounded one-term groups and
    # source-defined abbreviations. All other historical digests and schemas remain pinned.
    fixture["calls"][2]["prompt_sha256"] = "7850bf1ea86f009abe6d373831f2cabeb3e8c530dc85d5af0cafe9ce4487ae4b"
    assert calls == fixture["calls"]
    assert len(calls) == 5


def test_resolved_profile_matches_pinned_controls_and_preserves_topic_policies():
    historical = yaml.safe_load(
        (ROOT / "configs/cardiology_three_topic_v2_20260930.yaml").read_text()
    )
    current = yaml.safe_load((ROOT / "configs/cardiology_three_topic.yaml").read_text())
    for field in ["topics", "split", "entrez"]:
        assert current[field] == historical[field]
    expected_dataset = {
        **historical["dataset"],
        "hf_repo": "roymgabriel/meta-analysis-screen-dataset",
        "hf_local_dir": "data/hf/roymgabriel/meta-analysis-screen-dataset",
    }
    assert {key: current["dataset"][key] for key in expected_dataset} == expected_dataset
    assert current["retrieval"] == {
        **historical["retrieval"], "num_meta_analyses_per_topic": 750,
        "nonref_multiplier": 9, "nonref_search_page_size": 200,
        "nonref_search_max_records": 9999,
    }
    assert {k: current["llm"][k] for k in historical["llm"]} == historical["llm"]
    assert current["llm"]["model"] == "qwen2.5:14b"
    assert (
        current["generation_quality"]["temporal_policy"]
        == historical["generation_quality"]["temporal_policy"]
    )
    content = manifest_bytes("bundled:development-exclusions-v2")
    assert hashlib.sha256(content).hexdigest() == EXCLUSIONS_SHA256
    manifest = json.loads(content)
    assert len(manifest["development_target_pmids"]) == 67
    assert len(manifest["development_candidate_pmids"]) == 4408


def test_missing_custom_exclusions_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        manifest_bytes(str(tmp_path / "missing.json"))


def test_raw_commit_recovery_is_idempotent(tmp_path):
    raw = tmp_path / "raw.csv"
    committed = b"header\ncommitted\n"
    raw.write_bytes(committed + b"orphan,half-a-row")
    ledger = ProgressLedger(tmp_path / "progress.jsonl")
    ledger.mark("1", "committed", raw_end_offset=len(committed), meta_id=1)
    recover_raw(raw, ledger)
    recover_raw(raw, ledger)
    assert raw.read_bytes() == committed
    raw.write_bytes(b"broken")
    with pytest.raises(ValueError, match="shorter"):
        recover_raw(raw, ledger)


def test_first_write_crash_recovery_keeps_no_uncommitted_rows(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_bytes(b"header\nuncommitted")
    recover_raw(raw, ProgressLedger(tmp_path / "progress.jsonl"))
    assert raw.read_bytes() == b""


def test_changed_model_config_or_source_cannot_resume(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/cardiology_three_topic.yaml").read_text())
    generation = {**cfg["llm"], "model_digest": cfg["llm"]["expected_digest"]}
    expected = checkpoint_identity(cfg, 750, generation)
    path = tmp_path / "run_config.json"
    path.write_text(json.dumps(expected))
    verify_checkpoint(path, expected)
    for field, value in [
        ("code_sha256", "changed"),
        ("llm_generation", {"model": "llama3"}),
        ("configuration_sha256", "changed"),
    ]:
        with pytest.raises(ValueError, match="Checkpoint inputs differ"):
            verify_checkpoint(path, {**expected, field: value})


def test_oa_path_is_shared_and_explicit_path_never_uses_global_cache(
    tmp_path, monkeypatch
):
    from meta_screening.oa_paths import oa_paths
    from meta_screening.provenance import _effective_oa_source

    monkeypatch.chdir(tmp_path)
    (tmp_path / "oa_pmid_to_pmcid.pkl").write_bytes(b"legacy")
    assert oa_paths()[1] == Path("oa_pmid_to_pmcid.pkl")
    folder = tmp_path / "data/oa"
    folder.mkdir(parents=True)
    (folder / "oa_pmid_to_pmcid.pkl").write_bytes(b"new")
    assert _effective_oa_source({}) == folder / "oa_pmid_to_pmcid.pkl"
    cfg = {"paths": {"oa_file_list": "custom/index.csv"}}
    assert oa_paths(cfg)[1] == Path("custom/oa_pmid_to_pmcid.pkl")
    assert _effective_oa_source(cfg) is None


def test_provider_routes_structured_generation_to_qwen(monkeypatch):
    from meta_screening import retrieval_core as core

    schema = {"type": "object"}
    monkeypatch.setattr(core, "OLLAMA_MODEL", "qwen2.5:14b")
    monkeypatch.setattr(core, "OLLAMA_TEMPERATURE", 0.0)
    monkeypatch.setattr(core, "OLLAMA_SEED", 42)
    provider = Mock(
        return_value={
            "prompt_eval_count": 100,
            "done_reason": "stop",
            "message": {"content": "{}"},
        }
    )
    monkeypatch.setattr(core.ollama, "chat", provider)
    assert core.call_llama3("evidence", json_output=True, json_schema=schema) == "{}"
    assert provider.call_args.kwargs == {
        "model": "qwen2.5:14b",
        "messages": [{"role": "user", "content": "evidence"}],
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 8192,
            "num_predict": 1200,
        },
        "format": schema,
    }


def test_doctor_checks_historical_model_digest_and_bundled_exclusions(monkeypatch):
    from meta_screening import preflight as p

    cfg = yaml.safe_load((ROOT / "configs/cardiology_three_topic.yaml").read_text())
    monkeypatch.setattr(p, "check_ncbi_credentials", lambda **kw: [])
    monkeypatch.setattr(
        p,
        "check_oa_index",
        lambda cfg: p._result("PMC Open Access index", "pass", "fixture"),
    )
    monkeypatch.setattr(
        p,
        "check_ollama",
        lambda model: [
            p._result(
                "Ollama model",
                "pass",
                "fixture",
                metadata={"digest": cfg["llm"]["expected_digest"]},
            )
        ],
    )
    report = p.run_rebuild_checks(
        cfg, tokenizer="unused", require_tokenizer=False, online=False
    )
    assert report["passed"]
    assert any(
        c["name"] == "Generation quality inputs" and c["status"] == "pass"
        for c in report["checks"]
    )
    monkeypatch.setattr(
        p,
        "check_ollama",
        lambda model: [
            p._result("Ollama model", "pass", "fixture", metadata={"digest": "wrong"})
        ],
    )
    assert not p.run_rebuild_checks(
        cfg, tokenizer="unused", require_tokenizer=False, online=False
    )["passed"]


def test_doctor_does_not_report_digest_mismatch_when_ollama_is_unreachable(monkeypatch):
    from meta_screening import preflight as p

    cfg = yaml.safe_load((ROOT / "configs/cardiology_three_topic.yaml").read_text())
    monkeypatch.setattr(p, "check_ncbi_credentials", lambda **kw: [])
    monkeypatch.setattr(p, "check_oa_index", lambda cfg: p._result("OA index", "pass", "fixture"))

    def connection_refused(*args, **kwargs):
        raise p.requests.ConnectionError("Connection refused")

    monkeypatch.setattr(p.requests, "get", connection_refused)
    report = p.run_rebuild_checks(cfg, tokenizer="unused", require_tokenizer=False, online=False)

    assert report["failures"] == ["Ollama server"]
    assert report["retryable"]
    assert "Generation model digest" not in {check["name"] for check in report["checks"]}


def test_relocation_verifies_all_copies_and_refuses_conflicts(tmp_path):
    import pickle
    from meta_screening.oa_index import relocate_legacy_index

    source, dest = tmp_path / "old", tmp_path / "data/oa"
    source.mkdir()
    (source / "oa_pmid_to_pmcid.pkl").write_bytes(pickle.dumps({"123": "456"}))
    (source / "oa_index_source.json").write_text('{"source":"fixture"}')
    originals = {p.name: p.read_bytes() for p in source.iterdir()}
    assert relocate_legacy_index(source, dest)
    assert not list(source.iterdir())
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == originals
    for name, value in originals.items():
        (source / name).write_bytes(value)
    (dest / "oa_index_source.json").write_text("conflict")
    with pytest.raises(ValueError, match="conflicts"):
        relocate_legacy_index(source, dest)
    assert {p.name: p.read_bytes() for p in source.iterdir()} == originals


def test_missing_checkpoint_identity_cannot_resume(tmp_path):
    with pytest.raises(ValueError, match="Missing checkpoint identity"):
        verify_checkpoint(tmp_path / "missing.json", {})


def test_parser_and_screening_prompt_bytes_match_rc5():
    from meta_screening.parse.prompts import PARSE_QUALITY_PROMPT
    from meta_screening.screening_prompt import PROMPT_TEMPLATE
    expected = json.loads((ROOT/'tests/fixtures/rc5_static_prompt_hashes.json').read_text())
    for name, value in [('PARSE_QUALITY_PROMPT', PARSE_QUALITY_PROMPT), ('PROMPT_TEMPLATE', PROMPT_TEMPLATE)]:
        assert hashlib.sha256(value.encode()).hexdigest() == expected[name]
