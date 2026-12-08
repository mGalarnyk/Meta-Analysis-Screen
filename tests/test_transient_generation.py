"""Transient outages preserve scientific decisions and the current target."""
from unittest.mock import Mock
import httpx
import pytest
from meta_screening import retrieval_core as core
from meta_screening.transient import ModelServiceError, is_transient_error


def test_exhausted_ollama_connection_error_is_not_a_scientific_rejection(monkeypatch):
    monkeypatch.setattr(core.ollama, "chat", Mock(side_effect=httpx.ConnectError("offline")))
    monkeypatch.setattr(core.time, "sleep", lambda _: None)
    with pytest.raises(ModelServiceError):
        core.call_llama3("synthetic fixture", max_retries=2)


def test_retry_policy_rejects_authentication_and_missing_models():
    import ollama
    for status in [400, 401, 403, 404]:
        assert not is_transient_error(ollama.ResponseError("permanent", status_code=status))
    for status in [429, 500, 502, 503, 504]:
        assert is_transient_error(ollama.ResponseError("temporary", status_code=status))
    assert is_transient_error(httpx.ReadTimeout("timeout"))
    assert not is_transient_error(ValueError("invalid scientific profile"))


def test_permanent_model_error_is_not_a_skipped_scientific_target(monkeypatch):
    import ollama
    monkeypatch.setattr(core.ollama, "chat", Mock(side_effect=ollama.ResponseError("missing", status_code=404)))
    with pytest.raises(ollama.ResponseError):
        core.call_llama3("synthetic fixture", max_retries=2)


def test_builder_marks_transient_failure_for_same_run_resume(tmp_path, monkeypatch):
    import json, sys, yaml
    from meta_screening import dataset_builder as builder
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"paths":{"raw_csv":str(tmp_path/"raw.csv"),"split_dir":str(tmp_path/"splits")},"retrieval":{}}))
    monkeypatch.setattr(sys, "argv", ["builder", "--config", str(cfg)])
    monkeypatch.setattr(builder, "build_dataset", Mock(side_effect=httpx.ReadTimeout("temporary")))
    assert builder.main() == 75
    report=json.loads((tmp_path/"splits/checkpoint/retryable_error.json").read_text())
    assert report['retryable'] is True and report['current_target_committed'] is False
    assert not (tmp_path/'raw.csv').exists()


def test_builder_never_masks_configuration_or_integrity_errors(tmp_path, monkeypatch):
    import sys, yaml
    from meta_screening import dataset_builder as builder
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"paths":{"raw_csv":str(tmp_path/"raw.csv"),"split_dir":str(tmp_path/"splits")},"retrieval":{}}))
    monkeypatch.setattr(sys, "argv", ["builder", "--config", str(cfg)])
    monkeypatch.setattr(builder, "build_dataset", Mock(side_effect=ValueError("integrity")))
    with pytest.raises(ValueError,match="integrity"):
        builder.main()
    assert not (tmp_path/"splits/checkpoint/retryable_error.json").exists()
