from __future__ import annotations

import json
import os
import stat
import sys
from types import SimpleNamespace


class _Response:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self):
        return self._payload


def test_env_file_permissions_and_hf_alias(tmp_path, monkeypatch):
    from meta_screening.env_file import load_local_env, write_env_values

    path = tmp_path / ".env"
    write_env_values({"NCBI_EMAIL": "user@example.com", "HF_TOKEN": "secret"}, path)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    alias_path = tmp_path / "alias.env"
    alias_path.write_text("HUGGINGFACE_HUB_TOKEN=legacy-secret\n", encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    load_local_env(alias_path)
    assert os.environ["HF_TOKEN"] == "legacy-secret"

    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "shell-legacy-secret")
    load_local_env(tmp_path / "does-not-exist")
    assert os.environ["HF_TOKEN"] == "shell-legacy-secret"


def test_interactive_setup_masks_secrets_and_never_prints_values(
    tmp_path, monkeypatch, capsys
):
    from meta_screening import setup_credentials

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NCBI_API_KEY", "existing-ncbi-secret")
    monkeypatch.setenv("HF_TOKEN", "existing-hf-secret")
    monkeypatch.setattr("builtins.input", lambda prompt: "user@example.com")
    prompts = []
    values = iter(["", ""])

    def fake_getpass(prompt):
        prompts.append(prompt)
        return next(values)

    monkeypatch.setattr(setup_credentials, "getpass", fake_getpass)
    result = setup_credentials.run_interactive_setup()
    output = capsys.readouterr().out

    assert result["NCBI_API_KEY"] == "existing-ncbi-secret"
    assert result["HF_TOKEN"] == "existing-hf-secret"
    assert all("[configured]" in prompt for prompt in prompts[:2])
    for secret in ["existing-ncbi-secret", "existing-hf-secret"]:
        assert secret not in output
        assert all(secret not in prompt for prompt in prompts)


def test_ncbi_check_never_reports_api_key(monkeypatch):
    from meta_screening import preflight

    secret = "do-not-print-this-key"
    monkeypatch.setenv("NCBI_EMAIL", "user@example.com")
    monkeypatch.setenv("NCBI_API_KEY", secret)
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(params)
        return _Response(status_code=400)

    monkeypatch.setattr(preflight.requests, "get", fake_get)
    checks = preflight.check_ncbi_credentials()
    rendered = json.dumps([check.__dict__ for check in checks])
    assert seen["api_key"] == secret
    assert secret not in rendered
    assert any(check.status == "fail" for check in checks)


def test_ollama_check_accepts_latest_tag(monkeypatch):
    from meta_screening import preflight

    monkeypatch.setattr(
        preflight.requests,
        "get",
        lambda *args, **kwargs: _Response(
            payload={"models": [{"name": "llama3:latest", "model": "llama3:latest"}]}
        ),
    )
    checks = preflight.check_ollama("llama3")
    assert all(check.status == "pass" for check in checks)


def test_llm_decoding_controls_are_reported():
    from meta_screening import preflight

    check = preflight.check_llm_generation_settings(
        {"llm": {"provider": "ollama", "temperature": 0.0, "seed": 42}}
    )
    assert check.status == "pass"
    assert "temperature=0" in check.detail
    assert "seed=42" in check.detail


def test_llm_decoding_controls_reject_invalid_values():
    from meta_screening import preflight

    check = preflight.check_llm_generation_settings(
        {"llm": {"provider": "ollama", "temperature": -1, "seed": 42}}
    )
    assert check.status == "fail"


def test_gated_dataset_check_requires_hugging_face_login(monkeypatch):
    from meta_screening import preflight

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(preflight, "_resolve_hf_token", lambda: "")
    monkeypatch.setattr(
        preflight.requests,
        "get",
        lambda *args, **kwargs: _Response(
            status_code=200,
            payload={"gated": "auto"},
        ),
    )

    check = preflight.check_public_dataset()

    assert check.status == "fail"
    assert "hf auth login" in check.detail
    assert check.metadata == {"gated": "auto"}


def test_gated_dataset_check_verifies_authenticated_file_download(monkeypatch):
    from meta_screening import preflight

    secret = "dataset-access-token"
    monkeypatch.setattr(preflight, "_resolve_hf_token", lambda: secret)
    calls = []

    def fake_get(url, headers, timeout):
        calls.append((url, headers, timeout))
        if url == preflight.HF_DATASET_API:
            return _Response(status_code=200, payload={"gated": "auto"})
        assert url == preflight.HF_DATASET_README
        return _Response(status_code=200)

    monkeypatch.setattr(preflight.requests, "get", fake_get)

    check = preflight.check_public_dataset()

    assert check.status == "pass"
    assert check.metadata == {"gated": "auto"}
    assert len(calls) == 2
    assert [call[1] for call in calls] == [{}, {"Authorization": f"Bearer {secret}"}]
    assert secret not in json.dumps(check.__dict__)


def test_public_dataset_check_is_anonymous(monkeypatch):
    from meta_screening import preflight

    monkeypatch.setattr(preflight, "_resolve_hf_token", lambda: pytest.fail("public probe must not need a token"))
    urls = []

    def fake_get(url, headers, timeout):
        assert not headers
        urls.append(url)
        return _Response(status_code=200, payload={"gated": False})

    monkeypatch.setattr(preflight.requests, "get", fake_get)

    assert preflight.check_public_dataset().passed
    assert urls == [preflight.HF_DATASET_API, preflight.HF_DATASET_README]
    assert all("roymgabriel/meta-analysis-screen-dataset" in url for url in urls)


def test_hugging_face_token_prefers_environment(monkeypatch):
    from meta_screening import preflight

    monkeypatch.setenv("HF_TOKEN", "environment-token")
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "legacy-token")

    assert preflight._resolve_hf_token() == "environment-token"


def test_rebuild_summary_fails_if_required_check_fails(monkeypatch):
    from meta_screening import preflight

    monkeypatch.setattr(
        preflight,
        "check_ncbi_credentials",
        lambda online=True: [preflight.CheckResult("NCBI", "pass", "ok")],
    )
    monkeypatch.setattr(
        preflight,
        "check_oa_index",
        lambda cfg: preflight.CheckResult("OA", "pass", "ok"),
    )
    monkeypatch.setattr(
        preflight,
        "check_ollama",
        lambda model: [preflight.CheckResult("Ollama", "fail", "missing")],
    )
    report = preflight.run_rebuild_checks(
        {"llm": {"model": "llama3"}},
        tokenizer="unused",
        require_tokenizer=False,
    )
    assert report["passed"] is False
    assert report["failures"] == ["Ollama"]


def test_build_preflight_failure_starts_no_pipeline(tmp_path, monkeypatch):
    from meta_screening import cli

    config = tmp_path / "config.yaml"
    config.write_text(
        "paths:\n  raw_csv: raw.csv\n  split_dir: splits\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NCBI_EMAIL", "user@example.com")
    monkeypatch.setattr(
        cli,
        "run_rebuild_checks",
        lambda *args, **kwargs: {
            "mode": "rebuild",
            "passed": False,
            "failures": ["Ollama"],
            "warnings": [],
            "checks": [
                {"name": "Ollama", "status": "fail", "detail": "missing", "required": True}
            ],
        },
    )
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda *args: calls.append(args) or 0)
    args = SimpleNamespace(
        config=str(config),
        num_per_topic=1,
        split_dir=None,
        output_dir=None,
        add_token_counts=False,
        tokenizer="unused",
        token_batch_size=1,
        run_flatten=False,
        skip_preflight=False,
    )
    assert cli.cmd_build(args) == 2
    assert calls == []


def test_doctor_download_only_needs_no_rebuild_credentials(monkeypatch):
    from meta_screening import cli

    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.setattr(
        cli,
        "run_download_checks",
        lambda: {
            "mode": "gated-dataset-download",
            "passed": True,
            "failures": [],
            "warnings": [],
            "checks": [
                {
                    "name": "Published Hugging Face dataset",
                    "status": "pass",
                    "detail": "public",
                    "required": True,
                }
            ],
        },
    )
    args = SimpleNamespace(download_only=True, out=None)
    assert cli.cmd_doctor(args) == 0


def test_oa_index_rejects_downloaded_error_page(tmp_path, monkeypatch):
    from meta_screening import preflight
    monkeypatch.chdir(tmp_path)
    (tmp_path / "oa_file_list.csv").write_text('<?xml version="1.0"?><html>404</html>')
    check = preflight.check_oa_index({})
    assert check.status == "fail"
    assert "HTML" in check.detail
    assert "retired" in check.detail


def test_oa_index_validates_mapping(tmp_path, monkeypatch):
    from meta_screening import preflight
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "oa_file_list.csv"
    path.write_text("Accession ID,PMID\nPMC123,456\n")
    assert preflight.check_oa_index({}).status == "pass"
    path.write_text("Accession ID,PMID\n")
    assert preflight.check_oa_index({}).status == "fail"


def test_tokenizer_probe_uses_saved_login(monkeypatch):
    from meta_screening import preflight
    calls = []
    sentinel = SimpleNamespace(name_or_path="test/model")
    def load(*args, **kwargs):
        if kwargs.get("local_files_only"):
            raise OSError("not cached")
        return sentinel
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setattr(preflight, "_resolve_hf_token", lambda: "test-login-token")
    def head(*args, **kwargs):
        calls.append(kwargs["headers"])
        return _Response()
    monkeypatch.setattr(preflight.requests, "head", head)
    assert preflight.check_tokenizer("test/model").status == "pass"
    assert calls == [{"Authorization": "Bearer test-login-token"}]


def test_missing_oa_files_are_reported_as_missing_not_invalid(tmp_path, monkeypatch):
    from meta_screening import preflight
    monkeypatch.chdir(tmp_path)
    check = preflight.check_oa_index({})
    assert check.status == "fail"
    assert "Missing OA index" in check.detail
    assert "missing PMID/PMCID CSV columns" not in check.detail
    assert "prepare-oa-index" in check.detail


def test_only_transient_preflight_failures_allow_automatic_retry():
    from meta_screening.preflight import _result, summarize_checks
    temporary = _result("NCBI Entrez connectivity", "fail", "temporary", metadata={"retryable":True})
    assert summarize_checks("rebuild", [temporary])["retryable"] is True
    permanent = _result("NCBI API key", "fail", "invalid credentials")
    assert summarize_checks("rebuild", [temporary,permanent])["retryable"] is False
