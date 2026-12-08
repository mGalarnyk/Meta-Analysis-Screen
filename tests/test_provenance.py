from __future__ import annotations

import json


def test_provenance_records_reproduction_inputs_without_credentials(tmp_path, monkeypatch):
    from meta_screening.provenance import write_run_provenance

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NCBI_API_KEY", "must-not-appear")
    config = tmp_path / "config.yaml"
    config.write_text(
        "paths:\n  oa_file_list: oa.csv\n"
        "llm:\n  provider: ollama\n  model: llama3\n  temperature: 0.0\n  seed: 42\n"
        "split:\n  seed: 42\n",
        encoding="utf-8",
    )
    oa = tmp_path / "oa_pmid_to_pmcid.pkl"
    oa.write_bytes(b"fixed OA snapshot")
    preflight = {
        "mode": "rebuild",
        "passed": True,
        "checks": [
            {
                "name": "Ollama model",
                "status": "pass",
                "detail": "installed",
                "required": True,
                "metadata": {"name": "llama3:latest", "digest": "abc123"},
            }
        ],
    }

    output = write_run_provenance(
        split_dir=tmp_path / "run" / "splits",
        config_path=config,
        cfg={
            "paths": {"oa_file_list": "oa.csv"},
            "llm": {
                "provider": "ollama",
                "model": "llama3",
                "temperature": 0.0,
                "seed": 42,
            },
            "split": {"seed": 42},
        },
        preflight_report=preflight,
        mode="build",
        num_per_topic=750,
        tokenizer="meta-llama/Meta-Llama-3-8B-Instruct",
        token_batch_size=8,
        add_token_counts=True,
        build_release_artifacts=True,
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    rendered = output.read_text(encoding="utf-8")
    assert report["controls"]["llm_temperature"] == 0.0
    assert report["controls"]["llm_seed"] == 42
    assert report["controls"]["split_seed"] == 42
    assert report["ollama_model_runtime"]["digest"] == "abc123"
    assert report["inputs"]["oa_index"]["sha256"]
    assert report["package"]["package_code_sha256"]
    assert "must-not-appear" not in rendered
    assert (
        tmp_path / "run" / "splits" / "config_snapshot.yaml"
    ).read_bytes() == config.read_bytes()
    assert (tmp_path / "run" / "splits" / "preflight_report.json").is_file()


def test_ollama_preflight_exposes_model_digest(monkeypatch):
    from meta_screening import preflight

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "models": [
                    {
                        "name": "llama3:latest",
                        "model": "llama3:latest",
                        "digest": "365c0bd3c000",
                        "size": 4661224676,
                    }
                ]
            }

    monkeypatch.setattr(preflight.requests, "get", lambda *args, **kwargs: Response())
    checks = preflight.check_ollama("llama3")
    model_check = next(check for check in checks if check.name == "Ollama model")
    assert model_check.metadata["digest"] == "365c0bd3c000"
    assert "365c0bd3c000" in model_check.detail
