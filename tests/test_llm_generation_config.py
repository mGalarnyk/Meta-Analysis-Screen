"""Regression coverage for configured Ollama decoding controls."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from meta_screening import dataset_builder
from meta_screening import retrieval_core as core


def _config(*, temperature=0.0, seed=42, provider="ollama"):
    return {
        "entrez": {},
        "llm": {
            "provider": provider,
            "model": "llama3:test",
            "temperature": temperature,
            "seed": seed,
        },
        "retrieval": {},
    }


def test_call_llama3_sends_temperature_and_seed_to_ollama():
    response = {"message": {"content": " generated query "}}
    with patch.object(core.ollama, "chat", return_value=response) as chat:
        result = core.call_llama3(
            "prompt",
            model="llama3:test",
            temperature=0.0,
            seed=42,
        )

    assert result == "generated query"
    chat.assert_called_once_with(
        model="llama3:test",
        messages=[{"role": "user", "content": "prompt"}],
        options={"temperature": 0.0, "seed": 42},
    )


def test_builder_forwards_and_reports_configured_decoding(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    monkeypatch.setattr(core, "OLLAMA_MODEL", core.OLLAMA_MODEL)
    monkeypatch.setattr(core, "OLLAMA_TEMPERATURE", core.OLLAMA_TEMPERATURE)
    monkeypatch.setattr(core, "OLLAMA_SEED", core.OLLAMA_SEED)
    configured = _config(temperature=0.0, seed=31415)

    response = {"message": {"content": "ok"}}
    with patch.object(core.ollama, "chat", return_value=response) as chat:
        settings = dataset_builder._apply_config_to_core(configured)
        assert core.call_llama3("prompt") == "ok"

    assert settings == {
        "provider": "ollama",
        "model": "llama3:test",
        "temperature": 0.0,
        "seed": 31415,
    }
    chat.assert_called_once_with(
        model="llama3:test",
        messages=[{"role": "user", "content": "prompt"}],
        options={"temperature": 0.0, "seed": 31415},
    )


def test_builder_rejects_invalid_generation_settings(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    with pytest.raises(ValueError, match="non-negative"):
        dataset_builder._apply_config_to_core(_config(temperature=-0.1))
    with pytest.raises(ValueError, match="Unsupported"):
        dataset_builder._apply_config_to_core(_config(provider="unknown"))


def test_explicit_thinking_control_is_forwarded_and_recorded(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    monkeypatch.setattr(core, "OLLAMA_THINK", None, raising=False)
    configured = _config()
    configured["llm"]["think"] = False
    response = {"message": {"content": "ok"}}
    with patch.object(core.ollama, "chat", return_value=response) as chat:
        settings = dataset_builder._apply_config_to_core(configured)
        assert core.call_llama3("prompt") == "ok"
    assert settings["think"] is False
    assert chat.call_args.kwargs["think"] is False
