import json
from pathlib import Path

import yaml

from meta_screening import cli
from meta_screening.build_identity import checkpoint_identity


def test_generate_uses_ablation_search_cap_and_pins_installed_model(tmp_path, monkeypatch):
    root = tmp_path / "qwen"
    monkeypatch.setattr(cli, "ensure_ncbi_credentials", lambda: None)
    monkeypatch.setattr(cli, "_build_preflight", lambda *_: {"passed": True, "checks": [{
        "name": "Ollama model", "metadata": {"digest": "1" * 64},
    }]})
    monkeypatch.setattr("meta_screening.preflight.probe_generation_model", lambda _: None)
    monkeypatch.setattr(cli, "_run_build_pipeline", lambda *args, **kwargs: 0)
    assert cli.main(["generate", "qwen2.5:14b", "--output-dir", str(root)]) == 0

    cfg = yaml.safe_load((root / "generation.yaml").read_text())
    assert cfg["dataset"]["validation_profile"] == "research"
    assert cfg["retrieval"]["num_meta_analyses_per_topic"] == 1500
    assert cfg["llm"]["expected_digest"] == "1" * 64


def test_generate_and_resume_with_a_new_ollama_model(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ensure_ncbi_credentials", lambda: None)
    template = Path(__file__).resolve().parents[1] / "configs/cardiology_three_topic.yaml"
    source = yaml.safe_load(template.read_text())
    oa = tmp_path / "oa.csv"
    oa.write_text("placeholder\n")
    source["paths"]["oa_file_list"] = str(oa)
    config = tmp_path / "template.yaml"
    config.write_text(yaml.safe_dump(source))
    original = config.read_bytes()
    digest = "1" * 64
    preflight = {"mode": "rebuild", "passed": True, "checks": [{
        "name": "Ollama model", "status": "pass", "detail": "Installed", "metadata": {"digest": digest},
    }]}
    monkeypatch.setattr(cli, "run_rebuild_checks", lambda *a, **kw: preflight)
    probes = []
    monkeypatch.setattr("meta_screening.preflight.probe_generation_model", probes.append)
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda module, argv: calls.append((module, argv)) or 0)
    root = tmp_path / "new-model"

    assert cli.main([
        "generate", "new-model:120b", "--think", "off", "--config", str(config),
        "--output-dir", str(root), "--num-per-topic", "1500",
    ]) == 0

    resolved = yaml.safe_load((root / "generation.yaml").read_text())
    assert config.read_bytes() == original
    assert resolved["topics"] == source["topics"]
    assert resolved["llm"] == {
        "provider": "ollama", "model": "new-model:120b", "temperature": 0.0,
        "seed": 42, "expected_digest": digest, "think": False,
    }
    assert len(probes) == 1
    build_module, build_argv = calls[0]
    assert build_module == "meta_screening.dataset_builder"
    assert str(root / "generation.yaml") in build_argv
    assert "--overwrite" in build_argv
    assert any(module == "meta_screening.release_artifacts" for module, _ in calls)
    assert all(module != "meta_screening.release_check" for module, _ in calls)

    checkpoint = root / "splits/checkpoint"
    checkpoint.mkdir()
    generation = {
        "provider": "ollama", "model": "new-model:120b", "temperature": 0.0,
        "seed": 42, "think": False, "model_digest": digest,
    }
    (checkpoint / "run_config.json").write_text(json.dumps(checkpoint_identity(resolved, 1500, generation)))
    calls.clear()

    assert cli.main(["generate", "--resume", "--output-dir", str(root)]) == 0
    assert "--overwrite" not in calls[0][1]
    assert calls[0][1][-2:] == ["--num-per-topic", "1500"]

    calls.clear()
    assert cli.main(["generate", "another:latest", "--output-dir", str(root)]) == 2
    assert cli.main(["generate", "--resume", "--output-dir", str(root), "--think", "on"]) == 2
    preflight["checks"][0]["metadata"]["digest"] = "2" * 64
    assert cli.main(["generate", "--resume", "--output-dir", str(root)]) == 2
    assert calls == []
