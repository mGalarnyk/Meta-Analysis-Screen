"""CLI and pip-install smoke tests."""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import string
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ENV = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}


def test_cli_version_flag():
    proc = subprocess.run(
        [sys.executable, "-m", "meta_screening.cli", "--version"],
        cwd=REPO_ROOT,
        env=SOURCE_ENV,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "meta-screening" in proc.stdout


def test_package_versions_stay_in_sync():
    from meta_screening import __version__

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(r'^version = "([^"]+)"$', pyproject, flags=re.MULTILINE)
    assert declared is not None
    assert declared.group(1) == __version__


def test_cli_info_subcommand():
    proc = subprocess.run(
        [sys.executable, "-m", "meta_screening.cli", "info"],
        cwd=REPO_ROOT,
        env=SOURCE_ENV,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "huggingface.co/datasets/roymgabriel/meta-analysis-screen-dataset" in proc.stdout
    assert "https://pypi.org/project/meta-analysis-screen/" in proc.stdout
    assert "*_clean.parquet" in proc.stdout
    assert "docs/INFERENCE.md" in proc.stdout
    assert "--skip-tokenizer" in proc.stdout
    assert "meta-screening download --cohort nemotron --all-splits" in proc.stdout
    assert "citation-conditioned relevance prioritization" in proc.stdout


def test_reference_labels_and_identifiers_never_enter_inference_prompt():
    script = REPO_ROOT / "scripts" / "screen_llama31_8b.py"
    spec = importlib.util.spec_from_file_location("screen_llama31_8b", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    prompt_fields = {
        field_name
        for _, field_name, _, _ in string.Formatter().parse(module.PROMPT_TEMPLATE)
        if field_name
    }
    assert prompt_fields == {
        "research_question", "target_meta_title", "candidate_label", "candidate_text"
    }

    prompt = module.PROMPT_TEMPLATE.format(
        research_question="RQ_SENTINEL",
        target_meta_title="TARGET_TITLE_SENTINEL",
        candidate_label="Candidate paper:",
        candidate_text="CANDIDATE_TEXT_SENTINEL",
    )
    assert "RQ_SENTINEL" in prompt
    assert "TARGET_TITLE_SENTINEL" in prompt
    assert "CANDIDATE_TEXT_SENTINEL" in prompt
    assert "high-recall" in prompt
    assert "final inclusion" not in prompt.lower()


def test_build_without_config_fails_with_helpful_message():
    proc = subprocess.run(
        [sys.executable, "-m", "meta_screening.cli", "build", "--config", "missing.yaml"],
        cwd=REPO_ROOT,
        env=SOURCE_ENV,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "config not found" in proc.stderr.lower() or "config not found" in proc.stdout.lower()


def test_audit_module_importable():
    mod = importlib.import_module("meta_screening.audit_splits")
    assert callable(mod.main)
    assert callable(importlib.import_module("meta_screening.truncation_audit").main)
    assert callable(importlib.import_module("meta_screening.release_check").main)
    assert callable(importlib.import_module("meta_screening.compare_runs").main)
    assert callable(importlib.import_module("meta_screening.io_utils").retry_transient_io)
    assert callable(importlib.import_module("meta_screening.pipeline_timing").PipelineTimer)


def test_excel_exports_module_importable():
    mod = importlib.import_module("meta_screening.excel_exports")
    assert callable(mod.main)
    assert callable(mod.rewrite_existing_csv_for_excel)

    release = importlib.import_module("meta_screening.release_artifacts")
    assert callable(release.csv_to_canonical_parquet)
    assert callable(release.parquet_to_excel_preview)


def test_flatten_wrapper_runs_from_uninstalled_source_checkout():
    proc = subprocess.run(
        [sys.executable, "scripts/flatten_csv_exports.py", "--help"],
        cwd=REPO_ROOT,
        env=SOURCE_ENV,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--manual-review-seed" in proc.stdout


def test_cli_defaults_use_three_topic_config():
    import ast

    source = (REPO_ROOT / "src/meta_screening/cli.py").read_text(encoding="utf-8")
    assert "cardiology_three_topic.yaml" in source
    assert "cardiology_two_topic.yaml" not in source


def test_build_finalizes_then_flattens_then_creates_previews(tmp_path, monkeypatch):
    from meta_screening import cli

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    config = tmp_path / "custom.yaml"
    raw_path = tmp_path / "custom_raw.csv"
    split_path = tmp_path / "custom_splits"
    config.write_text(
        "paths:\n"
        f"  raw_csv: {raw_path}\n"
        f"  split_dir: {split_path}\n",
        encoding="utf-8",
    )
    calls = []

    def fake_run_module(module, argv):
        calls.append((module, argv))
        return 0

    monkeypatch.setattr(cli, "run_module", fake_run_module)
    args = SimpleNamespace(
        config=str(config),
        num_per_topic=12,
        split_dir=None,
        output_dir=None,
        add_token_counts=True,
        tokenizer="test-tokenizer",
        token_batch_size=3,
        run_flatten=True,
        skip_preflight=True,
    )

    assert cli.cmd_build(args) == 0
    assert [module for module, _ in calls] == [
        "meta_screening.dataset_builder",
        "meta_screening.finalize_dataset",
        "meta_screening.release_artifacts",
        "meta_screening.release_artifacts",
        "meta_screening.audit_splits",
        "meta_screening.dataset_stats",
        "meta_screening.truncation_audit",
        "meta_screening.release_check",
    ]
    assert calls[0][1][calls[0][1].index("--output") + 1] == str(raw_path)
    assert calls[0][1][calls[0][1].index("--split-dir") + 1] == str(split_path)
    assert calls[1][1][calls[1][1].index("--batch-size") + 1] == "3"
    assert str(split_path / "train_clean.parquet") in calls[3][1]
    assert str(split_path / "test_clean.parquet") in calls[3][1]
    assert str(split_path / "manual_debug_100_rows.csv") in calls[3][1]
    assert calls[3][1][-2:] == ["--manual-review-seed", "42"]
    assert str(split_path / "audit_report.json") in calls[4][1]
    assert str(split_path / "dataset_stats.json") in calls[5][1]
    assert str(split_path / "truncation_report.json") in calls[6][1]
    assert "--require-release-artifacts" in calls[7][1]
    assert str(split_path / "dataset_ready_report.json") in calls[7][1]


def test_release_build_rejects_missing_token_finalization(tmp_path):
    from meta_screening import cli

    args = SimpleNamespace(
        config=str(tmp_path / "unused.yaml"),
        run_flatten=True,
        add_token_counts=False,
    )
    assert cli.cmd_build(args) == 2


def test_isolated_output_dir_routes_every_build_stage(tmp_path, monkeypatch):
    from meta_screening import cli

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    config = tmp_path / "custom.yaml"
    config.write_text(
        "paths:\n"
        "  raw_csv: data/do_not_touch.csv\n"
        "  split_dir: data/do_not_touch_splits\n"
        "split:\n"
        "  seed: 42\n",
        encoding="utf-8",
    )
    run_root = tmp_path / "new-run"
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda module, argv: calls.append((module, argv)) or 0)

    args = SimpleNamespace(
        config=str(config), num_per_topic=5, split_dir=None, output_dir=str(run_root),
        add_token_counts=False, tokenizer="unused", token_batch_size=1, run_flatten=False,
        skip_preflight=True,
    )
    assert cli.cmd_build(args) == 0
    build_argv = calls[0][1]
    assert build_argv[build_argv.index("--output") + 1] == str(run_root / "raw.csv")
    assert build_argv[build_argv.index("--split-dir") + 1] == str(run_root / "splits")
    assert "data/do_not_touch.csv" not in build_argv
    assert "data/do_not_touch_splits" not in build_argv


def test_isolated_output_dir_refuses_existing_run(tmp_path, monkeypatch):
    from meta_screening import cli

    config = tmp_path / "custom.yaml"
    config.write_text(
        "paths:\n  raw_csv: unused.csv\n  split_dir: unused-splits\n",
        encoding="utf-8",
    )
    run_root = tmp_path / "existing-run"
    (run_root / "splits").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda module, argv: calls.append((module, argv)) or 0)

    args = SimpleNamespace(
        config=str(config), num_per_topic=5, split_dir=None, output_dir=str(run_root),
        add_token_counts=False, tokenizer="unused", token_batch_size=1, run_flatten=False,
    )
    assert cli.cmd_build(args) == 2
    assert calls == []


def test_packaged_default_config_is_declared():
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"share/meta-analysis-screen/configs"' in pyproject
    assert '"configs/cardiology_three_topic.yaml"' in pyproject
    assert '"share/meta-analysis-screen" = [".env.example"]' in pyproject
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "cardiology_three_topic.yaml").read_text(encoding="utf-8")
    )
    assert config["dataset"]["task_definition"] == "citation_conditioned_relevance_prioritization"


def test_doctor_subcommand_exposes_download_and_rebuild_modes():
    proc = subprocess.run(
        [sys.executable, "-m", "meta_screening.cli", "doctor", "--help"],
        cwd=REPO_ROOT,
        env=SOURCE_ENV,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    for option in ["--download-only", "--skip-tokenizer", "--out"]:
        assert option in proc.stdout


def test_shell_pipeline_uses_the_shared_cli_gate():
    source = (REPO_ROOT / "scripts/build_dataset.sh").read_text()
    assert 'configs/cardiology_three_topic.yaml' in source
    assert '-m meta_screening.cli' in source
    assert '--add-token-counts' in source
    assert '--build-release-artifacts' in source
    assert '${TOKEN_BATCH_SIZE:-8}' in source
    assert 'python - ' not in source  # No duplicate embedded publication gate.


def test_legacy_sample_debug_keeps_seed_and_sampling_options():
    proc = subprocess.run(
        [sys.executable, "-m", "meta_screening.cli", "sample-debug", "--help"],
        cwd=REPO_ROOT,
        env=SOURCE_ENV,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    for option in ["--clean", "--rows-per-split", "--seed", "--out"]:
        assert option in proc.stdout


def test_manual_review_exposes_seed():
    proc = subprocess.run(
        [sys.executable, "-m", "meta_screening.cli", "manual-review", "--help"],
        cwd=REPO_ROOT,
        env=SOURCE_ENV,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--seed" in proc.stdout


def test_hugging_face_card_uses_canonical_release_files():
    from scripts.export_hf_release import render_card

    card = render_card({
        "generation_model": "qwen2.5:14b",
        "splits": {split: {"rows": 2, "label_counts": {"0": 1, "1": 1}}
                   for split in ("train", "validation", "test")},
    })
    frontmatter = yaml.safe_load(card.split("---", 2)[1])

    assert [item["path"] for item in frontmatter["configs"][0]["data_files"]] == [
        "train_clean.parquet",
        "validation_clean.parquet",
        "test_clean.parquet",
    ]
    assert frontmatter["license"] == "other"
    assert frontmatter["license_name"] == "article-level-licenses"
    assert "license_link" not in frontmatter
    assert "[LICENSE](LICENSE)" in card
    assert "| validation | 2 | 1 | 1 |" in card


def test_bundled_smoke_config_resolves_without_checkout(tmp_path, monkeypatch):
    from meta_screening import cli
    installed = tmp_path / 'share/configs/cardiology_three_topic.yaml'
    installed.parent.mkdir(parents=True)
    smoke = installed.with_name('cardiology_smoke.yaml')
    smoke.write_text('dataset:\n  validation_profile: smoke\n')
    monkeypatch.setattr(cli, 'INSTALLED_DEFAULT_CONFIG', installed)
    monkeypatch.chdir(tmp_path)
    assert cli.resolve_config_path('bundled:smoke') == smoke


def test_unknown_bundled_config_has_actionable_error():
    import pytest
    from meta_screening import cli
    with pytest.raises(SystemExit, match='bundled:smoke'):
        cli.resolve_config_path('bundled:unknown')


def test_full_config_and_cli_candidate_defaults_agree():
    cfg = yaml.safe_load((REPO_ROOT / 'configs/cardiology_three_topic.yaml').read_text())
    assert cfg['retrieval']['num_meta_analyses_per_topic'] == 750
    assert {k: cfg['llm'][k] for k in ('provider','model','temperature','seed')} == {'provider': 'ollama', 'model': 'qwen2.5:14b', 'temperature': 0.0, 'seed': 42}


def test_download_wrapper_uses_installed_module():
    source = (REPO_ROOT / 'scripts/fetch_benchmark.py').read_text()
    assert 'from meta_screening.download_dataset import main' in source
    assert 'main(default_repo=LEGACY_REPO)' in source


@pytest.mark.parametrize("command, flag", [
    ("clean-sections", "--run"), ("screen", "--split-file"), ("screen-metrics", "--out-json"),
])
def test_inference_tool_commands_are_available_from_package(command, flag, capsys):
    from meta_screening.cli import main

    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    assert flag in capsys.readouterr().out


def test_curation_cli_resolves_workflow_outside_checkout(tmp_path):
    command = [sys.executable, "-m", "meta_screening.cli", "curate-release"]
    help_result = subprocess.run([*command, "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert help_result.returncode == 0, help_result.stderr
    assert "--section-cleaned" in help_result.stdout
    result = subprocess.run(
        [*command, "--run", "not-a-run", "--output-dir", "new-release"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "Expected a completed standalone build or paired Nemotron and Qwen run" in result.stderr
    assert not (tmp_path / "new-release").exists()
