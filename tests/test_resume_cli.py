"""TDD for the `meta-screening resume` command: users need an explicit way
to continue an interrupted build without repo-internals knowledge."""
from __future__ import annotations

from types import SimpleNamespace

import pytest


def _write_config(tmp_path, split_dir):
    config = tmp_path / "config.yaml"
    config.write_text(
        "paths:\n"
        f"  raw_csv: {tmp_path / 'raw.csv'}\n"
        f"  split_dir: {split_dir}\n"
        "split:\n"
        "  seed: 42\n",
        encoding="utf-8",
    )
    config.write_text(config.read_text() + "topics: []\n")
    return config


def _save_identity(config, checkpoint, count):
    import json, yaml
    from meta_screening.build_identity import checkpoint_identity
    cfg = yaml.safe_load(config.read_text())
    identity = checkpoint_identity(cfg, count, {"provider":"ollama","model":"llama3","temperature":0.0,"seed":42})
    checkpoint.with_name("run_config.json").write_text(json.dumps(identity))


def test_resume_refuses_when_no_checkpoint_exists(tmp_path, monkeypatch):
    from meta_screening import cli

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    split_dir = tmp_path / "splits"
    config = _write_config(tmp_path, split_dir)

    calls = []
    monkeypatch.setattr(cli, "run_module", lambda module, argv: calls.append((module, argv)) or 0)

    args = SimpleNamespace(
        config=str(config), num_per_topic=10, split_dir=None,
        add_token_counts=False, tokenizer="test-tokenizer", run_flatten=False,
        skip_preflight=True,
    )
    rc = cli.cmd_resume(args)
    assert rc == 2
    assert calls == []  # never attempted to run anything


def test_resume_proceeds_when_checkpoint_exists(tmp_path, monkeypatch):
    from meta_screening import cli

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    split_dir = tmp_path / "splits"
    config = _write_config(tmp_path, split_dir)

    checkpoint = split_dir / "checkpoint" / "progress.jsonl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text('{"target_pmid": "1", "status": "committed", "meta_id": 1}\n', encoding="utf-8")

    calls = []
    monkeypatch.setattr(cli, "run_module", lambda module, argv: calls.append((module, argv)) or 0)

    args = SimpleNamespace(
        config=str(config), num_per_topic=10, split_dir=None,
        add_token_counts=False, tokenizer="test-tokenizer", run_flatten=False,
        skip_preflight=True,
    )
    _save_identity(config, checkpoint, 10)
    rc = cli.cmd_resume(args)
    assert rc == 0
    assert calls[0][0] == "meta_screening.dataset_builder"
    assert "--overwrite" not in calls[0][1]  # resume must never wipe checkpoint state


def test_resume_skips_completed_builder_and_completed_finalizations(tmp_path, monkeypatch):
    from meta_screening import cli

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    run_root = tmp_path / "run"
    split_dir = run_root / "splits"
    config = _write_config(tmp_path, split_dir)
    checkpoint = split_dir / "checkpoint" / "progress.jsonl"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        '{"target_pmid": "1", "status": "committed", "meta_id": 1}\n',
        encoding="utf-8",
    )
    (split_dir / "build_report.json").write_text("{}", encoding="utf-8")
    (run_root / "raw.csv").write_text("a\n1\n", encoding="utf-8")

    calls = []
    monkeypatch.setattr(cli, "run_module", lambda module, argv: calls.append((module, argv)) or 0)
    args = SimpleNamespace(
        config=str(config), num_per_topic=10, split_dir=None,
        output_dir=str(run_root), add_token_counts=True,
        tokenizer="test-tokenizer", token_batch_size=3, run_flatten=True,
        skip_preflight=True,
    )

    _save_identity(config, checkpoint, 10)
    assert cli.cmd_resume(args) == 0
    assert all(module != "meta_screening.dataset_builder" for module, _ in calls)
    assert calls[0][0] == "meta_screening.finalize_dataset"
    assert "--skip-complete" in calls[0][1]


def test_resume_missing_config_fails_helpfully(tmp_path, monkeypatch):
    from meta_screening import cli

    args = SimpleNamespace(
        config=str(tmp_path / "missing.yaml"), num_per_topic=10, split_dir=None,
        add_token_counts=False, tokenizer="test-tokenizer", run_flatten=False,
    )
    rc = cli.cmd_resume(args)
    assert rc == 2


def test_resume_subcommand_registered_in_parser():
    import subprocess, sys
    proc = subprocess.run(
        [sys.executable, "-m", "meta_screening.cli", "resume", "--help"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--config" in proc.stdout


def test_smoke_resume_runs_integrity_checks_without_claiming_release(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    import json
    from meta_screening import cli
    run = tmp_path / "run"
    splits = run / "splits"
    config = _write_config(tmp_path, splits)
    config.write_text(config.read_text() + "dataset:\n  validation_profile: smoke\n")
    checkpoint = splits / 'checkpoint/progress.jsonl'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text('{}\n')
    (splits / 'build_report.json').write_text('{}')
    (run / 'raw.csv').write_text('a\n1\n')
    calls = []
    def run_module(module, argv):
        calls.append((module, argv))
        if module == 'meta_screening.audit_splits':
            (splits / 'audit_report.json').write_text(json.dumps({'passed': True, 'summaries': {'train': {'rows': 2}}}))
        return 0
    monkeypatch.setattr(cli, 'run_module', run_module)
    args = SimpleNamespace(config=str(config), num_per_topic=3, split_dir=None,
        output_dir=str(run), add_token_counts=True, tokenizer='test-tokenizer',
        token_batch_size=1, run_flatten=False, skip_preflight=True)
    _save_identity(config, checkpoint, 3)
    assert cli.cmd_resume(args) == 0
    assert all(module != 'meta_screening.dataset_builder' for module, _ in calls)
    assert all(module != 'meta_screening.release_check' for module, _ in calls)
    audit_argv = next(argv for module, argv in calls if module == 'meta_screening.audit_splits')
    assert '--smoke' in audit_argv
    assert any(module == 'meta_screening.truncation_audit' for module, _ in calls)
    report = json.loads((splits / 'smoke_ready_report.json').read_text())
    assert report['passed'] and report['release_eligible'] is False
    assert not (splits / 'dataset_ready_report.json').exists()


def test_smoke_profile_refuses_release_artifact_build(tmp_path):
    from meta_screening import cli
    config = _write_config(tmp_path, tmp_path / 'splits')
    args = SimpleNamespace(run_flatten=True)
    assert cli._run_build_pipeline(args, config, {'dataset': {'validation_profile': 'smoke'}}, False) == 2


def test_completed_legacy_run_without_identity_is_preserved(tmp_path, monkeypatch):
    from meta_screening import cli
    monkeypatch.setenv('NCBI_EMAIL','test@example.com')
    run = tmp_path/'run'
    splits = run/'splits'
    config = _write_config(tmp_path, splits)
    checkpoint = splits/'checkpoint/progress.jsonl'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text('{}\n')
    (splits/'build_report.json').write_text('{}')
    raw = run/'raw.csv'
    raw.write_text('original historical bytes\n')
    calls = []
    monkeypatch.setattr(cli, 'run_module', lambda *args:calls.append(args) or 0)
    args = SimpleNamespace(config=str(config), num_per_topic=3, split_dir=None,
        output_dir=str(run), add_token_counts=True, tokenizer='fixture',
        token_batch_size=1, run_flatten=False, skip_preflight=True)
    assert cli.cmd_resume(args) == 2
    assert raw.read_text() == 'original historical bytes\n'
    assert calls == []
    assert not (splits/'run_provenance.json').exists()


def test_demo_runs_scientific_audits_without_publication_license_gate(tmp_path, monkeypatch):
    from meta_screening import cli
    config = _write_config(tmp_path, tmp_path / "run/splits")
    config.write_text(config.read_text() + "dataset:\n  validation_profile: demo\n")
    called = []
    monkeypatch.setattr(cli, "run_module", lambda module, argv: called.append((module, argv)) or 0)
    monkeypatch.setattr(cli, "write_run_provenance", lambda **kw: tmp_path / "provenance.json")
    import yaml
    cfg = yaml.safe_load(config.read_text())
    args = SimpleNamespace(num_per_topic=1500, output_dir=str(tmp_path/"run"), split_dir=None,
        add_token_counts=True, tokenizer="test-tokenizer", token_batch_size=8,
        run_flatten=False, preflight_report={})
    assert cli._run_build_pipeline(args, config, cfg, overwrite=True) == 0
    assert {"meta_screening.audit_splits", "meta_screening.truncation_audit"} <= {m for m, _ in called}
    assert "meta_screening.release_check" not in {m for m, _ in called}
