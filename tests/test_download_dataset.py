import json
from types import SimpleNamespace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from meta_screening import download_dataset as download


def model_file(path, label='1'):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({'meta_id': ['1'], 'pmid': ['123'], 'label': [label],
                           'title': ['Paper'], 'research_question': ['Question'],
                           'full_text': ['Complete text.']}), path)


def args(tmp_path, **overrides):
    values = dict(local_dir=tmp_path, all_splits=False, revision='main', verify_only=False,
                  repo_id=download.LEGACY_REPO, cohort=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def test_download_pins_revision_and_verifies_file(tmp_path, monkeypatch):
    monkeypatch.setattr(download, 'load_local_env', lambda: None)
    monkeypatch.setattr(download, '_token', lambda repo: 'secret-token')
    requests = []
    class Api:
        def dataset_info(self, repo, revision, token):
            assert token == 'secret-token'
            return SimpleNamespace(sha='pinned-commit')
    def fetch(repo, filename, **kwargs):
        requests.append((repo, filename, kwargs['revision']))
        path = Path(kwargs['local_dir']) / filename
        model_file(path)
        return str(path)
    monkeypatch.setattr(download, 'HfApi', Api)
    monkeypatch.setattr(download, 'hf_hub_download', fetch)
    assert download.run(args(tmp_path, all_splits=True)) == 0
    assert len(requests) == 3
    assert all(item[2] == 'pinned-commit' for item in requests)
    report = json.loads((tmp_path / 'download_report.json').read_text())
    assert report['total_rows'] == 3
    assert report['release_schema_matches'] is False
    assert 'secret-token' not in json.dumps(report)


def test_verify_only_is_offline_and_checks_existing_split(tmp_path, monkeypatch):
    monkeypatch.setattr(download, 'load_local_env', lambda: None)
    model_file(tmp_path / 'validation_clean.parquet')
    monkeypatch.setattr(download, '_token', lambda: pytest.fail('offline verification must not request auth'))
    assert download.run(args(tmp_path, verify_only=True)) == 0
    assert not (tmp_path / 'train_clean.parquet').exists()


def test_bad_labels_and_corrupt_files_are_rejected(tmp_path):
    path = tmp_path / 'bad.parquet'
    model_file(path, 'not-a-label')
    with pytest.raises(ValueError, match='invalid labels'):
        download.verify_file(path)
    path.write_text('not parquet')
    with pytest.raises(Exception):
        download.verify_file(path)


def test_token_prompt_saves_only_hf_token_and_preserves_existing_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.env').write_text('NCBI_EMAIL=user@example.com\n')
    monkeypatch.setattr(download, '_resolve_hf_token', lambda: '')
    monkeypatch.setattr(download.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(download, 'getpass', lambda prompt: 'hf-test-read-token')
    monkeypatch.delenv('HF_TOKEN', raising=False)
    assert download._token() == 'hf-test-read-token'
    assert 'NCBI_EMAIL=user@example.com' in (tmp_path / '.env').read_text()
    assert 'HF_TOKEN=hf-test-read-token' in (tmp_path / '.env').read_text()


def test_noninteractive_missing_token_has_clear_error(monkeypatch):
    monkeypatch.setattr(download, '_resolve_hf_token', lambda: '')
    monkeypatch.setattr(download.sys.stdin, 'isatty', lambda: False)
    with pytest.raises(ValueError, match='hf auth login'):
        download._token()


def test_network_error_does_not_expose_secrets(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download, 'load_local_env', lambda: None)
    monkeypatch.setattr(download, '_token', lambda repo: 'private-token')
    class Api:
        def dataset_info(self, *args, **kwargs):
            raise RuntimeError('private-token')
    monkeypatch.setattr(download, 'HfApi', Api)
    assert download.run(args(tmp_path)) == 1
    assert 'private-token' not in capsys.readouterr().err


def test_validate_alternate_dataset_uses_its_own_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(download, "load_local_env", lambda: None)
    local = tmp_path / "data/hf/team/qwen-demo"
    model_file(local / "validation_clean.parquet")
    assert download.main(["--repo-id", "team/qwen-demo", "--verify-only"]) == 0
    report = json.loads((local / "download_report.json").read_text())
    assert report["repo_id"] == "team/qwen-demo"


def test_verify_only_rejects_cached_revision_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "load_local_env", lambda: None)
    path = tmp_path / "validation_clean.parquet"
    model_file(path)
    metadata = tmp_path / ".cache/huggingface/download/validation_clean.parquet.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("actual-revision\netag\n")
    assert download.main(["--repo-id", download.LEGACY_REPO, "--local-dir", str(tmp_path),
                          "--revision", "other-revision", "--verify-only"]) == 1


@pytest.mark.parametrize(("options", "cohort", "local_repo"), [
    ([], "nemotron", download.HF_REPO),
    (["--cohort", "qwen"], "qwen", download.HF_REPO),
    (["--repo-id", download.FORMER_PUBLIC_REPO], "nemotron", download.FORMER_PUBLIC_REPO),
])
def test_public_download_uses_selected_cohort_without_token(tmp_path, monkeypatch, options, cohort, local_repo):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(download, "load_local_env", lambda: None)
    monkeypatch.setattr(download, "_token", lambda repo: pytest.fail("public download must not request auth"))
    names = []

    class Api:
        def dataset_info(self, repo, revision, token):
            assert (repo, revision, token) == (download.HF_REPO, "main", False)
            return SimpleNamespace(sha="pinned-commit")

    def fetch(repo, filename, **kwargs):
        assert repo == download.HF_REPO
        assert kwargs["token"] is False
        assert kwargs["revision"] == "pinned-commit"
        names.append(filename)
        path = Path(kwargs["local_dir"]) / filename
        model_file(path)
        return str(path)

    monkeypatch.setattr(download, "HfApi", Api)
    monkeypatch.setattr(download, "hf_hub_download", fetch)
    assert download.main([*options, "--all-splits"]) == 0
    assert names == [f"{cohort}/{name}" for name in download.MODEL_FILES]
    report_path = tmp_path / "data/hf" / local_repo / cohort / "download_report.json"
    report = json.loads(report_path.read_text())
    assert report["cohort"] == cohort
    assert report["repo_id"] == download.HF_REPO


def test_public_offline_verification_checks_nested_download_metadata(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download, "load_local_env", lambda: None)
    model_file(tmp_path / "nemotron/validation_clean.parquet")
    cached = tmp_path / ".cache/huggingface/download/nemotron/validation_clean.parquet.metadata"
    cached.parent.mkdir(parents=True)
    cached.write_text("pinned-commit\n" + "0" * 64 + "\n")
    assert download.main(["--local-dir", str(tmp_path), "--verify-only"]) == 1
    assert "SHA-256 does not match" in capsys.readouterr().err
