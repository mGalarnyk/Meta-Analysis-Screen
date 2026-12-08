"""Download published model inputs independently of local rebuild outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from getpass import getpass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from huggingface_hub.utils import validate_repo_id

from .env_file import load_local_env, write_env_values
from .excel_exports import RELEASE_COLUMNS
from .preflight import HF_DATASET_REPO, _resolve_hf_token

HF_REPO = HF_DATASET_REPO
FORMER_PUBLIC_REPO = "roymgabriel/meta-screening-benchmark"
LEGACY_REPO = "pranesh-sk/meta-screening-benchmark"
LEGACY_DIR = Path("data/hf/meta-screening-benchmark")
COHORTS = ("nemotron", "qwen")
MODEL_FILES = ("validation_clean.parquet", "train_clean.parquet", "test_clean.parquet")


def _token(repo=LEGACY_REPO) -> str:
    token = _resolve_hf_token()
    if token:
        return token
    if not sys.stdin.isatty():
        raise ValueError("Hugging Face read token missing. Run hf auth login or set HF_TOKEN; accept the dataset terms first.")
    print(f"Accept dataset terms at https://huggingface.co/datasets/{repo}")
    print("Create a read token at https://huggingface.co/settings/tokens")
    token = getpass("HF_TOKEN (hidden; saved to .env): ").strip()
    if not token or any(c in token for c in '\r\n'):
        raise ValueError("A nonempty single-line read token is required")
    write_env_values({"HF_TOKEN": token})
    os.environ["HF_TOKEN"] = token
    return token


def verify_file(path: Path, *, cache_metadata: Path | None = None) -> dict:
    parquet = pq.ParquetFile(path)
    columns = parquet.schema_arrow.names
    required = {"meta_id", "pmid", "label", "title", "research_question", "full_text"}
    missing = sorted(required - set(columns))
    if missing or not parquet.metadata.num_rows:
        raise ValueError(f"{path.name}: empty model file or missing core columns: {missing}")
    labels = set()
    for batch in parquet.iter_batches(batch_size=4096, columns=['label']):
        labels.update(str(value) for value in batch.column(0).to_pylist())
    if not labels.issubset({'0', '1'}):
        raise ValueError(f"{path.name}: invalid labels; expected only 0 and 1")
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    sha = digest.hexdigest()
    cached = cache_metadata or (path.parent / '.cache/huggingface/download' / (path.name + '.metadata'))
    cached_revision = None
    if cached.exists():
        lines = cached.read_text().splitlines()
        if len(lines) >= 2:
            cached_revision, etag = lines[:2]
            if len(etag) == 64 and etag != sha:
                raise ValueError(f"{path.name}: SHA-256 does not match its Hugging Face download metadata")
    return {"path": str(path.resolve()), "rows": parquet.metadata.num_rows,
            "columns": len(columns), "sha256": sha, "cached_revision": cached_revision,
            "release_schema_matches": columns == list(RELEASE_COLUMNS),
            "missing_release_columns": sorted(set(RELEASE_COLUMNS) - set(columns)),
            "unexpected_release_columns": sorted(set(columns) - set(RELEASE_COLUMNS)),
            "schema_matches_model_input_contract": columns == list(RELEASE_COLUMNS)}


def run(args: argparse.Namespace) -> int:
    load_local_env()
    requested_repo = args.repo_id
    repo = HF_REPO if requested_repo == FORMER_PUBLIC_REPO else requested_repo
    files = MODEL_FILES if args.all_splits else MODEL_FILES[:1]
    revision = args.revision
    try:
        validate_repo_id(repo)
        if repo.count("/") != 1:
            raise ValueError("Dataset repo ID must be namespace/name")
        cohort = args.cohort or ("nemotron" if repo == HF_REPO else None)
        default_dir = LEGACY_DIR if repo == LEGACY_REPO else Path("data/hf") / requested_repo
        directory = Path(args.local_dir or default_dir).expanduser().resolve()
        model_directory = directory / cohort if cohort else directory
        if not args.verify_only:
            token = False if repo == HF_REPO else _token(repo)
            # Pin all files to one immutable commit, even if main changes mid-download.
            revision = HfApi().dataset_info(repo, revision=revision, token=token).sha
            if not revision:
                raise ValueError("Hugging Face did not return a dataset revision")
        entries = []
        for name in files:
            relative = f"{cohort}/{name}" if cohort else name
            if args.verify_only:
                path = directory / relative
            else:
                path = Path(hf_hub_download(repo, relative, repo_type='dataset', revision=revision,
                                           local_dir=str(directory), token=token))
            cached = directory / '.cache/huggingface/download' / f"{relative}.metadata"
            entry = verify_file(path, cache_metadata=cached)
            entries.append(entry)
            print(f"[hf] {relative}: {entry['rows']:,} rows, {entry['columns']} columns")
        report = {"repo_id": repo, "cohort": cohort, "requested_revision": args.revision,
                  "resolved_revision": revision if not args.verify_only else None,
                  "verification_only": args.verify_only, "files": entries,
                  "total_rows": sum(e['rows'] for e in entries),
                  "release_schema_matches": all(e['release_schema_matches'] for e in entries)}
        revisions = {e['cached_revision'] for e in entries if e['cached_revision']}
        report['consistent_cached_revision'] = len(revisions) <= 1
        if args.verify_only and len(revisions) == 1:
            report['resolved_revision'] = next(iter(revisions))
        if len(revisions) > 1:
            raise ValueError("Files came from different cached revisions; download them together before use")
        if revisions and revision != "main" and revisions != {revision}:
            raise ValueError("Cached files do not match the requested commit. Offline verification requires a commit SHA.")
        report_path = model_directory / 'download_report.json'
        report_path.write_text(json.dumps(report, indent=2) + '\n')
        if not report['release_schema_matches']:
            print("[WARN] These model files are readable, but do not match the 74-column release schema. "
                  "Treat them as a different dataset snapshot; review download_report.json.")
        print(f"[hf] Verified model inputs in {model_directory}\n[hf] Report: {report_path}")
        return 0
    except GatedRepoError:
        print(f"[error] Dataset access denied. Accept terms at https://huggingface.co/datasets/{repo} "
              "with the account that owns your read token, then retry.", file=sys.stderr)
    except HfHubHTTPError as exc:
        response = getattr(exc, 'response', None)
        status = getattr(response, 'status_code', 'unknown')
        print(f"[error] Hugging Face returned HTTP {status}. Check dataset access, token, revision, and filename; then retry.", file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\n[hf] Interrupted. Rerun download to reuse completed transfers.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[error] Dataset download/verification failed ({type(exc).__name__}). Check connectivity and retry.", file=sys.stderr)
    return 1


def add_arguments(parser):
    parser.add_argument('--repo-id', default=HF_REPO, help='Hugging Face dataset namespace/name.')
    parser.add_argument('--cohort', choices=COHORTS, help='Cohort subfolder. Defaults to nemotron for the published dataset.')
    parser.add_argument('--local-dir', type=Path, help='Override the dataset directory. The cohort subfolder is kept.')
    parser.add_argument('--all-splits', action='store_true', help='Download/verify train, validation, and test; default is validation only.')
    parser.add_argument('--revision', default='main', help='Dataset commit or branch; downloads are pinned to its resolved commit.')
    parser.add_argument('--verify-only', action='store_true', help='Verify existing local files without network access.')


def main(argv=None, *, default_repo=HF_REPO):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.set_defaults(repo_id=default_repo)
    return run(parser.parse_args(argv))
