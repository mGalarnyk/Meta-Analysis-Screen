"""Machine-readable, non-secret provenance for reproducible package builds."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from meta_screening import DISTRIBUTION_NAME, __version__
from meta_screening.io_utils import retry_transient_io


DEPENDENCIES = (
    "pandas",
    "pyarrow",
    "transformers",
    "tokenizers",
    "ollama",
    "biopython",
    "PyYAML",
    "requests",
)


def _sha256_file_once(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    return retry_transient_io(
        lambda: _sha256_file_once(path),
        description=f"hash {path}",
    )


def _package_code_sha256() -> tuple[Path, str]:
    package_dir = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package_dir.rglob("*.py")):
        relative = path.relative_to(package_dir).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return package_dir, digest.hexdigest()


def _dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _effective_oa_source(cfg: dict[str, Any]) -> Path | None:
    from .oa_paths import oa_paths
    csv_path, pickle_path = oa_paths(cfg)
    source = pickle_path if pickle_path.is_file() else csv_path
    return source.resolve() if source.is_file() else None



def _ollama_metadata(preflight_report: dict[str, Any]) -> dict[str, Any] | None:
    for check in preflight_report.get("checks", []):
        if check.get("name") == "Ollama model" and isinstance(check.get("metadata"), dict):
            return check["metadata"]
    return None


def _tokenizer_metadata(preflight_report: dict[str, Any]) -> dict[str, Any] | None:
    for check in preflight_report.get("checks", []):
        if (
            check.get("name") == "Hugging Face tokenizer"
            and isinstance(check.get("metadata"), dict)
        ):
            return check["metadata"]
    return None


def _execution_environment():
    import subprocess

    def read_command(argv):
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=5)
            return result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    service = os.environ.get("META_SCREENING_OLLAMA_SERVICE", "ollama.service")
    if "META_SCREENING_OLLAMA_SERVICE" not in os.environ:
        standard = read_command(["systemctl", "show", service, "--property=LoadState", "--value"])
        if standard != "loaded" and read_command(["systemctl", "show", "snap.ollama.listener.service", "--property=LoadState", "--value"]) == "loaded":
            service = "snap.ollama.listener.service"
    environment = read_command(["systemctl", "show", service, "--property=Environment", "--value"])
    allowed = {"OLLAMA_NUM_PARALLEL", "OLLAMA_KEEP_ALIVE", "OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_CONTEXT_LENGTH"}
    settings = {}
    for assignment in shlex.split(environment or ""):
        key, separator, value = assignment.partition("=")
        if separator and key in allowed:
            settings[key] = value
    return {
        "gpu": read_command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "ollama_version": read_command(["ollama", "--version"]),
        "ollama_systemd_service": service,
        "observed_systemd_environment": settings or None,
        "note": "Missing fields mean unavailable; manual server settings are not inferred from client shell variables.",
    }


def write_run_provenance(
    *,
    split_dir: Path,
    config_path: Path,
    cfg: dict[str, Any],
    preflight_report: dict[str, Any],
    mode: str,
    num_per_topic: int,
    tokenizer: str,
    token_batch_size: int,
    add_token_counts: bool,
    build_release_artifacts: bool,
    export_model_inputs: bool = False,
) -> Path:
    """Write exact build inputs before dataset work starts; never record secrets."""
    split_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_path.resolve()
    config_bytes = config_path.read_bytes()
    snapshot_path = split_dir / "config_snapshot.yaml"
    snapshot_path.write_bytes(config_bytes)

    preflight_path = split_dir / "preflight_report.json"
    preflight_path.write_text(
        json.dumps(preflight_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    package_dir, code_sha256 = _package_code_sha256()
    oa_source = _effective_oa_source(cfg)
    llm = cfg.get("llm", {})
    split = cfg.get("split", {})
    portable_argv = [
        "meta-screening",
        *(["generate", str(llm["model"])] if export_model_inputs else ["build"]),
        "--config=<config_snapshot.yaml>",
        "--output-dir=<new-empty-directory>",
        f"--num-per-topic={int(num_per_topic)}",
    ]
    if export_model_inputs:
        portable_argv.append(f"--workers={cfg.get('execution', {}).get('verification_workers', 1)}")
    elif add_token_counts:
        portable_argv.extend(
            ["--add-token-counts", f"--token-batch-size={int(token_batch_size)}"]
        )
    if build_release_artifacts:
        portable_argv.append("--build-release-artifacts")

    from .config_inputs import manifest_bytes
    manifest_inputs = []
    for index, value in enumerate(cfg.get("generation_quality", {}).get("development_manifests", [])):
        content = manifest_bytes(str(value))
        saved = split_dir / "inputs" / f"exclusions-{index}.json"
        saved.parent.mkdir(exist_ok=True)
        saved.write_bytes(content)
        manifest_inputs.append({"identifier": str(value), "sha256": hashlib.sha256(content).hexdigest(),
                                "snapshot_path": str(saved.resolve())})

    report = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "capture_mode": mode,
        "command": {
            "argv": list(sys.argv),
            "shell_equivalent": shlex.join(sys.argv),
            "portable_argv": portable_argv,
            "portable_shell_equivalent": shlex.join(portable_argv),
        },
        "package": {
            "name": DISTRIBUTION_NAME,
            "version": __version__,
            "package_directory": str(package_dir),
            "package_code_sha256": code_sha256,
        },
        "runtime": {
            "execution_environment": _execution_environment(),
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
            "dependency_versions": _dependency_versions(),
        },
        "config": {
            "source_path": str(config_path),
            "snapshot_path": str(snapshot_path),
            "sha256": hashlib.sha256(config_bytes).hexdigest(),
        },
        "controls": {
            "verification_workers": cfg.get("execution", {}).get("verification_workers", 1),
            "llm_provider": str(llm.get("provider", "ollama")),
            "llm_model": str(llm.get("model", "llama3")),
            "llm_temperature": float(llm.get("temperature", 0.0)),
            "llm_seed": int(llm.get("seed", 42)),
            "llm_think": llm.get("think"),
            "split_seed": int(split.get("seed", 42)),
            "num_meta_analyses_per_topic": int(num_per_topic),
            "tokenizer": tokenizer if add_token_counts else None,
            "token_batch_size": int(token_batch_size) if add_token_counts else None,
            "build_release_artifacts": bool(build_release_artifacts),
            "export_model_inputs": export_model_inputs,
        },
        "ollama_model_runtime": _ollama_metadata(preflight_report),
        "tokenizer_runtime": _tokenizer_metadata(preflight_report),
        "inputs": {
            "exclusion_manifests": manifest_inputs,
            "oa_index": None
            if oa_source is None
            else {
                "path": str(oa_source),
                "size_bytes": oa_source.stat().st_size,
                "sha256": _sha256_file(oa_source),
            }
        },
        "reports": {
            "preflight": str(preflight_path),
            "timing": str(split_dir / "pipeline_timing.json"),
            "release_gate": str(split_dir / "dataset_ready_report.json"),
        },
        "credentials_recorded": False,
    }

    output = split_dir / "run_provenance.json"
    if mode == "resume" and output.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = split_dir / f"resume_provenance_{stamp}.json"
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    return output
