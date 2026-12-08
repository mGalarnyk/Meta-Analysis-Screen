"""Minimal local .env support (no third-party dependency).

Keeps credentials (NCBI email/API key, HF_TOKEN) out of the codebase and out
of shell history. Existing shell environment variables always take
precedence over values loaded from a .env file.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_FILENAME = ".env"


def load_local_env(path: str | Path = ENV_FILENAME) -> None:
    """Load KEY=VALUE pairs from a local .env file into os.environ, if present."""
    path = Path(path)
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)

    # HF_TOKEN is the current Hugging Face Hub variable. Preserve compatibility
    # with the alternate name documented by older project environments.
    if not os.environ.get("HF_TOKEN") and os.environ.get("HUGGINGFACE_HUB_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_HUB_TOKEN"]


def write_env_values(values: dict[str, str], path: str | Path = ENV_FILENAME) -> None:
    """Set KEY=VALUE pairs in a local .env file, preserving unrelated lines/comments."""
    path = Path(path)
    lines: list[str] = []
    seen: set[str] = set()

    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key = stripped.split("=", 1)[0].strip()
                if key in values:
                    lines.append(f"{key}={values[key]}")
                    seen.add(key)
                    continue
            lines.append(raw_line)

    for key, value in values.items():
        if key not in seen:
            lines.append(f"{key}={value}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        # Windows ACLs do not map cleanly to POSIX modes. The file remains
        # git-ignored; Windows users should rely on their user profile ACL.
        pass
