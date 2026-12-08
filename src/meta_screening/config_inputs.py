"""Resolve immutable bundled inputs without depending on the working directory."""

from importlib.resources import files
from pathlib import Path
import hashlib

EXCLUSIONS_SHA256 = "bda5e10bf3423f45f3a6ce612c1faeb3d4998bfaaba01e267fe54ddcef004463"


def manifest_bytes(value: str) -> bytes:
    if value in {
        "bundled:development-exclusions-v2",
        "docs/generation-quality-v2/development_exclusions.json",
    }:
        path = Path(value)
        content = (
            path.read_bytes()
            if path.is_file()
            else files("meta_screening.resources")
            .joinpath("development_exclusions_v2.json")
            .read_bytes()
        )
        if hashlib.sha256(content).hexdigest() != EXCLUSIONS_SHA256:
            raise ValueError("Historical v2 exclusion manifest checksum mismatch")
        return content
    return Path(value).expanduser().read_bytes()


def package_fingerprint(root: Path | None = None) -> str:
    """Pin Python and resource bytes so resume cannot mix implementations."""
    from .generation_quality import fingerprint

    root = root if root is not None else Path(__file__).parent
    return fingerprint(
        {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.suffix in {".py", ".txt", ".json"}
        }
    )
