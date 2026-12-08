"""Parse-quality validation prompt.

The prompt text itself lives in ``meta_screening.prompts.parse_quality`` so
the paper, the released package, and the running code share a single source
of truth.
"""
from __future__ import annotations

from importlib.resources import files

PARSE_QUALITY_PROMPT = (
    files("meta_screening.prompts")
    .joinpath("parse_quality.txt")
    .read_text(encoding="utf-8")
)

__all__ = ["PARSE_QUALITY_PROMPT"]
