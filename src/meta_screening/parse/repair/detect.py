"""Error detection for extracted sections against source JATS XML.

Combines deterministic structural checks with an LLM-assisted auditor that
uses the prompt in ``meta_screening.prompts.parser_repair.detect_system``.
Outputs a list of suspected bugs for the repair agent to investigate.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import Iterable


DETECT_SYSTEM_PROMPT = (
    files("meta_screening.prompts.parser_repair")
    .joinpath("detect_system.txt")
    .read_text(encoding="utf-8")
)


@dataclass(frozen=True)
class SuspectedBug:
    paper_id: str
    category: str
    evidence: str
    proposed_fix_hint: str


def detect_bugs(paper_ids: Iterable[str]) -> list[SuspectedBug]:
    """Return suspected parser bugs for the given papers.

    Placeholder. The real implementation is tracked in the parser-repair
    appendix work and will land alongside the Flyte 2 orchestration.
    """
    raise NotImplementedError("parser-repair detection is scheduled appendix work")
