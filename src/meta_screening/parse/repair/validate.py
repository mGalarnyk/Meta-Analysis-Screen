"""Design interface for testing proposed parser patches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .agent import RepairProposal


@dataclass(frozen=True)
class ValidationResult:
    proposal: RepairProposal
    tests_passed: bool
    documents_re_parsed: int
    newly_clean: int
    regressions: int
    notes: str


def validate_proposals(
    proposals: Iterable[RepairProposal],
    *,
    split: str = "dev",
) -> list[ValidationResult]:
    """Re-parse repair-sample documents and summarize effects of each patch.

    Placeholder. The real implementation invokes the Flyte 2 workflow in
    ``workflows/parser_repair_flyte2.py``.
    """
    raise NotImplementedError("parser-repair validation is scheduled appendix work")
