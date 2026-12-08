"""OpenShell-hosted repair agent orchestration.

Wraps the Nemotron-powered coding agent that runs inside an isolated NVIDIA
OpenShell environment. The agent reads suspected bugs, inspects the parser
source, and proposes a patch plus regression tests.

The agent never writes to the released dataset and never bypasses human
review. See ``meta_screening.prompts.parser_repair.repair_system``.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import Iterable

from .detect import SuspectedBug


REPAIR_SYSTEM_PROMPT = (
    files("meta_screening.prompts.parser_repair")
    .joinpath("repair_system.txt")
    .read_text(encoding="utf-8")
)


@dataclass(frozen=True)
class RepairProposal:
    bug: SuspectedBug
    diff: str
    regression_tests: tuple[str, ...]
    notes: str


def propose_repairs(bugs: Iterable[SuspectedBug]) -> list[RepairProposal]:
    """Run the OpenShell agent for each suspected bug.

    Placeholder. The real implementation submits OpenShell jobs with the
    repair prompt and a scratch workspace copy of the parser.
    """
    raise NotImplementedError("OpenShell-driven repair is scheduled appendix work")
