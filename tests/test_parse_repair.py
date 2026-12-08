"""Import and resource checks for the parser repair design interfaces."""
from __future__ import annotations

import importlib


def test_repair_subpackage_imports_cleanly():
    detect = importlib.import_module("meta_screening.parse.repair.detect")
    agent = importlib.import_module("meta_screening.parse.repair.agent")
    validate = importlib.import_module("meta_screening.parse.repair.validate")

    assert hasattr(detect, "SuspectedBug")
    assert hasattr(detect, "detect_bugs")
    assert hasattr(agent, "RepairProposal")
    assert hasattr(agent, "propose_repairs")
    assert hasattr(validate, "ValidationResult")
    assert hasattr(validate, "validate_proposals")


def test_repair_prompts_are_shipped_as_resources():
    from importlib.resources import files

    root = files("meta_screening.prompts.parser_repair")
    for name in ("detect_system.txt", "repair_system.txt"):
        text = root.joinpath(name).read_text(encoding="utf-8")
        assert text.strip(), f"empty prompt resource: {name}"
