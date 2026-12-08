"""Verifies parse/ was correctly converted into the meta_screening.parse subpackage."""
import importlib

import pytest


def test_meta_screening_parse_importable():
    module = importlib.import_module("meta_screening.parse")
    assert hasattr(module, "PARSE_QUALITY_PROMPT")


def test_prompt_submodule_importable():
    from meta_screening.parse.prompts import PARSE_QUALITY_PROMPT

    assert isinstance(PARSE_QUALITY_PROMPT, str)
    assert "{full_paper_text}" in PARSE_QUALITY_PROMPT
    assert "{parsed_sections_json}" in PARSE_QUALITY_PROMPT


def test_old_top_level_parse_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("parse")


def test_validate_parse_quality_script_imports_from_new_location():
    import ast
    from pathlib import Path

    source = Path("scripts/validate_parse_quality.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    import_modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert "meta_screening.parse.prompts" in import_modules
    assert "parse.prompts" not in import_modules
