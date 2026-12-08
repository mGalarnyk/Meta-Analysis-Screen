"""Verifies every real subpackage under src/meta_screening is declared in pyproject.toml.

Explicit `packages = [...]` (not auto-discovery) means a subpackage missing from
that list silently doesn't ship in a real (non-editable) install, even though it
still imports fine in a lenient editable dev install.
"""
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]


def _declared_packages() -> set[str]:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return set(data["tool"]["setuptools"]["packages"])


def _real_subpackages() -> set[str]:
    src = REPO_ROOT / "src" / "meta_screening"
    found = {"meta_screening"}
    for init_file in src.rglob("__init__.py"):
        rel = init_file.relative_to(src.parent).parent
        found.add(".".join(rel.parts))
    return found


def test_all_meta_screening_subpackages_are_declared():
    declared = _declared_packages()
    real = _real_subpackages()
    missing = real - declared
    assert not missing, f"Subpackages present on disk but missing from pyproject.toml packages list: {missing}"


def test_pypi_distribution_name_and_version_match_runtime():
    from meta_screening import DISTRIBUTION_NAME, __version__

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == DISTRIBUTION_NAME == "meta-analysis-screen"
    assert data["project"]["version"] == __version__


def test_cli_console_script_command_stays_meta_screening():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["meta-screening"] == "meta_screening.cli:main"


def test_authors_follow_paper_citation_order():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    names = [author["name"] for author in data["project"]["authors"]]
    assert names == [
        "Roy M. Gabriel",
        "Michael Galarnyk",
        "Pranesh Sathish Kumar",
        "Nattakorn Kittisut",
        "Abanoub E. Abdelmalak",
        "Marly van Assen",
        "Carlo N. De Cecco",
        "Sudheer Chava",
        "Ali Adibi",
    ]


def test_hard_runtime_imports_are_declared_as_dependencies():
    # These are imported unconditionally (not inside try/except) somewhere under
    # src/meta_screening, so a plain `pip install` must pull them in or the
    # installed package is broken out of the box.
    required_import_to_dist = {
        "pandas": "pandas",
        "requests": "requests",
        "ollama": "ollama",
        "Bio": "biopython",
        "yaml": "pyyaml",
    }
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = " ".join(data["project"].get("dependencies", [])).lower()
    missing = [
        dist for dist in required_import_to_dist.values() if dist.lower() not in declared
    ]
    assert not missing, f"Hard-imported packages missing from project.dependencies: {missing}"


def test_both_configs_are_shipped_in_distribution():
    data = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text())
    shipped = data['tool']['setuptools']['data-files']['share/meta-analysis-screen/configs']
    assert set(shipped) == {'configs/cardiology_three_topic.yaml', 'configs/cardiology_smoke.yaml', 'configs/cardiology_three_topic_v2_20260930.yaml'}
