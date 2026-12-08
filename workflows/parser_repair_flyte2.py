"""Flyte 2 workflow for the agent-assisted parser-repair loop.

Steps (one task per stage):
    1. parse   - run the current parser on a curated repair sample.
    2. detect  - compare each paper's XML to extracted sections and flag
                 suspected bugs via ``meta_screening.parse.repair.detect``.
    3. repair  - hand each bug to the OpenShell-isolated Nemotron agent
                 (``meta_screening.parse.repair.agent``) which proposes a
                 patch and regression tests.
    4. validate- re-run the parser with the patch applied, execute tests,
                 compute diffs, and summarize regressions.
    5. report  - write a run report for human review. Merging the patch is
                 not automated.

This module is a design scaffold. See docs/PARSER_REPAIR.md for the
implemented parser validation workflow.
"""
from __future__ import annotations

# NOTE: left as a scaffold so the subpackage import graph is complete.
# The concrete flyte.workflow / flyte.task wiring lands with the appendix
# experiments.
