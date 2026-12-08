"""Agent-assisted parser validation and repair.

Supporting software artifact described in Appendix A of the paper. The main
scientific contributions remain the dataset and section-aware screening
benchmark; this subpackage orchestrates how the ``meta-screening`` parser was
iteratively improved during dataset construction.

Pipeline:
    detect  -> flag extracted sections that disagree with the source JATS XML
    agent   -> a Nemotron-powered coding agent inside NVIDIA OpenShell
               proposes reusable source-level fixes with regression tests
    validate-> re-parse affected documents, run tests, and summarize diffs

A human reviewer approves each patch before it is merged. Nothing in this
subpackage rewrites dataset records.
"""
