"""Shared zero-shot screening prompt for high-recall relevance prioritization.

Used by vLLM (OpenAI-compatible) screeners. The prompt text itself lives in
``meta_screening.prompts.screening`` so the paper, the released package, and
the running code share a single source of truth.
"""
from __future__ import annotations

import hashlib
from importlib.resources import files

CANDIDATE_LABELS = {
    "title": "Candidate paper title only:",
    "abstract": "Candidate paper abstract only:",
    "title_abstract": "Candidate paper title and abstract only:",
    "title_abstract_no_tables": "Candidate paper title and abstract only:",
    "introduction": "Candidate paper introduction section only:",
    "methods": "Candidate paper methods section only:",
    "results": "Candidate paper results section only:",
    "discussion": "Candidate paper discussion section only:",
    "conclusion": "Candidate paper conclusion section only:",
    "discussion_conclusion": "Candidate paper discussion and conclusion sections only:",
    "other": "Candidate paper other sections only:",
    "full_text": "Candidate paper full text (structured, with section headings inline):",
    "full_text_no_tables": "Candidate paper full text (structured, with section headings inline; tables removed):",
    "screening_evidence_2k": (
        "Candidate paper evidence excerpt (title and abstract plus budgeted "
        "methods, results, and discussion/conclusion sections; 2K-token budget):"
    ),
    "screening_evidence_4k": (
        "Candidate paper evidence excerpt (title and abstract plus budgeted "
        "methods, results, and discussion/conclusion sections; 4K-token budget):"
    ),
    "screening_evidence_8k": (
        "Candidate paper evidence excerpt (title and abstract plus budgeted "
        "methods, results, and discussion/conclusion sections; 8K context):"
    ),
}

PROMPT_TEMPLATE = (
    files("meta_screening.prompts").joinpath("screening.txt").read_text(encoding="utf-8")
)

PROMPT_HASH = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:16]


def render_prompt(
    *,
    research_question: str,
    target_meta_title: str,
    candidate_text_col: str,
    candidate_text: str,
) -> str:
    return PROMPT_TEMPLATE.format(
        research_question=research_question or "",
        target_meta_title=target_meta_title or "",
        candidate_label=CANDIDATE_LABELS[candidate_text_col],
        candidate_text=candidate_text or "",
    )
