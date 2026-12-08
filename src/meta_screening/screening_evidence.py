"""Context-safe candidate evidence construction for screening prompts."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from meta_screening.screening_prompt import CANDIDATE_LABELS, render_prompt


EVIDENCE_POLICY_VERSION = "canonical-sections-delimited-table-exclusion-v2"
SCREENING_EVIDENCE_COLUMN = "screening_evidence_8k"
SCREENING_EVIDENCE_TOKEN_BUDGETS = {
    "screening_evidence_2k": 2000,
    "screening_evidence_4k": 4000,
    SCREENING_EVIDENCE_COLUMN: 7200,
}
SCREENING_EVIDENCE_SOURCE_COLUMNS = (
    "title_abstract",
    "methods",
    "results",
    "discussion_conclusion",
)


class TokenizerLike(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str: ...


@dataclass(frozen=True)
class PreparedPrompt:
    text: str
    input_tokens: int
    candidate_tokens: int
    candidate_truncated: bool


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _narrative(value: Any) -> str:
    """Exclude parser-delimited tables at inference time without stored copies."""
    lines = []
    in_table = False
    for line in _clean(value).splitlines():
        stripped = line.strip()
        if stripped.startswith("[TABLE_START:"):
            if in_table:
                raise ValueError("Nested table markers in screening evidence")
            in_table = True
        elif stripped == "[TABLE_END]":
            if not in_table:
                raise ValueError("Unmatched table end in screening evidence")
            in_table = False
        elif not in_table and not stripped.startswith("[TABLE:"):
            lines.append(line)
    if in_table:
        raise ValueError("Unterminated table in screening evidence")
    return "\n".join(lines).strip()

def truncate_text_tokens(
    text: str,
    tokenizer: TokenizerLike,
    max_tokens: int,
) -> tuple[str, int, bool]:
    """Truncate text at a token boundary, preferring a nearby sentence end."""
    text = _clean(text)
    if not text or max_tokens <= 0:
        return "", 0, bool(text)
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text, len(token_ids), False

    decoded = tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True).strip()
    sentence_cut = max(decoded.rfind(". "), decoded.rfind("? "), decoded.rfind("! "))
    if sentence_cut >= int(len(decoded) * 0.8):
        decoded = decoded[: sentence_cut + 1].strip()
    used_tokens = len(tokenizer.encode(decoded, add_special_tokens=False))
    return decoded, used_tokens, True


def _allocate_evenly(lengths: list[int], budget: int) -> list[int]:
    """Allocate a shared budget fairly while redistributing unused capacity."""
    allocations = [0] * len(lengths)
    remaining = max(0, int(budget))
    active = {index for index, length in enumerate(lengths) if length > 0}
    while active and remaining > 0:
        share = max(1, remaining // len(active))
        progressed = False
        for index in list(active):
            available = lengths[index] - allocations[index]
            take = min(share, available, remaining)
            allocations[index] += take
            remaining -= take
            progressed = progressed or take > 0
            if allocations[index] >= lengths[index]:
                active.remove(index)
            if remaining <= 0:
                break
        if not progressed:
            break
    return allocations


def build_screening_evidence(
    row: Mapping[str, Any],
    tokenizer: TokenizerLike,
    max_tokens: int,
) -> tuple[str, int, bool]:
    """Build title/abstract plus balanced body evidence within a token cap."""
    max_tokens = max(1, int(max_tokens))
    title_abstract = _narrative(row.get("title_abstract"))
    body_sections = [
        ("METHODS", _narrative(row.get("methods"))),
        ("RESULTS", _narrative(row.get("results"))),
        (
            "DISCUSSION AND CONCLUSION",
            _narrative(row.get("discussion_conclusion")),
        ),
    ]

    title_block = f"TITLE AND ABSTRACT\n{title_abstract}" if title_abstract else ""
    title_ids = tokenizer.encode(title_block, add_special_tokens=False)
    title_budget = min(len(title_ids), max_tokens)
    title_text, title_used, title_truncated = truncate_text_tokens(
        title_block,
        tokenizer,
        title_budget,
    )

    remaining = max_tokens - title_used
    body_blocks = [f"{heading}\n{text}" if text else "" for heading, text in body_sections]
    body_lengths = [
        len(tokenizer.encode(block, add_special_tokens=False)) if block else 0
        for block in body_blocks
    ]
    allocations = _allocate_evenly(body_lengths, remaining)

    blocks = [title_text] if title_text else []
    truncated = title_truncated
    for block, length, allocation in zip(body_blocks, body_lengths, allocations, strict=True):
        if not block:
            continue
        section_text, _, section_truncated = truncate_text_tokens(
            block,
            tokenizer,
            allocation,
        )
        if section_text:
            blocks.append(section_text)
        truncated = truncated or section_truncated or allocation < length

    evidence = "\n\n".join(blocks).strip()
    evidence, token_count, final_truncated = truncate_text_tokens(
        evidence,
        tokenizer,
        max_tokens,
    )
    return evidence, token_count, truncated or final_truncated


def candidate_source_columns(candidate_text_col: str) -> tuple[str, ...]:
    if candidate_text_col not in CANDIDATE_LABELS:
        raise ValueError(f"Unknown screening condition: {candidate_text_col}")
    if candidate_text_col in SCREENING_EVIDENCE_TOKEN_BUDGETS:
        return SCREENING_EVIDENCE_SOURCE_COLUMNS
    return (candidate_text_col,)


def chat_input_tokens(tokenizer: TokenizerLike, prompt: str) -> int:
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        encoded = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        return len(encoded["input_ids"])
    return len(tokenizer.encode(prompt, add_special_tokens=True))


def prepare_screening_prompt(
    row: Mapping[str, Any],
    *,
    candidate_text_col: str,
    tokenizer: TokenizerLike,
    max_candidate_tokens: int,
    max_context_tokens: int,
    max_output_tokens: int,
    context_safety_tokens: int,
) -> PreparedPrompt:
    """Render a prompt after enforcing candidate and total context budgets."""
    candidate_source_columns(candidate_text_col)
    empty_prompt = render_prompt(
        research_question=_clean(row.get("research_question")),
        target_meta_title=_clean(row.get("target_meta_title")),
        candidate_text_col=candidate_text_col,
        candidate_text="",
    )
    fixed_tokens = chat_input_tokens(tokenizer, empty_prompt)
    available = (
        int(max_context_tokens)
        - int(max_output_tokens)
        - int(context_safety_tokens)
        - fixed_tokens
    )
    candidate_budget = max(1, min(int(max_candidate_tokens), available))

    if candidate_text_col in SCREENING_EVIDENCE_TOKEN_BUDGETS:
        evidence_budget = min(
            candidate_budget,
            SCREENING_EVIDENCE_TOKEN_BUDGETS[candidate_text_col],
        )
        candidate_text, candidate_tokens, truncated = build_screening_evidence(
            row,
            tokenizer,
            evidence_budget,
        )
    else:
        candidate_text, candidate_tokens, truncated = truncate_text_tokens(
            _clean(row.get(candidate_text_col)),
            tokenizer,
            candidate_budget,
        )

    prompt = render_prompt(
        research_question=_clean(row.get("research_question")),
        target_meta_title=_clean(row.get("target_meta_title")),
        candidate_text_col=candidate_text_col,
        candidate_text=candidate_text,
    )
    input_tokens = chat_input_tokens(tokenizer, prompt)
    hard_limit = int(max_context_tokens) - int(max_output_tokens) - int(
        context_safety_tokens
    )
    if input_tokens > hard_limit:
        overshoot = input_tokens - hard_limit
        candidate_text, candidate_tokens, second_truncation = truncate_text_tokens(
            candidate_text,
            tokenizer,
            max(1, candidate_tokens - overshoot - 8),
        )
        truncated = truncated or second_truncation
        prompt = render_prompt(
            research_question=_clean(row.get("research_question")),
            target_meta_title=_clean(row.get("target_meta_title")),
            candidate_text_col=candidate_text_col,
            candidate_text=candidate_text,
        )
        input_tokens = chat_input_tokens(tokenizer, prompt)
    if input_tokens > hard_limit:
        raise ValueError(
            f"Prepared prompt still exceeds safe context: "
            f"input={input_tokens} safe_limit={hard_limit}"
        )
    return PreparedPrompt(
        text=prompt,
        input_tokens=input_tokens,
        candidate_tokens=candidate_tokens,
        candidate_truncated=truncated,
    )
