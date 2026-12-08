from __future__ import annotations

import pandas as pd

from meta_screening import screen_openai_compat
from meta_screening.screening_evidence import (
    SCREENING_EVIDENCE_COLUMN,
    SCREENING_EVIDENCE_SOURCE_COLUMNS,
    build_screening_evidence,
    candidate_source_columns,
    prepare_screening_prompt,
    truncate_text_tokens,
)
from meta_screening.screening_metrics import summarize_frame


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


def test_screening_evidence_uses_relevant_sections_and_excludes_other():
    row = {
        "title_abstract": "Title and abstract.",
        "methods": "Methods evidence.",
        "results": "Results evidence.",
        "discussion_conclusion": "Conclusion evidence.",
        "other": "References and boilerplate must not appear.",
    }

    evidence, token_count, truncated = build_screening_evidence(
        row,
        CharacterTokenizer(),
        max_tokens=500,
    )

    assert "TITLE AND ABSTRACT" in evidence
    assert "METHODS" in evidence
    assert "RESULTS" in evidence
    assert "DISCUSSION AND CONCLUSION" in evidence
    assert "References and boilerplate" not in evidence
    assert token_count <= 500
    assert not truncated


def test_screening_evidence_respects_hard_token_budget():
    row = {
        "title_abstract": "A" * 40,
        "methods": "B" * 100,
        "results": "C" * 100,
        "discussion_conclusion": "D" * 100,
    }

    evidence, token_count, truncated = build_screening_evidence(
        row,
        CharacterTokenizer(),
        max_tokens=120,
    )

    assert token_count <= 120
    assert len(evidence) <= 120
    assert truncated
    assert "TITLE AND ABSTRACT" in evidence


def test_plain_text_truncation_reports_metadata():
    text, token_count, truncated = truncate_text_tokens(
        "First sentence. Second sentence. Third sentence.",
        CharacterTokenizer(),
        max_tokens=34,
    )

    assert token_count <= 34
    assert truncated
    assert text.endswith(".")


def test_prepared_prompt_keeps_formatting_inside_context_limit():
    row = {
        "research_question": "Does treatment improve outcomes?",
        "target_meta_title": "Treatment review",
        "title_abstract": "A" * 1000,
        "methods": "B" * 1000,
        "results": "C" * 1000,
        "discussion_conclusion": "D" * 1000,
    }
    tokenizer = CharacterTokenizer()
    fixed_prompt_size = len(
        screen_openai_compat.render_prompt(
            research_question=row["research_question"],
            target_meta_title=row["target_meta_title"],
            candidate_text_col=SCREENING_EVIDENCE_COLUMN,
            candidate_text="",
        )
    )
    max_context = fixed_prompt_size + 300

    prepared = prepare_screening_prompt(
        row,
        candidate_text_col=SCREENING_EVIDENCE_COLUMN,
        tokenizer=tokenizer,
        max_candidate_tokens=1000,
        max_context_tokens=max_context,
        max_output_tokens=64,
        context_safety_tokens=128,
    )

    assert prepared.input_tokens <= max_context - 64 - 128
    assert prepared.candidate_tokens <= 108
    assert prepared.candidate_truncated
    assert "Respond ONLY with valid JSON" in prepared.text


def test_screening_evidence_declares_required_source_columns():
    assert candidate_source_columns(SCREENING_EVIDENCE_COLUMN) == (
        SCREENING_EVIDENCE_SOURCE_COLUMNS
    )
    assert candidate_source_columns("screening_evidence_2k") == (
        SCREENING_EVIDENCE_SOURCE_COLUMNS
    )
    assert candidate_source_columns("title_abstract") == ("title_abstract",)


def test_named_evidence_budget_caps_candidate_tokens():
    row = {
        "research_question": "Does treatment improve outcomes?",
        "target_meta_title": "Treatment review",
        "title_abstract": "A" * 3000,
        "methods": "B" * 3000,
        "results": "C" * 3000,
        "discussion_conclusion": "D" * 3000,
    }

    prepared = prepare_screening_prompt(
        row,
        candidate_text_col="screening_evidence_2k",
        tokenizer=CharacterTokenizer(),
        max_candidate_tokens=7200,
        max_context_tokens=10000,
        max_output_tokens=64,
        context_safety_tokens=128,
    )

    assert prepared.candidate_tokens <= 2000
    assert prepared.candidate_truncated


def test_summary_reports_coverage_error_rate_and_metric_scope():
    frame = pd.DataFrame(
        {
            "parsed_ok": [1, 0],
            "error": ["", "context error"],
            "gold_label": [1, 0],
            "predicted_label": [1, None],
            "confidence": [0.8, None],
        }
    )

    summary = summarize_frame(frame)

    assert summary["parsed_coverage"] == 0.5
    assert summary["n_parse_failures"] == 1
    assert summary["parse_failure_rate"] == 0.5
    assert summary["error_rate"] == 0.5
    assert summary["n_metric_rows"] == 1
    assert summary["metrics_scope"] == "parsed_rows_only"


def test_vllm_response_format_is_strict_json_schema():
    response_format = screen_openai_compat.STRICT_RESPONSE_FORMAT
    schema = response_format["json_schema"]["schema"]

    assert response_format["type"] == "json_schema"
    assert schema["required"] == ["label"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["label"]["enum"] == [0, 1]
    assert "confidence" not in schema["properties"]


def test_extract_label_logprobs_normalizes_binary_probability():
    choice = {
        "logprobs": {
            "content": [
                {"token": '{"label":'},
                {
                    "token": "1",
                    "logprob": -0.2,
                    "top_logprobs": [
                        {"token": "1", "logprob": -0.2},
                        {"token": "0", "logprob": -1.7},
                    ],
                },
                {"token": "}"},
            ]
        }
    }

    score, logprob_0, logprob_1 = screen_openai_compat.extract_label_logprobs(
        choice,
        '{"label":1}',
    )

    assert score is not None
    assert 0.81 < score < 0.82
    assert logprob_0 == -1.7
    assert logprob_1 == -0.2


def test_failed_batch_is_recursively_isolated(monkeypatch):
    def fake_batch(*, prompts, **kwargs):
        if len(prompts) > 1:
            return (
                [""] * len(prompts),
                [(None, None, None)] * len(prompts),
                "HTTP Error 400: Bad Request",
                0.2,
            )
        return (
            [f'{{"label": 0, "prompt": "{prompts[0]}"}}'],
            [(0.2, -0.2, -1.6)],
            "",
            0.1,
        )

    monkeypatch.setattr(
        screen_openai_compat,
        "call_openai_compat_batch",
        fake_batch,
    )

    raw, errors, elapsed, scores, unsupported = (
        screen_openai_compat.call_batch_with_isolation(
            api_base="http://localhost/v1",
            api_key="EMPTY",
            model="test",
            prompts=["a", "b", "c"],
            temperature=0.0,
            max_output_tokens=64,
            retries=1,
        )
    )

    assert len(raw) == len(errors) == len(elapsed) == len(scores) == 3
    assert errors == ["", "", ""]
    assert scores == [(0.2, -0.2, -1.6)] * 3
    assert unsupported == ""
