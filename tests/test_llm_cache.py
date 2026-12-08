"""TDD for LLMCache: a crashed-and-resumed run must replay the exact same
LLM answer it got before, never re-ask and risk a different one.
"""
from __future__ import annotations

from meta_screening.llm_cache import LLMCache


def test_cache_miss_calls_and_stores(tmp_path):
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    calls = []

    def call_fn():
        calls.append(1)
        return "answer-1"

    result = cache.get_or_call("k1", "prompt text", "llama3", call_fn)
    assert result == "answer-1"
    assert len(calls) == 1
    assert (tmp_path / "llm_cache.jsonl").exists()


def test_cache_hit_skips_call_fn():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "llm_cache.jsonl")
        cache = LLMCache(path)
        calls = []

        def call_fn():
            calls.append(1)
            return "same-answer"

        first = cache.get_or_call("k1", "prompt text", "llama3", call_fn)
        second = cache.get_or_call("k1", "prompt text", "llama3", call_fn)

        assert first == "same-answer"
        assert second == "same-answer"
        assert len(calls) == 1  # call_fn only invoked once


def test_cache_hit_returns_original_answer_even_if_call_fn_would_differ(tmp_path):
    """The core guarantee: a non-deterministic LLM must not be allowed to
    change its answer between the original run and a resumed one."""
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    responses = iter(["research question A", "a totally different question B"])

    def flaky_call_fn():
        return next(responses)

    first = cache.get_or_call("meta:123:research_question", "title prompt", "llama3", flaky_call_fn)
    second = cache.get_or_call("meta:123:research_question", "title prompt", "llama3", flaky_call_fn)

    assert first == "research question A"
    assert second == "research question A"  # NOT "a totally different question B"


def test_prompt_hash_mismatch_is_treated_as_miss(tmp_path):
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    cache.put("k1", "old prompt", "llama3", "old answer")

    calls = []

    def call_fn():
        calls.append(1)
        return "new answer"

    result = cache.get_or_call("k1", "new prompt text", "llama3", call_fn)
    assert result == "new answer"
    assert len(calls) == 1


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "llm_cache.jsonl"
    cache1 = LLMCache(path)
    cache1.put("k1", "prompt", "llama3", "stored answer")

    # Simulate a process restart: brand new instance, same file.
    cache2 = LLMCache(path)
    assert cache2.get("k1", "prompt", "llama3") == "stored answer"


def test_ignores_corrupted_trailing_line(tmp_path):
    path = tmp_path / "llm_cache.jsonl"
    cache1 = LLMCache(path)
    cache1.put("k1", "prompt", "llama3", "good answer")

    # Simulate a hard crash mid-write: append a truncated line.
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"key": "k2", "prompt_ha')

    cache2 = LLMCache(path)
    assert cache2.get("k1", "prompt", "llama3") == "good answer"
    assert cache2.get("k2", "prompt", "llama3") is None


def test_empty_response_is_not_cached(tmp_path):
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    calls = []

    def call_fn():
        calls.append(1)
        return None

    first = cache.get_or_call("k1", "prompt", "llama3", call_fn)
    second = cache.get_or_call("k1", "prompt", "llama3", call_fn)

    assert first is None
    assert second is None
    assert len(calls) == 2  # both attempts actually called; nothing bad got cached


def test_different_keys_are_independent(tmp_path):
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    cache.put("k1", "prompt", "llama3", "answer-1")
    cache.put("k2", "prompt", "llama3", "answer-2")

    assert cache.get("k1", "prompt", "llama3") == "answer-1"
    assert cache.get("k2", "prompt", "llama3") == "answer-2"
