"""TDD for wiring LLMCache into retrieval_core's LLM-calling functions and
process_meta_analysis, so a resumed run replays prior Ollama answers instead
of re-asking (and possibly getting a different answer)."""
from __future__ import annotations

from unittest.mock import patch

from meta_screening import retrieval_core as core
from meta_screening.llm_cache import LLMCache


def _dated_sections(title: str, pmid: str = "") -> dict[str, str]:
    return {
        "pmid": pmid,
        "title": title,
        "abstract": "x" * 200,
        "year": "2023",
        "month": "06",
        "day": "15",
        "pub_date": "2023-06-15",
        "pub_date_precision": "day",
    }


def test_generate_research_question_without_cache_calls_llm_each_time():
    responses = iter(["question A", "question B"])
    with patch.object(core, "call_llama3", side_effect=lambda *a, **k: next(responses)):
        first = core.generate_research_question("Some title")
        second = core.generate_research_question("Some title")
    assert first == "question A"
    assert second == "question B"


def test_generate_research_question_with_cache_replays_first_answer(tmp_path):
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    responses = iter(["question A", "question B"])
    with patch.object(core, "call_llama3", side_effect=lambda *a, **k: next(responses)):
        first = core.generate_research_question("Some title", cache=cache, cache_key="pmid1:research_question")
        second = core.generate_research_question("Some title", cache=cache, cache_key="pmid1:research_question")
    assert first == "question A"
    assert second == "question A"  # replayed, not re-asked


def test_generate_research_question_cache_survives_process_restart(tmp_path):
    cache_path = tmp_path / "llm_cache.jsonl"
    cache1 = LLMCache(cache_path)
    with patch.object(core, "call_llama3", return_value="question A"):
        core.generate_research_question("Some title", cache=cache1, cache_key="pmid1:research_question")

    # Simulate a crash + resume: brand new cache instance from the same file.
    cache2 = LLMCache(cache_path)
    with patch.object(core, "call_llama3", return_value="a different question entirely"):
        result = core.generate_research_question("Some title", cache=cache2, cache_key="pmid1:research_question")
    assert result == "question A"


def test_generate_search_query_with_cache_replays_first_answer(tmp_path):
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    responses = iter(["query A", "query B"])
    with patch.object(core, "call_llama3", side_effect=lambda *a, **k: next(responses)):
        first = core.generate_search_query("Some RQ", cache=cache, cache_key="pmid1:search_query:0")
        second = core.generate_search_query("Some RQ", cache=cache, cache_key="pmid1:search_query:0")
    assert first == "query A"
    assert second == "query A"


def test_generate_search_query_broaden_uses_distinct_key(tmp_path):
    """A broaden attempt has a different prompt than the initial query, so it
    must not collide with (or reuse) the initial query's cache entry."""
    cache = LLMCache(tmp_path / "llm_cache.jsonl")
    with patch.object(core, "call_llama3", return_value="initial query"):
        core.generate_search_query("Some RQ", cache=cache, cache_key="pmid1:search_query:0")
    with patch.object(core, "call_llama3", return_value="broadened query"):
        broadened = core.generate_search_query(
            "Some RQ", broaden=True, previous_query="initial query",
            cache=cache, cache_key="pmid1:search_query:1",
        )
    assert broadened == "broadened query"


def test_process_meta_analysis_threads_cache_into_research_question_call():
    cache = object()  # sentinel; we only check it's forwarded, not real caching here
    with patch.object(core, "get_paper_details", return_value={
        "title": "A meta-analysis",
        "reference_pmids": [str(i) for i in range(20)],
        "pmid": "999",
        "target_meta_year": "2024", "target_meta_month": "01",
        "target_meta_pub_date": "2024-01-01", "target_meta_article_types": "",
    }), patch.object(core, "generate_research_question", return_value=None) as mock_rq:
        core.process_meta_analysis(meta_id=1, pmid="999", cache=cache)

    assert mock_rq.call_count == 1
    _, kwargs = mock_rq.call_args
    assert kwargs.get("cache") is cache
    assert kwargs.get("cache_key") == "999:research_question"


def test_process_meta_analysis_threads_cache_into_search_query_call():
    cache = object()
    with patch.object(core, "get_paper_details", return_value={
        "title": "A meta-analysis",
        "reference_pmids": [str(i) for i in range(20)],
        "pmid": "999",
        "target_meta_year": "2024", "target_meta_month": "01",
        "target_meta_pub_date": "2024-01-01", "target_meta_article_types": "",
    }), patch.object(core, "generate_research_question", return_value="an RQ"), \
         patch.object(core, "_fetch_sections_for_pmids", return_value={
             str(i): _dated_sections(f"ref {i}") for i in range(12)
         }), \
         patch.object(core, "generate_search_query", return_value=None) as mock_sq:
        core.process_meta_analysis(meta_id=1, pmid="999", cache=cache)

    assert mock_sq.call_count == 1
    _, kwargs = mock_sq.call_args
    assert kwargs.get("cache") is cache
    assert kwargs.get("cache_key") == "999:search_query:0"


def test_medline_dates_preserve_precision_and_use_electronic_publication():
    month = core._parse_medline_date("2024 Feb", source="MEDLINE_DP")
    assert month == {
        "year": "2024",
        "month": "02",
        "day": "",
        "date": "2024-02-01",
        "precision": "month",
        "ceiling": "2024-02-29",
        "source": "MEDLINE_DP",
        "raw": "2024 Feb",
    }
    exact_first = core._parse_medline_date("2024 Feb 2", source="MEDLINE_DP")
    assert exact_first["date"] == "2024-02-02"
    assert exact_first["precision"] == "day"

    resolved = core._resolve_target_publication_date(
        {"DEP": "20231215", "DP": "2024 Feb"}
    )
    assert resolved["date"] == "2023-12-15"
    assert resolved["precision"] == "day"
    assert resolved["source"] == "MEDLINE_DEP"

    print_first = core._resolve_target_publication_date(
        {"DEP": "20240315", "DP": "2024 Jan"}
    )
    assert print_first["date"] == "2024-01-01"
    assert print_first["precision"] == "month"
    assert print_first["source"] == "MEDLINE_DP"

    impossible = core._parse_medline_date("20240231", source="MEDLINE_DEP")
    assert impossible["date"] == ""
    assert impossible["ceiling"] == ""


def test_candidate_query_always_has_per_target_publication_ceiling():
    bounded = core._with_publication_ceiling("cardiotoxicity", "2024-06-30")
    assert "cardiotoxicity" in bounded
    assert '"2024/06/30"[Date - Publication]' in bounded
    assert "3000" not in bounded


def test_known_citation_can_never_be_rediscovered_as_negative():
    refs = ["111", "222"]
    details = {
        "title": "A cardio meta-analysis",
        "reference_pmids": refs,
        "pmid": "999",
        "target_meta_year": "2024",
        "target_meta_month": "06",
        "target_meta_pub_date": "2024-06-15",
        "target_meta_pub_date_precision": "day",
        "target_meta_pub_date_ceiling": "2024-06-15",
        "target_meta_pub_date_source": "MEDLINE_DEP",
        "target_meta_article_types": "Meta-Analysis",
    }

    fetch_calls = 0

    def fake_fetch(pmids, seen, timeout_seconds, batch_size):
        nonlocal fetch_calls
        fetch_calls += 1
        if fetch_calls == 1:
            # PMID 222 is cited but fails the reference full-text fetch.
            return {"111": _dated_sections("cited paper", "111")}
        return {"333": _dated_sections("hard negative", "333")}

    def fake_search(query, exclude_pmids, max_results, publication_ceiling):
        assert "222" in exclude_pmids
        assert publication_ceiling == "2024-06-15"
        return ["333"]

    with patch.object(core, "MIN_REFS_TOTAL", 1), \
         patch.object(core, "MIN_USABLE_REFS", 1), \
         patch.object(core, "NONREF_MULTIPLIER", 1), \
         patch.object(core, "NONREF_ACCEPT_FRACTION", 1.0), \
         patch.object(core, "get_paper_details", return_value=details), \
         patch.object(core, "generate_research_question", return_value="RQ"), \
         patch.object(core, "generate_search_query", return_value="query"), \
         patch.object(core, "_fetch_sections_for_pmids", side_effect=fake_fetch), \
         patch.object(core, "search_similar_papers", side_effect=fake_search):
        rows = core.process_meta_analysis(meta_id=1, pmid="999")

    assert [row[-1] for row in rows] == [1, 0]
    assert rows[0][core.CSV_HEADER.index("pmid")] == "111"
    assert rows[1][core.CSV_HEADER.index("pmid")] == "333"


def test_temporal_policy_is_strict_for_both_labels():
    year_only = {
        "year": "2024", "month": "", "day": "",
        "pub_date": "2024-01-01", "pub_date_precision": "year",
    }
    assert core._candidate_is_temporally_valid(
        year_only, target_boundary="2024-06-30", cited=False
    ) == (False, "candidate_not_certainly_available_by_target_publication")
    assert core._candidate_is_temporally_valid(
        year_only, target_boundary="2024-06-30", cited=True
    ) == (False, "candidate_not_certainly_available_by_target_publication")

    later = {
        "year": "2025", "month": "01", "day": "02",
        "pub_date": "2025-01-02", "pub_date_precision": "day",
    }
    accepted, reason = core._candidate_is_temporally_valid(
        later, target_boundary="2024-06-30", cited=True
    )
    assert accepted is False
    assert reason == "candidate_not_certainly_available_by_target_publication"
