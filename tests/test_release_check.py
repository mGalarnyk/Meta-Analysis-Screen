import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from meta_screening.compare_runs import compare_runs
from meta_screening import dataset_builder
from meta_screening.release_check import (
    LABEL_DEFINITIONS,
    TASK_DEFINITION,
    _count_null_text_sentinels,
    _validate_parquet_against_target_provenance,
)
from meta_screening import release_check


def test_release_gate_task_and_label_contract_matches_builder():
    assert TASK_DEFINITION == dataset_builder.TASK_DEFINITION
    assert LABEL_DEFINITIONS == {
        "1": dataset_builder.POSITIVE_LABEL_DEFINITION,
        "0": dataset_builder.NEGATIVE_LABEL_DEFINITION,
    }


def test_topic_coverage_counts_only_clean_reviews_with_both_labels(tmp_path):
    rows = [
        {"target_meta_pmid": "1", "topic_id": "covered", "label": "0"},
        {"target_meta_pmid": "1", "topic_id": "covered", "label": "1"},
        {"target_meta_pmid": "2", "topic_id": "single_label", "label": "0"},
    ]
    for split in ("train", "validation", "test"):
        pq.write_table(pa.Table.from_pylist(rows if split == "train" else [], schema=pa.Table.from_pylist(rows).schema),
                       tmp_path / f"{split}_clean.parquet")
    report = release_check.clean_topic_coverage(
        tmp_path, ["covered", "single_label", "absent"], parquet=True,
        minimum_reviews_per_topic=1, require_each_split=False,
    )
    assert report["passed"] is False
    assert report["underpowered_topics"] == {"single_label": 0, "absent": 0}
    assert report["splits"]["train"]["covered"] == {
        "both_label_reviews": 1, "label_counts": {"0": 1, "1": 1},
    }
    assert report["splits"]["train"]["single_label"]["both_label_reviews"] == 0
    assert report["missing_topics_by_split"]["validation"] == ["covered", "single_label", "absent"]


def test_clean_coverage_requires_heldout_topic_presence_for_full_release(tmp_path):
    rows = pa.table({"target_meta_pmid": ["1", "1"], "topic_id": ["topic", "topic"], "label": ["0", "1"]})
    for split in ("train", "validation", "test"):
        pq.write_table(rows if split == "train" else rows.slice(0, 0), tmp_path / f"{split}_clean.parquet")
    report = release_check.clean_topic_coverage(tmp_path, ["topic"], parquet=True,
        minimum_reviews_per_topic=1, require_each_split=True,
    )
    assert report["passed"] is False
    assert report["missing_topics_by_split"] == {"validation": ["topic"], "test": ["topic"]}
    assert report["underpowered_topics"] == {}


def test_release_gate_detects_literal_missing_value_text(tmp_path: Path):
    path = tmp_path / "split.parquet"
    pq.write_table(
        pa.table({"abstract": [None, "nan", "A real abstract."], "methods": ["", "", "None"]}),
        path,
    )

    assert _count_null_text_sentinels(path) == {"abstract": 1, "methods": 1}


def test_release_gate_uses_exact_target_date_provenance(tmp_path: Path):
    path = tmp_path / "split.parquet"
    pq.write_table(
        pa.table(
            {
                "meta_id": ["1", "1"],
                "target_meta_pmid": ["review-1", "review-1"],
                "target_meta_pub_date": ["2024-06-01", "2024-06-01"],
                "pmid": ["positive", "negative"],
                "label": ["1", "0"],
                "pub_date": ["2024-06-01", "2024-06-15"],
                "pub_date_precision": ["day", "day"],
            }
        ),
        path,
    )
    provenance = [
        {
            "meta_id": 1,
            "target_meta_pmid": "review-1",
            "normalized_date": "2024-06-01",
            "floor": "2024-06-01",
            "precision": "day",
            "ceiling": "2024-06-01",
            "source": "MEDLINE_DEP",
            "raw": "20240601",
        }
    ]

    report = _validate_parquet_against_target_provenance(path, provenance)
    assert report["passed"] is False
    assert report["negative_candidates_not_certainly_available_by_target"] == 1
    assert report["positive_candidates_not_certainly_available_by_target"] == 0


def _write_run(root: Path, pmid_suffix: str) -> None:
    root.mkdir()
    for split in ["train", "validation", "test"]:
        pq.write_table(
            pa.table(
                {
                    "target_meta_pmid": [f"review-{split}"],
                    "pmid": [f"paper-{pmid_suffix}-{split}"],
                    "label": ["1"],
                    "topic_id": ["topic"],
                }
            ),
            root / f"{split}_clean.parquet",
        )


def test_compare_runs_reports_snapshot_overlap(tmp_path: Path):
    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    _write_run(baseline, "same")
    _write_run(candidate, "same")

    report = compare_runs(baseline, candidate)

    assert report["baseline"]["rows"] == 3
    assert report["candidate"]["rows"] == 3
    assert report["review_overlap"]["jaccard"] == 1.0
    assert report["pair_overlap"]["all"]["jaccard"] == 1.0
    assert report["llm_response_determinism"]["available"] is False


def test_compare_runs_measures_llm_cache_response_determinism(tmp_path: Path):
    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    _write_run(baseline, "same")
    _write_run(candidate, "same")
    for split_dir in [baseline, candidate]:
        cache = split_dir / "checkpoint" / "llm_cache.jsonl"
        cache.parent.mkdir(parents=True)
        records = [
            {
                "key": "100:research_question",
                "prompt_hash": "same-rq-prompt",
                "model": "llama3",
                "response": "What is the question?",
            },
            {
                "key": "100:search_query:0",
                "prompt_hash": "same-query-prompt",
                "model": "llama3",
                "response": "query A" if split_dir == baseline else "query B",
            },
        ]
        cache.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    result = compare_runs(baseline, candidate)["llm_response_determinism"]
    assert result["available"] is True
    assert result["identical_prompt_and_model_keys"] == 2
    assert result["identical_responses"] == 1
    assert result["different_responses"] == 1
    assert result["exact_response_rate_for_identical_prompts"] == 0.5
    assert result["by_role"]["research_question"]["exact_response_rate"] == 1.0
    assert result["by_role"]["search_query"]["exact_response_rate"] == 0.0
