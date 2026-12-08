import pandas as pd
import pytest

from meta_screening.prepare_dataset import (
    _candidate_is_evidence_synthesis,
    _candidate_temporal_integrity,
    _norm_article_type,
    _strip_citation_markers,
    _strip_table_blocks,
    _target_publication_ceiling,
    prepare_dataset,
)


def test_missing_scalars_are_not_serialized_as_nan_text():
    missing_values = [None, float("nan"), pd.NA]

    for value in missing_values:
        assert _norm_article_type(value) == ""
        assert _strip_citation_markers(value) == ""
        assert _strip_table_blocks(value) == ""

    row = pd.Series({"article_type_norm": "research-article", "title": pd.NA})
    assert _candidate_is_evidence_synthesis(row) is False


def test_citation_and_table_cleaning_behavior_is_unchanged_for_text():
    assert _strip_citation_markers("Result [12, 13] remains.") == "Result remains."
    assert _strip_table_blocks("Before [TABLE: omitted] after") == "Before after"


def test_temporal_integrity_requires_certain_availability_for_both_labels():
    assert str(_target_publication_ceiling("2024-01-01", "").date()) == "2024-12-31"
    assert str(_target_publication_ceiling("2024-02-01", "02").date()) == "2024-02-29"
    rows = pd.DataFrame(
        [
            {
                "meta_id": "1", "target_meta_pmid": "t1", "pmid": "p1",
                "target_meta_pub_date": "2024-06-15", "pub_date": "2024-01-01",
                "pub_date_precision": "year", "label": 1,
            },
            {
                "meta_id": "1", "target_meta_pmid": "t1", "pmid": "p2",
                "target_meta_pub_date": "2024-06-15", "pub_date": "2024-01-01",
                "pub_date_precision": "year", "label": 0,
            },
            {
                "meta_id": "1", "target_meta_pmid": "t1", "pmid": "p3",
                "target_meta_pub_date": "2024-06-15", "pub_date": "2025-01-01",
                "pub_date_precision": "day", "label": 1,
            },
        ]
    )
    report = _candidate_temporal_integrity(rows)
    assert report["passed"] is False
    assert report["negative_candidates_not_certainly_available_by_target"] == 1
    assert report["positive_candidates_not_certainly_available_by_target"] == 2


def test_candidate_evidence_syntheses_follow_same_policy_in_all_splits(tmp_path):
    raw = tmp_path / "raw.csv"
    split_dir = tmp_path / "splits"
    records = []
    for index in range(3):
        for label in [0, 1]:
            records.append(
                {
                    "meta_id": str(index + 1),
                    "topic_id": "topic",
                    "topic_name": "Topic",
                    "topic_research_question": "Which papers are relevant?",
                    "topic_query": "query",
                    "llm_model": "llama3",
                    "label": str(label),
                    "article_type": "review-article",
                    "target_meta_pmid": f"target-{index}",
                    "target_meta_title": f"Target review {index}",
                    "target_meta_pub_date": "2024-06-15",
                    "research_question": f"Question {index}?",
                    "pmid": f"candidate-{index}-{label}",
                    "title": f"Systematic review candidate {index}-{label}",
                    "abstract": "A" * 200,
                    "introduction": "B" * 600,
                    "full_text": "A" * 200 + "\n" + "B" * 600,
                    "year": "2023",
                    "month": "05",
                    "day": "10",
                    "pub_date": "2023-05-10",
                    "pub_date_precision": "day",
                }
            )
    pd.DataFrame(records).to_csv(raw, index=False)

    report = prepare_dataset(
        input_csv=raw,
        out_dir=split_dir,
        cutoff="2024-01-01",
        seed=42,
        min_meta_analyses_per_topic=3,
    )

    clean_frames = [
        pd.read_csv(split_dir / f"{split}_clean.csv", dtype=str)
        for split in ["train", "validation", "test"]
    ]
    assert sum(len(frame) for frame in clean_frames) == 6
    assert all(set(frame["candidate_is_evidence_synthesis"]) == {"True"} for frame in clean_frames)
    assert report["rules"]["candidate_evidence_synthesis_policy"] == "retained_and_flagged_uniformly"
    assert "train_excluded_evidence_synthesis_csv" not in report["paths"]


def _valid_raw_records() -> pd.DataFrame:
    records = []
    for index in range(3):
        for label in [0, 1]:
            records.append(
                {
                    "meta_id": str(index + 1),
                    "topic_id": "topic",
                    "topic_name": "Topic",
                    "topic_research_question": "Which papers are relevant?",
                    "topic_query": "query",
                    "llm_model": "llama3",
                    "label": str(label),
                    "article_type": "research-article",
                    "target_meta_pmid": f"target-{index}",
                    "target_meta_title": f"Target review {index}",
                    "target_meta_pub_date": "2024-06-15",
                    "research_question": f"Question {index}?",
                    "pmid": f"candidate-{index}-{label}",
                    "title": f"Candidate {index}-{label}",
                    "abstract": "A" * 200,
                    "introduction": "B" * 600,
                    "full_text": "A" * 200 + "\n" + "B" * 600,
                    "year": "2023",
                    "month": "05",
                    "day": "10",
                    "pub_date": "2023-05-10",
                    "pub_date_precision": "day",
                }
            )
    return pd.DataFrame(records)


def test_prepare_dataset_refuses_to_coerce_missing_label_to_negative(tmp_path):
    raw = tmp_path / "raw.csv"
    records = _valid_raw_records()
    records.loc[0, "label"] = ""
    records.to_csv(raw, index=False)

    with pytest.raises(ValueError, match="refusing to coerce invalid values"):
        prepare_dataset(
            input_csv=raw,
            out_dir=tmp_path / "splits",
            cutoff="2024-01-01",
            min_meta_analyses_per_topic=3,
        )


def test_prepare_dataset_refuses_duplicate_candidate_grain(tmp_path):
    raw = tmp_path / "raw.csv"
    records = _valid_raw_records()
    records = pd.concat([records, records.iloc[[0]]], ignore_index=True)
    records.to_csv(raw, index=False)

    with pytest.raises(ValueError, match=r"Duplicate \(meta_id, pmid\)"):
        prepare_dataset(
            input_csv=raw,
            out_dir=tmp_path / "splits",
            cutoff="2024-01-01",
            min_meta_analyses_per_topic=3,
        )


def test_only_biomedical_profile_is_supported(tmp_path):
    raw = tmp_path / 'raw.csv'
    _valid_raw_records().to_csv(raw, index=False)
    with pytest.raises(ValueError, match='Only the biomed benchmark profile'):
        prepare_dataset(input_csv=raw, out_dir=tmp_path / 'out', cutoff='2024-01-01',
                        benchmark_profile='title_abstract')


def test_frozen_manifest_preserves_group_assignments(tmp_path):
    raw = tmp_path / "raw.csv"
    frame = _valid_raw_records()
    frame.to_csv(raw, index=False)
    manifest = tmp_path / "manifest.csv"
    groups = frame[["meta_id", "topic_id", "target_meta_pmid"]].drop_duplicates()
    groups["split"] = ["test", "train", "validation"]
    groups.to_csv(manifest, index=False)
    report = prepare_dataset(raw, tmp_path / "out", "2024-01-01", split_manifest=manifest)
    for name in ("train", "validation", "test"):
        rows = pd.read_csv(tmp_path / "out" / f"{name}_clean.csv", dtype=str)
        assert set(rows["meta_id"]) == set(groups.loc[groups.split == name, "meta_id"])
    assert report["split_manifest_sha256"]


@pytest.mark.parametrize("mutation", ["missing", "extra", "duplicate", "wrong_target", "wrong_topic", "invalid_split"])
def test_frozen_manifest_refuses_changed_or_ambiguous_cohort(tmp_path, mutation):
    raw = tmp_path / "raw.csv"
    frame = _valid_raw_records()
    frame.to_csv(raw, index=False)
    groups = frame[["meta_id", "topic_id", "target_meta_pmid"]].drop_duplicates()
    groups["split"] = ["test", "train", "validation"]
    if mutation == "missing": groups = groups.iloc[:-1]
    if mutation == "extra": groups = pd.concat([groups, pd.DataFrame([{**groups.iloc[0].to_dict(), "meta_id": "999"}])])
    if mutation == "duplicate": groups = pd.concat([groups, groups.iloc[:1]])
    if mutation == "wrong_target": groups.iloc[0, groups.columns.get_loc("target_meta_pmid")] = "other"
    if mutation == "wrong_topic": groups.iloc[0, groups.columns.get_loc("topic_id")] = "other"
    if mutation == "invalid_split": groups.iloc[0, groups.columns.get_loc("split")] = "other"
    manifest = tmp_path / "manifest.csv"
    groups.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="Frozen split manifest"):
        prepare_dataset(raw, tmp_path / "out", "2024-01-01", split_manifest=manifest)
