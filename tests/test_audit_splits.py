from __future__ import annotations

import pandas as pd

from meta_screening.audit_splits import split_summary


def _rows() -> pd.DataFrame:
    common = {
        "meta_id": "1",
        "target_meta_pmid": "target-1",
        "topic_id": "topic",
        "research_question": "Which papers are relevant?",
        "target_meta_title": "Target review",
        "target_meta_pub_date": "2024-06-15",
        "title": "Candidate",
        "article_type": "research-article",
        "article_type_norm": "research-article",
        "benchmark_usable_strict": "True",
        "candidate_is_evidence_synthesis": "False",
        "pub_date_precision": "day",
    }
    return pd.DataFrame(
        [
            {**common, "pmid": "positive", "label": "1", "pub_date": "2023-01-02"},
            {**common, "pmid": "negative", "label": "0", "pub_date": "2023-02-03"},
        ]
    )


def test_split_summary_records_temporal_label_and_pool_invariants():
    summary = split_summary("test_clean", _rows(), "2024-01-01")
    assert summary["candidate_temporal_integrity"]["passed"] is True
    assert summary["meta_ids_without_positive"] == []
    assert summary["meta_ids_without_negative"] == []
    assert summary["candidate_pool_rows_per_meta"] == {"min": 2, "median": 2.0, "max": 2}
    assert summary["positive_rate"] == 0.5


def test_split_summary_flags_post_target_negative():
    rows = _rows()
    rows.loc[rows["label"] == "0", "pub_date"] = "2025-01-01"
    summary = split_summary("test_clean", rows, "2024-01-01")
    temporal = summary["candidate_temporal_integrity"]
    assert temporal["passed"] is False
    assert temporal["negative_candidates_not_certainly_available_by_target"] == 1


def test_split_summary_marks_empty_input_as_failure_condition():
    summary = split_summary("test_clean", pd.DataFrame(), "2024-01-01")
    assert summary["rows"] == 0
    assert summary["empty_or_missing_split"] is True


def _smoke_files(tmp_path):
    raw = tmp_path / "raw.csv"
    splits = tmp_path / "splits"
    splits.mkdir()
    rows = _rows()
    rows.to_csv(raw, index=False)
    for name in ["train", "train_clean", "validation", "validation_clean", "test", "test_clean"]:
        (rows if name.startswith("train") else rows.iloc[:0]).to_csv(splits / f"{name}.csv", index=False)
    return ["--raw", str(raw), "--split-dir", str(splits), "--out", str(splits / "audit_report.json")]


def test_smoke_allows_empty_held_out_splits_but_release_stays_strict(tmp_path):
    import json
    from meta_screening.audit_splits import main
    argv = _smoke_files(tmp_path)
    assert main(argv + ["--smoke"]) == 0
    report = json.loads((tmp_path / "splits/audit_report.json").read_text())
    assert report["validation_profile"] == "smoke"
    assert report["release_eligible"] is False
    assert main(argv) == 1


def test_smoke_does_not_allow_missing_split_files_or_bad_dates(tmp_path):
    from meta_screening.audit_splits import main
    argv = _smoke_files(tmp_path)
    path = tmp_path / "splits/test.csv"
    original = path.read_text()
    path.unlink()
    assert main(argv + ["--smoke"]) == 1
    path.write_text(original)
    bad = _rows()
    bad.loc[bad['label'] == '0', 'pub_date'] = '2025-01-01'
    bad.to_csv(tmp_path / 'splits/train.csv', index=False)
    assert main(argv + ["--smoke"]) == 1
