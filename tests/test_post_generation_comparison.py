"""Comparisons never repair outputs to match the reference."""
import json
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from meta_screening import compare_runs as comparison
from meta_screening.generation_quality import BuildAudit


compare_text = comparison.compare_text


def test_text_split_and_label_agreement_are_reported_separately(tmp_path):
    old,new=tmp_path/'old',tmp_path/'new'
    old.mkdir();new.mkdir()
    for index,name in enumerate(['train','validation','test']):
        row={key:'' for key in ['title','abstract','introduction','methods','results','discussion','conclusion','other','full_text']}
        row.update(target_meta_pmid=str(index),pmid=str(index+10),label='1',title='Source title',full_text='Exact text')
        pq.write_table(pa.Table.from_pylist([row]),old/f'{name}_clean.parquet')
        if name=='train':row['label']='0'
        if name=='test':row['full_text']='Different text'
        pq.write_table(pa.Table.from_pylist([row]),new/f'{name}_clean.parquet')
    report=compare_text(old,new)
    assert report['shared_identity_pairs']==3
    assert report['same_label_pairs']==2
    assert report['same_split_pairs']==3
    assert report['all_text_equal_pairs']==2
    assert report['different_text_fields']=={'full_text':1}


def test_pair_comparison_counts_label_drift_and_total_retention(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    rows = {
        old: [("1", "10", "1"), ("1", "20", "0"), ("1", "30", "0"), ("2", "10", "1")],
        new: [("1", "10", "1"), ("1", "20", "1"), ("1", "30", "0"), ("3", "10", "1")],
    }
    for path, pairs in rows.items():
        path.mkdir()
        for split in comparison.SPLITS:
            table = pa.table({
                key: pa.array(
                    [(*row, "topic")[index] for row in pairs] if split == "train" else [],
                    type=pa.string(),
                )
                for index, key in enumerate(comparison.COMPARE_COLUMNS)
            })
            pq.write_table(table, path / f"{split}_clean.parquet")

    report = comparison.compare_runs(old, new)
    assert report["baseline"]["labels"] == {"0": 2, "1": 2}
    assert report["candidate"]["labels"] == {"0": 1, "1": 3}
    assert report["pair_overlap"]["all_positive"]["candidate_recall_of_baseline"] == 0.5
    assert report["pair_overlap"]["all_negative"]["candidate_recall_of_baseline"] == 0.5
    assert report["pair_label_agreement"] == {
        "shared_identity_pairs": 3, "same_label_pairs": 2, "relabelled_pairs": 1,
    }


def test_recorded_inputs_distinguish_search_order_citations_and_decisions(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for directory in (old, new):
        audit = BuildAudit(directory / "quality")
        audit.save_source("target_search", ["topic-a"], json.dumps(
            ["1", "2"] if directory == old else ["2", "1"]
        ))
        audit.save_source("candidate_search", ["query", 0], json.dumps(
            {"Count": 2, "IdList": ["11", "12"] if directory == old else ["11", "13"]}
        ))
        audit.save_source("details", ["1", True], json.dumps({
            "reference_pmids": ["11", "14"], "metadata": directory.name,
        }))
        audit.save_source("details", ["2", True], json.dumps({
            "reference_pmids": ["11", "12"] if directory == old else ["12", "11"],
        }))
        for identity, prompt, settings, response in [
            ("1", "same", {"seed": 42}, '{"decision":"accept"}' if directory == old else '{"decision": "accept"}'),
            ("2", "same", {"seed": 42}, '{"decision":"reject"}' if directory == old else '{"decision":"accept"}'),
            ("3", "same", {"seed": 42 if directory == old else 123}, '{"decision":"accept"}'),
        ]:
            audit.record("llm_response", stage="target", identity=identity, model="model",
                         prompt_hash=prompt, settings=settings, response=response)

    report = comparison.compare_recorded_inputs(old, new, common_reviews={"1"})
    assert report["source_requests"]["target_search"]["changed_body_bytes"] == 1
    assert report["search_results"]["target_search"]["changed_order_same_membership"] == 1
    assert report["search_results"]["candidate_search"]["changed_membership"] == 1
    assert report["citations"]["all_shared_targets"] == {
        "shared_records": 2, "changed_order_same_membership": 1, "changed_membership": 0,
    }
    assert report["citations"]["common_retained_targets"]["shared_records"] == 1
    target = report["model_outputs"]["target"]
    assert target["matched_prompt_model_settings"] == 2
    assert target["different_response_bytes"] == 2
    assert target["different_response_json"] == 1
    assert target["different_decisions"] == 1

    source = next((new / "quality" / "sources").glob("candidate_search-*.data"))
    source.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        comparison.compare_recorded_inputs(old, new)


@pytest.mark.parametrize("pmid,label", [(None, "1"), ("10", "unknown")])
def test_pair_comparison_refuses_invalid_identity_or_label(tmp_path, pmid, label):
    path = tmp_path / "train_clean.parquet"
    pq.write_table(pa.table({
        "target_meta_pmid": ["1"], "pmid": pa.array([pmid], type=pa.string()),
        "label": [label], "topic_id": ["topic"],
    }), path)
    with pytest.raises(ValueError, match="Incomplete pair identity or invalid label"):
        comparison.compare_runs(tmp_path, tmp_path)
