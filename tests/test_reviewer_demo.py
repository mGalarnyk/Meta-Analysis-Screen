from pathlib import Path
import subprocess
import sys

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "reviewer_demo.py"


def test_reviewer_selects_two_pairs_and_validates_cached_predictions(tmp_path):
    # Synthetic unit-test fixture. The reviewer guide uses real benchmark rows.
    split = tmp_path / "validation.parquet"
    shared = {
        "target_meta_pmid": "42", "target_meta_title": "Review",
        "research_question": "Review question?", "meta_id": "3",
        "url": "https://pmc.ncbi.nlm.nih.gov/",
    }
    pd.DataFrame([
        {**shared, "pmid": pmid, "pmcid": f"PMC{pmid}", "label": label,
         "title": f"Paper {pmid}", "methods": f"Methods for {pmid}",
         "methods_llama3_tokens": "3"}
        for pmid, label in (("1", "1"), ("2", "1"), ("3", "0"))
    ]).to_parquet(split, index=False)
    predictions = tmp_path / "saved.csv"
    scores = pd.DataFrame([
        {"meta_id": "3", "pmid": pmid, "prompt_condition": "methods",
         "model_name": "fixture", "prompt_hash": "fixture", "gold_label": label,
         "predicted_label": label, "score": "0.5", "parsed_ok": "1",
         "candidate_truncated": "0", "error": ""}
        for pmid, label in (("1", "1"), ("3", "0"))
    ])
    scores.to_csv(predictions, index=False)
    export = tmp_path / "sample"
    cmd = [sys.executable, str(SCRIPT), str(split), "--condition", "methods",
           "--predictions", str(predictions)]
    result = subprocess.run([*cmd, "--export-dir", str(export)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Precomputed screening output" in result.stdout
    assert "Released Llama 3 token count: 3" in result.stdout
    assert "Methods for 1" in result.stdout
    assert pd.read_parquet(export / "review.parquet")["pmid"].tolist() == ["1", "3"]
    assert pd.read_csv(export / "candidates.csv")["prediction_source"].tolist() == ["saved CSV"] * 2

    scores.loc[1, "gold_label"] = "1"
    scores.to_csv(predictions, index=False)
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2
    assert "citation labels differ" in result.stderr
