"""Offline release workflow using synthetic text, never a live provider."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from meta_screening import generation_review
from meta_screening.excel_exports import RELEASE_COLUMNS, create_manual_review
from meta_screening.release_artifacts import (
    csv_to_canonical_parquet,
    parquet_to_excel_preview,
)
from meta_screening.provenance import _package_code_sha256
from meta_screening.verify_generation import verify


def test_canonical_export_review_and_final_verification(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    rows = []
    for index, split in enumerate(["train", "validation", "test"]):
        records = []
        for i in range(50):
            record = dict.fromkeys(RELEASE_COLUMNS, "")
            text = f"Abstract {index}-{i}.\nMethods [95% interval].\nResults retained."
            record.update(
                topic_id="fixture",
                topic_name="Synthetic topic",
                meta_id=str(index),
                target_meta_pmid=str(900000000 + index),
                target_meta_title="Synthetic review",
                pmid=str(950000000 + index * 100 + i),
                pmcid=str(950000000 + index * 100 + i),
                label=str(i % 2),
                full_text=text,
                full_text_chars=str(len(text)),
                abstract=f"Abstract {index}-{i}.",
                methods="Methods [95% interval].",
                results="Results retained.",
            )
            records.append(record)
        frame = pd.DataFrame(records, columns=RELEASE_COLUMNS)
        frame.to_csv(splits / f"{split}_clean.csv", index=False)
        csv_to_canonical_parquet(
            splits / f"{split}_clean.csv", splits / f"{split}_clean.parquet"
        )
        parquet_to_excel_preview(
            splits / f"{split}_clean.parquet",
            splits / f"{split}_clean_excel_preview.csv",
        )
        rows.extend(records)
    pd.DataFrame(rows).to_csv(tmp_path / "raw.csv", index=False)
    create_manual_review(splits, splits / "manual_debug_100_rows.csv")
    (splits / "dataset_ready_report.json").write_text('{"passed":true}')
    (splits / "run_provenance.json").write_text(
        json.dumps({"package": {"package_code_sha256": _package_code_sha256()[1]}})
    )
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/cardiology_three_topic.yaml").read_text()
    )
    (splits / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg))
    argv = ["--split-dir", str(splits), "--out", str(tmp_path / "manual_review")]
    assert generation_review.main(argv) == 0
    before = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in (tmp_path / "manual_review").rglob("*")
        if p.is_file()
    }
    assert generation_review.main(argv) == 0
    assert before == {
        p.relative_to(tmp_path): p.read_bytes()
        for p in (tmp_path / "manual_review").rglob("*")
        if p.is_file()
    }
    report = verify(tmp_path)
    assert report["passed"]
    assert (
        report["historical_files_preserved"] is None
    )  # No fictional historical input checks.
    assert report["manual_review_rows"] == report["balanced_review_rows"] == 100
    assert report["balanced_label_counts"] == {"1": 50, "0": 50}
    path = splits / "train_clean.parquet"
    changed = pd.read_parquet(path)
    changed.loc[0, "full_text"] += " altered"
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.Table.from_pandas(
            changed, schema=pq.read_schema(path), preserve_index=False
        ),
        path,
    )
    with pytest.raises(ValueError, match="source text changed"):
        verify(tmp_path)
