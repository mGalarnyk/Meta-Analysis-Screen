"""TDD for dataset_builder's resume behavior: a build interrupted mid-run
must not reprocess already-terminal (committed/skipped/dropped) target
meta-analyses on the next invocation, must continue meta_id numbering
without collisions, and must thread an LLMCache into process_meta_analysis
so any Ollama calls already made get replayed rather than re-asked.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from meta_screening import dataset_builder
from meta_screening.progress_ledger import ProgressLedger


def _minimal_config():
    return {
        "paths": {"raw_csv": "raw.csv", "split_dir": "splits", "oa_file_list": "oa.csv"},
        "llm": {"provider": "ollama", "model": "llama3", "temperature": 0.0, "seed": 42},
        "retrieval": {"timeout": 30, "batch_size": 10},
        "entrez": {},
        "split": {"val_frac": 0.15, "test_frac": 0.15, "seed": 42, "min_meta_analyses_per_topic": 1},
        "dataset": {"target_meta_cutoff": "2024-01-01"},
        "topics": [
            {
                "topic_id": "t1",
                "topic_name": "Topic One",
                "topic_research_question": "irrelevant",
                "target_meta_query": "cancer",
                "target_title_required_any": ["cardio"],
            }
        ],
    }


def _details(pmid, title="Accepted title cardio"):
    return {
        "title": title,
        "reference_pmids": [str(i) for i in range(20)],
        "pmid": pmid,
        "target_meta_year": "2024",
        "target_meta_month": "01",
        "target_meta_pub_date": "2024-06-01",
        "target_meta_pub_date_precision": "day",
        "target_meta_pub_date_ceiling": "2024-06-01",
        "target_meta_pub_date_source": "MEDLINE_DEP",
        "target_meta_pub_date_raw": "20240601",
        "target_meta_article_types": "",
    }


def test_target_query_always_intersects_configured_cutoff():
    bounded = dataset_builder._with_target_date_filter(
        'cardio AND ("2020"[Date - Publication] : "2022"[Date - Publication])',
        "2024-01-01",
    )
    assert '"2024/01/01"[Date - Publication]' in bounded
    assert '"2020"[Date - Publication]' in bounded


def _run_build(tmp_path, monkeypatch, pmids, details_by_pmid, process_result_by_pmid, overwrite=False):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    monkeypatch.delenv("NCBI_API_KEY", raising=False)

    def fake_process(meta_id, pmid, **kwargs):
        return process_result_by_pmid.get(pmid, [])

    with patch.object(dataset_builder.core, "load_oa_index", return_value=True), \
         patch.object(dataset_builder.core, "_oa_index_loaded", True), \
         patch.object(dataset_builder.core, "search_meta_analyses", return_value=pmids), \
         patch.object(dataset_builder.core, "get_paper_details", side_effect=lambda p: details_by_pmid.get(p)), \
         patch.object(dataset_builder.core, "process_meta_analysis", side_effect=fake_process) as mock_process, \
         patch("meta_screening.prepare_dataset.prepare_dataset", return_value={}):
        cfg = _minimal_config()
        report = dataset_builder.build_dataset(
            cfg=cfg,
            output_file=tmp_path / "raw.csv",
            split_dir=tmp_path / "splits",
            num_per_topic=10,
            overwrite=overwrite,
        )
    return report, mock_process


def test_fresh_run_processes_all_and_writes_ledger(tmp_path, monkeypatch):
    pmids = ["100", "200"]
    details = {p: _details(p) for p in pmids}
    results = {"100": [["row1"]], "200": [["row2"]]}

    report, mock_process = _run_build(tmp_path, monkeypatch, pmids, details, results)

    assert mock_process.call_count == 2
    ledger = ProgressLedger(tmp_path / "splits" / "checkpoint" / "progress.jsonl")
    assert ledger.status("100") == "committed"
    assert ledger.status("200") == "committed"
    assert ledger.get("100")["meta_id"] == 1
    assert ledger.get("200")["meta_id"] == 2
    assert report["llm_generation"] == {
        "provider": "ollama",
        "model": "llama3",
        "temperature": 0.0,
        "seed": 42,
    }
    assert mock_process.call_args_list[0].kwargs["details"] is details["100"]


def test_resumed_run_skips_already_committed_pmid(tmp_path, monkeypatch):
    pmids = ["100", "200"]
    details = {p: _details(p) for p in pmids}
    results = {"100": [["row1"]], "200": [["row2"]]}

    # First run: both succeed.
    _run_build(tmp_path, monkeypatch, pmids, details, results)

    # Second "run" (simulating a resume after crash): process_meta_analysis
    # must not be called again for either -- both are already terminal.
    _, mock_process = _run_build(tmp_path, monkeypatch, pmids, details, results)
    assert mock_process.call_count == 0


def test_resume_refuses_changed_llm_generation_settings(tmp_path, monkeypatch):
    import pytest

    _run_build(
        tmp_path,
        monkeypatch,
        ["100"],
        {"100": _details("100")},
        {"100": [["row1"]]},
    )
    cfg = _minimal_config()
    cfg["llm"]["seed"] = 99
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")

    with pytest.raises(SystemExit, match="Checkpoint configuration mismatch"):
        dataset_builder.build_dataset(
            cfg=cfg,
            output_file=tmp_path / "raw.csv",
            split_dir=tmp_path / "splits",
            num_per_topic=10,
            overwrite=False,
        )


def test_resumed_run_only_processes_the_new_pmid_and_continues_meta_id(tmp_path, monkeypatch):
    # First run: only PMID 100 is discovered and committed.
    _run_build(tmp_path, monkeypatch, ["100"], {"100": _details("100")}, {"100": [["row1"]]})

    # Second run: PMID 100 (already done) plus a new PMID 200 show up in search results.
    pmids = ["100", "200"]
    details = {"100": _details("100"), "200": _details("200")}
    results = {"200": [["row2"]]}
    report, mock_process = _run_build(tmp_path, monkeypatch, pmids, details, results)

    assert mock_process.call_count == 1
    called_pmid = mock_process.call_args.kwargs.get("pmid") or mock_process.call_args.args[1]
    assert called_pmid == "200"

    ledger = ProgressLedger(tmp_path / "splits" / "checkpoint" / "progress.jsonl")
    assert ledger.get("100")["meta_id"] == 1
    assert ledger.get("200")["meta_id"] == 2  # continues, doesn't collide with meta_id 1
    assert report["successful_target_meta_analyses"] == 2
    assert [item["target_meta_pmid"] for item in report["target_date_provenance"]] == [
        "100",
        "200",
    ]
    assert report["topic_reports"][0]["successful_meta_analyses"] == 2
    assert report["topic_reports"][0]["rows"] == 2
    assert report["topic_reports"][0]["successful_meta_analyses_this_invocation"] == 1
    assert report["topic_reports"][0]["rows_this_invocation"] == 1


def test_gate_rejected_pmid_is_marked_skipped_and_not_reprocessed_on_resume(tmp_path, monkeypatch):
    pmids = ["300"]
    # Matches the required term ("cardio") but also an exclusion term, so the
    # rejection reason is specifically the exclusion, not a plain non-match.
    details = {"300": _details("300", title="Cardio study but unrelated to scope")}

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    cfg = _minimal_config()
    cfg["topics"][0]["target_title_exclude_any"] = ["unrelated"]

    import pytest

    # Every candidate is gate-rejected, so no raw CSV is ever created --
    # build_dataset() correctly raises SystemExit for that. The ledger write
    # happens during the loop, before that final check.
    with patch.object(dataset_builder.core, "load_oa_index", return_value=True), \
         patch.object(dataset_builder.core, "_oa_index_loaded", True), \
         patch.object(dataset_builder.core, "search_meta_analyses", return_value=pmids), \
         patch.object(dataset_builder.core, "get_paper_details", side_effect=lambda p: details.get(p)), \
         patch.object(dataset_builder.core, "process_meta_analysis") as mock_process, \
         pytest.raises(SystemExit):
        dataset_builder.build_dataset(
            cfg=cfg, output_file=tmp_path / "raw.csv", split_dir=tmp_path / "splits",
            num_per_topic=10, overwrite=False,
        )
    assert mock_process.call_count == 0  # gate rejected before process_meta_analysis

    ledger = ProgressLedger(tmp_path / "splits" / "checkpoint" / "progress.jsonl")
    assert ledger.status("300") == "skipped:topic_gate:matched_exclusion_term"

    # Resume: gate check (and get_paper_details) must not run again either.
    with patch.object(dataset_builder.core, "load_oa_index", return_value=True), \
         patch.object(dataset_builder.core, "_oa_index_loaded", True), \
         patch.object(dataset_builder.core, "search_meta_analyses", return_value=pmids), \
         patch.object(dataset_builder.core, "get_paper_details") as mock_details, \
         patch.object(dataset_builder.core, "process_meta_analysis") as mock_process2, \
         pytest.raises(SystemExit):
        dataset_builder.build_dataset(
            cfg=cfg, output_file=tmp_path / "raw.csv", split_dir=tmp_path / "splits",
            num_per_topic=10, overwrite=False,
        )
    assert mock_details.call_count == 0
    assert mock_process2.call_count == 0


def test_dropped_pmid_is_marked_dropped(tmp_path, monkeypatch):
    import pytest

    pmids = ["400"]
    details = {"400": _details("400")}
    results = {}  # process_meta_analysis returns [] -> dropped

    # No rows ever get committed, so build_dataset() correctly raises
    # SystemExit ("no raw CSV was created") -- that's expected here.
    with pytest.raises(SystemExit):
        _run_build(tmp_path, monkeypatch, pmids, details, results)

    ledger = ProgressLedger(tmp_path / "splits" / "checkpoint" / "progress.jsonl")
    assert ledger.status("400").startswith("dropped")


def test_skip_report_is_written_to_the_actual_split_dir_not_the_config_value(tmp_path, monkeypatch):
    """Regression: _write_skip_report used to re-read cfg["paths"]["split_dir"]
    (here, the relative literal "splits") instead of the split_dir the caller
    actually passed in, silently misdirecting the report and polluting the
    current working directory."""
    import pytest

    pmids = ["300"]
    details = {"300": _details("300", title="Cardio study but unrelated to scope")}

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    cfg = _minimal_config()
    cfg["topics"][0]["target_title_exclude_any"] = ["unrelated"]

    real_split_dir = tmp_path / "actual_splits"
    with patch.object(dataset_builder.core, "load_oa_index", return_value=True), \
         patch.object(dataset_builder.core, "_oa_index_loaded", True), \
         patch.object(dataset_builder.core, "search_meta_analyses", return_value=pmids), \
         patch.object(dataset_builder.core, "get_paper_details", side_effect=lambda p: details.get(p)), \
         patch.object(dataset_builder.core, "process_meta_analysis"), \
         pytest.raises(SystemExit):
        dataset_builder.build_dataset(
            cfg=cfg, output_file=tmp_path / "raw.csv", split_dir=real_split_dir,
            num_per_topic=10, overwrite=False,
        )

    assert (real_split_dir / "target_meta_skip_report.json").exists()
    assert not (Path.cwd() / "splits" / "target_meta_skip_report.json").exists()


def test_process_meta_analysis_receives_a_cache(tmp_path, monkeypatch):
    pmids = ["500"]
    details = {"500": _details("500")}
    results = {"500": [["row1"]]}

    _, mock_process = _run_build(tmp_path, monkeypatch, pmids, details, results)
    _, kwargs = mock_process.call_args
    assert kwargs.get("cache") is not None


def test_overwrite_clears_checkpoint_so_everything_reprocesses(tmp_path, monkeypatch):
    pmids = ["600"]
    details = {"600": _details("600")}
    results = {"600": [["row1"]]}

    _run_build(tmp_path, monkeypatch, pmids, details, results)
    ledger = ProgressLedger(tmp_path / "splits" / "checkpoint" / "progress.jsonl")
    assert ledger.status("600") == "committed"

    # --overwrite should wipe checkpoint state too, not just the raw CSV.
    _, mock_process = _run_build(tmp_path, monkeypatch, pmids, details, results, overwrite=True)
    assert mock_process.call_count == 1
