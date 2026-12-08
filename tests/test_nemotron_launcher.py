"""Offline launcher controls; no downloads, live inference or dataset generation."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location(
    "run_nemotron", Path(__file__).resolve().parents[1] / "scripts/run_nemotron.py"
)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def demo_ready(root):
    files = ["raw.csv", *[f"splits/{s}_clean.parquet" for s in ("train", "validation", "test")]]
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mock canonical data")
    (root / "demo_ready_report.json").write_text(json.dumps({
        "passed": True, "validation_scope": "demo_integrity", "failures": [],
        "files": {name: launcher.sha(root / name) for name in files},
    }))


def baseline(tmp_path):
    from meta_screening.config_inputs import package_fingerprint
    from meta_screening.generation_quality import fingerprint

    root = tmp_path / "qwen"
    (root / "splits/checkpoint").mkdir(parents=True)
    cfg = yaml.safe_load((launcher.REPO / "configs/cardiology_three_topic.yaml").read_text())
    checkpoint = {"code_sha256": package_fingerprint(),
                  "configuration_sha256": fingerprint(cfg),
                  "num_meta_analyses_per_topic": 750}
    (root / "splits/checkpoint/run_config.json").write_text(json.dumps(checkpoint))
    (root / "splits/config_snapshot.yaml").write_text(yaml.safe_dump(cfg))
    (root / "splits/dataset_ready_report.json").write_text('{"passed": true}')
    (root / "independent_verification.json").write_text('{"passed": true}')
    return root, cfg, checkpoint


@pytest.mark.parametrize("report", ["splits/dataset_ready_report.json", "independent_verification.json"])
@pytest.mark.parametrize("value", [None, False, "true"])
def test_unfinished_qwen_blocks_before_download_or_output(tmp_path, monkeypatch, report, value):
    root, _, _ = baseline(tmp_path)
    if value is None:
        (root / report).unlink()
    else:
        (root / report).write_text(json.dumps({"passed": value}))
    monkeypatch.setattr(launcher, "run", lambda *a: pytest.fail("No subprocess allowed"))
    out = tmp_path / "nemotron"
    with pytest.raises(ValueError):
        launcher.main(["build", "--baseline", str(root), "--output-dir", str(out)])
    assert not out.exists()


def test_changed_baseline_implementation_blocks(tmp_path):
    root, _, checkpoint = baseline(tmp_path)
    checkpoint["code_sha256"] = "changed"
    (root / "splits/checkpoint/run_config.json").write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError, match="Package differs"):
        launcher.baseline_inputs(root)


def test_topic_pilot_runs_only_the_diagnostic_smoke_path(tmp_path, monkeypatch):
    from contextlib import nullcontext

    out = tmp_path / "diagnostic"
    calls = []
    monkeypatch.setattr(launcher, "upstream_host", lambda: "http://127.0.0.1:11434")
    monkeypatch.setattr(launcher, "baseline_inputs", lambda *_: pytest.fail("No baseline access"))
    monkeypatch.setattr(launcher, "model_digest", lambda _: "a" * 64)
    monkeypatch.setattr(launcher, "nemotron_api", lambda *args: nullcontext("http://127.0.0.1:1234"))
    monkeypatch.setattr(launcher, "execute", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert launcher.main([
        "pilot", "--output-dir", str(out), "--pilot-targets", "5", "--candidate-record-cap", "80",
    ]) == 0
    assert len(calls) == 1 and calls[0][0][1] == "smoke" and calls[0][0][3] == 5
    assert calls[0][1]["ollama_host"] == "http://127.0.0.1:1234"
    stored = yaml.safe_load((out / "smoke.yaml").read_text())
    assert [topic["topic_id"] for topic in stored["topics"]] == ["cardio_oncology"]
    assert stored["retrieval"]["nonref_search_max_records"] == 80
    assert stored["retrieval"]["min_nonrefs"] == 10


def test_topic_pilot_can_use_explicit_reviews_without_launching_a_build(tmp_path, monkeypatch):
    from contextlib import nullcontext

    calls = []
    monkeypatch.setattr(launcher, "upstream_host", lambda: "http://127.0.0.1:11434")
    monkeypatch.setattr(launcher, "model_digest", lambda _: "a" * 64)
    monkeypatch.setattr(launcher, "nemotron_api", lambda *args: nullcontext("http://127.0.0.1:1234"))
    monkeypatch.setattr(launcher, "execute", lambda *args, **kwargs: pytest.fail("No full builder"))
    monkeypatch.setattr(launcher, "run", lambda argv, *args, **kwargs: calls.append((argv, kwargs)))
    assert launcher.main([
        "pilot", "--output-dir", str(tmp_path / "targeted"), "--candidate-record-cap", "80",
        "--target-pmid", "123", "--target-pmid", "456",
    ]) == 0
    [call] = calls
    assert call[0][1:3] == ["-m", "meta_screening.quality_pilot"]
    assert call[0][-4:] == ["--target-pmid", "123", "--target-pmid", "456"]
    assert call[1]["ollama_host"] == "http://127.0.0.1:1234"


def test_explicit_review_diagnostic_processes_only_supplied_ids(tmp_path, monkeypatch):
    from meta_screening import quality_pilot

    cfg = yaml.safe_load((launcher.REPO / "configs/cardiology_three_topic.yaml").read_text())
    cfg["topics"] = [topic for topic in cfg["topics"] if topic["topic_id"] == "cardio_oncology"]
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    core = quality_pilot.core
    monkeypatch.setattr(core, "BUILD_AUDIT", None)
    monkeypatch.setattr(quality_pilot.builder, "_apply_config_to_core",
                        lambda _: {"model": cfg["llm"]["model"]})
    monkeypatch.setattr("ollama.list", lambda: {
        "models": [{"model": cfg["llm"]["model"], "digest": cfg["llm"]["expected_digest"]}],
    })
    monkeypatch.setattr(core, "load_oa_index", lambda **_: None)
    monkeypatch.setattr(core, "_oa_index_loaded", True)
    monkeypatch.setattr(core, "_oa_index", {"333": "3"})
    monkeypatch.setattr(core, "MIN_REFS_TOTAL", 1)
    monkeypatch.setattr(core, "MIN_USABLE_REFS", 1)
    monkeypatch.setattr(core, "search_meta_analyses", lambda *a, **kw: pytest.fail("No target search"))
    monkeypatch.setattr(quality_pilot.builder, "_title_gate_diagnostics", lambda *a: {"accepted": True})
    monkeypatch.setattr(quality_pilot, "ScopeVerifier", lambda *a: SimpleNamespace(
        target=lambda _: {"decision": "accept"},
    ))
    checked = []

    def paper(pmid):
        checked.append(pmid)
        return {"title": "Review", "reference_pmids": ["333"],
                "target_meta_pub_date": "2026-09-29", "target_meta_pub_date_precision": "day"}

    def build(meta_id, pmid, *, collection_report, **kwargs):
        assert kwargs["stop_at_minimum_nonrefs"] is True
        collection_report["accepted_negatives"] = 10
        return [["1"] * (len(core.CSV_HEADER) - 1) + [label] for label in (0, 1)]

    monkeypatch.setattr(core, "get_paper_details", paper)
    monkeypatch.setattr(core, "process_meta_analysis", build)
    out = tmp_path / "diagnostic"
    assert quality_pilot.main([
        "--config", str(config), "--out", str(out), "--stop-at-minimum-nonrefs",
        "--target-pmid", "123", "--target-pmid", "456",
    ]) == 0
    assert checked == ["123", "456"]
    assert not (out / "review_manifest.json").exists()
    targets = json.loads((out / "target_diagnostics.json").read_text())["targets"]
    assert targets["123"]["source_date"] == "2026-09-29"
    assert targets["456"]["negative_collection"]["accepted_negatives"] == 10


def test_independent_nemotron_build_pins_config_and_runs_all_topic_pilot(tmp_path, monkeypatch):
    from contextlib import nullcontext

    out = tmp_path / "independent"
    calls = []
    monkeypatch.setattr(launcher, "upstream_host", lambda: "http://127.0.0.1:11434")
    monkeypatch.setattr(launcher, "baseline_inputs", lambda *_: pytest.fail("No baseline access"))
    monkeypatch.setattr(launcher, "run", lambda *args: None)
    monkeypatch.setattr(launcher, "model_digest", lambda _: "a" * 64)
    monkeypatch.setattr(launcher, "nemotron_api", lambda *args: nullcontext("http://127.0.0.1:1234"))
    monkeypatch.setattr(launcher, "probe_model", lambda _: {"passed": True})
    monkeypatch.setattr(launcher, "execute", lambda *args, **kwargs: calls.append(args[1:4]))
    monkeypatch.setattr("ollama.Client", lambda **_: SimpleNamespace(show=lambda _: {}))
    argv = [
        "--config", "bundled:cardiology", "--num-per-topic", "1500",
        "--pilot-targets", "60", "--output-dir", str(out),
    ]
    assert launcher.main(["build", *argv]) == 0
    assert [(stage, cap) for stage, _, cap in calls] == [("smoke", 60), ("full", 1500)]
    assert len(yaml.safe_load((out / "smoke.yaml").read_text())["topics"]) == 3
    plan = json.loads((out / "plan.json").read_text())
    assert plan["input_mode"] == "independent_config"
    assert "baseline" not in plan and plan["full_targets_per_topic"] == 1500
    assert launcher.main(["resume", *argv]) == 0
    with pytest.raises(ValueError, match="preparation inputs differ"):
        launcher.main(["resume", *[str(1499) if a == "1500" else a for a in argv]])


def test_offline_inspection_reports_original_and_corrected_dates_without_writes(tmp_path, capsys):
    from meta_screening.generation_quality import BuildAudit

    splits = tmp_path / "arm" / "splits"
    checkpoint = splits / "checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "progress.jsonl").write_text(
        '{"target_pmid":"123","topic_id":"cardio_oncology","status":"dropped"}\n'
    )
    audit = BuildAudit(splits / "quality")
    audit.save_source("pubmed", "123", '{"TI":"Target","PMC":"PMC321","DEP":"20260929"}')
    audit.save_source("details", ["123", True], '{"reference_pmids":["234"]}')
    audit.save_source("target_dates", "123", '{"selected_date":"2026-01-01","precision":"year"}')
    audit.save_source("pmc", ["321", "432"], (
        '<articles><article><front><article-meta>'
        '<article-id pub-id-type="pmid">123</article-id>'
        '<article-id pub-id-type="pmc">321</article-id>'
        '<pub-date date-type="collection" publication-format="electronic"><year>2026</year></pub-date>'
        '<pub-date date-type="pub" publication-format="electronic" iso-8601-date="2026-09-29"/>'
        '</article-meta></front></article><article><front><article-meta>'
        '<article-id pub-id-type="pmid">234</article-id>'
        '<article-id pub-id-type="pmc">432</article-id>'
        '<pub-date pub-type="epub" iso-8601-date="2026-05-20"/>'
        '</article-meta></front></article></articles>'
    ))
    audit.record("scope_decision", identity="123", stage="question_fidelity",
                 decision="accept", reason="supported")
    audit.record("scope_decision", identity=["123", "234"], stage="candidate",
                 decision="accept", reason="supported")
    before = {str(path): launcher.sha(path) for path in splits.rglob("*") if path.is_file()}
    assert launcher.main([
        "inspect", "--from-run", str(splits.parent), "--target-pmid", "123", "--candidate-pmid", "234",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    target = report["targets"]["123"]
    assert target["recorded_dates"]["selected_date"] == "2026-01-01"
    assert target["current_jats_dates"][0]["date"] == "2026-09-29"
    assert target["verification"][0]["decision"] == "accept"
    assert report["candidates"]["234"]["current_jats_dates"][0]["date"] == "2026-05-20"
    assert report["candidates"]["234"]["cited_by_targets"] == ["123"]
    assert before == {str(path): launcher.sha(path) for path in splits.rglob("*") if path.is_file()}


def test_frozen_controls_match_except_model_and_output(tmp_path):
    _, cfg, _ = baseline(tmp_path)
    original = copy.deepcopy(cfg)
    full, smoke = launcher.configs_for(cfg, "a" * 64, tmp_path / "nemotron", 3)
    expected = copy.deepcopy(original)
    expected["llm"].update(model="nemotron-3-nano:30b", expected_digest="a" * 64)
    expected["ablation_transport"] = {"model": launcher.MODEL, "think": False,
                                     "launcher_sha256": launcher.sha(launcher.__file__)}
    expected["paths"].update(raw_csv=str(tmp_path / "nemotron/full/raw.csv"),
                             split_dir=str(tmp_path / "nemotron/full/splits"))
    assert full == expected
    assert cfg == original
    assert smoke["dataset"]["validation_profile"] == "smoke"
    assert smoke["topics"] == full["topics"]
    assert smoke["generation_quality"] == full["generation_quality"]
    assert smoke["llm"] == full["llm"]


def test_model_digest_requires_exact_tag():
    client = SimpleNamespace(list=lambda: {"models": [{"model": "other:70b", "digest": "a" * 64}]})
    with pytest.raises(ValueError, match="No valid local digest"):
        launcher.model_digest(client)
    client.list = lambda: {"models": [{"model": "nemotron-3-nano:30b", "digest": "a" * 64}]}
    assert launcher.model_digest(client) == "a" * 64


def client_for(response, gpu=100):
    return SimpleNamespace(
        chat=lambda **kw: response,
        ps=lambda: {"models": [{"model": "nemotron-3-nano:30b", "size": 100, "size_vram": gpu}]},
    )


def test_probe_checks_both_output_paths_and_matching_decoding():
    calls = []
    response = {"message": {"content": '{"ok": true}'}, "prompt_eval_count": 30, "done_reason": "stop"}
    client = client_for(response)
    client.chat = lambda **kw: calls.append(kw) or response
    assert launcher.probe_model(client)["passed"] is True
    assert len(calls) == 2
    assert "format" not in calls[0] and calls[1]["format"]["type"] == "object"
    assert all(c["model"] == "nemotron-3-nano:30b" and c["think"] is False for c in calls)
    assert calls[1]["options"] == {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1200}


@pytest.mark.parametrize("change", [
    {"done_reason": "length"}, {"prompt_eval_count": None}, {"prompt_eval_count": 8000},
    {"message": {"content": '{"ok": true}', "thinking": "reasoning"}},
    {"message": {"content": '{"ok": false}'}},
])
def test_probe_rejects_unusable_responses(change):
    response = {"message": {"content": '{"ok": true}'}, "prompt_eval_count": 30, "done_reason": "stop"}
    response.update(change)
    with pytest.raises(ValueError):
        launcher.probe_model(client_for(response))


def test_probe_rejects_partial_cpu_offload():
    response = {"message": {"content": '{"ok": true}'}, "prompt_eval_count": 30, "done_reason": "stop"}
    with pytest.raises(ValueError, match="GPU-resident"):
        launcher.probe_model(client_for(response, gpu=70))


def test_resume_uses_same_stage_and_keeps_tokenizer(tmp_path, monkeypatch):
    root = tmp_path / "nemotron/full"
    (root / "splits/checkpoint").mkdir(parents=True)
    (root / "splits/checkpoint/run_config.json").write_text("{}")
    commands = []
    def run(argv, log, **kwargs):
        commands.append(argv)
        (root / "independent_verification.json").write_text('{"passed": true}')
        (root / "splits/dataset_ready_report.json").write_text('{"passed": true}')
        if launcher.DEMO_FINALIZER in argv:
            demo_ready(root)
    monkeypatch.setattr(launcher, "run", run)
    launcher.execute(root, "full", tmp_path / "full.yaml", 750, tmp_path / "build.log", ollama_host="http://127.0.0.1:11435")
    assert commands[0][3] == "resume"
    assert commands[0][commands[0].index("--output-dir") + 1] == root
    assert commands[0][commands[0].index("--tokenizer") + 1] == launcher.TOKENIZER
    assert "--build-release-artifacts" not in commands[0]
    assert launcher.DEMO_FINALIZER in commands[1]


def test_offline_failure_can_resume_preparation(tmp_path, monkeypatch):
    root, _, _ = baseline(tmp_path)
    out = tmp_path / "nemotron"
    def fail_tests(argv, log):
        raise ValueError("Offline tests failed")
    monkeypatch.setattr(launcher, "run", fail_tests)
    with pytest.raises(ValueError, match="Offline tests failed"):
        launcher.main(["build", "--baseline", str(root), "--output-dir", str(out)])
    assert (out / "request.json").is_file()
    assert not (out / "full").exists()
    with pytest.raises(ValueError, match="Offline tests failed"):
        launcher.main(["resume", "--baseline", str(root), "--output-dir", str(out)])


def test_pilot_failure_blocks_full_then_resume_continues_same_run(tmp_path, monkeypatch):
    baseline_root, _, _ = baseline(tmp_path)
    root = tmp_path / "nemotron"
    client = SimpleNamespace(
        list=lambda: {"models": [{"model": "nemotron-3-nano:30b", "digest": "a" * 64}]},
        show=lambda model: {"details": {"quantization_level": "Q4_K_M"}},
    )
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(Client=lambda **kw: client))
    monkeypatch.setattr(launcher, "probe_model", lambda client: {"passed": True})
    from contextlib import nullcontext
    monkeypatch.setattr(launcher, "nemotron_api", lambda *a: nullcontext("http://127.0.0.1:11435"))
    calls = []
    fail_pilot = True
    def fake_run(argv, log, **kwargs):
        nonlocal fail_pilot
        calls.append(argv)
        if "meta_screening.cli" not in argv:
            if launcher.DEMO_FINALIZER in argv:
                demo_ready(root / "full")
            return
        assert kwargs["ollama_host"] == "http://127.0.0.1:11435"
        run_root = Path(argv[argv.index("--output-dir") + 1])
        (run_root / "splits/checkpoint").mkdir(parents=True, exist_ok=True)
        (run_root / "splits/checkpoint/run_config.json").write_text("{}")
        if run_root.name == "smoke" and fail_pilot:
            fail_pilot = False
            raise subprocess.CalledProcessError(2, argv)
        if run_root.name == "smoke":
            (run_root / "splits/smoke_ready_report.json").write_text('{"passed": true}')
            import csv
            for split in ("train", "validation", "test"):
                with (run_root / "splits" / f"{split}_clean.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["topic_id", "target_meta_pmid", "label"])
                    if split == "train":
                        for index, topic in enumerate(yaml.safe_load((root / "smoke.yaml").read_text())["topics"]):
                            writer.writerows([[topic["topic_id"], index, label] for label in (0, 1)])
        else:
            (run_root / "splits/dataset_ready_report.json").write_text('{"passed": true}')
            (run_root / "independent_verification.json").write_text('{"passed": true}')
    monkeypatch.setattr(launcher, "run", fake_run)
    options = ["--baseline", str(baseline_root), "--output-dir", str(root)]
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main(["build", *options])
    assert not (root / "full").exists()
    frozen = (root / "full.yaml").read_bytes()
    assert launcher.main(["resume", *options]) == 0
    assert (root / "full.yaml").read_bytes() == frozen
    build_calls = [c for c in calls if "meta_screening.cli" in c]
    assert [c[3] for c in build_calls] == ["build", "resume", "build"]
    assert sum(c[:2] == ["ollama", "pull"] for c in calls) == 1
    assert (root / "full/independent_verification.json").is_file()


def test_pipeline_passing_pilot_cannot_hide_missing_cardio_oncology(tmp_path, monkeypatch):
    splits = tmp_path / "splits"
    splits.mkdir()
    cfg = tmp_path / "smoke.yaml"
    cfg.write_text(yaml.safe_dump({"topics": [{"topic_id": "risk"}, {"topic_id": "cardio_oncology"}]}))
    (splits / "smoke_ready_report.json").write_text('{"passed": true}')
    header = "topic_id,target_meta_pmid,label\n"
    (splits / "train_clean.csv").write_text(header + "risk,111,0\nrisk,111,1\n")
    for split in ("validation", "test"):
        (splits / f"{split}_clean.csv").write_text(header)
    monkeypatch.setattr(launcher, "run", lambda *args, **kwargs: pytest.fail("Archived pilot is already built"))
    with pytest.raises(ValueError, match="cardio_oncology"):
        launcher.execute(tmp_path, "smoke", cfg, 25, tmp_path / "log", ollama_host="http://localhost:11434")
    report = json.loads((splits / "pilot_coverage_report.json").read_text())
    assert report["underpowered_topics"] == {"cardio_oncology": 0}


def test_completed_full_still_requires_release_report(tmp_path, monkeypatch):
    root = tmp_path / "full"
    root.mkdir()
    (root / "independent_verification.json").write_text('{"passed": true}')
    monkeypatch.setattr(launcher, "run", lambda *a: pytest.fail("No generation allowed"))
    with pytest.raises(ValueError, match="passing report"):
        launcher.execute(root, "full", tmp_path / "full.yaml", 750, tmp_path / "build.log", ollama_host="http://127.0.0.1:11435")


def license_only_stage(root):
    from scripts.validate_licenses import CONSTRUCTION_STAGES, LICENSE_FAILURE
    splits = root / "splits"
    (splits / "quality").mkdir(parents=True, exist_ok=True)
    (splits / "dataset_ready_report.json").write_text(json.dumps({"passed": False, "failures": [LICENSE_FAILURE]}))
    (splits / "audit_report.json").write_text('{"passed":true,"failures":[]}')
    (splits / "quality/quality_report.json").write_text('{"passed":true,"failures":[]}')
    (splits / "pipeline_timing.json").write_text(json.dumps({"attempts": [{"stages": [
        {"stage": name, "status": "completed", "exit_code": 0} for name in CONSTRUCTION_STAGES
    ]}]}))


def test_completed_qwen_can_start_nemotron_while_publication_is_pending(tmp_path):
    root, cfg, checkpoint = baseline(tmp_path)
    license_only_stage(root)
    (root / "independent_verification.json").unlink()
    assert launcher.baseline_inputs(root) == (cfg, checkpoint)


def test_full_license_only_exit_is_reported_separately_from_generation_failure(tmp_path, monkeypatch):
    root = tmp_path / "full"
    def fake_run(argv, log, **kwargs):
        if launcher.DEMO_FINALIZER in argv:
            demo_ready(root)
            return
        license_only_stage(root)
        raise subprocess.CalledProcessError(1, argv)
    monkeypatch.setattr(launcher, "run", fake_run)
    status = launcher.execute(root, "full", tmp_path / "full.yaml", 750, tmp_path / "build.log",
                              ollama_host="http://127.0.0.1:11435")
    assert status["generation_complete"] is True
    assert status["demo_ready"] is True
    assert not (root / "independent_verification.json").exists()


def test_bridge_applies_reasoning_control_without_changing_prompts_or_options():
    original = {"model": launcher.MODEL, "messages": [{"role": "user", "content": "exact scientific prompt"}],
                "options": {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1200},
                "format": {"type": "object"}, "think": True}
    before = copy.deepcopy(original)
    forwarded = launcher.request_payload("/api/chat", original)
    assert original == before
    assert forwarded == {**before, "think": False, "stream": False}
    assert launcher.request_payload("/api/show", {"model": launcher.MODEL}) == {"model": launcher.MODEL}


@pytest.mark.parametrize("body", [
    {"model": "qwen2.5:14b"}, {"model": launcher.MODEL, "stream": True},
])
def test_bridge_rejects_wrong_model_and_streaming(body):
    with pytest.raises(ValueError):
        launcher.request_payload("/api/chat", body)


def test_bridge_refuses_server_that_ignores_reasoning_control():
    content = json.dumps({"message": {"content": '{"ok": true}', "thinking": "unexpected"}}).encode()
    with pytest.raises(ValueError, match="despite think=false"):
        launcher.bridge_response("/api/chat", content)


def test_child_api_override_does_not_change_parent_environment(tmp_path, monkeypatch):
    import io
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    children = []
    def popen(*args, **kwargs):
        children.append(kwargs)
        return SimpleNamespace(stdout=io.StringIO("mock output\n"), wait=lambda: 0)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    launcher.run(["mock-child"], tmp_path / "build.log", ollama_host="http://127.0.0.1:11435")
    assert children[0]["env"]["OLLAMA_HOST"] == "http://127.0.0.1:11435"
    assert launcher.os.environ["OLLAMA_HOST"] == "http://127.0.0.1:11434"


@pytest.mark.parametrize("host", ["https://remote.example", "http://secret@localhost:11434", "http://localhost:11434/private"])
def test_bridge_upstream_requires_plain_local_server(host, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", host)
    with pytest.raises(ValueError):
        launcher.upstream_host()


def test_http_bridge_forwards_controls_and_records_no_prompt(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    import urllib.request

    received = []
    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = b'{"message":{"content":"ok"},"prompt_eval_count":30}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    except PermissionError:
        pytest.skip("Sandbox does not permit loopback listeners; owner launcher tests this outside sandbox.")
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with launcher.nemotron_api(f"http://127.0.0.1:{server.server_port}", tmp_path) as endpoint:
            request = urllib.request.Request(endpoint + "/api/chat", data=json.dumps({
                "model": launcher.MODEL, "messages": [{"role": "user", "content": "PRIVATE_PROMPT"}],
                "options": {"temperature": 0, "seed": 42}, "stream": False,
            }).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=3) as result:
                assert json.load(result)["message"]["content"] == "ok"
        assert received[0]["think"] is False
        assert received[0]["messages"][0]["content"] == "PRIVATE_PROMPT"
        session = (tmp_path / "transport_sessions.jsonl").read_text()
        assert "PRIVATE_PROMPT" not in session
        assert json.loads(session)["chat_requests"] == 1
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
