"""Owner-launched independent generation; all providers/subprocesses are mocked."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import yaml

SPEC = importlib.util.spec_from_file_location("overnight", Path(__file__).parents[1]/"scripts/run_generation.py")
job = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(job)


def config():
    return yaml.safe_load((job.REPO/"configs/cardiology_three_topic.yaml").read_text())


@pytest.mark.parametrize("name", ["source_cache_dirs", "llm_cache_files"])
def test_old_or_hf_caches_are_rejected_not_silently_imported(name):
    cfg=config();cfg["generation_quality"][name]=["runs/hf-reference/old-evidence"]
    with pytest.raises(ValueError, match="independent"):
        job.independent_config(cfg)


def test_no_historical_cohort_or_data_can_be_passed_as_generation_inputs():
    cfg=config();cfg["generation_quality"]["frozen_targets"]="old-targets.json"
    with pytest.raises(ValueError, match="Unsupported"):
        job.independent_config(cfg)


def test_configs_keep_scientific_controls_and_do_not_import_baseline_data(tmp_path):
    cfg=config();before=copy.deepcopy(cfg)
    result=job.arm_config(cfg,tmp_path/"qwen",cfg['llm']['model'],cfg['llm']['expected_digest'],8)
    for key in ["retrieval","topics","split","generation_quality","entrez"]:
        assert result[key]==before[key]
    assert result['execution']['verification_workers']==8
    assert result['dataset']['validation_profile']=='demo'
    assert cfg==before


def test_temporary_failure_resumes_same_directory_after_ten_seconds(tmp_path,monkeypatch):
    calls=[];sleeps=[]
    def execute(root,stage,cfg,cap,log,**kwargs):
        calls.append((root,stage))
        if len(calls)==1: raise subprocess.CalledProcessError(75,['fixture'])
        return {'generation_complete':True}
    monkeypatch.setattr(job.nano,'execute',execute)
    monkeypatch.setattr(job.time,'sleep',sleeps.append)
    job.run_stage(tmp_path/'qwen','full',tmp_path/'qwen.yaml',1500,tmp_path/'log','http://localhost:11434')
    assert calls==[(tmp_path/'qwen','full')]*2
    assert sleeps==[10]


def test_integrity_failure_is_not_retried_or_relabelled(tmp_path,monkeypatch):
    monkeypatch.setattr(job.nano,'execute',lambda *a,**kw: (_ for _ in ()).throw(ValueError('text mismatch')))
    monkeypatch.setattr(job.time,'sleep',lambda _: pytest.fail('Must not hide integrity error'))
    with pytest.raises(ValueError,match='text mismatch'):
        job.run_stage(tmp_path/'qwen','full',tmp_path/'qwen.yaml',1500,tmp_path/'log','http://localhost:11434')


def test_comparison_waits_until_both_generators_are_complete(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(job,'run_stage',lambda root,stage,cfg,cap,*a: calls.append((root.name,stage,cap)))
    from contextlib import nullcontext
    monkeypatch.setattr(job.nano,'nemotron_api',lambda *a: nullcontext('http://localhost:11435'))
    monkeypatch.setattr(job.nano,'run',lambda *a,**kw: None)
    monkeypatch.setattr(job.nano,'probe_model',lambda *a: {'passed':True})
    client=SimpleNamespace()
    monkeypatch.setattr(job,'client_for',lambda host:client)
    monkeypatch.setattr(job,'compare_outputs',lambda *a: calls.append(('hf','compare',None)) or {})
    plan={'pilot_targets':25,'targets_per_topic':1500,'upstream':'http://localhost:11434'}
    timing_path = tmp_path / 'run_timing.json'
    with job.PipelineTimer(timing_path, 'build') as timing:
        job.generate_pair(tmp_path,plan,tmp_path/'hf',timing)
    assert calls==[('nemotron','smoke',25),('qwen','smoke',25),('nemotron','full',1500),('qwen','full',1500),('hf','compare',None)]
    report = json.loads(timing_path.read_text())
    assert report['completed']
    stages = report['attempts'][0]['stages']
    assert [stage['stage'] for stage in stages] == [
        'nemotron_probe', 'nemotron_pilot', 'qwen_pilot', 'nemotron_full', 'qwen_full', 'comparison',
    ]
    assert all(stage['elapsed_seconds'] >= 0 for stage in stages)


def test_calibration_recommendation_requires_measured_improvement():
    assert job.choose_workers({4:4.0,8:3.9})==4
    assert job.choose_workers({4:4.0,8:3.0})==8
    assert job.choose_workers({4:4.0})==4


def test_resume_checks_code_configs_and_model_digests(tmp_path,monkeypatch):
    cfg=config();cfg_path=tmp_path/'source.yaml';cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(job,'environment_identity',lambda:{'package_sha256':'pinned','helpers':{}})
    client=SimpleNamespace(list=lambda:{'models':[{'model':job.QWEN,'digest':cfg['llm']['expected_digest']},{'model':job.nano.MODEL,'digest':'a'*64}]})
    monkeypatch.setattr(job,'client_for',lambda host:client)
    first=job.prepare(tmp_path,cfg_path,'4',25,'http://localhost:11434',resume=False,num_per_topic=1500)
    assert first['targets_per_topic'] == 1500
    for arm in ('qwen', 'nemotron'):
        saved = yaml.safe_load((tmp_path / f'{arm}.yaml').read_text())
        smoke = yaml.safe_load((tmp_path / f'{arm}_smoke.yaml').read_text())
        assert smoke['topics'] == saved['topics']
        assert saved['retrieval']['num_meta_analyses_per_topic'] == 1500
        assert smoke['retrieval']['num_meta_analyses_per_topic'] == 25
        assert saved['llm']['temperature'] == 0
        assert saved['llm']['seed'] == saved['split']['seed'] == 42
    assert job.prepare(tmp_path,cfg_path,'4',25,'http://localhost:11434',resume=True,num_per_topic=1500)==first
    with pytest.raises(ValueError,match='Run inputs changed'):
        job.prepare(tmp_path,cfg_path,'4',25,'http://localhost:11434',resume=True,num_per_topic=750)
    (tmp_path/'qwen.yaml').write_text('changed')
    with pytest.raises(ValueError,match='configuration changed'):
        job.prepare(tmp_path,cfg_path,'4',25,'http://localhost:11434',resume=True,num_per_topic=1500)
    monkeypatch.setattr(job,'environment_identity',lambda:{'package_sha256':'changed','helpers':{}})
    with pytest.raises(ValueError,match='Run inputs changed'):
        job.prepare(tmp_path,cfg_path,'4',25,'http://localhost:11434',resume=True,num_per_topic=1500)


def test_pilot_only_never_launches_full_generation_or_comparison(tmp_path, monkeypatch):
    from contextlib import nullcontext

    stages = []
    monkeypatch.setattr(job, 'run_stage', lambda root, stage, *args: stages.append((root.name, stage)))
    monkeypatch.setattr(job.nano, 'run', lambda *args: None)
    monkeypatch.setattr(job.nano, 'nemotron_api', lambda *args: nullcontext('http://localhost:11435'))
    monkeypatch.setattr(job.nano, 'probe_model', lambda *args: {'passed': True})
    monkeypatch.setattr(job, 'client_for', lambda host: object())
    monkeypatch.setattr(job, 'compare_outputs', lambda *args: pytest.fail("No comparison allowed"))
    plan = {'pilot_targets': 25, 'targets_per_topic': 1500, 'upstream': 'http://localhost:11434'}
    job.generate_pair(tmp_path, plan, tmp_path / 'hf', pilot_only=True)
    assert stages == [('nemotron', 'smoke'), ('qwen', 'smoke')]
    assert not (tmp_path / 'generation_complete_report.json').exists()


def test_full_scan_can_measure_topic_coverage_without_truncated_pilot(tmp_path, monkeypatch):
    from contextlib import nullcontext

    stages = []
    monkeypatch.setattr(job, 'run_stage', lambda root, stage, cfg, cap, *args: stages.append((root.name, stage, cap)))
    monkeypatch.setattr(job.nano, 'run', lambda *args: None)
    monkeypatch.setattr(job.nano, 'nemotron_api', lambda *args: nullcontext('http://localhost:11435'))
    monkeypatch.setattr(job.nano, 'probe_model', lambda *args: {'passed': True})
    monkeypatch.setattr(job, 'client_for', lambda host: object())
    monkeypatch.setattr(job, 'compare_outputs', lambda *args: {'both_arms_meet_coverage': False})
    plan = {'pilot_targets': 0, 'targets_per_topic': 1500, 'upstream': 'http://localhost:11434'}
    result = job.generate_pair(tmp_path, plan, None)
    assert stages == [('nemotron', 'full', 1500), ('qwen', 'full', 1500)]
    assert result['both_arms_meet_coverage'] is False


def test_coverage_reports_incomplete_arm_without_hf_input(tmp_path, monkeypatch):
    statuses = []
    monkeypatch.setattr(job.nano, "construction_status", lambda root: statuses.append(root.name))
    monkeypatch.setattr(job.nano, "complete_coverage", lambda root: {
        "passed": root.name == "qwen",
        "underpowered_topics": {} if root.name == "qwen" else {"cardio_oncology": 0},
    }, raising=False)
    report = job.compare_outputs(tmp_path, None)
    assert statuses == ["qwen", "nemotron"]
    assert report["both_arms_meet_coverage"] is False
    assert report["scientific_coverage"]["nemotron"]["underpowered_topics"] == {"cardio_oncology": 0}
    assert not (tmp_path / "hf_comparison.json").exists()


def test_paired_timer_records_interruption_and_resume(tmp_path):
    path = tmp_path / 'run_timing.json'
    with pytest.raises(KeyboardInterrupt), job.PipelineTimer(path, 'build') as timing:
        with timing.measure('qwen_full'):
            raise KeyboardInterrupt
    with job.PipelineTimer(path, 'resume') as timing:
        with timing.measure('qwen_full'):
            pass
    report = json.loads(path.read_text())
    assert [item['exit_code'] for item in report['attempts']] == [130, 0]
    assert report['attempts'][0]['stages'][0]['status'] == 'exception'
    assert report['completed']


def test_repeat_build_replays_same_request_and_times_each_arm(tmp_path, monkeypatch):
    root = tmp_path / "paired"
    source_config = job.REPO / "configs/cardiology_three_topic.yaml"
    digest = config()["llm"]["expected_digest"]
    identity = {"package_sha256": "test-code", "dependencies": {}, "python": "3.14.1"}
    monkeypatch.setattr(job, "environment_identity", lambda: identity)
    monkeypatch.setattr(job, "client_for", lambda host: SimpleNamespace(list=lambda: {
        "models": [{"model": job.QWEN, "digest": digest}, {"model": job.nano.MODEL, "digest": "b" * 64}],
    }))
    monkeypatch.setattr(job.nano, "run", lambda *args: None)
    monkeypatch.setattr(job.nano, "construction_status", lambda arm: None)
    calls = []

    def build(output, plan, *args):
        calls.append(("build", plan["targets_per_topic"]))
        for name in ("qwen", "nemotron"):
            sources = output / name / "splits/quality/sources"
            sources.mkdir(parents=True)
            (sources / "candidate_search-request-sample.json").write_text("{}")
        return {}

    def replay(source, output):
        calls.append(("replay", source.name))
        return {"raw_byte_identical": True}

    monkeypatch.setattr(job, "generate_pair", build)
    monkeypatch.setattr("meta_screening.replay_dataset.replay_generation", replay)
    argv = ["build", "--output-dir", str(root), "--config", str(source_config),
            "--num-per-topic", "3", "--replay-if-complete"]
    assert job.main(argv) == 0
    assert job.main(argv) == 0
    assert calls == [("build", 3), ("replay", "qwen"), ("replay", "nemotron")]
    output = tmp_path / "paired-replay"
    timing = json.loads((output / "run_timing.json").read_text())
    assert timing["completed"]
    assert [stage["stage"] for stage in timing["attempts"][0]["stages"]] == [
        "verify_recorded_inputs", "qwen_replay", "nemotron_replay",
    ]
    assert timing["wall_clock_elapsed_seconds"] >= 0
    report = json.loads((output / "generation_replay_report.json").read_text())
    assert report["timing"] == "run_timing.json"
    with pytest.raises(ValueError, match="recorded build settings"):
        job.main([*argv, "--num-per-topic", "4"])


def test_records_only_package_and_replay_helpers(tmp_path):
    identity = job.environment_identity()
    job.capture_implementation(tmp_path)
    snapshot = tmp_path / "implementation"
    manifest = json.loads((snapshot / "manifest.json").read_text())
    assert manifest["package_sha256"] == identity["package_sha256"]
    assert manifest["helpers"] == identity["helpers"]
    assert (snapshot / "src/meta_screening/prompts/scope_v2_profile.txt").is_file()
    assert not (snapshot / ".env").exists()
    assert not (snapshot / "data").exists()
    assert job.capture_implementation(tmp_path) == manifest
    (snapshot / "scripts/run_generation.py").write_text("changed")
    with pytest.raises(ValueError, match="Implementation snapshot checksum"):
        job.capture_implementation(tmp_path)
