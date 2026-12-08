#!/usr/bin/env python3
"""Run the Nemotron primary arm and Qwen generation ablation independently.

No reference dataset, historical source cache or historical model response is
used to construct either arm. Scientific configuration is shared; each arm has
its own live retrieval, model cache, raw rows and checkpoint.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import yaml

from meta_screening.pipeline_timing import PipelineTimer

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nemotron_launcher", REPO / "scripts/run_nemotron.py")
nano = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nano)
QWEN = "qwen2.5:14b"
IMPLEMENTATION_HELPERS = ("run_generation.py", "run_nemotron.py", "finalize_demo.py", "validate_licenses.py")


def independent_config(cfg):
    quality = cfg.get("generation_quality", {})
    allowed = {"enabled", "version", "temporal_policy", "development_manifests",
               "source_cache_dirs", "llm_cache_files"}
    if set(quality) - allowed:
        raise ValueError("Unsupported generation-quality inputs in independent generation")
    if quality.get("source_cache_dirs") or quality.get("llm_cache_files"):
        raise ValueError("Fresh independent generation cannot import external sources or model responses")
    if any(key in cfg for key in ("frozen_targets", "cohort", "reference_dataset", "replay")):
        raise ValueError("Unsupported frozen cohort input in independent generation")
    if (cfg["llm"]["model"], cfg["llm"]["temperature"], cfg["llm"]["seed"]) != (QWEN, 0, 42):
        raise ValueError("The baseline must use Qwen 2.5 14B, temperature 0, seed 42")
    return copy.deepcopy(cfg)


def arm_config(cfg, root, model, digest, workers):
    result = independent_config(cfg)
    # Download metadata is irrelevant to generation and is kept out of arm inputs.
    result["dataset"].pop("hf_repo", None)
    result["dataset"].pop("hf_local_dir", None)
    result["dataset"]["validation_profile"] = "demo"
    result["llm"].update(model=model, expected_digest=digest)
    result["paths"].update(raw_csv=str(root / "raw.csv"), split_dir=str(root / "splits"))
    result["execution"] = {"verification_workers": workers}
    if model == nano.MODEL:
        result["ablation_transport"] = {"model": model, "think": False,
                                       "launcher_sha256": nano.sha(nano.__file__)}
    return result


def client_for(host):
    import ollama
    return ollama.Client(host=host, timeout=300)


def choose_workers(durations):
    return 8 if 8 in durations and durations[8] <= durations[4] * 0.90 else 4


def calibrate(client):
    """Small synthetic scheduling measurement; no research documents or labels."""
    schema = {"type": "object", "properties": {"values": {
        "type": "array", "items": {"type": "integer", "enum": [1]}, "minItems": 128, "maxItems": 128}},
        "required": ["values"], "additionalProperties": False}
    prompt = ("Synthetic server scheduling test. No real study or benchmark data is present. " * 60
              + "Return a JSON object with values containing exactly 128 integers, all equal to 1.")
    def call(_):
        response = nano.as_dict(client.chat(model=QWEN, messages=[{"role": "user", "content": prompt}],
            format=schema, options={"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1200},
            keep_alive="30m"))
        if (response.get("done_reason") == "length" or
                json.loads(nano.as_dict(response["message"])["content"]) != {"values": [1] * 128}):
            raise ValueError("Synthetic scheduling check returned invalid/truncated output")
        return response.get("eval_count", 0)
    call(0)  # Warm-up is excluded from both measurements.
    durations = {}
    for workers in (4, 8):
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(call, range(8)))
        durations[workers] = time.monotonic() - started
    return {"workload": "synthetic_only", "requests_per_measurement": 8,
            "elapsed_seconds": durations, "selected_workers": choose_workers(durations),
            "selection_rule": "8 only when this measurement is at least 10% faster than 4"}


def environment_identity():
    from meta_screening.config_inputs import package_fingerprint
    packages = ["pandas", "pyarrow", "requests", "biopython", "ollama", "PyYAML",
                "huggingface_hub", "transformers", "tokenizers", "numpy"]
    return {"package_sha256": package_fingerprint(), "python": sys.version,
            "dependencies": {name: importlib.metadata.version(name) for name in packages},
            "helpers": {name: nano.sha(REPO / "scripts" / name) for name in IMPLEMENTATION_HELPERS}}


def capture_implementation(root):
    """Save the exact executable source and resources for trusted offline replay."""
    from meta_screening import config_inputs
    from meta_screening.replay_dataset import capture_generation_source, verify_generation_source

    destination = root / "implementation"
    expected = {
        "package_sha256": config_inputs.package_fingerprint(),
        "helpers": {name: nano.sha(REPO / "scripts" / name) for name in IMPLEMENTATION_HELPERS},
    }

    def verify(snapshot):
        verify_generation_source(snapshot / "src", expected["package_sha256"])
        if any(nano.sha(snapshot / "scripts" / name) != digest for name, digest in expected["helpers"].items()):
            raise ValueError("Implementation snapshot checksum mismatch")

    if destination.exists():
        verify(destination)
        if json.loads((destination / "manifest.json").read_text()) != expected:
            raise ValueError("Implementation snapshot checksum manifest mismatch")
        return expected
    with TemporaryDirectory(prefix=".record-implementation-", dir=root) as temporary:
        staging = Path(temporary) / "implementation"
        staging.mkdir()
        capture_generation_source(staging, expected["package_sha256"])
        (staging / "scripts").mkdir()
        for name in IMPLEMENTATION_HELPERS:
            shutil.copyfile(REPO / "scripts" / name, staging / "scripts" / name)
        verify(staging)
        (staging / "manifest.json").write_text(json.dumps(expected, indent=2) + "\n")
        staging.rename(destination)
    return expected


def run_stage(root, stage, config, cap, log, host, timing=None):
    while True:
        try:
            return nano.execute(root, stage, config, cap, log, ollama_host=host, timing=timing)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 75:
                raise
            # A failure before model identity/checkpoint creation may leave
            # provenance only. Preserve it, then allow a fresh preparation.
            split_dir = root / "splits"
            if (split_dir.exists() and not (root / "raw.csv").exists()
                    and not (split_dir / "checkpoint/run_config.json").exists()
                    and not (split_dir / "checkpoint/progress.jsonl").exists()):
                archive = root / "preparation_attempts"
                archive.mkdir(exist_ok=True)
                shutil.move(str(split_dir), str(archive / str(len(list(archive.iterdir())) + 1)))
            print("[retry] Temporary service outage; waiting 10 seconds, then resuming the same run.", flush=True)
            time.sleep(10)


def compare_outputs(root, reference, baseline_run=None):
    """Summarize coverage and compare a requested reference after construction."""
    from meta_screening.compare_runs import compare_runs, compare_text
    from meta_screening.replay_dataset import HF_HASHES, HF_REVISION

    arms = ("qwen", "nemotron")
    for arm in arms:
        nano.construction_status(root / arm)
    coverage = {arm: nano.complete_coverage(root / arm) for arm in arms}
    result = {
        "primary_arm": "nemotron",
        "ablation_arm": "qwen",
        "primary_coverage_passed": coverage["nemotron"]["passed"],
        "scientific_coverage": coverage,
        "both_arms_meet_coverage": all(report["passed"] for report in coverage.values()),
        "reference_used_during_generation": False,
    }
    (root / "coverage_report.json").write_text(json.dumps(result, indent=2) + "\n")
    if reference is not None:
        reference_hashes = {name: nano.sha(reference / f"{name}_clean.parquet")
                            for name in ("train", "validation", "test")}
        if reference_hashes != HF_HASHES:
            raise ValueError("Comparison files do not match the pinned published HF revision")
        reports = {arm: compare_runs(reference, root / arm / "splits") for arm in arms}
        for arm in arms:
            reports[arm]["source_text_and_label_agreement"] = compare_text(reference, root / arm / "splits")
        overlap = reports["qwen"]["pair_overlap"]["all"]["jaccard"]
        result.update(hf_revision=HF_REVISION, reference_hashes=reference_hashes,
                      qwen_pair_jaccard=overlap, models=reports)
        (root / "hf_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    if baseline_run is not None:
        comparisons = {}
        for arm in arms:
            nano.construction_status(baseline_run / arm)
            baseline_splits = baseline_run / arm / "splits"
            candidate_splits = root / arm / "splits"
            comparison = compare_runs(baseline_splits, candidate_splits)
            comparison["source_text_and_label_agreement"] = compare_text(baseline_splits, candidate_splits)
            comparisons[arm] = comparison
        (root / "run_comparison.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    return result


def generate_pair(root, plan, reference, timing=None, baseline_run=None, *, pilot_only=False):
    log = root / "build.log"
    host = plan["upstream"]
    def measured(stage):
        return timing.measure(stage) if timing else nullcontext()

    nano.run(["ollama", "stop", QWEN], log)
    with nano.nemotron_api(host, root) as endpoint:
        with measured("nemotron_probe"):
            probe = nano.probe_model(client_for(endpoint))
            (root / "nemotron_probe.json").write_text(json.dumps(probe, indent=2, default=str) + "\n")
        if plan["pilot_targets"]:
            with measured("nemotron_pilot"):
                run_stage(root / "pilots/nemotron", "smoke", root / "nemotron_smoke.yaml", plan["pilot_targets"], log, endpoint, timing)
            nano.run(["ollama", "stop", nano.MODEL], log)
            with measured("qwen_pilot"):
                run_stage(root / "pilots/qwen", "smoke", root / "qwen_smoke.yaml", plan["pilot_targets"], log, host, timing)
            nano.run(["ollama", "stop", QWEN], log)
        if pilot_only:
            return None
        with measured("nemotron_full"):
            run_stage(root / "nemotron", "full", root / "nemotron.yaml", plan["targets_per_topic"], log, endpoint, timing)
    nano.run(["ollama", "stop", nano.MODEL], log)
    with measured("qwen_full"):
        run_stage(root / "qwen", "full", root / "qwen.yaml", plan["targets_per_topic"], log, host, timing)
    (root / "generation_complete_report.json").write_text(json.dumps({
        "both_generators_completed": True, "reference_used_during_generation": False,
        "comparison_status": "pending"}, indent=2) + "\n")
    with measured("comparison"):
        return compare_outputs(root, reference, baseline_run)


def replay_pair(source, output):
    from meta_screening.replay_dataset import replay_generation

    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Replay requires an output directory separate from the recorded run.")
    arms = ("qwen", "nemotron")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "generation_replay_report.json"
    with PipelineTimer(output / "run_timing.json", "replay") as timing:
        with timing.measure("verify_recorded_inputs"):
            plan = json.loads((source / "plan.json").read_text())
            identity = environment_identity()
            if any(plan[key] != identity[key] for key in ("package_sha256", "dependencies", "helpers") if key in plan):
                raise ValueError(
                    "Replay needs the recorded package and dependency versions from plan.json. "
                    "Use the saved implementation/ source if available."
                )
            if plan["python"].split()[0] != identity["python"].split()[0]:
                raise ValueError("Replay needs the Python version from plan.json.")
            for arm in arms:
                sources = source / arm / "splits/quality/sources"
                if not any(sources.glob("candidate_search-request-*.json")):
                    raise ValueError(f"{arm} is missing candidate search snapshots required for exact generation replay.")
                nano.construction_status(source / arm)
        results = {}
        for arm in arms:
            with timing.measure(f"{arm}_replay"):
                results[arm] = replay_generation(source / arm, output / arm)
        report = {"passed": True, "recorded_run": str(source), "live_search_or_model_calls": False,
                  "hf_reference_used": False, "timing": timing.path.name, "arms": results}
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[replay] Both models reproduced exactly. Report: {path}", flush=True)


def build_settings(cfg_path, workers, pilot_targets, num_per_topic):
    cfg = independent_config(yaml.safe_load(cfg_path.read_text()))
    if num_per_topic is not None:
        cfg["retrieval"]["num_meta_analyses_per_topic"] = num_per_topic
    return cfg, {
        "source_config_sha256": nano.sha(cfg_path), "workers_requested": workers,
        "pilot_targets": pilot_targets,
        "targets_per_topic": cfg["retrieval"]["num_meta_analyses_per_topic"],
    }


def replay_completed_build(root, cfg_path, workers, pilot_targets, num_per_topic):
    marker = root / "generation_complete_report.json"
    if not marker.is_file() or json.loads(marker.read_text()).get("both_generators_completed") is not True:
        raise ValueError("The original build is incomplete. Use resume with its original settings.")
    _, settings = build_settings(cfg_path, workers, pilot_targets, num_per_topic)
    recorded = json.loads((root / "request.json").read_text())
    if any(recorded.get(key) != value for key, value in settings.items()):
        raise ValueError("Offline replay requires the recorded build settings.")
    destination = root.with_name(f"{root.name}-replay")
    suffix = 2
    while destination.exists():
        destination = root.with_name(f"{root.name}-replay-{suffix}")
        suffix += 1
    print(f"[replay] Rebuilding from recorded inputs into {destination}", flush=True)
    replay_pair(root, destination)


def prepare(root, cfg_path, workers, pilot_targets, upstream, *, resume, num_per_topic=None):
    cfg, settings = build_settings(cfg_path, workers, pilot_targets, num_per_topic)
    identity = environment_identity()
    request = {**identity, **settings, "upstream": upstream,
               "generation_inputs": "independent_live_pubmed_pmc_only"}
    request_path = root / "request.json"
    if request_path.exists():
        if json.loads(request_path.read_text()) != request:
            raise ValueError("Run inputs changed; restore the frozen code, dependencies and settings before resume")
    elif resume:
        raise ValueError("No saved generation request; use build with a new output directory")
    else:
        capture_implementation(root)
        request_path.write_text(json.dumps(request, indent=2) + "\n")
    plan_path = root / "plan.json"
    client = client_for(upstream)
    installed = [nano.as_dict(item) for item in nano.as_dict(client.list()).get("models", [])]
    digests = {name: next((item.get("digest") for item in installed
                         if item.get("model", item.get("name")) == name), None) for name in (QWEN, nano.MODEL)}
    for name, digest in digests.items():
        if not digest:
            raise ValueError(f"Model is missing: run ollama pull {name}")
    if digests[QWEN] != cfg["llm"]["expected_digest"]:
        raise ValueError("Qwen digest differs from the historical generation model")
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan["model_digests"] != digests:
            raise ValueError("Installed model digest changed since preparation")
        for name, expected in plan["config_hashes"].items():
            if nano.sha(root / name) != expected:
                raise ValueError(f"Frozen run configuration changed: {name}")
        return plan
    if workers == "auto":
        nano.run(["ollama", "stop", nano.MODEL], root / "build.log")
        measurement = calibrate(client)
        (root / "scheduling_measurement.json").write_text(json.dumps(measurement, indent=2) + "\n")
        selected = measurement["selected_workers"]
    else:
        selected = int(workers)
    configs = {}
    for arm, model in (("qwen", QWEN), ("nemotron", nano.MODEL)):
        full = arm_config(cfg, root / arm, model, digests[model], selected)
        smoke = copy.deepcopy(full)
        smoke["dataset"]["validation_profile"] = "smoke"
        smoke["retrieval"]["num_meta_analyses_per_topic"] = pilot_targets
        smoke["split"]["min_meta_analyses_per_topic"] = 1
        smoke["paths"].update(raw_csv=str(root / f"pilots/{arm}/raw.csv"), split_dir=str(root / f"pilots/{arm}/splits"))
        for name, value in ((f"{arm}.yaml", full), (f"{arm}_smoke.yaml", smoke)):
            (root / name).write_text(yaml.safe_dump(value, sort_keys=False))
            configs[name] = nano.sha(root / name)
    plan = {**request, "model_digests": digests, "config_hashes": configs,
            "selected_workers": selected}
    (root / "plan.json.tmp").write_text(json.dumps(plan, indent=2) + "\n")
    (root / "plan.json.tmp").replace(plan_path)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "pilot", "resume", "verify", "replay"])
    parser.add_argument("--output-dir", type=Path, default=Path("runs/paired-001"))
    parser.add_argument("--from-run", type=Path, help="Completed paired run to replay offline")
    parser.add_argument("--replay-if-complete", action="store_true",
                        help="Replay a completed build offline when repeating the same build command")
    parser.add_argument("--config", type=Path, default=Path("configs/cardiology_three_topic.yaml"))
    parser.add_argument("--workers", choices=["auto", "4", "8"], default="4")
    parser.add_argument("--pilot-targets", type=int,
                        help="Search cap per topic for each pilot; 0 goes directly to a full scan")
    parser.add_argument("--num-per-topic", type=int, help="Override the full-run search cap for both models")
    parser.add_argument("--compare-with", type=Path,
                        help="Compare against pinned HF files after independent generation")
    parser.add_argument("--compare-run", type=Path, help="Also compare both models against an earlier paired run")
    args = parser.parse_args(argv)
    root = args.output_dir.resolve()
    if args.replay_if_complete and args.mode != "build":
        parser.error("--replay-if-complete is only used with build")
    if args.mode == "replay":
        if args.from_run is None:
            parser.error("replay requires --from-run and a new --output-dir")
        replay_pair(args.from_run.resolve(), root)
        return 0
    if args.from_run is not None:
        parser.error("--from-run is only used with replay")
    os.chdir(REPO)
    if args.pilot_targets is None:
        args.pilot_targets = 25 if args.mode == "pilot" else 0
    if args.pilot_targets not in (0,) and args.pilot_targets < 3:
        parser.error("A pilot needs a search cap of at least three per topic.")
    if args.mode == "pilot" and args.pilot_targets == 0:
        parser.error("A pilot needs a search cap of at least three per topic.")
    if args.num_per_topic is not None and args.num_per_topic < 1:
        parser.error("--num-per-topic must be positive")
    baseline_run = args.compare_run.resolve() if args.compare_run else None
    if baseline_run == root:
        parser.error("--compare-run must refer to an earlier run in a separate directory")
    reference = args.compare_with.resolve() if args.compare_with else None
    if args.mode == "verify":
        report = compare_outputs(root, reference, baseline_run)
        print(f"Topic coverage: {root / 'coverage_report.json'}")
        if reference is not None:
            print(f"HF comparison: {root / 'hf_comparison.json'}")
            print(f"Qwen pair Jaccard: {report['qwen_pair_jaccard']:.1%}")
        return 0 if report["both_arms_meet_coverage"] else 2
    if args.mode in {"build", "pilot"}:
        if args.replay_if_complete and root.exists():
            replay_completed_build(root, args.config.resolve(), args.workers,
                                   args.pilot_targets, args.num_per_topic)
            return 0
        root.mkdir(parents=True, exist_ok=False)
    elif not root.is_dir():
        raise ValueError("No generation run found; use build with a new directory")
    with (root / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from meta_screening.transient import is_transient_error

        with PipelineTimer(root / "run_timing.json", args.mode) as timing:
            with timing.measure("offline_tests"):
                nano.run([sys.executable, "-m", "pytest", "-q"], root / "build.log")
            with timing.measure("prepare"):
                while True:
                    try:
                        plan = prepare(root, args.config.resolve(), args.workers, args.pilot_targets,
                                       nano.upstream_host(), resume=args.mode == "resume",
                                       num_per_topic=args.num_per_topic)
                        break
                    except Exception as exc:
                        if not is_transient_error(exc):
                            raise
                        print("[retry] Temporary preparation outage; waiting 10 seconds.", flush=True)
                        time.sleep(10)
            timing.report["targets_per_topic"] = plan["targets_per_topic"]
            timing.report["verification_workers"] = plan["selected_workers"]
            print(f"[generation] {plan['targets_per_topic']} target cap per topic for both models, "
                  f"{plan['selected_workers']} ordered workers. Timing: {timing.path}", flush=True)
            while True:
                try:
                    if args.mode == "pilot":
                        generate_pair(root, plan, reference, timing, baseline_run, pilot_only=True)
                        print(f"[pilot] Both models passed topic coverage. Reports: {root / 'pilots'}", flush=True)
                        return 0
                    comparison = generate_pair(root, plan, reference, timing, baseline_run)
                    break
                except Exception as exc:
                    if not is_transient_error(exc):
                        raise
                    print("[retry] Temporary model-probe outage; waiting 10 seconds before verified resume.", flush=True)
                    time.sleep(10)
            (root / "generation_complete_report.json").write_text(json.dumps({
                "both_generators_completed": True, "reference_used_during_generation": False,
                "primary_arm": "nemotron", "ablation_arm": "qwen",
                "primary_coverage_passed": comparison.get("primary_coverage_passed"),
                "both_arms_meet_coverage": comparison.get("both_arms_meet_coverage"),
                "coverage": "coverage_report.json", "timing": timing.path.name,
                **({"hf_comparison": "hf_comparison.json"} if reference else {}),
                **({"earlier_run_comparison": "run_comparison.json"} if baseline_run else {}),
            }, indent=2) + "\n")
        print(f"[generation] Both arms produced datasets. Topic coverage: {root / 'coverage_report.json'}", flush=True)
        if not comparison.get("both_arms_meet_coverage"):
            print("[generation] The paired datasets fall short of the configured topic-coverage minimum.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped. Resume the same generation directory with the original settings.", file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"[error] Generation run stopped: {exc}", file=sys.stderr)
        raise SystemExit(2)
