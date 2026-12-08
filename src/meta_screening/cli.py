"""Public CLI for `meta-screening`. Runs from a pip install, not only a git checkout."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from meta_screening import DISTRIBUTION_NAME, __version__
from meta_screening.env_file import load_local_env
from meta_screening.preflight import (
    HF_DATASET_URL,
    print_report as print_preflight_report,
    run_download_checks,
    run_rebuild_checks,
    write_report as write_preflight_report,
)
from meta_screening.pipeline_timing import PipelineTimer
from meta_screening.provenance import write_run_provenance
from meta_screening.setup_credentials import ensure_ncbi_credentials, run_interactive_setup

DEFAULT_CONFIG = "configs/cardiology_three_topic.yaml"
INSTALLED_DEFAULT_CONFIG = (
    Path(sys.prefix)
    / "share"
    / DISTRIBUTION_NAME
    / "configs"
    / "cardiology_three_topic.yaml"
)
DEFAULT_RAW = "data/cardiology_three_topic_raw.csv"
DEFAULT_SPLIT_DIR = "data/cardiology_three_topic_splits"
GITHUB = "https://github.com/mGalarnyk/Meta-Analysis-Screen"
PYPI = f"https://pypi.org/project/{DISTRIBUTION_NAME}/"


def run_module(module: str, argv: list[str]) -> int:
    cmd = [sys.executable, "-m", module, *argv]
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def resolve_config_path(value: str | None) -> Path:
    """Resolve an explicit config or the source/wheel default config."""
    if value and value.startswith("bundled:"):
        presets = {"bundled:smoke": "cardiology_smoke.yaml", "bundled:cardiology": "cardiology_three_topic.yaml", "bundled:v2": "cardiology_three_topic.yaml"}
        if value not in presets:
            raise SystemExit("[error] Unknown bundled config. Use bundled:smoke or bundled:cardiology.")
        installed = INSTALLED_DEFAULT_CONFIG.with_name(presets[value])
        if installed.is_file():
            return installed
        return Path(__file__).resolve().parents[2] / "configs" / presets[value]
    if value:
        return Path(value)
    source_checkout = Path(DEFAULT_CONFIG)
    if source_checkout.is_file():
        return source_checkout
    if INSTALLED_DEFAULT_CONFIG.is_file():
        return INSTALLED_DEFAULT_CONFIG
    return source_checkout


def resolve_output_paths(args: argparse.Namespace, cfg: dict) -> tuple[Path, Path]:
    """Return raw/split paths, with --output-dir providing an isolated run root."""
    output_dir = getattr(args, "output_dir", None)
    if output_dir:
        root = Path(output_dir).expanduser().resolve()
        return root / "raw.csv", root / "splits"
    return (
        Path(cfg["paths"]["raw_csv"]),
        Path(getattr(args, "split_dir", None) or cfg["paths"]["split_dir"]),
    )


def cmd_replay(args: argparse.Namespace) -> int:
    from .replay_dataset import main as replay_main
    return replay_main(["--reference", str(args.reference), "--output-dir", str(args.output_dir)])


def workflow_script(name: str) -> Path:
    source = Path(__file__).resolve().parents[2] / "scripts" / name
    installed = INSTALLED_DEFAULT_CONFIG.parents[1] / "scripts" / name
    return source if source.is_file() else installed


def cmd_curate_release(args: argparse.Namespace) -> int:
    script = workflow_script("curate_release.py")
    if not script.is_file():
        print("[error] Release curation script is missing from this installation.", file=sys.stderr)
        return 2
    command = [sys.executable, str(script), "--run", str(args.run), "--output-dir", str(args.output_dir)]
    for option, path in (("--adjudications", args.adjudications), ("--section-cleaned", args.section_cleaned)):
        if path is not None:
            command.extend((option, str(path)))
    return subprocess.call(command)


def cmd_prepare_inference(args: argparse.Namespace) -> int:
    from .inference_cohort import prepare_cohort

    try:
        report = prepare_cohort(
            args.split_dir, args.output_dir, args.condition, args.require_topic,
            args.min_reviews_per_topic,
        )
    except (OSError, ValueError) as exc:
        print(f"[error] Inference preparation failed: {exc}", file=sys.stderr)
        return 2
    for split, item in report["splits"].items():
        print(f"[inference] {split}: {item['retained']['rows']:,}/{item['original']['rows']:,} pairs retained")
        if item["insufficient_topics"]:
            print(f"[error] {split} has insufficient review coverage: {', '.join(item['insufficient_topics'])}")
    print(f"[inference] Report: {args.output_dir / 'inference_cohort.json'}")
    return 0 if report["coverage_passed"] else 2


def cmd_info(_: argparse.Namespace) -> int:
    print(f"meta-screening  |  {__version__}")
    print("Task: citation-conditioned relevance prioritization; human final eligibility.")
    print(f"\nDataset  {HF_DATASET_URL}\nSource   {GITHUB}\nPyPI     {PYPI}")
    print("\nUse the published Nemotron or Qwen cohort")
    print("  Model input        *_clean.parquet within the selected cohort")
    print(f"  Usage guide        {GITHUB}/blob/main/docs/INFERENCE.md")
    print("  Download           meta-screening download --cohort nemotron --all-splits")
    print("\nRebuild from PubMed")
    print("  1. meta-screening init")
    print("  2. Install/start Ollama, then ollama pull qwen2.5:14b")
    print("  3. meta-screening prepare-oa-index --oa-source pubmed")
    print("  4. meta-screening doctor --config bundled:smoke --skip-tokenizer")
    print("  5. meta-screening build --config bundled:smoke --output-dir ./runs/smoke --num-per-topic 25")
    print("\nOptional token counts require access to the Llama 3 tokenizer.")
    print("The paired build uses Nemotron 3 Nano and Qwen 2.5 14B for generation.")
    print("Generation temperature and seed are forwarded to Ollama and recorded.")
    print("Use a fresh run directory each time; resume an existing run with meta-screening resume.")
    print("Full builds record provenance, audits, and dataset_ready_report.json.")
    print("Run timing: splits/pipeline_timing.json. Compare runs: meta-screening compare-runs --help")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    run_interactive_setup()
    return 0


def cmd_prepare_oa_index(args: argparse.Namespace) -> int:
    import requests
    from meta_screening.oa_index import generate_index

    if args.max_batches is not None and args.max_batches < 1:
        print("[error] --max-batches must be positive", file=sys.stderr)
        return 2
    try:
        complete = generate_index(Path(args.output_dir), Path(args.work_dir),
                                  force=args.force, max_batches=args.max_batches, retry_delay=args.retry_delay,
                                  fetch_batch_size=args.fetch_batch_size, oa_source=args.oa_source)
    except KeyboardInterrupt:
        print("\n[oa-index] Interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        status = f", HTTP {response.status_code}" if response is not None else ""
        print(f"[error] NCBI request failed ({type(exc).__name__}{status}). "
              "Check the HTTP status or connection settings; the failed batch was not saved.", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"[error] OA index preparation failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        # Request exception URLs can contain credentials; do not echo them.
        print(f"[error] OA index preparation failed ({type(exc).__name__}). "
              "Check connectivity and rerun the same command to resume.", file=sys.stderr)
        return 2
    return 0 if complete else 3


def cmd_download(args: argparse.Namespace) -> int:
    from meta_screening.download_dataset import run
    return run(args)


def cmd_doctor(args: argparse.Namespace) -> int:
    if args.download_only:
        report = run_download_checks()
    else:
        config = resolve_config_path(args.config)
        if not config.is_file():
            print(
                f"[error] config not found: {config.resolve()}",
                file=sys.stderr,
            )
            return 2
        try:
            cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            print(f"[error] could not read config: {type(exc).__name__}", file=sys.stderr)
            return 2
        if not isinstance(cfg, dict):
            print("[error] config is empty or is not a YAML mapping", file=sys.stderr)
            return 2
        report = run_rebuild_checks(
            cfg,
            tokenizer=args.tokenizer,
            require_tokenizer=not args.skip_tokenizer,
            online=not args.offline,
        )
    print_preflight_report(report)
    if args.out:
        write_preflight_report(report, args.out)
        print(f"Report: {Path(args.out).resolve()}")
    return 0 if report["passed"] else 2


def _build_preflight(args: argparse.Namespace, cfg: dict) -> dict:
    if bool(getattr(args, "skip_preflight", False)):
        print("[warning] Skipping environment preflight at user request.")
        return {
            "mode": "rebuild",
            "passed": True,
            "failures": [],
            "warnings": ["preflight skipped by user"],
            "checks": [],
        }
    report = run_rebuild_checks(
        cfg,
        tokenizer=args.tokenizer,
        require_tokenizer=bool(args.add_token_counts),
        online=True,
    )
    print_preflight_report(report)
    return report


def _run_build_pipeline(args: argparse.Namespace, config: Path, cfg: dict, overwrite: bool) -> int:
    profile = cfg.get("dataset", {}).get("validation_profile", "release")
    if profile not in {"smoke", "release", "demo", "research"}:
        print("[error] dataset.validation_profile must be smoke, demo, research or release", file=sys.stderr)
        return 2
    smoke = profile == "smoke"
    model_inputs = getattr(args, "model_inputs", False)
    if smoke and args.run_flatten:
        print("[error] Smoke validation cannot build publication release artifacts. Use the full config.", file=sys.stderr)
        return 2
    raw_output, split_dir = resolve_output_paths(args, cfg)
    if not overwrite:
        from .build_identity import checkpoint_identity, verify_checkpoint
        llm = cfg.get("llm", {})
        generation = {"provider": str(llm.get("provider", "ollama")), "model": str(llm.get("model", "llama3")),
                      "temperature": float(llm.get("temperature", 0)), "seed": int(llm.get("seed", 42))}
        if llm.get("think") is not None:
            generation["think"] = llm["think"]
        model_check = next((c for c in args.preflight_report.get("checks", []) if c.get("name") == "Ollama model"), {})
        digest = model_check.get("metadata", {}).get("digest")
        if not digest and cfg.get("generation_quality", {}).get("enabled"):
            print("[error] Resume requires a preflight model digest; run without --skip-preflight.", file=sys.stderr)
            return 2
        if cfg.get("generation_quality", {}).get("enabled"):
            generation["model_digest"] = digest
        try:
            verify_checkpoint(split_dir / "checkpoint" / "run_config.json", checkpoint_identity(cfg, args.num_per_topic, generation))
        except (ValueError, OSError) as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 2
    provenance_path = write_run_provenance(
        split_dir=split_dir,
        config_path=config,
        cfg=cfg,
        preflight_report=args.preflight_report,
        mode="build" if overwrite else "resume",
        num_per_topic=args.num_per_topic,
        tokenizer=args.tokenizer,
        token_batch_size=getattr(args, "token_batch_size", 64),
        add_token_counts=bool(args.add_token_counts),
        build_release_artifacts=bool(args.run_flatten),
        export_model_inputs=model_inputs,
    )
    print(f"Run provenance: {provenance_path}", flush=True)
    timer = PipelineTimer(
        split_dir / "pipeline_timing.json",
        mode="build" if overwrite else "resume",
    )

    def run_stage(stage: str, module: str, argv: list[str]) -> int:
        return timer.run(stage, lambda: run_module(module, argv))

    split_seed = int(cfg.get("split", {}).get("seed", 42))
    cutoff = str(cfg.get("dataset", {}).get("target_meta_cutoff", "2024-01-01"))
    cmd = [
        "--config",
        str(config),
        "--output",
        str(raw_output),
        "--split-dir",
        str(split_dir),
        "--num-per-topic",
        str(args.num_per_topic),
    ]
    if overwrite:
        cmd.append("--overwrite")
    completed_builder_report = split_dir / "build_report.json"
    if not overwrite and completed_builder_report.is_file() and raw_output.is_file():
        print(
            f"[resume] Raw construction and splitting already completed; "
            f"preserving {raw_output} and continuing post-processing.",
            flush=True,
        )
        timer.skip("dataset_builder", "raw construction and splitting already completed")
    else:
        rc = run_stage("dataset_builder", "meta_screening.dataset_builder", cmd)
        if rc != 0:
            return timer.finish(rc)
    if args.add_token_counts:
        finalize_argv = [
            "--split-dir",
            str(split_dir),
            "--tokenizer",
            args.tokenizer,
            "--batch-size",
            str(getattr(args, "token_batch_size", 64)),
            "--include-clean",
            "--overwrite",
        ]
        if not overwrite:
            finalize_argv.append("--skip-complete")
        rc = run_stage(
            "finalize_dataset",
            "meta_screening.finalize_dataset",
            finalize_argv,
        )
        if rc != 0:
            return timer.finish(rc)
    if args.run_flatten or model_inputs:
        rc = run_stage(
            "parquet_export",
            "meta_screening.release_artifacts",
            [
                "--from-clean-dir",
                str(split_dir),
                "--out-report",
                str(split_dir / "parquet_export_report.json"),
            ],
        )
        if rc != 0:
            return timer.finish(rc)
    if args.run_flatten:
        preview_argv: list[str] = []
        for split in ["train", "validation", "test"]:
            preview_argv.extend(
                ["--preview-input", str(split_dir / f"{split}_clean.parquet")]
            )
        preview_argv.extend(
            [
                "--out-report",
                str(split_dir / "excel_preview_report.json"),
                "--manual-review-out",
                str(split_dir / "manual_debug_100_rows.csv"),
                "--manual-review-seed",
                str(split_seed),
            ]
        )
        rc = run_stage(
            "excel_previews_and_manual_review",
            "meta_screening.release_artifacts",
            preview_argv,
        )
        if rc != 0:
            return timer.finish(rc)

    audit_steps = [
        (
            "meta_screening.audit_splits",
            [
                "--raw", str(raw_output),
                "--split-dir", str(split_dir),
                "--cutoff", cutoff,
                "--out", str(split_dir / "audit_report.json"),
            ],
        ),
        (
            "meta_screening.dataset_stats",
            [
                "--raw", str(raw_output),
                "--split-dir", str(split_dir),
                "--out", str(split_dir / "dataset_stats.json"),
            ],
        ),
        (
            "meta_screening.truncation_audit",
            [
                "--raw", str(raw_output),
                "--split-dir", str(split_dir),
                "--out", str(split_dir / "truncation_report.json"),
            ],
        ),
    ]
    if smoke:
        audit_steps[0][1].append("--smoke")
    for module, argv in audit_steps:
        rc = run_stage(module.rsplit(".", 1)[-1], module, argv)
        if rc != 0:
            return timer.finish(rc)

    if smoke:
        audit = json.loads((split_dir / "audit_report.json").read_text())
        smoke_report = {
            "passed": bool(audit.get("passed")), "validation_profile": "smoke",
            "release_eligible": False, "token_counts_requested": bool(args.add_token_counts),
            "rows": {name: summary.get("rows", 0) for name, summary in audit.get("summaries", {}).items()},
            "note": "Pipeline smoke check only; empty held-out splits are allowed. Full release validation is required before publication.",
        }
        report_path = split_dir / "smoke_ready_report.json"
        report_path.write_text(json.dumps(smoke_report, indent=2) + "\n")
        timer.skip("release_check", "smoke profile; publication validation remains required for a full build")
        print(f"[smoke] Pipeline checks passed. Report: {report_path}", flush=True)
        return timer.finish(0)

    if model_inputs:
        print(f"[generate] Construction, Parquet export, and split audits passed. Model inputs: {split_dir}", flush=True)
        return timer.finish(0)

    if profile == "demo" and not args.run_flatten:
        timer.skip("release_check", "demo completion records source rights separately from redistribution policy")
        print("[demo] Construction and scientific audits passed; the launcher will finalize model files.", flush=True)
        return timer.finish(0)

    if args.add_token_counts:
        ready_argv = [
            "--config", str(config),
            "--raw", str(raw_output),
            "--split-dir", str(split_dir),
            "--out", str(split_dir / "dataset_ready_report.json"),
        ]
        if args.run_flatten:
            ready_argv.append("--require-release-artifacts")
        rc = run_stage("release_check", "meta_screening.release_check", ready_argv)
        if rc == 0 and args.run_flatten and cfg.get("generation_quality", {}).get("enabled"):
            rc = run_stage("generation_review", "meta_screening.generation_review",
                           ["--split-dir", str(split_dir), "--out", str(split_dir.parent / "manual_review")])
        if rc == 0 and args.run_flatten and cfg.get("generation_quality", {}).get("enabled"):
            rc = run_stage("verify_generation", "meta_screening.verify_generation", ["--run", str(split_dir.parent)])
        return timer.finish(rc)
    return timer.finish(0)


def cmd_build(args: argparse.Namespace) -> int:
    if args.run_flatten and not args.add_token_counts:
        print(
            "[error] --build-release-artifacts requires --add-token-counts for the exact "
            "74-column v2 release schema.",
            file=sys.stderr,
        )
        return 2
    config = resolve_config_path(args.config)
    if not config.is_file():
        print(
            f"[error] config not found: {config.resolve()}\n"
            "Pass --config to a YAML file. Default configs live in the GitHub repo "
            f"under configs/ ({GITHUB}).",
            file=sys.stderr,
        )
        return 2
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw_output, split_dir = resolve_output_paths(args, cfg)
    if getattr(args, "output_dir", None):
        existing = [path for path in (raw_output, split_dir) if path.exists()]
        if existing:
            print(
                "[error] --output-dir must identify a new run. Refusing to replace: "
                + ", ".join(str(path) for path in existing)
                + "\nChoose another directory, or use `meta-screening resume` for that run.",
                file=sys.stderr,
            )
            return 2
    ancestor = split_dir.resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        print(f"[error] Output path is not writable: {split_dir}. "
              "Choose a local path such as ./runs/smoke-001.", file=sys.stderr)
        return 2
    ensure_ncbi_credentials()
    preflight_report = _build_preflight(args, cfg)
    if not preflight_report["passed"]:
        print(
            "[error] Environment preflight failed; no dataset work was started. "
            "Fix the failed checks or inspect them with `meta-screening doctor`.",
            file=sys.stderr,
        )
        return 75 if preflight_report.get("retryable") else 2
    args.preflight_report = preflight_report
    return _run_build_pipeline(args, config, cfg, overwrite=True)


def cmd_resume(args: argparse.Namespace) -> int:
    """Continue a build that crashed or was interrupted partway through.

    Uses the same checkpoint (progress ledger + LLM answer cache) that `build`
    writes as it goes, so already-committed target meta-analyses are never
    reprocessed and any Ollama answers already given are replayed rather than
    re-asked (an LLM can answer the same prompt differently on a retry).
    """
    if args.run_flatten and not args.add_token_counts:
        print(
            "[error] --build-release-artifacts requires --add-token-counts for the exact "
            "74-column v2 release schema.",
            file=sys.stderr,
        )
        return 2
    config = resolve_config_path(args.config)
    if not config.is_file():
        print(
            f"[error] config not found: {config.resolve()}\n"
            "Pass --config to a YAML file. Default configs live in the GitHub repo "
            f"under configs/ ({GITHUB}).",
            file=sys.stderr,
        )
        return 2
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    _, split_dir = resolve_output_paths(args, cfg)
    checkpoint_path = split_dir / "checkpoint" / "progress.jsonl"
    if not checkpoint_path.exists():
        print(
            f"[error] No checkpoint found at {checkpoint_path}.\n"
            "There's nothing to resume. Use `meta-screening build` to start a new run.",
            file=sys.stderr,
        )
        return 2
    ensure_ncbi_credentials()
    preflight_report = _build_preflight(args, cfg)
    if not preflight_report["passed"]:
        print(
            "[error] Environment preflight failed; the checkpoint was not changed.",
            file=sys.stderr,
        )
        return 75 if preflight_report.get("retryable") else 2
    args.preflight_report = preflight_report
    print(f"[resume] Continuing from checkpoint: {checkpoint_path}")
    return _run_build_pipeline(args, config, cfg, overwrite=False)


def cmd_generate(args: argparse.Namespace) -> int:
    """Build local Parquet inputs with a selected Ollama model."""
    from filelock import FileLock, Timeout

    from .execution import verification_workers
    from .preflight import probe_generation_model

    root = Path(args.output_dir).expanduser().resolve()
    config = root / "generation.yaml"
    checkpoint = root / "splits" / "checkpoint" / "run_config.json"
    try:
        if args.resume:
            if any(v is not None for v in (args.model, args.config, args.num_per_topic,
                                          args.workers, args.think, args.tokenizer)) or args.pull:
                raise ValueError("--resume uses the saved settings. Pass only --resume and --output-dir.")
            if not config.is_file():
                raise ValueError(f"No generation settings found at {config}.")
            cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        else:
            model = (args.model or "").strip()
            if not model or model.startswith("-"):
                raise ValueError("Specify an Ollama model tag, such as qwen2.5:14b.")
            if root.exists():
                raise ValueError(f"Output directory already exists: {root}. Choose a new path or use --resume.")
            bundled_recipe = args.config in (None, "bundled:cardiology", "bundled:v2")
            template = resolve_config_path(args.config or "bundled:cardiology")
            cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
            if cfg.get("dataset", {}).get("validation_profile") == "smoke":
                raise ValueError("Use the default three-topic recipe or a full YAML config for generate.")
            cfg.setdefault("dataset", {})["validation_profile"] = "research"
            llm = cfg.setdefault("llm", {})
            if ":" not in model.rsplit("/", 1)[-1]:
                model += ":latest"
            if bundled_recipe or model != llm.get("model"):
                llm.pop("expected_digest", None)
            llm["model"] = model
            cfg.pop("ablation_transport", None)
            if args.think == "auto":
                llm.pop("think", None)
            elif args.think is not None:
                llm["think"] = {"off": False, "on": True}.get(args.think, args.think)
            cfg.setdefault("execution", {})["verification_workers"] = 1 if args.workers is None else args.workers
            if args.num_per_topic is not None:
                cfg["retrieval"]["num_meta_analyses_per_topic"] = args.num_per_topic
            elif bundled_recipe:
                cfg["retrieval"]["num_meta_analyses_per_topic"] = 1500
            inputs = cfg.setdefault("model_inputs", {})
            inputs["tokenizer"] = args.tokenizer or inputs.get("tokenizer") or os.environ.get(
                "LLAMA3_TOKENIZER", "meta-llama/Meta-Llama-3-8B-Instruct"
            )
            paths = cfg["paths"]
            paths["raw_csv"] = str(root / "raw.csv")
            paths["split_dir"] = str(root / "splits")

        verification_workers(cfg)
        args.num_per_topic = int(cfg["retrieval"]["num_meta_analyses_per_topic"])
        if args.num_per_topic < 1:
            raise ValueError("--num-per-topic must be positive.")
        args.tokenizer = cfg["model_inputs"]["tokenizer"]
        ensure_ncbi_credentials()
        if args.pull and subprocess.call(["ollama", "pull", cfg["llm"]["model"]]):
            raise ValueError(f"Ollama could not pull {cfg['llm']['model']}.")
        args.preflight_report = _build_preflight(args, cfg)
        if not args.preflight_report["passed"]:
            return 75 if args.preflight_report.get("retryable") else 2
        installed = next((c.get("metadata") or {} for c in args.preflight_report["checks"]
                          if c["name"] == "Ollama model"), {})
        digest = installed.get("digest")
        if not digest:
            raise ValueError("Ollama did not report a model digest. Verify the installed model with `ollama list`.")
        if cfg["llm"].get("expected_digest", digest) != digest:
            raise ValueError("The installed model differs from the saved model digest.")
        probe_generation_model(cfg)

        if not args.resume:
            root.mkdir(parents=True, exist_ok=False)
        with FileLock(str(root / ".generate.lock"), timeout=0):
            if not args.resume:
                cfg["llm"]["expected_digest"] = digest
                config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            if args.resume and not checkpoint.is_file() and (root / "raw.csv").exists():
                raise ValueError("Run has raw output but no checkpoint identity. Preserve it and choose a new path.")
            return _run_build_pipeline(args, config, cfg, overwrite=not checkpoint.is_file())
    except Timeout:
        print(f"[generate] A generation command already holds the run lock at {root}.", file=sys.stderr)
    except (OSError, ValueError, KeyError, AttributeError, TypeError, yaml.YAMLError) as exc:
        print(f"[generate] {exc}", file=sys.stderr)
    return 2


def cmd_excel_preview(args: argparse.Namespace) -> int:
    argv: list[str] = []
    for path in args.input:
        argv.extend(["--preview-input", path])
    if args.out_report:
        argv.extend(["--out-report", args.out_report])
    if args.manual_review_out:
        argv.extend(["--manual-review-out", args.manual_review_out])
        argv.extend(["--manual-review-seed", str(args.manual_review_seed)])
    return run_module("meta_screening.release_artifacts", argv)


def cmd_validate_preview(args: argparse.Namespace) -> int:
    argv = ["--validate-preview", args.source, args.preview]
    if args.out_report:
        argv.extend(["--out-report", args.out_report])
    return run_module("meta_screening.release_artifacts", argv)


def cmd_parquet_export(args: argparse.Namespace) -> int:
    argv: list[str] = []
    for path in args.input:
        argv.extend(["--input-csv", path])
    if args.out_report:
        argv.extend(["--out-report", args.out_report])
    return run_module("meta_screening.release_artifacts", argv)


def cmd_audit(args: argparse.Namespace) -> int:
    return run_module(
        "meta_screening.audit_splits",
        [
            "--raw",
            args.raw,
            "--split-dir",
            args.split_dir,
            "--cutoff",
            args.cutoff,
            "--out",
            args.out,
        ],
    )


def cmd_stats(args: argparse.Namespace) -> int:
    return run_module(
        "meta_screening.dataset_stats",
        ["--raw", args.raw, "--split-dir", args.split_dir, "--out", args.out],
    )


def cmd_truncation_audit(args: argparse.Namespace) -> int:
    argv = ["--raw", args.raw, "--split-dir", args.split_dir, "--out", args.out]
    if args.flagged_out_dir:
        argv.extend(["--flagged-out-dir", args.flagged_out_dir])
    return run_module("meta_screening.truncation_audit", argv)


def cmd_release_check(args: argparse.Namespace) -> int:
    config = resolve_config_path(args.config)
    argv = [
        "--config", str(config),
        "--raw", args.raw,
        "--split-dir", args.split_dir,
        "--out", args.out,
    ]
    if args.require_release_artifacts:
        argv.append("--require-release-artifacts")
    return run_module("meta_screening.release_check", argv)


def cmd_generation_review(args: argparse.Namespace) -> int:
    return run_module("meta_screening.generation_review", ["--split-dir", args.split_dir, "--out", args.out])


def cmd_quality_pilot(args: argparse.Namespace) -> int:
    from .quality_pilot import run
    args.config = str(resolve_config_path(args.config))
    args.rows = 25
    return run(args)


def cmd_compare_runs(args: argparse.Namespace) -> int:
    return run_module(
        "meta_screening.compare_runs",
        [
            "--baseline-split-dir", args.baseline_split_dir,
            "--candidate-split-dir", args.candidate_split_dir,
            "--out", args.out,
        ],
    )


def cmd_finalize_existing(args: argparse.Namespace) -> int:
    argv = ["--split-dir", args.split_dir, "--tokenizer", args.tokenizer]
    if args.include_clean:
        argv.append("--include-clean")
    if args.overwrite:
        argv.append("--overwrite")
    if args.skip_token_counts:
        argv.append("--skip-token-counts")
    return run_module("meta_screening.finalize_dataset", argv)


def cmd_sample_debug(args: argparse.Namespace) -> int:
    script = workflow_script("sample_debug_rows.py")
    if not script.is_file():
        print(
            "[error] The sample-debug script is missing from this installation.",
            file=sys.stderr,
        )
        return 2
    cmd = [
        sys.executable,
        str(script),
        "--split-dir",
        args.split_dir,
        "--rows-per-split",
        str(args.rows_per_split),
        "--seed",
        str(args.seed),
        "--out",
        args.out,
    ]
    if args.clean:
        cmd.append("--clean")
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def cmd_manual_review(args: argparse.Namespace) -> int:
    return run_module(
        "meta_screening.excel_exports",
        [
            "--manual-review-only",
            "--split-dir",
            args.split_dir,
            "--manual-review-out",
            args.out,
            "--manual-review-seed",
            str(args.seed),
        ],
    )


def main(argv: list[str] | None = None) -> int:
    load_local_env()

    parser = argparse.ArgumentParser(
        prog="meta-screening",
        description=(
            "Build and audit full-text systematic-review screening benchmarks. "
            "Most users only need the Hugging Face dataset; use the CLI to rebuild."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generation-review", help="Create full-text and balanced citation-label QA companions; preserve existing judgments.")
    p.add_argument("--split-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_generation_review)

    p = sub.add_parser("quality-pilot", help="Run a source-audited development pilot (see python -m meta_screening.quality_pilot --help).")
    p.add_argument("--config", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--max-targets-per-topic", type=int, default=30)
    p.add_argument("--accepted-targets-per-topic", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--prioritize-run")
    p.add_argument("--stop-at-minimum-nonrefs", action="store_true")
    p.set_defaults(func=cmd_quality_pilot)

    p = sub.add_parser("info", help="Show package version, dataset URL, and rebuild requirements.")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser(
        "init",
        help="Interactively set NCBI_EMAIL / NCBI_API_KEY / HF_TOKEN and save them to a local .env file.",
    )
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("download", help="Download and verify the gated Hugging Face model splits; no NCBI/Ollama needed.")
    from meta_screening.download_dataset import add_arguments
    add_arguments(p)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("prepare-oa-index", help="Generate a resumable PMC Open Access lookup from current NCBI data.")
    p.add_argument("--output-dir", default="data/oa", help="Destination for OA CSV, pickle, and source report (default: data/oa).")
    p.add_argument("--work-dir", default="runs/oa-index-cache", help="Persistent download and checkpoint directory; reuse to resume.")
    p.add_argument("--force", action="store_true", help="Regenerate even when a valid local index exists; replace outputs only at completion.")
    p.add_argument("--max-batches", type=int, help="Pause after this many batches; saves progress without publishing a partial index (exit 3).")
    p.add_argument("--retry-delay", type=float, default=10, help="Seconds to wait after disconnections or transient HTTP errors before retrying (default: 10). Retries continue until recovery or Ctrl+C.")
    p.add_argument("--fetch-batch-size", type=int, default=100, help="Articles per EFetch request, 1-500 (default: 100). Larger batches reduce request overhead but use more memory and transfer larger XML responses.")
    p.add_argument("--oa-source", choices=["auto", "pubmed"], default="pubmed", help="OA verification source (default: pubmed). PubMed downloads OA-qualified ID lists; auto uses PMC search/EFetch. Switching sources preserves progress.")
    p.set_defaults(func=cmd_prepare_oa_index)

    p = sub.add_parser(
        "doctor",
        help="Validate credentials, dataset access, Ollama, and tokenizer access before a run.",
    )
    p.add_argument("--config", default=None, help="Rebuild YAML; defaults to the bundled cardiology config.")
    p.add_argument(
        "--tokenizer",
        default=os.environ.get("LLAMA3_TOKENIZER", "meta-llama/Meta-Llama-3-8B-Instruct"),
    )
    p.add_argument(
        "--download-only",
        action="store_true",
        help="Only verify Hugging Face dataset access; no rebuild services are needed.",
    )
    p.add_argument("--skip-tokenizer", action="store_true", help="Do not load/test the tokenizer.")
    p.add_argument("--offline", action="store_true", help="Skip NCBI internet probes.")
    p.add_argument("--out", default=None, help="Optional JSON report path.")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("generate", help="Build and export a dataset with an Ollama model of your choice.")
    p.add_argument("model", nargs="?", help="Ollama model tag, such as qwen2.5:14b.")
    p.add_argument("--output-dir", required=True, help="New run directory, or the original run directory with --resume.")
    p.add_argument("--config", help="Custom YAML recipe. Defaults to the bundled three-topic recipe.")
    p.add_argument("--num-per-topic", type=int,
                   help="Max target search results per topic (default: 1,500 with the bundled recipe).")
    p.add_argument("--workers", type=int, help="Concurrent candidate verifiers, from 1 to 16 (default: 1).")
    p.add_argument("--think", choices=("auto", "off", "on", "low", "medium", "high"),
                   help="Set thinking mode if the model supports it. Defaults to the recipe or Ollama's automatic mode.")
    p.add_argument("--tokenizer", help="Tokenizer path or Hub ID for export token counts. Defaults to Llama 3.")
    p.add_argument("--pull", action="store_true", help="Run `ollama pull` before building.")
    p.add_argument("--resume", action="store_true", help="Continue using settings saved in --output-dir.")
    p.set_defaults(func=cmd_generate, add_token_counts=True, token_batch_size=8,
                   model_inputs=True, run_flatten=False)

    p = sub.add_parser("build", help="Run the cardiology dataset build pipeline.")
    p.add_argument(
        "--config",
        default=None,
        help=(
            "YAML config path. Defaults to configs/cardiology_three_topic.yaml in a "
            "source checkout or the copy bundled with the installed wheel."
        ),
    )
    p.add_argument("--num-per-topic", type=int, default=750, help="Target evidence syntheses per topic before filtering.")
    build_outputs = p.add_mutually_exclusive_group()
    build_outputs.add_argument(
        "--output-dir",
        default=None,
        help="New isolated run root; writes raw.csv and splits/ below it and refuses reuse.",
    )
    build_outputs.add_argument(
        "--split-dir",
        default=None,
        help="Advanced override for the split directory; raw output still comes from the YAML.",
    )
    p.add_argument(
        "--build-release-artifacts",
        "--run-flatten",
        dest="run_flatten",
        action="store_true",
        help=(
            "After finalization, create canonical Parquet model files and CSV previews. "
            "--run-flatten remains as a backward-compatible alias."
        ),
    )
    p.add_argument("--add-token-counts", action="store_true", help="After build, add Llama 3 token counts.")
    p.add_argument(
        "--token-batch-size",
        type=int,
        default=64,
        help="Tokenizer batch size; use 1-4 on memory-constrained machines (default: 64).",
    )
    p.add_argument(
        "--tokenizer",
        default=os.environ.get("LLAMA3_TOKENIZER", "meta-llama/Meta-Llama-3-8B-Instruct"),
    )
    p.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip environment checks (not recommended; intended for controlled/offline runs).",
    )
    p.set_defaults(func=cmd_build)

    p = sub.add_parser(
        "resume",
        help="Continue a build that crashed or was interrupted, from its checkpoint.",
    )
    p.add_argument(
        "--config",
        default=None,
        help="YAML config used for the original build; defaults to the source/wheel config.",
    )
    p.add_argument("--num-per-topic", type=int, default=750, help="Same value used for the original build.")
    resume_outputs = p.add_mutually_exclusive_group()
    resume_outputs.add_argument(
        "--output-dir",
        default=None,
        help="Same isolated run root passed to the original build.",
    )
    resume_outputs.add_argument(
        "--split-dir",
        default=None,
        help="Same advanced split-directory override used for the original build.",
    )
    p.add_argument(
        "--build-release-artifacts",
        "--run-flatten",
        dest="run_flatten",
        action="store_true",
        help="After finalization, create canonical Parquet model files and CSV previews.",
    )
    p.add_argument("--add-token-counts", action="store_true", help="After build, add Llama 3 token counts.")
    p.add_argument(
        "--token-batch-size",
        type=int,
        default=64,
        help="Same tokenizer batch size desired for finalization (use 1-4 for low memory).",
    )
    p.add_argument(
        "--tokenizer",
        default=os.environ.get("LLAMA3_TOKENIZER", "meta-llama/Meta-Llama-3-8B-Instruct"),
    )
    p.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip environment checks (not recommended; intended for controlled/offline runs).",
    )
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser(
        "excel-preview",
        help="Create all-column GUI review copies from canonical Parquet files.",
    )
    p.add_argument(
        "--input",
        action="append",
        required=True,
        help="Input *_clean.parquet path; repeat for multiple splits.",
    )
    p.add_argument("--out-report", default=None)
    p.add_argument(
        "--manual-review-out",
        default=None,
        help="With all three split inputs, also write the deterministic 100-row review CSV.",
    )
    p.add_argument("--manual-review-seed", type=int, default=42)
    p.set_defaults(func=cmd_excel_preview)

    p = sub.add_parser("replay", help="Re-parse the frozen HF cohort offline and reconstruct its saved splits.")
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("prepare-inference", help="Prepare common complete-case Parquet cohorts and report attrition.")
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--condition", action="append", required=True)
    p.add_argument("--require-topic", action="append", default=[])
    p.add_argument("--min-reviews-per-topic", type=int, default=1)
    p.set_defaults(func=cmd_prepare_inference)

    from . import clean_sections, screen_openai_compat, summarize_screen_results

    p = sub.add_parser("clean-sections", help="Recover source-backed sections from saved parse receipts.")
    clean_sections.add_arguments(p)
    p.set_defaults(func=clean_sections.run_command)

    p = sub.add_parser("curate-release", help="Curate a standalone or paired generation run offline.")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--adjudications", type=Path)
    p.add_argument("--section-cleaned", type=Path)
    p.set_defaults(func=cmd_curate_release)

    p = sub.add_parser("screen", help="Run a prepared split through an OpenAI-compatible model.")
    screen_openai_compat.add_arguments(p)
    p.set_defaults(func=screen_openai_compat.run_command)

    p = sub.add_parser("screen-metrics", help="Summarize screening predictions and ranking metrics.")
    summarize_screen_results.add_arguments(p)
    p.set_defaults(func=summarize_screen_results.run_command)

    p = sub.add_parser(
        "parquet-export",
        help="Convert complete 74-column v2 clean/flat CSVs to canonical Parquet.",
    )
    p.add_argument(
        "--input",
        action="append",
        required=True,
        help="Input *_clean.csv or legacy *_clean_flat.csv; repeat for multiple splits.",
    )
    p.add_argument("--out-report", default=None)
    p.set_defaults(func=cmd_parquet_export)

    p = sub.add_parser(
        "validate-preview",
        help="Compare canonical Parquet and an Excel preview cell by cell.",
    )
    p.add_argument("--source", required=True, help="Canonical *_clean.parquet file.")
    p.add_argument("--preview", required=True, help="Derived *_clean_excel_preview.csv file.")
    p.add_argument("--out-report", default=None)
    p.set_defaults(func=cmd_validate_preview)

    p = sub.add_parser("audit", help="Audit split integrity and leakage.")
    p.add_argument("--raw", default=DEFAULT_RAW)
    p.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    p.add_argument("--cutoff", default="2024-01-01")
    p.add_argument("--out", default=f"{DEFAULT_SPLIT_DIR}/audit_report.json")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("stats", help="Generate dataset statistics.")
    p.add_argument("--raw", default=DEFAULT_RAW)
    p.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    p.add_argument("--out", default=f"{DEFAULT_SPLIT_DIR}/dataset_stats.json")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser(
        "truncation-audit",
        help="Compare split text with citation-cleaned raw text and flag ending heuristics.",
    )
    p.add_argument("--raw", default=DEFAULT_RAW)
    p.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    p.add_argument("--out", default=f"{DEFAULT_SPLIT_DIR}/truncation_report.json")
    p.add_argument("--flagged-out-dir", default=None)
    p.set_defaults(func=cmd_truncation_audit)

    p = sub.add_parser(
        "release-check",
        help="Run the fail-closed publication gate on a completed build.",
    )
    p.add_argument("--config", default=None)
    p.add_argument("--raw", required=True)
    p.add_argument("--split-dir", required=True)
    p.add_argument("--require-release-artifacts", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_release_check)

    p = sub.add_parser(
        "compare-runs",
        help="Compare aggregate statistics and exact review/candidate overlap between runs.",
    )
    p.add_argument("--baseline-split-dir", required=True)
    p.add_argument("--candidate-split-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_compare_runs)

    p = sub.add_parser(
        "finalize-existing",
        help="Finalize existing splits with merged text fields and token counts.",
    )
    p.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    p.add_argument(
        "--tokenizer",
        default=os.environ.get("LLAMA3_TOKENIZER", "meta-llama/Meta-Llama-3-8B-Instruct"),
    )
    p.add_argument("--include-clean", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip-token-counts", action="store_true")
    p.set_defaults(func=cmd_finalize_existing)

    p = sub.add_parser("sample-debug", help="Create a small manual debug sample (git checkout).")
    p.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--rows-per-split", type=int, default=34)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/debug_samples/manual_debug_102_rows_clean.csv")
    p.set_defaults(func=cmd_sample_debug)

    p = sub.add_parser(
        "manual-review",
        help="Create the deterministic 100-row release review CSV from previews.",
    )
    p.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=f"{DEFAULT_SPLIT_DIR}/manual_debug_100_rows.csv")
    p.set_defaults(func=cmd_manual_review)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
