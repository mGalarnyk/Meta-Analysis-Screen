"""Flyte 2 local orchestration for vLLM inside a PACE Slurm allocation.

Run with ``flyte run --local``. PACE and Slurm own GPU allocation, while
Flyte executes and records the local task graph. No Union or Flyte control
plane is required.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import flyte


DEFAULT_MODELS = (
    "llama3.1:8b,llama3.1:70b,mistral,mixtral,biomistral,"
    "meditron3-8b,meditron3-70b"
)

pace_env = flyte.TaskEnvironment(
    name="pace-vllm-screening",
    env_vars={
        "VLLM_ATTENTION_BACKEND": "FLASHINFER",
    },
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pace_env.task(report=True)
def run_vllm_screening(
    dataset: str = "data/hf/meta-screening-benchmark/validation_clean.parquet",
    split_name: str = "validation",
    models: str = DEFAULT_MODELS,
    candidate_text_cols: str = "title_abstract,screening_evidence_8k",
    out_dir: str = "runs/context_safe_all_models",
    classify_limit: int = 0,
    classify_concurrency: int = 4,
    classify_batch_size: int = 32,
    vllm_max_num_seqs: int = 32,
) -> str:
    """Run the existing vLLM launcher under Flyte local task execution."""
    root = _repo_root()
    output = Path(out_dir)
    if not output.is_absolute():
        output = root / output
    output.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    hf_token = env.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is not set. Source .env before running Flyte.")
    env["HUGGING_FACE_HUB_TOKEN"] = hf_token
    env.setdefault("VLLM_ATTENTION_BACKEND", "FLASHINFER")

    command = [
        "bash",
        str(root / "scripts" / "run_parse_and_classify.sh"),
        "--backend",
        "vllm",
        "--skip-parse",
        "--csv",
        dataset,
        "--split-name",
        split_name,
        "--models",
        models,
        "--candidate-text-cols",
        candidate_text_cols,
        "--classify-limit",
        str(classify_limit),
        "--classify-concurrency",
        str(classify_concurrency),
        "--classify-batch-size",
        str(classify_batch_size),
        "--vllm-max-num-seqs",
        str(vllm_max_num_seqs),
        "--vllm-start-timeout-sec",
        "1800",
        "--out-dir",
        str(output),
        "--no-fetch-latest",
    ]
    subprocess.run(command, cwd=root, env=env, check=True)
    return str(output)


@pace_env.task(report=True)
def summarize_pace_run(out_dir: str) -> str:
    """Write one JSON metrics file for every prediction CSV in the run."""
    root = _repo_root()
    output = Path(out_dir)
    csv_paths = sorted(output.glob("screen_*.csv"))
    if not csv_paths:
        raise RuntimeError(f"No prediction CSVs found in {output}")
    summary_path = output / "summary.json"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "summarize_screen_results.py"),
            *[str(path) for path in csv_paths],
            "--out-json",
            str(summary_path),
        ],
        cwd=root,
        check=True,
    )
    return str(summary_path)


@pace_env.task(entrypoint=True, report=True)
def screen_all_models_pace(
    dataset: str = "data/hf/meta-screening-benchmark/validation_clean.parquet",
    split_name: str = "validation",
    models: str = DEFAULT_MODELS,
    candidate_text_cols: str = "title_abstract,screening_evidence_8k",
    out_dir: str = "runs/context_safe_all_models",
    classify_limit: int = 0,
) -> str:
    """Run all requested models sequentially and return the summary path."""
    output = run_vllm_screening(
        dataset=dataset,
        split_name=split_name,
        models=models,
        candidate_text_cols=candidate_text_cols,
        out_dir=out_dir,
        classify_limit=classify_limit,
    )
    return summarize_pace_run(out_dir=output)
