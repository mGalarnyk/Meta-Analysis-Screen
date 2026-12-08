"""Native Flyte 2 + vLLM batch screening.

Architecture:
  VLLMAppEnvironment -> async client task with TokenBatcher -> File artifacts

Unlike the legacy workflow, this module does not start vLLM with subprocesses
or depend on node-local output directories.
"""
from __future__ import annotations

import asyncio
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import flyte
import flyte.artifacts as artifacts
from flyte.extras import TokenBatcher
from flyte.io import File
from flyteplugins.vllm import VLLMAppEnvironment
import httpx
import pandas as pd

from meta_screening.screening_evidence import (
    candidate_source_columns,
    prepare_screening_prompt,
)
from meta_screening.screening_metrics import summarize_frame
from meta_screening.screening_prompt import PROMPT_HASH


OUTPUT_COLUMNS = [
    "split",
    "row_index",
    "meta_id",
    "pmid",
    "model_name",
    "prompt_condition",
    "prompt_hash",
    "predicted_label",
    "confidence",
    "gold_label",
    "raw_response",
    "parsed_ok",
    "error",
    "elapsed_s",
    "input_tokens",
    "candidate_tokens",
    "candidate_truncated",
]

STRICT_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "screening_decision",
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "integer", "enum": [0, 1]},
            },
            "required": ["label"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}

HF_SECRET = flyte.Secret(key="hf-token", as_env_var="HF_TOKEN")

# The plugin's default image is deliberately used here. It ships a mutually
# compatible Flyte, vLLM, Torch, and FlashInfer stack.
llama31_8b_app = VLLMAppEnvironment(
    name="meta-screening-llama31-8b",
    model_hf_path="meta-llama/Llama-3.1-8B-Instruct",
    model_id="llama31-8b",
    resources=flyte.Resources(
        cpu="8",
        memory="64Gi",
        gpu="H100:1",
        disk="200Gi",
    ),
    extra_args=[
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.9",
    ],
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=600),
    secrets=[HF_SECRET],
    # Intended for an internal Flyte app network. Enable auth before exposing
    # this endpoint outside the cluster.
    requires_auth=False,
)

llama31_70b_app = VLLMAppEnvironment(
    name="meta-screening-llama31-70b",
    model_hf_path="meta-llama/Llama-3.1-70B-Instruct",
    model_id="llama31-70b",
    resources=flyte.Resources(
        cpu="16",
        memory="128Gi",
        gpu="H100:2",
        disk="400Gi",
    ),
    extra_args=[
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "16384",
        "--gpu-memory-utilization",
        "0.9",
        "--disable-custom-all-reduce",
    ],
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=600),
    secrets=[HF_SECRET],
    requires_auth=False,
)

mistral_7b_app = VLLMAppEnvironment(
    name="meta-screening-mistral-7b",
    model_hf_path="mistralai/Mistral-7B-Instruct-v0.1",
    model_id="mistral-7b",
    resources=flyte.Resources(cpu="8", memory="64Gi", gpu="H100:1", disk="200Gi"),
    extra_args=[
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.9",
    ],
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=600),
    secrets=[HF_SECRET],
    requires_auth=False,
)

mixtral_8x7b_app = VLLMAppEnvironment(
    name="meta-screening-mixtral-8x7b",
    model_hf_path="mistralai/Mixtral-8x7B-Instruct-v0.1",
    model_id="mixtral-8x7b",
    resources=flyte.Resources(cpu="16", memory="128Gi", gpu="H100:2", disk="400Gi"),
    extra_args=[
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "16384",
        "--gpu-memory-utilization",
        "0.9",
        "--disable-custom-all-reduce",
    ],
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=600),
    secrets=[HF_SECRET],
    requires_auth=False,
)

biomistral_7b_app = VLLMAppEnvironment(
    name="meta-screening-biomistral-7b",
    model_hf_path="BioMistral/BioMistral-7B",
    model_id="biomistral-7b",
    resources=flyte.Resources(cpu="8", memory="64Gi", gpu="H100:1", disk="200Gi"),
    extra_args=[
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.9",
    ],
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=600),
    secrets=[HF_SECRET],
    requires_auth=False,
)

meditron3_8b_app = VLLMAppEnvironment(
    name="meta-screening-meditron3-8b",
    model_hf_path="EPFLiGHT/Meditron3-8B",
    model_id="meditron3-8b",
    resources=flyte.Resources(cpu="8", memory="64Gi", gpu="H100:1", disk="200Gi"),
    extra_args=[
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.9",
    ],
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=600),
    secrets=[HF_SECRET],
    requires_auth=False,
)

meditron3_70b_app = VLLMAppEnvironment(
    name="meta-screening-meditron3-70b",
    model_hf_path="EPFLiGHT/Meditron3-70B",
    model_id="meditron3-70b",
    resources=flyte.Resources(cpu="16", memory="128Gi", gpu="H100:2", disk="400Gi"),
    extra_args=[
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "16384",
        "--gpu-memory-utilization",
        "0.9",
        "--disable-custom-all-reduce",
    ],
    scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=600),
    secrets=[HF_SECRET],
    requires_auth=False,
)

client_image = (
    flyte.Image.from_debian_base(python_version=(3, 12))
    .with_pip_packages(
        "flyte>=2.5,<3",
        "httpx>=0.28,<1",
        "pandas>=2,<3",
        "pyarrow>=15",
        "transformers>=4.57,<6",
    )
    .with_source_folder(Path(__file__).resolve().parents[1] / "src")
)

llama31_8b_client_env = flyte.TaskEnvironment(
    name="meta-screening-llama31-8b-client",
    image=client_image,
    depends_on=[llama31_8b_app],
    secrets=[HF_SECRET],
    resources=flyte.Resources(cpu="4", memory="16Gi"),
)

llama31_70b_client_env = flyte.TaskEnvironment(
    name="meta-screening-llama31-70b-client",
    image=client_image,
    depends_on=[llama31_70b_app],
    secrets=[HF_SECRET],
    resources=flyte.Resources(cpu="4", memory="16Gi"),
)

mistral_7b_client_env = flyte.TaskEnvironment(
    name="meta-screening-mistral-7b-client",
    image=client_image,
    depends_on=[mistral_7b_app],
    secrets=[HF_SECRET],
    resources=flyte.Resources(cpu="4", memory="16Gi"),
)

mixtral_8x7b_client_env = flyte.TaskEnvironment(
    name="meta-screening-mixtral-8x7b-client",
    image=client_image,
    depends_on=[mixtral_8x7b_app],
    secrets=[HF_SECRET],
    resources=flyte.Resources(cpu="4", memory="16Gi"),
)

biomistral_7b_client_env = flyte.TaskEnvironment(
    name="meta-screening-biomistral-7b-client",
    image=client_image,
    depends_on=[biomistral_7b_app],
    secrets=[HF_SECRET],
    resources=flyte.Resources(cpu="4", memory="16Gi"),
)

meditron3_8b_client_env = flyte.TaskEnvironment(
    name="meta-screening-meditron3-8b-client",
    image=client_image,
    depends_on=[meditron3_8b_app],
    secrets=[HF_SECRET],
    resources=flyte.Resources(cpu="4", memory="16Gi"),
)

meditron3_70b_client_env = flyte.TaskEnvironment(
    name="meta-screening-meditron3-70b-client",
    image=client_image,
    depends_on=[meditron3_70b_app],
    secrets=[HF_SECRET],
    resources=flyte.Resources(cpu="4", memory="16Gi"),
)

cpu_env = flyte.TaskEnvironment(
    name="meta-screening-artifacts",
    image=client_image,
    resources=flyte.Resources(cpu="2", memory="8Gi"),
)


@dataclass(frozen=True)
class PromptRecord:
    row_index: int
    meta_id: str
    pmid: str
    gold_label: int
    prompt_condition: str
    prompt: str
    input_tokens: int
    candidate_tokens: int
    candidate_truncated: bool

    def estimate_tokens(self) -> int:
        return max(1, self.input_tokens)


def _parse_label(raw: str) -> tuple[int | None, float | None, bool, str]:
    if not raw:
        return None, None, False, "empty response"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", raw, flags=re.DOTALL)
        if not match:
            return None, None, False, "no JSON found"
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            return None, None, False, f"invalid JSON: {exc}"
    if not isinstance(obj, dict):
        return None, None, False, "response is not a JSON object"
    label = obj.get("label")
    try:
        label = int(label)
    except (TypeError, ValueError):
        return None, None, False, f"bad label value: {label!r}"
    if label not in (0, 1):
        return None, None, False, f"bad label value: {label!r}"
    confidence: float | None
    try:
        confidence = float(obj["confidence"]) if obj.get("confidence") is not None else None
    except (TypeError, ValueError):
        confidence = None
    return label, confidence, True, ""


def _endpoint_v1(endpoint: str) -> str:
    endpoint = endpoint.rstrip("/")
    return endpoint if endpoint.endswith("/v1") else f"{endpoint}/v1"


def _read_dataset(path: str, candidate_columns: list[str], cutoff: str) -> pd.DataFrame:
    source_columns = [
        source
        for candidate_column in candidate_columns
        for source in candidate_source_columns(candidate_column)
    ]
    columns = list(
        dict.fromkeys(
            [
                "meta_id",
                "pmid",
                "label",
                "target_meta_pub_date",
                "research_question",
                "target_meta_title",
                *source_columns,
            ]
        )
    )
    if path.lower().endswith(".parquet"):
        frame = pd.read_parquet(path, columns=columns)
    else:
        frame = pd.read_csv(path, usecols=columns)
    frame["label"] = pd.to_numeric(frame["label"], errors="raise").astype(int)
    pub_date = pd.to_datetime(frame["target_meta_pub_date"], errors="coerce")
    return frame[pub_date >= pd.Timestamp(cutoff)].reset_index(drop=True)


async def _screen_dataset(
    *,
    dataset: File,
    endpoint: str,
    model_id: str,
    model_name: str,
    split_name: str,
    candidate_text_cols: str,
    cutoff: str,
    target_batch_tokens: int,
    max_batch_size: int,
    batch_timeout_s: float,
    max_candidate_tokens: int = 7200,
    max_context_tokens: int = 8192,
    max_output_tokens: int = 64,
    context_safety_tokens: int = 128,
) -> File:
    local_dataset = str(await dataset.download())
    candidate_columns = [part.strip() for part in candidate_text_cols.split(",") if part.strip()]
    if not candidate_columns:
        raise ValueError("candidate_text_cols must contain at least one column")
    frame = _read_dataset(local_dataset, candidate_columns, cutoff)
    base_url = _endpoint_v1(endpoint)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    timeout = httpx.Timeout(connect=60, read=1200, write=1200, pool=1200)
    async with httpx.AsyncClient(timeout=timeout) as client:

        async def infer_batch(batch: list[PromptRecord]) -> list[dict[str, Any]]:
            started = time.perf_counter()
            response = await client.post(
                f"{base_url}/chat/completions/batch",
                json={
                    "model": model_id,
                    "messages": [
                        [{"role": "user", "content": record.prompt}] for record in batch
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_output_tokens,
                    "n": 1,
                    "response_format": STRICT_RESPONSE_FORMAT,
                },
            )
            if response.status_code == 400:
                if len(batch) > 1:
                    midpoint = len(batch) // 2
                    left, right = await asyncio.gather(
                        infer_batch(batch[:midpoint]),
                        infer_batch(batch[midpoint:]),
                    )
                    return left + right
                return [
                    {
                        "raw": "",
                        "elapsed_s": time.perf_counter() - started,
                        "error": f"HTTP 400: {response.text[:500]}",
                    }
                ]
            response.raise_for_status()
            payload = response.json()
            elapsed_per_row = (time.perf_counter() - started) / max(len(batch), 1)
            choices = {
                int(choice["index"]): str((choice.get("message") or {}).get("content", "")).strip()
                for choice in payload.get("choices", [])
            }
            if len(choices) != len(batch):
                raise RuntimeError(
                    f"vLLM batch returned {len(choices)} choices for {len(batch)} prompts"
                )
            return [
                {"raw": choices[index], "elapsed_s": elapsed_per_row, "error": ""}
                for index in range(len(batch))
            ]

        output_rows: list[dict[str, Any]] = []
        for candidate_column in candidate_columns:
            records: list[PromptRecord] = []
            for index, row in frame.iterrows():
                prepared = prepare_screening_prompt(
                    row,
                    candidate_text_col=candidate_column,
                    tokenizer=tokenizer,
                    max_candidate_tokens=max_candidate_tokens,
                    max_context_tokens=max_context_tokens,
                    max_output_tokens=max_output_tokens,
                    context_safety_tokens=context_safety_tokens,
                )
                records.append(
                    PromptRecord(
                        row_index=index,
                        meta_id=str(row.get("meta_id", "") or ""),
                        pmid=str(row.get("pmid", "") or ""),
                        gold_label=int(row["label"]),
                        prompt_condition=candidate_column,
                        prompt=prepared.text,
                        input_tokens=prepared.input_tokens,
                        candidate_tokens=prepared.candidate_tokens,
                        candidate_truncated=prepared.candidate_truncated,
                    )
                )

            async with TokenBatcher(
                inference_fn=infer_batch,
                target_batch_tokens=target_batch_tokens,
                max_batch_size=max_batch_size,
                batch_timeout_s=batch_timeout_s,
                max_queue_size=5000,
                prefetch_batches=2,
            ) as batcher:
                futures = [
                    await batcher.submit(record, estimated_tokens=record.estimate_tokens())
                    for record in records
                ]
                results = await asyncio.gather(*futures)

            for record, result in zip(records, results, strict=True):
                raw = str(result["raw"])
                label, confidence, parsed_ok, error = _parse_label(raw)
                error = str(result.get("error", "") or error)
                output_rows.append(
                    {
                        "split": split_name,
                        "row_index": record.row_index,
                        "meta_id": record.meta_id,
                        "pmid": record.pmid,
                        "model_name": model_name,
                        "prompt_condition": record.prompt_condition,
                        "prompt_hash": PROMPT_HASH,
                        "predicted_label": "" if label is None else label,
                        "confidence": "" if confidence is None else confidence,
                        "gold_label": record.gold_label,
                        "raw_response": raw.replace("\n", " "),
                        "parsed_ok": int(parsed_ok),
                        "error": error,
                        "elapsed_s": float(result["elapsed_s"]),
                        "input_tokens": record.input_tokens,
                        "candidate_tokens": record.candidate_tokens,
                        "candidate_truncated": int(record.candidate_truncated),
                    }
                )

    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / f"{model_id}_{split_name}_predictions.csv"
        with output_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(output_rows)
        uploaded = await File.from_local(str(output_path))
        return artifacts.new(
            uploaded,
            artifacts.Metadata(
                name=f"meta-screening-{model_id}-{split_name}-predictions",
                kind="dataset",
                description=(
                    f"Native Flyte 2 vLLM screening predictions; prompt={PROMPT_HASH}"
                ),
            ),
        )


@llama31_8b_client_env.task(retries=1, report=True, produces_artifacts=True)
async def predict_llama31_8b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
    cutoff: str = "2024-01-01",
    target_batch_tokens: int = 32_000,
    max_batch_size: int = 64,
    batch_timeout_s: float = 0.05,
) -> File:
    """Screen through a Flyte-managed, autoscaling Llama 3.1 8B vLLM app."""
    return await _screen_dataset(
        dataset=dataset,
        endpoint=llama31_8b_app.endpoint,
        model_id="llama31-8b",
        model_name="meta-llama/Llama-3.1-8B-Instruct",
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
        cutoff=cutoff,
        target_batch_tokens=target_batch_tokens,
        max_batch_size=max_batch_size,
        batch_timeout_s=batch_timeout_s,
    )


@llama31_70b_client_env.task(retries=1, report=True, produces_artifacts=True)
async def predict_llama31_70b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
    cutoff: str = "2024-01-01",
    target_batch_tokens: int = 32_000,
    max_batch_size: int = 32,
    batch_timeout_s: float = 0.05,
) -> File:
    """Screen through a Flyte-managed, autoscaling Llama 3.1 70B vLLM app."""
    return await _screen_dataset(
        dataset=dataset,
        endpoint=llama31_70b_app.endpoint,
        model_id="llama31-70b",
        model_name="meta-llama/Llama-3.1-70B-Instruct",
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
        cutoff=cutoff,
        target_batch_tokens=target_batch_tokens,
        max_batch_size=max_batch_size,
        batch_timeout_s=batch_timeout_s,
    )


@mistral_7b_client_env.task(retries=1, report=True, produces_artifacts=True)
async def predict_mistral_7b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
    cutoff: str = "2024-01-01",
    target_batch_tokens: int = 32_000,
    max_batch_size: int = 64,
    batch_timeout_s: float = 0.05,
) -> File:
    return await _screen_dataset(
        dataset=dataset,
        endpoint=mistral_7b_app.endpoint,
        model_id="mistral-7b",
        model_name="mistralai/Mistral-7B-Instruct-v0.1",
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
        cutoff=cutoff,
        target_batch_tokens=target_batch_tokens,
        max_batch_size=max_batch_size,
        batch_timeout_s=batch_timeout_s,
    )


@mixtral_8x7b_client_env.task(retries=1, report=True, produces_artifacts=True)
async def predict_mixtral_8x7b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
    cutoff: str = "2024-01-01",
    target_batch_tokens: int = 32_000,
    max_batch_size: int = 32,
    batch_timeout_s: float = 0.05,
) -> File:
    return await _screen_dataset(
        dataset=dataset,
        endpoint=mixtral_8x7b_app.endpoint,
        model_id="mixtral-8x7b",
        model_name="mistralai/Mixtral-8x7B-Instruct-v0.1",
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
        cutoff=cutoff,
        target_batch_tokens=target_batch_tokens,
        max_batch_size=max_batch_size,
        batch_timeout_s=batch_timeout_s,
    )


@biomistral_7b_client_env.task(retries=1, report=True, produces_artifacts=True)
async def predict_biomistral_7b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
    cutoff: str = "2024-01-01",
    target_batch_tokens: int = 32_000,
    max_batch_size: int = 64,
    batch_timeout_s: float = 0.05,
) -> File:
    return await _screen_dataset(
        dataset=dataset,
        endpoint=biomistral_7b_app.endpoint,
        model_id="biomistral-7b",
        model_name="BioMistral/BioMistral-7B",
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
        cutoff=cutoff,
        target_batch_tokens=target_batch_tokens,
        max_batch_size=max_batch_size,
        batch_timeout_s=batch_timeout_s,
    )


@meditron3_8b_client_env.task(retries=1, report=True, produces_artifacts=True)
async def predict_meditron3_8b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
    cutoff: str = "2024-01-01",
    target_batch_tokens: int = 32_000,
    max_batch_size: int = 64,
    batch_timeout_s: float = 0.05,
) -> File:
    return await _screen_dataset(
        dataset=dataset,
        endpoint=meditron3_8b_app.endpoint,
        model_id="meditron3-8b",
        model_name="EPFLiGHT/Meditron3-8B",
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
        cutoff=cutoff,
        target_batch_tokens=target_batch_tokens,
        max_batch_size=max_batch_size,
        batch_timeout_s=batch_timeout_s,
    )


@meditron3_70b_client_env.task(retries=1, report=True, produces_artifacts=True)
async def predict_meditron3_70b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
    cutoff: str = "2024-01-01",
    target_batch_tokens: int = 32_000,
    max_batch_size: int = 32,
    batch_timeout_s: float = 0.05,
) -> File:
    return await _screen_dataset(
        dataset=dataset,
        endpoint=meditron3_70b_app.endpoint,
        model_id="meditron3-70b",
        model_name="EPFLiGHT/Meditron3-70B",
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
        cutoff=cutoff,
        target_batch_tokens=target_batch_tokens,
        max_batch_size=max_batch_size,
        batch_timeout_s=batch_timeout_s,
    )


async def _summarize_prediction_files(prediction_files: list[File]) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for predictions in prediction_files:
        local_predictions = str(await predictions.download())
        frame = pd.read_csv(local_predictions)
        for prompt_condition, group in frame.groupby("prompt_condition", sort=True):
            report = summarize_frame(group)
            report["model_name"] = str(group["model_name"].iloc[0])
            report["prompt_condition"] = str(prompt_condition)
            report["prompt_hash"] = str(group["prompt_hash"].iloc[0])
            reports.append(report)
    return reports


@cpu_env.task(report=True, produces_artifacts=True)
async def summarize_predictions(predictions: File) -> File:
    """Create a named JSON metrics artifact from a predictions artifact."""
    reports = await _summarize_prediction_files([predictions])

    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "screening_summary.json"
        output_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        uploaded = await File.from_local(str(output_path))
        return artifacts.new(
            uploaded,
            artifacts.Metadata(
                name="meta-screening-summary",
                kind="dataset",
                description="Screening precision, recall, retention, and WSS@95",
            ),
        )


@cpu_env.task(report=True, produces_artifacts=True)
async def summarize_all_predictions(predictions: list[File]) -> File:
    """Create one metrics artifact spanning every model prediction artifact."""
    reports = await _summarize_prediction_files(predictions)
    reports.sort(key=lambda report: (report["model_name"], report["prompt_condition"]))
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "all_models_screening_summary.json"
        output_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        uploaded = await File.from_local(str(output_path))
        return artifacts.new(
            uploaded,
            artifacts.Metadata(
                name="meta-screening-all-models-summary",
                kind="dataset",
                description="All-model screening metrics, including WSS@95",
            ),
        )


@cpu_env.task(entrypoint=True, report=True)
async def screen_llama31_8b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
) -> File:
    """End-to-end native 8B screening; returns the summary artifact."""
    predictions = await predict_llama31_8b(
        dataset=dataset,
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
    )
    return await summarize_predictions(predictions=predictions)


@cpu_env.task(entrypoint=True, report=True)
async def screen_llama31_70b(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract",
) -> File:
    """End-to-end native 70B screening; returns the summary artifact."""
    predictions = await predict_llama31_70b(
        dataset=dataset,
        split_name=split_name,
        candidate_text_cols=candidate_text_cols,
    )
    return await summarize_predictions(predictions=predictions)


@cpu_env.task(entrypoint=True, report=True)
async def screen_all_models(
    dataset: File,
    split_name: str = "validation",
    candidate_text_cols: str = "title_abstract,screening_evidence_8k",
) -> File:
    """Run all seven model profiles sequentially and return combined metrics.

    Sequential execution limits active inference demand to at most two H100s.
    Each prediction CSV remains available as its own named Flyte artifact.
    """
    predictions: list[File] = []
    predictions.append(
        await predict_llama31_8b(
            dataset=dataset,
            split_name=split_name,
            candidate_text_cols=candidate_text_cols,
        )
    )
    predictions.append(
        await predict_llama31_70b(
            dataset=dataset,
            split_name=split_name,
            candidate_text_cols=candidate_text_cols,
        )
    )
    predictions.append(
        await predict_mistral_7b(
            dataset=dataset,
            split_name=split_name,
            candidate_text_cols=candidate_text_cols,
        )
    )
    predictions.append(
        await predict_mixtral_8x7b(
            dataset=dataset,
            split_name=split_name,
            candidate_text_cols=candidate_text_cols,
        )
    )
    predictions.append(
        await predict_biomistral_7b(
            dataset=dataset,
            split_name=split_name,
            candidate_text_cols=candidate_text_cols,
        )
    )
    predictions.append(
        await predict_meditron3_8b(
            dataset=dataset,
            split_name=split_name,
            candidate_text_cols=candidate_text_cols,
        )
    )
    predictions.append(
        await predict_meditron3_70b(
            dataset=dataset,
            split_name=split_name,
            candidate_text_cols=candidate_text_cols,
        )
    )
    return await summarize_all_predictions(predictions=predictions)
