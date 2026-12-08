"""Shared vLLM model tags and GPU sizing helpers.

Used by Flyte 2 workflows and documented for the bash launcher.
GPU screening is vLLM only (no Ollama).

Detects GPU name + VRAM via nvidia-smi and estimates whether a model
fit is a good idea before starting vLLM.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import shutil
import subprocess
from typing import Any


MODEL_TO_HF: dict[str, str] = {
    "llama3.1:8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1:70b": "meta-llama/Llama-3.1-70B-Instruct",
    "llama-3.1-70b-instruct": "meta-llama/Llama-3.1-70B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.1",
    "mistral:latest": "mistralai/Mistral-7B-Instruct-v0.1",
    "mixtral": "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "mixtral:latest": "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "biomistral": "BioMistral/BioMistral-7B",
    "biomistral:latest": "BioMistral/BioMistral-7B",
    "meditron3-8b": "EPFLiGHT/Meditron3-8B",
    "meditron3:8b": "EPFLiGHT/Meditron3-8B",
    "meditron3-70b": "EPFLiGHT/Meditron3-70B",
    "meditron3:70b": "EPFLiGHT/Meditron3-70B",
}

# Rough bf16 weight footprint (GiB) before KV / activation headroom.
_MODEL_WEIGHT_GIB: dict[str, float] = {
    "70b": 140.0,
    "mixtral": 95.0,
    "8b": 16.0,
    "7b": 14.0,
}


def normalize_model_tag(model: str) -> str:
    return str(model).strip().lower()


def model_to_hf_id(model: str) -> str:
    key = normalize_model_tag(model)
    if key not in MODEL_TO_HF:
        raise KeyError(
            f"No Hugging Face mapping for model {model!r}. "
            f"Known tags: {', '.join(sorted(set(MODEL_TO_HF)))}"
        )
    return MODEL_TO_HF[key]


def model_needs_multi_gpu(model: str) -> bool:
    key = normalize_model_tag(model)
    return ("70b" in key) or key.startswith("mixtral")


def min_gpus_for_model(model: str) -> int:
    return 2 if model_needs_multi_gpu(model) else 1


def estimate_model_weight_mib(model: str) -> int:
    """Approximate bf16 weight footprint in MiB (no KV headroom)."""
    key = normalize_model_tag(model)
    weight_gib = _MODEL_WEIGHT_GIB["7b"]
    if "70b" in key:
        weight_gib = _MODEL_WEIGHT_GIB["70b"]
    elif key.startswith("mixtral"):
        weight_gib = _MODEL_WEIGHT_GIB["mixtral"]
    elif "8b" in key:
        weight_gib = _MODEL_WEIGHT_GIB["8b"]
    elif "7b" in key or key.startswith("mistral") or key.startswith("biomistral"):
        weight_gib = _MODEL_WEIGHT_GIB["7b"]
    return int(weight_gib * 1024)


def estimate_model_vram_mib(model: str, *, headroom: float = 1.25) -> int:
    """Estimate aggregate VRAM needed for vLLM bf16 serving (weights + headroom)."""
    return int(estimate_model_weight_mib(model) * headroom)


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    memory_total_mib: int
    memory_free_mib: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GpuInventory:
    devices: tuple[GpuDevice, ...] = ()
    query_ok: bool = True
    query_error: str = ""

    @property
    def count(self) -> int:
        return len(self.devices)

    @property
    def total_vram_mib(self) -> int:
        return sum(d.memory_total_mib for d in self.devices)

    @property
    def total_free_mib(self) -> int:
        return sum(d.memory_free_mib for d in self.devices)

    @property
    def min_vram_mib(self) -> int:
        if not self.devices:
            return 0
        return min(d.memory_total_mib for d in self.devices)

    @property
    def names(self) -> list[str]:
        return [d.name for d in self.devices]

    def summary(self) -> str:
        if not self.devices:
            return "no GPUs detected"
        parts = [
            f"GPU{d.index}:{d.name}({d.memory_total_mib}MiB total/{d.memory_free_mib}MiB free)"
            for d in self.devices
        ]
        return (
            f"n={self.count} total_vram_mib={self.total_vram_mib} "
            f"total_free_mib={self.total_free_mib} | " + "; ".join(parts)
        )

    def flyte_gpu_resource(self, quantity: int | None = None) -> str:
        """Map detected NVIDIA names to a Flyte Resources gpu= string."""
        n = self.count if quantity is None else int(quantity)
        if n <= 0:
            return "0"
        if not self.devices:
            return str(n)
        name = self.devices[0].name.upper()
        mem = self.min_vram_mib
        # Prefer specific Flyte literals when we can recognize the SKU.
        if "H200" in name:
            family = "H200"
        elif "H100" in name:
            family = "H100"
        elif "A100" in name and mem >= 70000:
            family = "A100 80G"
        elif "A100" in name:
            family = "A100"
        elif "L40" in name:
            family = "L40s"
        elif "L4" in name:
            family = "L4"
        elif "V100" in name:
            family = "V100"
        elif "T4" in name:
            family = "T4"
        elif "A10G" in name:
            family = "A10G"
        elif "A10" in name:
            family = "A10"
        else:
            return str(n)
        return f"{family}:{n}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total_vram_mib": self.total_vram_mib,
            "total_free_mib": self.total_free_mib,
            "min_vram_mib": self.min_vram_mib,
            "summary": self.summary(),
            "flyte_gpu_resource": self.flyte_gpu_resource(),
            "query_ok": self.query_ok,
            "query_error": self.query_error,
            "devices": [d.to_dict() for d in self.devices],
        }

    @staticmethod
    def empty(*, count: int = 0, memory_total_mib: int = 0, name: str = "unknown") -> "GpuInventory":
        if count <= 0:
            return GpuInventory(devices=(), query_ok=True, query_error="")
        devices = tuple(
            GpuDevice(
                index=i,
                name=name,
                memory_total_mib=memory_total_mib,
                memory_free_mib=memory_total_mib,
            )
            for i in range(count)
        )
        return GpuInventory(devices=devices, query_ok=True, query_error="")


def detect_gpu_inventory() -> GpuInventory:
    """Query nvidia-smi for GPU name and VRAM (total + free)."""
    if shutil.which("nvidia-smi") is None:
        return GpuInventory(devices=(), query_ok=False, query_error="nvidia-smi not found")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        return GpuInventory(devices=(), query_ok=False, query_error=str(exc))

    devices: list[GpuDevice] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            devices.append(
                GpuDevice(
                    index=int(parts[0]),
                    name=parts[1],
                    memory_total_mib=int(float(parts[2])),
                    memory_free_mib=int(float(parts[3])),
                )
            )
        except ValueError:
            continue
    return GpuInventory(devices=tuple(devices), query_ok=True, query_error="")


def detect_gpu_count() -> int:
    return detect_gpu_inventory().count


@dataclass(frozen=True)
class Feasibility:
    status: str  # ok | warn | fail
    reason: str
    estimated_vram_mib: int
    available_vram_mib: int
    available_free_mib: int
    min_gpus: int
    gpu_count: int
    flyte_gpu_resource: str

    @property
    def ok(self) -> bool:
        return self.status != "fail"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_model_feasibility(model: str, inventory: GpuInventory) -> Feasibility:
    """Decide if running this model on the detected GPUs is a good idea."""
    need = min_gpus_for_model(model)
    weights = estimate_model_weight_mib(model)
    estimated = estimate_model_vram_mib(model)
    n = inventory.count
    total = inventory.total_vram_mib
    free = inventory.total_free_mib
    resource = inventory.flyte_gpu_resource(quantity=max(need, n) if n else need)

    if n < need:
        return Feasibility(
            status="fail",
            reason=f"need>={need} GPUs for {model!r}, visible={n}",
            estimated_vram_mib=estimated,
            available_vram_mib=total,
            available_free_mib=free,
            min_gpus=need,
            gpu_count=n,
            flyte_gpu_resource=resource,
        )
    # Cannot load weights at all.
    if total > 0 and total < weights:
        return Feasibility(
            status="fail",
            reason=(
                f"aggregate VRAM too small for {model!r} weights: "
                f"need>={weights}MiB weights, have {total}MiB total "
                f"({inventory.summary()})"
            ),
            estimated_vram_mib=estimated,
            available_vram_mib=total,
            available_free_mib=free,
            min_gpus=need,
            gpu_count=n,
            flyte_gpu_resource=resource,
        )
    # Enough for weights but tight for KV / batches.
    if total > 0 and total < estimated:
        return Feasibility(
            status="warn",
            reason=(
                f"VRAM tight for {model!r}: weights~{weights}MiB, "
                f"comfort~{estimated}MiB, have {total}MiB total. "
                f"Prefer lower --vllm-max-num-seqs / max model len. "
                f"({inventory.summary()})"
            ),
            estimated_vram_mib=estimated,
            available_vram_mib=total,
            available_free_mib=free,
            min_gpus=need,
            gpu_count=n,
            flyte_gpu_resource=resource,
        )
    if free > 0 and free < weights:
        return Feasibility(
            status="warn",
            reason=(
                f"total VRAM OK but free VRAM low for {model!r}: "
                f"need>={weights}MiB free for weights, free={free}MiB "
                f"({inventory.summary()})"
            ),
            estimated_vram_mib=estimated,
            available_vram_mib=total,
            available_free_mib=free,
            min_gpus=need,
            gpu_count=n,
            flyte_gpu_resource=resource,
        )
    if need > 1 and inventory.min_vram_mib < (weights / need) * 0.90:
        return Feasibility(
            status="warn",
            reason=(
                f"per-GPU VRAM may be tight for TP on {model!r}: "
                f"min_card={inventory.min_vram_mib}MiB, "
                f"weight_share~{weights // need}MiB"
            ),
            estimated_vram_mib=estimated,
            available_vram_mib=total,
            available_free_mib=free,
            min_gpus=need,
            gpu_count=n,
            flyte_gpu_resource=resource,
        )
    return Feasibility(
        status="ok",
        reason=f"OK for {model!r} on {inventory.summary()}",
        estimated_vram_mib=estimated,
        available_vram_mib=total,
        available_free_mib=free,
        min_gpus=need,
        gpu_count=n,
        flyte_gpu_resource=resource,
    )


def default_tensor_parallel_size(model: str, inventory: GpuInventory | None = None) -> int:
    inv = inventory if inventory is not None else detect_gpu_inventory()
    need = min_gpus_for_model(model)
    if inv.count < need:
        raise RuntimeError(
            f"Model {model!r} needs >= {need} GPU(s); visible={inv.count}. "
            "Request a multi-GPU allocation before starting vLLM."
        )
    # Prefer minimum workable TP (2 for 70B), not all visible GPUs.
    return need


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


@dataclass(frozen=True)
class ScreenJob:
    model: str
    hf_id: str
    candidate_text_cols: str
    min_gpus: int
    tensor_parallel_size: int
    estimated_vram_mib: int = 0
    available_vram_mib: int = 0
    feasibility: str = "unknown"
    feasibility_reason: str = ""
    flyte_gpu_resource: str = "0"
    gpu_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_screen_jobs(
    models: list[str],
    candidate_text_cols: str,
    *,
    inventory: GpuInventory | None = None,
    gpu_count: int | None = None,
    require_gpus: bool = True,
) -> list[ScreenJob]:
    if inventory is not None:
        inv = inventory
    elif gpu_count is not None:
        # Test / override path: synthetic cards with unknown VRAM.
        inv = GpuInventory.empty(count=int(gpu_count), memory_total_mib=0, name="synthetic")
    else:
        inv = detect_gpu_inventory()

    jobs: list[ScreenJob] = []
    for model in models:
        tag = str(model).strip()
        if not tag:
            continue
        need = min_gpus_for_model(tag)
        estimated = estimate_model_vram_mib(tag)
        if inv.total_vram_mib <= 0 and inv.count > 0:
            # Synthetic count-only inventory: fall back to count checks.
            feas = Feasibility(
                status="fail" if inv.count < need else "warn",
                reason=(
                    f"count-only inventory (no VRAM data); "
                    f"gpus={inv.count} need>={need}"
                    + ("" if inv.count >= need else f" for {tag!r}")
                ),
                estimated_vram_mib=estimated,
                available_vram_mib=0,
                available_free_mib=0,
                min_gpus=need,
                gpu_count=inv.count,
                flyte_gpu_resource=str(max(need, inv.count) if inv.count else need),
            )
            if inv.count < need:
                feas = Feasibility(
                    status="fail",
                    reason=f"need>={need} GPUs for {tag!r}, visible={inv.count}",
                    estimated_vram_mib=estimated,
                    available_vram_mib=0,
                    available_free_mib=0,
                    min_gpus=need,
                    gpu_count=inv.count,
                    flyte_gpu_resource=str(need),
                )
        else:
            feas = assess_model_feasibility(tag, inv)

        if require_gpus and not feas.ok:
            raise RuntimeError(
                f"Refusing to plan {tag!r}: {feas.reason}"
            )

        if model_needs_multi_gpu(tag):
            tp = need if inv.count >= need else need
        else:
            tp = 1

        jobs.append(
            ScreenJob(
                model=tag,
                hf_id=model_to_hf_id(tag),
                candidate_text_cols=candidate_text_cols,
                min_gpus=need,
                tensor_parallel_size=tp,
                estimated_vram_mib=feas.estimated_vram_mib,
                available_vram_mib=feas.available_vram_mib,
                feasibility=feas.status,
                feasibility_reason=feas.reason,
                flyte_gpu_resource=feas.flyte_gpu_resource,
                gpu_summary=inv.summary(),
            )
        )
    if not jobs:
        raise ValueError("No models provided for screening jobs.")
    return jobs


def runtime_preflight(csv_path: str) -> dict[str, Any]:
    from pathlib import Path

    root = Path(os.environ.get("META_SCREENING_ROOT", "")).resolve()
    if not root.parts:
        root = Path(__file__).resolve().parents[2]
        if not (root / "scripts" / "run_parse_and_classify.sh").exists():
            root = Path.cwd().resolve()

    csv = Path(csv_path)
    if not csv.is_absolute():
        csv = (root / csv).resolve()

    inv = detect_gpu_inventory()
    inv_dict = inv.to_dict()
    return {
        "cwd": str(Path.cwd().resolve()),
        "repo_root": str(root),
        "csv_path": str(csv),
        "csv_exists": csv.is_file(),
        "gpu_count": inv.count,
        "gpu_summary": inv.summary(),
        "total_vram_mib": inv.total_vram_mib,
        "total_free_mib": inv.total_free_mib,
        "min_vram_mib": inv.min_vram_mib,
        "flyte_gpu_resource": inv.flyte_gpu_resource(),
        "gpu_query_ok": inv.query_ok,
        "gpu_query_error": inv.query_error,
        "gpus_json": json.dumps(inv_dict["devices"]),
        "has_run_script": (root / "scripts" / "run_parse_and_classify.sh").is_file(),
        "has_summarize": (root / "scripts" / "summarize_screen_results.py").is_file(),
        "vllm_policy": "vllm_only",
        "backend": "vllm",
    }
