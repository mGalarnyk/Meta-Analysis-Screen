from __future__ import annotations

import pytest

from meta_screening.vllm_launch import (
    GpuDevice,
    GpuInventory,
    assess_model_feasibility,
    build_screen_jobs,
    estimate_model_vram_mib,
    min_gpus_for_model,
    model_needs_multi_gpu,
    model_to_hf_id,
    split_csv,
)


def test_model_to_hf_id_llama():
    assert model_to_hf_id("llama3.1:8b") == "meta-llama/Llama-3.1-8B-Instruct"
    assert model_to_hf_id("llama3.1:70b") == "meta-llama/Llama-3.1-70B-Instruct"


def test_multi_gpu_requirements():
    assert min_gpus_for_model("llama3.1:8b") == 1
    assert min_gpus_for_model("llama3.1:70b") == 2
    assert model_needs_multi_gpu("mixtral")
    assert not model_needs_multi_gpu("mistral")


def test_estimate_vram_orders():
    assert estimate_model_vram_mib("llama3.1:70b") > estimate_model_vram_mib("llama3.1:8b")


def test_build_jobs_without_requiring_gpus():
    jobs = build_screen_jobs(
        ["llama3.1:8b", "llama3.1:70b"],
        "title_abstract,full_text",
        gpu_count=0,
        require_gpus=False,
    )
    assert [j.model for j in jobs] == ["llama3.1:8b", "llama3.1:70b"]
    assert jobs[0].min_gpus == 1
    assert jobs[1].min_gpus == 2


def test_build_jobs_refuses_70b_on_one_gpu():
    with pytest.raises(RuntimeError, match="70"):
        build_screen_jobs(
            ["llama3.1:70b"],
            "title_abstract",
            gpu_count=1,
            require_gpus=True,
        )


def test_two_40gb_cards_fail_70b_vram():
    inv = GpuInventory(
        devices=(
            GpuDevice(0, "NVIDIA A100-SXM4-40GB", 40960, 40960),
            GpuDevice(1, "NVIDIA A100-SXM4-40GB", 40960, 40960),
        )
    )
    feas = assess_model_feasibility("llama3.1:70b", inv)
    assert feas.status == "fail"
    assert "VRAM" in feas.reason or "vram" in feas.reason.lower() or "too small" in feas.reason


def test_two_80gb_cards_ok_for_70b():
    inv = GpuInventory(
        devices=(
            GpuDevice(0, "NVIDIA A100-SXM4-80GB", 81920, 80000),
            GpuDevice(1, "NVIDIA A100-SXM4-80GB", 81920, 80000),
        )
    )
    feas = assess_model_feasibility("llama3.1:70b", inv)
    # 2x80GB can load weights; may be warn if comfort headroom is higher.
    assert feas.status in {"ok", "warn"}
    assert feas.ok
    assert feas.flyte_gpu_resource.startswith("A100 80G:2")
    jobs = build_screen_jobs(
        ["llama3.1:70b"],
        "title_abstract",
        inventory=inv,
        require_gpus=True,
    )
    assert jobs[0].feasibility in {"ok", "warn"}
    assert jobs[0].tensor_parallel_size == 2


def test_8b_on_single_l40():
    inv = GpuInventory(devices=(GpuDevice(0, "NVIDIA L40S", 46068, 45000),))
    feas = assess_model_feasibility("llama3.1:8b", inv)
    assert feas.status == "ok"
    assert feas.flyte_gpu_resource == "L40s:1"


def test_split_csv():
    assert split_csv("a, b ,c") == ["a", "b", "c"]
