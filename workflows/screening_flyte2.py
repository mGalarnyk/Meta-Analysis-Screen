"""Compatibility entrypoint for the native Flyte 2 vLLM workflow.

New code should import ``workflows.screening_flyte2_native`` directly.
"""

from workflows.screening_flyte2_native import (
    biomistral_7b_app,
    llama31_8b_app,
    llama31_70b_app,
    meditron3_8b_app,
    meditron3_70b_app,
    mistral_7b_app,
    mixtral_8x7b_app,
    predict_biomistral_7b,
    predict_llama31_8b,
    predict_llama31_70b,
    predict_meditron3_8b,
    predict_meditron3_70b,
    predict_mistral_7b,
    predict_mixtral_8x7b,
    screen_all_models,
    screen_llama31_8b,
    screen_llama31_70b,
    summarize_all_predictions,
    summarize_predictions,
)

__all__ = [
    "biomistral_7b_app",
    "llama31_8b_app",
    "llama31_70b_app",
    "meditron3_8b_app",
    "meditron3_70b_app",
    "mistral_7b_app",
    "mixtral_8x7b_app",
    "predict_biomistral_7b",
    "predict_llama31_8b",
    "predict_llama31_70b",
    "predict_meditron3_8b",
    "predict_meditron3_70b",
    "predict_mistral_7b",
    "predict_mixtral_8x7b",
    "screen_all_models",
    "screen_llama31_8b",
    "screen_llama31_70b",
    "summarize_all_predictions",
    "summarize_predictions",
]
