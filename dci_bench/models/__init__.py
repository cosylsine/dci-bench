"""Model registry and neural baseline backends."""

from dci_bench.models.registry import (
    MODEL_KINDS,
    MODELS,
    ModelSpec,
    get_model,
    list_models,
    register_model,
)

__all__ = [
    "MODEL_KINDS",
    "MODELS",
    "ModelSpec",
    "get_model",
    "list_models",
    "register_model",
]
