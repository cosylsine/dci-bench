"""DCI-Bench document evaluation, registries, and retrieval scoring."""

from dci_bench.evaluation import DCIBench, get_tasks
from dci_bench.models import MODEL_KINDS, MODELS, ModelSpec, get_model, list_models, register_model
from dci_bench.tasks import (
    DEFAULT_DATA_ROOT,
    DOCUMENT_TASK_IDS,
    DOCUMENT_TASKS,
    DocumentTask,
    get_task,
    register_task,
    resolve_tasks,
)

__all__ = [
    "DCIBench",
    "DEFAULT_DATA_ROOT",
    "DOCUMENT_TASKS",
    "DOCUMENT_TASK_IDS",
    "DocumentTask",
    "MODEL_KINDS",
    "MODELS",
    "ModelSpec",
    "get_model",
    "get_task",
    "get_tasks",
    "list_models",
    "register_model",
    "register_task",
    "resolve_tasks",
]
