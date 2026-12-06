"""Inspect tasks and MTEB-style document task registry for DCI-Bench."""

from dci_bench.tasks.document import (
    DEFAULT_DATA_ROOT,
    DOCUMENT_TASK_IDS,
    DOCUMENT_TASKS,
    SPLITS,
    TIERS,
    DocumentTask,
    get_task,
    register_task,
    resolve_tasks,
)

__all__ = [
    "DEFAULT_DATA_ROOT",
    "DOCUMENT_TASK_IDS",
    "DOCUMENT_TASKS",
    "DocumentTask",
    "SPLITS",
    "TIERS",
    "get_task",
    "register_task",
    "resolve_tasks",
]
