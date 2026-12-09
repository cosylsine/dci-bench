"""Task discovery, selection, and Python evaluation API for DCI-Bench."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dci_bench.runner import (
    DEFAULT_RESULTS_ROOT,
    _validate_optional_positive_int,
    build_execution_plan,
    execute_plan,
    resolve_model_specs,
)
from dci_bench.tasks.document import DEFAULT_DATA_ROOT, TIERS, resolve_tasks


def get_tasks(tasks: str | Sequence[str] | None = None) -> list[str]:
    """Return sorted task IDs, accepting a name, list, comma-separated names, or 'en'/'zh'/'all'."""
    return [task.name for task in resolve_tasks(tasks)]


class DCIBench:
    """Evaluate models and tasks cell-by-cell in MTEB style."""

    def __init__(
        self,
        tasks: str | Sequence[str] | None = None,
        *,
        data_root: str | Path | None = None,
        suite: str | Path | None = None,
    ):
        root = data_root if data_root is not None else suite
        self.data_root = Path(root).resolve() if root is not None else DEFAULT_DATA_ROOT.resolve()
        self.task_specs = resolve_tasks(tasks, data_root=self.data_root)
        self.tasks = [t.name for t in self.task_specs]

    def run(
        self,
        model: str | Sequence[str],
        *,
        output_folder: str | Path = DEFAULT_RESULTS_ROOT,
        split: str = "test",
        tiers: Sequence[str] = tuple(TIERS),
        force: bool = False,
        execute: bool = True,
        gpus: str = "0,1,2,3",
        query_batch_size: int | None = None,
        doc_batch_size: int | None = None,
        workers: int = 8,
        backend_manifest: str | Path | None = None,
        prices: str | Path | None = None,
        concurrency: int = 4,
        preflight_concurrency: int = 4,
        runtime_config: str | Path | None = None,
        bridge_port: int | None = None,
        max_queries: int | None = None,
    ) -> dict[str, Any]:
        query_batch_size = _validate_optional_positive_int(query_batch_size, "query_batch_size")
        doc_batch_size = _validate_optional_positive_int(doc_batch_size, "doc_batch_size")
        max_queries = _validate_optional_positive_int(max_queries, "max_queries")
        models_arg = [model] if isinstance(model, str) else list(model)
        model_specs = resolve_model_specs(models_arg, backend_manifest=backend_manifest)
        plan = build_execution_plan(
            models=model_specs,
            tasks=self.task_specs,
            tiers=tiers,
            split=split,
            output_root=output_folder,
            data_root=self.data_root,
            force=force,
            max_queries=max_queries,
        )
        if not execute:
            return plan
        return execute_plan(
            plan,
            models=model_specs,
            tasks=self.task_specs,
            gpus=gpus,
            query_batch_size=query_batch_size,
            doc_batch_size=doc_batch_size,
            workers=workers,
            concurrency=concurrency,
            preflight_concurrency=preflight_concurrency,
            backend_manifest=backend_manifest,
            prices=prices,
            runtime_config=runtime_config,
            bridge_port=bridge_port,
            max_queries=max_queries,
        )
