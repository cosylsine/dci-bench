"""Unified CLI for DCI-Bench cell-by-cell evaluation, status, and reporting."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dci_bench.models.api_config import api_model_endpoints
from dci_bench.models.display import display_model_name
from dci_bench.models.registry import list_models
from dci_bench.runner import (
    DEFAULT_REPORT_DIR,
    DEFAULT_RESULTS_ROOT,
    aggregate_reports,
    build_execution_plan,
    collect_status_matrix,
    execute_plan,
    format_status_table,
    recorded_model_names,
    resolve_model_specs,
)
from dci_bench.tasks.document import DEFAULT_DATA_ROOT, TIERS, resolve_tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        "--model",
        "--model-key",
        dest="models",
        nargs="+",
        action="extend",
        help="Model name(s) or alias(es); single model for multi-task, or multi-model for single task",
    )
    parser.add_argument(
        "--tasks",
        "--task",
        dest="tasks",
        nargs="+",
        action="extend",
        help="Task IDs (or 'all', 'en', 'zh'); space- or comma-separated; default: all 20 tasks",
    )
    parser.add_argument(
        "--tiers",
        nargs="+",
        choices=tuple(TIERS),
        default=["lite", "full"],
        help="Candidate pool tiers to evaluate (default: lite full)",
    )
    parser.add_argument(
        "--max-queries",
        "--limit",
        dest="max_queries",
        type=int,
        default=None,
        help="Debug mode for api_llm: evaluate only the first N queries per task without writing official cells",
    )
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument("--split", choices=["smoke", "dev", "test"], default="smoke")
    split_group.add_argument(
        "--test-split",
        dest="split",
        action="store_const",
        const="test",
        help="Alias for --split test",
    )
    parser.add_argument(
        "--data-root",
        "--suite",
        dest="data_root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root directory of consolidated task data (default: DCI_DATA_ROOT or dci_bench_v1)",
    )
    parser.add_argument(
        "--output-root",
        "--output",
        dest="output_root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Cell results root directory (default: results/runs)",
    )
    parser.add_argument("--list-tasks", action="store_true", help="List registered tasks")
    parser.add_argument("--list-models", action="store_true", help="List registered models")
    parser.add_argument("--status", action="store_true", help="Summarize sealed systems and missing cells for the selected split")
    parser.add_argument("--report", action="store_true", help="Aggregate completed cells into report and PR SVGs")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--execute", action="store_true", help="Execute pending cells (default: plan only)")
    parser.add_argument("--force", action="store_true", help="Re-run even if cell _COMPLETE exists")
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=None,
        help="Per-GPU query batch size for neural baselines (default: model registry default)",
    )
    parser.add_argument(
        "--doc-batch-size",
        "--document-batch-size",
        dest="doc_batch_size",
        type=int,
        default=None,
        help="Per-GPU document batch size for neural baselines (default: model registry default)",
    )
    parser.add_argument("--workers", type=int, default=8, help="CPU workers for BM25")
    parser.add_argument(
        "--concurrency",
        type=int,
        choices=[1, 2, 4, 8, 16],
        default=int(os.environ.get("CONCURRENCY", "4")),
    )
    parser.add_argument(
        "--preflight-concurrency",
        type=int,
        choices=[1, 2, 4, 8, 16],
        default=int(os.environ.get("PREFLIGHT_CONCURRENCY", "4")),
    )
    parser.add_argument("--backend-manifest", type=Path, help="Use an already running model endpoint")
    parser.add_argument("--prices", type=Path, help="Pinned price quote for remote APIs")
    parser.add_argument("--runtime-config", type=Path, default=os.environ.get("DCI_RUNTIME_CONFIG"))
    parser.add_argument("--bridge-port", type=int)

    args = parser.parse_args(argv)

    if args.max_queries is not None:
        if args.max_queries < 1:
            parser.error("--max-queries must be a positive integer")
        if args.status or args.report:
            parser.error("--max-queries cannot be used with --status or --report")

    if args.list_tasks or args.list_models:
        payload: dict[str, object] = {}
        if args.list_tasks:
            tasks = resolve_tasks(args.tasks, data_root=args.data_root)
            payload["tasks"] = [
                {
                    "name": t.name,
                    "domain": t.domain,
                    "language": t.language,
                    "dataset": t.dataset,
                    "translated": t.translated,
                }
                for t in tasks
            ]
        if args.list_models:
            payload["models"] = [spec.to_dict() for spec in list_models()]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.status:
        model_specs = None
        if args.models:
            # An aggregate such as a merged API result can have no runnable registry entry.
            recorded = recorded_model_names(args.output_root, args.split)
            endpoints = api_model_endpoints()
            groups: dict[str, list[str]] = {}
            for key in recorded:
                label = display_model_name(key, endpoints.get(key, ""))
                groups.setdefault(label, []).append(key)
            model_specs = []
            for group in args.models:
                for name in map(str.strip, group.split(",")):
                    if name in groups:
                        model_specs.extend(groups[name])
                    elif name in recorded:
                        model_specs.append(name)
                    elif display_model_name(name) in groups:
                        model_specs.extend(groups[display_model_name(name)])
                    elif name:
                        model_specs.extend(resolve_model_specs([name], backend_manifest=args.backend_manifest))
        task_specs = resolve_tasks(args.tasks, data_root=args.data_root)
        status = collect_status_matrix(
            output_root=args.output_root,
            split=args.split,
            models=model_specs,
            tasks=task_specs,
        )
        print(format_status_table(status))
        return 0

    if args.report:
        task_specs = resolve_tasks(args.tasks, data_root=args.data_root) if args.tasks else None
        summary = aggregate_reports(
            output_root=args.output_root,
            report_dir=args.report_dir,
            split=args.split,
            tasks=[t.name for t in task_specs] if task_specs else None,
        )
        print(
            json.dumps(
                {
                    "report_dir": str(Path(args.report_dir).resolve()),
                    "models": {
                        name: {
                            "completed_tasks": row["completed_tasks"],
                            "f1_at_10": row["overall"].get("f1_at_10"),
                            "ndcg_at_10": row["overall"].get("ndcg_at_10"),
                            "recall_at_10": row["overall"].get("recall_at_10"),
                            "avg_k": row["overall"].get("avg_k"),
                        }
                        for name, row in summary["models"].items()
                    },
                    "charts": summary["charts"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if not args.models:
        parser.error("--models/--model is required unless using --list-tasks, --list-models, --status, or --report")
    for flag, value in (
        ("--query-batch-size", args.query_batch_size),
        ("--doc-batch-size", args.doc_batch_size),
    ):
        if value is not None and value < 1:
            parser.error(f"{flag} must be a positive integer")

    try:
        model_specs = resolve_model_specs(args.models, backend_manifest=args.backend_manifest)
        if args.prices and any(spec.kind != "api_llm" for spec in model_specs):
            raise ValueError("--prices is only supported for api_llm models")
        task_specs = resolve_tasks(args.tasks, data_root=args.data_root)
        tiers = list(dict.fromkeys(args.tiers))
        plan = build_execution_plan(
            models=model_specs,
            tasks=task_specs,
            tiers=tiers,
            split=args.split,
            output_root=args.output_root,
            data_root=args.data_root,
            force=args.force,
            max_queries=args.max_queries,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=os.sys.stderr)
        return 2

    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        return 0

    execute_plan(
        plan,
        models=model_specs,
        tasks=task_specs,
        gpus=args.gpus,
        query_batch_size=args.query_batch_size,
        doc_batch_size=args.doc_batch_size,
        workers=args.workers,
        concurrency=args.concurrency,
        preflight_concurrency=args.preflight_concurrency,
        backend_manifest=args.backend_manifest,
        prices=args.prices,
        runtime_config=args.runtime_config,
        bridge_port=args.bridge_port,
        max_queries=args.max_queries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
