"""Unified cell-by-cell execution, status inspection, and reporting for DCI-Bench."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from typing import Any

from dci_bench.models.registry import DEFAULT_BENCH_PYTHON, ModelSpec, get_model, list_models
from dci_bench.results.protocol import sha256_file, write_json_atomic
from dci_bench.scoring.plots import render_pr_iso_f1_svg
from dci_bench.scoring.retrieval import f1_at_avg_k, score_query, score_run
from dci_bench.tasks.document import (
    DEFAULT_DATA_ROOT,
    DOCUMENT_TASK_IDS,
    TIERS,
    DocumentTask,
    get_task,
    resolve_tasks,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = ROOT / "results" / "runs"
DEFAULT_REPORT_DIR = ROOT / "results" / "reports" / "current"
CELL_SCHEMA_VERSION = "dci-cell-result-v1"


def validate_selection(models: Sequence[ModelSpec], tasks: Sequence[DocumentTask]) -> None:
    """Allow 1x1, 1xN, or Nx1 selections; explicitly reject NxM matrices."""
    if not models:
        raise ValueError("Select at least one model")
    if not tasks:
        raise ValueError("Select at least one task")
    if len(models) > 1 and len(tasks) > 1:
        raise ValueError(
            "Multi-model x multi-task matrix runs are not supported; "
            "pass either a single model or a single task."
        )


def cell_dir(
    output_root: str | Path,
    model_name: str,
    split: str,
    task_name: str,
    tier: str,
) -> Path:
    return Path(output_root).resolve() / model_name / split / task_name / tier


def is_cell_complete(path: Path) -> bool:
    return (
        (path / "_COMPLETE").is_file()
        and (path / "summary.json").is_file()
        and (path / "predictions.jsonl").is_file()
    )


def write_cell_results(
    *,
    cell_path: Path,
    model: str,
    model_kind: str,
    task: DocumentTask,
    tier: str,
    split: str,
    qrels_by_query: Mapping[str, Mapping[str, float]],
    rows: Sequence[Mapping[str, Any]],
    extra_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score and atomically seal one (model, split, task, tier) cell."""
    cell_path.mkdir(parents=True, exist_ok=True)
    expected_qids = list(qrels_by_query.keys())
    by_qid: dict[str, dict[str, Any]] = {}
    predictions_map: dict[str, Any] = {}
    normalized_rows: list[dict[str, Any]] = []

    for row in rows:
        qid = str(row["query_id"])
        by_qid[qid] = dict(row)

    missing = [qid for qid in expected_qids if qid not in by_qid]
    if missing:
        raise ValueError(f"Missing predictions for {task.name}/{tier}/{split}: {missing[:5]}")

    for qid in expected_qids:
        row = dict(by_qid[qid])
        qrels = qrels_by_query[qid]
        ranked = row.get("ranked_doc_ids")
        valid_flag = row.get("valid_output")
        if valid_flag is False or not isinstance(ranked, list) or not ranked:
            scored = score_query({"ranked_doc_ids": []}, qrels, k=10)
            predictions_map[qid] = {"ranked_doc_ids": []}
            row["ranked_doc_ids"] = []
        else:
            scored = score_query(ranked, qrels, k=10)
            predictions_map[qid] = ranked if scored["valid_output"] else {"ranked_doc_ids": []}
            if not scored["valid_output"]:
                row["ranked_doc_ids"] = []
        row["task_id"] = task.name
        row["tier"] = tier
        row["split"] = split
        row["valid_output"] = bool(scored["valid_output"])
        row["positive_count"] = int(scored["gold_k"])
        row["returned_k"] = int(scored["returned_k"])
        row["gold_k"] = int(scored["gold_k"])
        row["metrics"] = scored
        normalized_rows.append(row)

    run_scores = score_run(predictions_map, qrels_by_query, k=10)
    summary: dict[str, Any] = {
        "schema_version": CELL_SCHEMA_VERSION,
        "model": model,
        "model_kind": model_kind,
        "task_id": task.name,
        "domain": task.domain,
        "language": task.language,
        "tier": tier,
        "split": split,
        "total_queries": run_scores["num_queries"],
        "valid_queries": run_scores["valid_outputs"],
        "invalid_queries": run_scores["invalid_outputs"],
        "valid_rate": 1.0 - float(run_scores["failure_rate"]),
        "f1_at_10": float(run_scores["mean_f1_at_10"]),
        "precision_at_10": float(run_scores["mean_precision_at_10"]),
        "recall_at_10": float(run_scores["mean_recall_at_10"]),
        "ndcg_at_10": float(run_scores["mean_ndcg_at_10"]),
        "r_precision": float(run_scores["mean_r_precision"]),
        "oracle_k_f1": float(run_scores["mean_oracle_k_f1"]),
        "avg_k": float(run_scores["avg_k"]),
        "avg_k_all": float(run_scores["avg_k_all"]),
        "avg_gold_k": float(run_scores["avg_gold_k"]),
        "avg_k_cutoff": int(run_scores["avg_k_cutoff"]),
        "f1_at_avg_k": float(run_scores["f1_at_avg_k"]),
        "pr_curve": run_scores["pr_curve"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra_summary:
        summary.update(extra_summary)

    pred_path = cell_path / "predictions.jsonl"
    pred_tmp = cell_path / f".predictions.jsonl.tmp.{os.getpid()}"
    pred_tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in normalized_rows),
        encoding="utf-8",
    )
    os.replace(pred_tmp, pred_path)

    summary_path = cell_path / "summary.json"
    write_json_atomic(summary_path, summary)
    write_json_atomic(
        cell_path / "_COMPLETE",
        {
            "schema_version": CELL_SCHEMA_VERSION,
            "model": model,
            "task_id": task.name,
            "tier": tier,
            "split": split,
            "total_queries": summary["total_queries"],
            "valid_queries": summary["valid_queries"],
            "artifacts_sha256": {
                "predictions.jsonl": sha256_file(pred_path),
                "summary.json": sha256_file(summary_path),
            },
        },
    )
    return summary


def resolve_model_specs(
    models: Sequence[str],
    *,
    backend_manifest: str | Path | None = None,
) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for item in models:
        for token in item.split(","):
            name = token.strip()
            if not name:
                continue
            spec = get_model(name, backend_manifest=backend_manifest)
            if spec.name not in seen:
                seen.add(spec.name)
                specs.append(spec)
    return specs


def collect_status_matrix(
    *,
    output_root: str | Path = DEFAULT_RESULTS_ROOT,
    split: str = "test",
    models: Sequence[ModelSpec] | None = None,
    tasks: Sequence[DocumentTask] | None = None,
) -> dict[str, Any]:
    root = Path(output_root).resolve()
    model_specs = list(models) if models is not None else list_models()
    task_specs = list(tasks) if tasks is not None else [get_task(t) for t in DOCUMENT_TASK_IDS]
    matrix: dict[str, dict[str, dict[str, bool]]] = {}
    for spec in model_specs:
        per_task: dict[str, dict[str, bool]] = {}
        for task in task_specs:
            per_task[task.name] = {
                tier: is_cell_complete(cell_dir(root, spec.name, split, task.name, tier))
                for tier in TIERS
            }
        matrix[spec.name] = per_task
    return {
        "output_root": str(root),
        "split": split,
        "models": [spec.name for spec in model_specs],
        "tasks": [task.name for task in task_specs],
        "matrix": matrix,
    }


def format_status_table(status: Mapping[str, Any]) -> str:
    models = list(status["models"])
    tasks = list(status["tasks"])
    matrix = status["matrix"]
    lines = [
        f"DCI-Bench Status Matrix (split={status['split']}, root={status['output_root']})",
        "Legend: OK = lite+full complete | L = lite only | F = full only | -- = pending",
        "",
    ]
    col_w = max(18, max((len(t) for t in tasks), default=18))
    header = f"{'Model':28s} | {'Done':>7s} | " + " ".join(f"{t[:6]:>6s}" for t in tasks)
    lines.append(header)
    lines.append("-" * len(header))
    for model in models:
        cells = matrix[model]
        done_tasks = sum(1 for t in tasks if cells[t]["lite"] and cells[t]["full"])
        markers = []
        for t in tasks:
            lite, full = cells[t]["lite"], cells[t]["full"]
            if lite and full:
                markers.append("  OK  ")
            elif lite:
                markers.append("  L   ")
            elif full:
                markers.append("  F   ")
            else:
                markers.append("  --  ")
        lines.append(f"{model:28s} | {done_tasks:2d}/{len(tasks):2d}   | " + " ".join(markers))
    lines.append("")
    lines.append("Tasks order: " + ", ".join(tasks))
    return "\n".join(lines)


def build_execution_plan(
    *,
    models: Sequence[ModelSpec],
    tasks: Sequence[DocumentTask],
    tiers: Sequence[str] = ("lite", "full"),
    split: str = "test",
    output_root: str | Path = DEFAULT_RESULTS_ROOT,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    force: bool = False,
) -> dict[str, Any]:
    validate_selection(models, tasks)
    for tier in tiers:
        if tier not in TIERS:
            raise ValueError(f"Unknown tier {tier!r}; expected {tuple(TIERS)}")
    resolved_output = Path(output_root).resolve()
    resolved_data = Path(data_root).resolve()

    jobs: list[dict[str, Any]] = []
    for spec in models:
        for task in tasks:
            for tier in tiers:
                cdir = cell_dir(resolved_output, spec.name, split, task.name, tier)
                complete = is_cell_complete(cdir)
                action = "run" if (force or not complete) else "skip"
                jobs.append(
                    {
                        "model": spec.name,
                        "model_kind": spec.kind,
                        "task_id": task.name,
                        "tier": tier,
                        "split": split,
                        "cell_dir": str(cdir),
                        "complete": complete,
                        "action": action,
                    }
                )
    return {
        "schema_version": "dci-execution-plan-v1",
        "shape": f"{len(models)}x{len(tasks)}",
        "models": [spec.name for spec in models],
        "tasks": [task.name for task in tasks],
        "tiers": list(tiers),
        "split": split,
        "data_root": str(resolved_data),
        "output_root": str(resolved_output),
        "force": force,
        "total_cells": len(jobs),
        "pending_cells": sum(1 for j in jobs if j["action"] == "run"),
        "skipped_cells": sum(1 for j in jobs if j["action"] == "skip"),
        "jobs": jobs,
    }


def _sync_llm_run_into_cells(
    *,
    staging_split_dir: Path,
    model_name: str,
    model_kind: str,
    tasks: Sequence[DocumentTask],
    tiers: Sequence[str],
    split: str,
    output_root: Path,
    data_root: Path,
) -> None:
    """Copy per-task LLM outputs from an evaluation staging run into canonical cells."""
    eval_model_dir = staging_split_dir / "evaluation" / model_name
    for task in tasks:
        qrels_full = task.load_qrels("full", data_root=data_root)
        qids = task.query_ids(split, data_root=data_root)
        qrels_split = {qid: qrels_full[qid] for qid in qids}
        for tier in tiers:
            run_dir = eval_model_dir / task.name / "runs" / f"{split}-{tier}"
            if not (run_dir / "_COMPLETE").is_file():
                raise FileNotFoundError(f"Expected completed LLM run at {run_dir}")
            task_result = json.loads((run_dir / "task-result.json").read_text(encoding="utf-8"))
            cdir = cell_dir(output_root, model_name, split, task.name, tier)
            samples_dst = cdir / "samples"
            samples_dst.mkdir(parents=True, exist_ok=True)
            rows: list[dict[str, Any]] = []
            for entry in task_result["samples"]:
                qid = entry["query_id"]
                src_result = run_dir / entry["result"]["path"]
                sample_data = json.loads(src_result.read_text(encoding="utf-8"))
                src_qdir = src_result.parent
                dst_qdir = samples_dst / src_qdir.name
                dst_qdir.mkdir(parents=True, exist_ok=True)
                for fname in ("result.json", "final.json", "trace.json", "runtime-timing.json", "_COMPLETE"):
                    cand = src_qdir / fname
                    if cand.is_file():
                        (dst_qdir / fname).write_bytes(cand.read_bytes())
                rows.append(
                    {
                        "query_id": qid,
                        "ranked_doc_ids": sample_data.get("ranked_doc_ids", []),
                        "valid_output": bool(sample_data.get("valid_output")),
                        "status": sample_data.get("status"),
                        "failure": sample_data.get("failure"),
                        "usage": sample_data.get("usage"),
                        "wall_seconds": (sample_data.get("timing") or {}).get("wall_time_seconds"),
                        "trajectory_tokens": sample_data.get("trajectory_tokens"),
                        "trajectory_token_method": sample_data.get("trajectory_token_method"),
                        "execution": sample_data.get("execution"),
                        "result_path": str((dst_qdir / "result.json").resolve()),
                    }
                )
            write_cell_results(
                cell_path=cdir,
                model=model_name,
                model_kind=model_kind,
                task=task,
                tier=tier,
                split=split,
                qrels_by_query=qrels_split,
                rows=rows,
            )


def _subprocess_env(python_exe: str, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build subprocess env with conda env lib dir prepended to LD_LIBRARY_PATH."""
    env = dict(os.environ)
    if extra:
        env.update(extra)
    lib_dir = Path(python_exe).resolve().parents[1] / "lib"
    if lib_dir.is_dir():
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else str(lib_dir)
    return env


def _validate_optional_positive_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _llm_staging_slug(split: str, task_names: Sequence[str]) -> str:
    if len(task_names) <= 3:
        return f"{split}-{'__'.join(task_names)}"
    digest = hashlib.sha256(",".join(task_names).encode("utf-8")).hexdigest()[:12]
    return f"{split}-{len(task_names)}tasks-{digest}"


def _fresh_staging_dir(output_root: Path, model_name: str, split: str) -> Path:
    base = output_root / "_staging" / model_name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = base / f"{split}-{stamp}"
    if not candidate.exists():
        return candidate
    suffix = 1
    while (base / f"{split}-{stamp}-{suffix}").exists():
        suffix += 1
    return base / f"{split}-{stamp}-{suffix}"


def _resolve_llm_staging_dir(
    *,
    output_root: Path,
    model_name: str,
    split: str,
    pending_task_names: Sequence[str],
    data_root: Path,
    concurrency: int,
    force: bool,
    local_llm: bool,
) -> tuple[Path, bool]:
    """Return (staging_root, should_resume) for a local_llm or api_llm run."""
    if force:
        return _fresh_staging_dir(output_root, model_name, split), False

    candidate = output_root / "_staging" / model_name / _llm_staging_slug(split, pending_task_names)
    if not candidate.exists():
        return candidate, False

    split_dir = (candidate / split) if local_llm else candidate
    if (split_dir / "_COMPLETE").is_file():
        return _fresh_staging_dir(output_root, model_name, split), False

    launch_path = split_dir / "launch.json"
    if launch_path.is_file():
        try:
            launch = json.loads(launch_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return _fresh_staging_dir(output_root, model_name, split), False
        manifest_path = data_root / "benchmark-manifest.json"
        selection_matches = True
        if manifest_path.is_file():
            selection_matches = launch.get("selection_sha256") == sha256_file(manifest_path)
        compatible = (
            isinstance(launch, dict)
            and launch.get("split") == split
            and launch.get("selected_tasks") == list(pending_task_names)
            and launch.get("concurrency") == concurrency
            and launch.get("model_key") == model_name
            and selection_matches
        )
        if compatible:
            return candidate, True
        return _fresh_staging_dir(output_root, model_name, split), False

    if local_llm:
        backend_path = candidate / "backend.json"
        if backend_path.is_file():
            try:
                backend = json.loads(backend_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return _fresh_staging_dir(output_root, model_name, split), False
            compatible = (
                isinstance(backend, dict)
                and backend.get("model", {}).get("model_key") == model_name
                and backend.get("backend", {}).get("max_num_seqs") == concurrency
            )
            if compatible:
                return candidate, True
            return _fresh_staging_dir(output_root, model_name, split), False
        return candidate, True

    return _fresh_staging_dir(output_root, model_name, split), False


def execute_plan(
    plan: Mapping[str, Any],
    *,
    models: Sequence[ModelSpec],
    tasks: Sequence[DocumentTask],
    gpus: str = "0,1,2,3",
    query_batch_size: int | None = None,
    doc_batch_size: int | None = None,
    workers: int = 8,
    concurrency: int = 4,
    preflight_concurrency: int = 4,
    backend_manifest: str | Path | None = None,
    prices: str | Path | None = None,
    runtime_config: str | Path | None = None,
    bridge_port: int | None = None,
) -> dict[str, Any]:
    """Execute all pending cells in the validated plan."""
    query_batch_size = _validate_optional_positive_int(query_batch_size, "query_batch_size")
    doc_batch_size = _validate_optional_positive_int(doc_batch_size, "doc_batch_size")
    data_root = Path(plan["data_root"])
    output_root = Path(plan["output_root"])
    split = str(plan["split"])
    tiers = list(plan["tiers"])
    force = bool(plan["force"])
    task_map = {t.name: t for t in tasks}

    executed: list[dict[str, Any]] = []
    for spec in models:
        pending_jobs = [
            j for j in plan["jobs"] if j["model"] == spec.name and j["action"] == "run"
        ]
        if not pending_jobs:
            print(f"[skip complete] {spec.name}: all selected cells already sealed", flush=True)
            continue

        pending_task_names = sorted({j["task_id"] for j in pending_jobs})
        pending_tiers = sorted({j["tier"] for j in pending_jobs}, key=lambda x: ("lite", "full").index(x))

        if spec.kind == "bm25":
            py = spec.python_env or DEFAULT_BENCH_PYTHON
            cmd = [
                py,
                str(ROOT / "scripts/eval/run_bm25_eval.py"),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output_root),
                "--split",
                split,
                "--tasks",
                *pending_task_names,
                "--tiers",
                *pending_tiers,
                "--workers",
                str(workers),
            ]
            if force:
                cmd.append("--force")
            subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(py), check=True)

        elif spec.kind in ("embedding", "reranker"):
            py = spec.python_env or sys.executable
            env = _subprocess_env(
                py,
                {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
            )
            cmd = [
                py,
                str(ROOT / "scripts/eval/run_neural_baselines.py"),
                "--data-root",
                str(data_root),
                "--output-root",
                str(output_root),
                "--models",
                spec.name,
                "--tasks",
                *pending_task_names,
                "--tiers",
                *pending_tiers,
                "--split",
                split,
                "--gpus",
                gpus,
            ]
            if query_batch_size is not None:
                cmd.extend(["--query-batch-size", str(query_batch_size)])
            if doc_batch_size is not None:
                cmd.extend(["--doc-batch-size", str(doc_batch_size)])
            cmd.append("--execute")
            if force:
                cmd.append("--force")
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)

        elif spec.kind == "local_llm":
            if sorted(pending_tiers) != ["full", "lite"] and set(pending_tiers) != {"lite", "full"}:
                raise ValueError(
                    "Local LLM serving evaluates lite and full together per task; select both tiers."
                )
            staging_root, should_resume = _resolve_llm_staging_dir(
                output_root=output_root,
                model_name=spec.name,
                split=split,
                pending_task_names=pending_task_names,
                data_root=data_root,
                concurrency=concurrency,
                force=force,
                local_llm=True,
            )
            cmd = [
                "bash",
                str(ROOT / "scripts/serving/launch_llm_5090.sh"),
                "--model",
                spec.name,
                "--split",
                split,
                "--tasks",
                *pending_task_names,
                "--resume-run" if should_resume else "--run-dir",
                str(staging_root),
            ]
            env = dict(
                os.environ,
                DRY_RUN="0",
                BENCHMARK_SUITE=str(data_root),
                CONCURRENCY=str(concurrency),
                PREFLIGHT_CONCURRENCY=str(preflight_concurrency),
            )
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = gpus
            if runtime_config is not None:
                env["DCI_RUNTIME_CONFIG"] = str(Path(runtime_config).resolve())
            if bridge_port is not None:
                env["BRIDGE_PORT"] = str(bridge_port)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            _sync_llm_run_into_cells(
                staging_split_dir=staging_root / split,
                model_name=spec.name,
                model_kind=spec.kind,
                tasks=[task_map[name] for name in pending_task_names],
                tiers=pending_tiers,
                split=split,
                output_root=output_root,
                data_root=data_root,
            )

        elif spec.kind == "api_llm":
            manifest = backend_manifest or spec.defaults.get("backend_manifest")
            if manifest is None:
                raise ValueError(f"API model {spec.name!r} requires --backend-manifest")
            staging_root, should_resume = _resolve_llm_staging_dir(
                output_root=output_root,
                model_name=spec.name,
                split=split,
                pending_task_names=pending_task_names,
                data_root=data_root,
                concurrency=concurrency,
                force=force,
                local_llm=False,
            )
            py = spec.python_env or DEFAULT_BENCH_PYTHON
            cmd = [
                py,
                str(ROOT / "scripts/eval/run_benchmark_v2.py"),
                "--suite",
                str(data_root),
                "--model",
                spec.name,
                "--split",
                split,
                "--tasks",
                *pending_task_names,
                "--backend-manifest",
                str(Path(manifest).resolve()),
                "--concurrency",
                str(concurrency),
                "--preflight-concurrency",
                str(preflight_concurrency),
                "--output",
                str(staging_root),
                "--execute",
            ]
            if should_resume:
                cmd.append("--resume")
            if prices is not None:
                cmd.extend(["--prices", str(Path(prices).resolve())])
            if runtime_config is not None:
                cmd.extend(["--runtime-config", str(Path(runtime_config).resolve())])
            if bridge_port is not None:
                cmd.extend(["--bridge-port", str(bridge_port)])
            subprocess.run(cmd, cwd=ROOT, env=_subprocess_env(py), check=True)
            _sync_llm_run_into_cells(
                staging_split_dir=staging_root,
                model_name=spec.name,
                model_kind=spec.kind,
                tasks=[task_map[name] for name in pending_task_names],
                tiers=pending_tiers,
                split=split,
                output_root=output_root,
                data_root=data_root,
            )
        else:
            raise ValueError(f"Unsupported model kind: {spec.kind}")

        for j in pending_jobs:
            cpath = Path(j["cell_dir"])
            if not is_cell_complete(cpath):
                raise RuntimeError(f"Expected sealed cell after execution: {cpath}")
            executed.append(json.loads((cpath / "summary.json").read_text(encoding="utf-8")))

    return {
        "executed_cells": len(executed),
        "skipped_cells": plan["skipped_cells"],
        "summaries": executed,
    }


def _aggregate_cell_summaries(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not cells:
        return {}
    keys = (
        "f1_at_10",
        "f1_at_avg_k",
        "oracle_k_f1",
        "r_precision",
        "ndcg_at_10",
        "recall_at_10",
        "precision_at_10",
        "avg_k",
        "avg_gold_k",
        "valid_rate",
    )
    out: dict[str, Any] = {
        "cell_count": len(cells),
        "total_queries": sum(int(c["total_queries"]) for c in cells),
        "valid_queries": sum(int(c["valid_queries"]) for c in cells),
        **{k: mean(float(c[k]) for c in cells) for k in keys},
    }
    # Macro-average PR curves across cells when present
    if all(isinstance(c.get("pr_curve"), list) and len(c["pr_curve"]) == 10 for c in cells):
        curve = []
        for idx in range(10):
            k_val = int(cells[0]["pr_curve"][idx]["k"])
            curve.append(
                {
                    "k": k_val,
                    "precision": mean(float(c["pr_curve"][idx]["precision"]) for c in cells),
                    "recall": mean(float(c["pr_curve"][idx]["recall"]) for c in cells),
                    "f1": mean(float(c["pr_curve"][idx]["f1"]) for c in cells),
                }
            )
        out["pr_curve"] = curve
    return out


def aggregate_reports(
    *,
    output_root: str | Path = DEFAULT_RESULTS_ROOT,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    split: str = "test",
    tasks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate all completed cells under output_root into Markdown, JSON, and PR+Iso-F1 SVGs."""
    root = Path(output_root).resolve()
    dest = Path(report_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    selected_tasks = set(tasks) if tasks is not None else set(DOCUMENT_TASK_IDS)

    cells_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if root.is_dir():
        for model_dir in sorted(root.iterdir()):
            if not model_dir.is_dir() or model_dir.name.startswith("_"):
                continue
            split_dir = model_dir / split
            if not split_dir.is_dir():
                continue
            for task_dir in sorted(split_dir.iterdir()):
                if not task_dir.is_dir() or task_dir.name not in selected_tasks:
                    continue
                for tier in ("lite", "full"):
                    cdir = task_dir / tier
                    if is_cell_complete(cdir):
                        cells_by_model[model_dir.name].append(
                            json.loads((cdir / "summary.json").read_text(encoding="utf-8"))
                        )

    model_summaries: dict[str, Any] = {}
    for model_name, cells in sorted(cells_by_model.items()):
        lite_cells = [c for c in cells if c["tier"] == "lite"]
        full_cells = [c for c in cells if c["tier"] == "full"]
        completed_tasks = sorted(
            {
                t
                for t in {c["task_id"] for c in cells}
                if any(c["task_id"] == t and c["tier"] == "lite" for c in cells)
                and any(c["task_id"] == t and c["tier"] == "full" for c in cells)
            }
        )
        model_kind = cells[0].get("model_kind", "unknown")
        model_summaries[model_name] = {
            "model": model_name,
            "model_kind": model_kind,
            "completed_tasks": len(completed_tasks),
            "total_selected_tasks": len(selected_tasks),
            "task_ids": completed_tasks,
            "overall": _aggregate_cell_summaries(cells),
            "tiers": {
                "lite": _aggregate_cell_summaries(lite_cells),
                "full": _aggregate_cell_summaries(full_cells),
            },
            "tasks": {
                c["task_id"] + "-" + c["tier"]: c for c in sorted(cells, key=lambda x: (x["task_id"], x["tier"]))
            },
        }

    # Sort leaderboard by overall F1@10 descending
    ranked_models = sorted(
        model_summaries.values(),
        key=lambda m: -float(m["overall"].get("f1_at_10", 0.0)),
    )

    # Render PR + Iso-F1 SVGs (overall + per tier)
    svg_files: dict[str, str] = {}
    chart_scopes = (
        ("overall", "Overall", lambda entry: entry.get("overall", {})),
        ("lite", "Lite", lambda entry: entry["tiers"].get("lite", {})),
        ("full", "Full", lambda entry: entry["tiers"].get("full", {})),
    )
    for scope_key, scope_label, get_agg in chart_scopes:
        baselines_plot = []
        agents_plot = []
        for entry in ranked_models:
            scope_agg = get_agg(entry)
            if not scope_agg:
                continue
            kind = entry["model_kind"]
            label = f"{entry['model']} ({entry['completed_tasks']}t)"
            if kind in ("bm25", "embedding", "reranker") and "pr_curve" in scope_agg:
                baselines_plot.append({"name": label, "curve": scope_agg["pr_curve"]})
            else:
                agents_plot.append(
                    {
                        "name": label,
                        "recall": scope_agg["recall_at_10"],
                        "precision": scope_agg["precision_at_10"],
                        "f1": scope_agg["f1_at_10"],
                    }
                )
        svg_path = dest / f"pr_curve_{scope_key}.svg"
        render_pr_iso_f1_svg(
            baselines_plot,
            agents_plot,
            title=f"DCI-Bench ({split}, {scope_label}) — PR Curve & Iso-F1",
            output_path=svg_path,
        )
        svg_files[scope_key] = str(svg_path)

    # Build Markdown main table following docs/metrics.md
    md_lines = [
        f"# DCI-Bench Evaluation Report (`{split}` split)",
        "",
        f"Generated from `{root}` at {datetime.now(timezone.utc).isoformat()}.",
        "",
        "## Main Comparison Table",
        "",
        "| Model | Kind | Tasks | F1@10 | F1@Avg-K | Oracle-K F1 (R-Prec) | nDCG@10 | Recall@10 | Avg. K | Avg. Gold K | Valid Rate |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in ranked_models:
        ov = entry["overall"]
        if not ov:
            continue
        md_lines.append(
            f"| **{entry['model']}** | {entry['model_kind']} | {entry['completed_tasks']}/{len(selected_tasks)} | "
            f"{100 * ov['f1_at_10']:.2f}% | {100 * ov['f1_at_avg_k']:.2f}% | {100 * ov['oracle_k_f1']:.2f}% | "
            f"{100 * ov['ndcg_at_10']:.2f}% | {100 * ov['recall_at_10']:.2f}% | "
            f"{ov['avg_k']:.2f} | {ov['avg_gold_k']:.2f} | {100 * ov['valid_rate']:.2f}% |"
        )
    md_lines.extend(
        [
            "",
            "## Precision-Recall & Iso-F1 Visualizations",
            "",
            "- Overall (Lite + Full macro-average): `pr_curve_overall.svg`",
            "- Lite (200 candidates): `pr_curve_lite.svg`",
            "- Full (1,000 candidates): `pr_curve_full.svg`",
            "",
            "## Per-Tier Breakdown",
            "",
            "| Model | Tier | Tasks | F1@10 | F1@Avg-K | Oracle-K F1 | nDCG@10 | Recall@10 | Avg. K |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for entry in ranked_models:
        for tier in ("lite", "full"):
            t = entry["tiers"].get(tier)
            if not t:
                continue
            md_lines.append(
                f"| {entry['model']} | {tier} | {t['cell_count']} | "
                f"{100 * t['f1_at_10']:.2f}% | {100 * t['f1_at_avg_k']:.2f}% | {100 * t['oracle_k_f1']:.2f}% | "
                f"{100 * t['ndcg_at_10']:.2f}% | {100 * t['recall_at_10']:.2f}% | {t['avg_k']:.2f} |"
            )

    report_md = "\n".join(md_lines) + "\n"
    (dest / "report.md").write_text(report_md, encoding="utf-8")

    payload = {
        "schema_version": "dci-report-summary-v1",
        "split": split,
        "output_root": str(root),
        "selected_task_count": len(selected_tasks),
        "models": model_summaries,
        "charts": svg_files,
    }
    write_json_atomic(dest / "summary.json", payload)
    return payload
