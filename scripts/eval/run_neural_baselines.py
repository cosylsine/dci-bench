#!/usr/bin/env python3
"""Cell-by-cell neural baseline runner (Embeddings & Rerankers) on frozen candidate pools."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dci_bench.models.registry import ModelSpec, get_model, list_models
from dci_bench.runner import (
    DEFAULT_RESULTS_ROOT,
    cell_dir,
    is_cell_complete,
    validate_selection,
    write_cell_results,
)
from dci_bench.tasks.document import DEFAULT_DATA_ROOT, TIERS, get_task, resolve_tasks


NEURAL_MODEL_NAMES = tuple(
    spec.name for spec in list_models() if spec.kind in ("embedding", "reranker")
)


def _verified_documents(corpus: Path, files: dict[str, str], inventory: dict[str, dict], doc_ids: list[str]):
    for doc_id in doc_ids:
        path = corpus / files[doc_id]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Non-regular candidate: {path}")
        raw = path.read_bytes()
        expected = inventory[doc_id]
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(f"Candidate content mismatch: {path}")
        yield doc_id, raw.decode("utf-8")


def _rank_top10(document_ids: list[str], scores) -> tuple[list[str], list[float]]:
    values = [float(value) for value in scores]
    if len(values) != len(document_ids) or any(not math.isfinite(value) for value in values):
        raise ValueError("Model must return one finite score for every candidate")
    order = sorted(range(len(values)), key=lambda i: (-values[i], document_ids[i]))[:10]
    return [document_ids[i] for i in order], [values[i] for i in order]


def _validate_optional_batch_size(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _resolve_model_config(
    spec: ModelSpec,
    *,
    query_batch_size: int | None = None,
    doc_batch_size: int | None = None,
) -> dict[str, Any]:
    query_bs = _validate_optional_batch_size(query_batch_size, "query_batch_size")
    doc_bs = _validate_optional_batch_size(doc_batch_size, "doc_batch_size")
    config: dict[str, Any] = dict(spec.defaults)
    config["path"] = spec.path

    if spec.kind == "embedding":
        effective_doc_bs = doc_bs if doc_bs is not None else int(config["batch_size"])
        effective_query_bs = query_bs if query_bs is not None else int(config.get("query_batch_size", 1))
        config["batch_size"] = effective_doc_bs
        config["doc_batch_size"] = effective_doc_bs
        config["query_batch_size"] = effective_query_bs
    elif "batch_size" in config or config.get("backend_class") == "KaLMReranker":
        effective_doc_bs = doc_bs if doc_bs is not None else int(config["batch_size"])
        effective_score_bs = query_bs if query_bs is not None else int(config.get("score_batch_size", 8))
        config["batch_size"] = effective_doc_bs
        config["doc_batch_size"] = effective_doc_bs
        config["score_batch_size"] = effective_score_bs
    else:
        if doc_bs is not None:
            effective_score_bs = doc_bs
        elif query_bs is not None:
            effective_score_bs = query_bs
        else:
            effective_score_bs = int(config.get("score_batch_size", 4))
        config["score_batch_size"] = effective_score_bs
    return config


def _batch_size_summary(config: dict[str, Any]) -> dict[str, int]:
    return {
        key: int(config[key])
        for key in ("doc_batch_size", "query_batch_size", "score_batch_size")
        if key in config and config[key] is not None
    }


def _format_batch_sizes(config: dict[str, Any]) -> str:
    summary = _batch_size_summary(config)
    return ", ".join(f"{k}={v}" for k, v in summary.items())


def _evaluate_cell(job: dict, *, backend, model_spec: ModelSpec) -> dict:
    started = time.perf_counter()
    data_root = Path(job["data_root"])
    task = get_task(job["task_id"], data_root=data_root)
    tier = job["tier"]
    split = job["split"]
    capacity = TIERS[tier]

    candidates = task.load_candidates(tier, split=split, data_root=data_root)
    queries = task.load_queries(tier, data_root=data_root)
    inventory = task.load_inventory(tier, data_root=data_root)
    files = task.load_doc_id_files(tier, data_root=data_root)
    corpus = task.corpus_dir(data_root=data_root)
    qrels_all = task.load_qrels(tier, data_root=data_root)
    qids = task.query_ids(split, data_root=data_root)

    for qid in qids:
        ids = candidates[qid]
        if len(ids) != capacity or len(set(ids)) != len(ids):
            raise ValueError(f"{task.name}/{qid}: wrong candidate capacity ({len(ids)} != {capacity})")

    backend_config = getattr(backend, "config", None) or {}
    query_batch_size = _validate_optional_batch_size(
        backend_config.get("query_batch_size"), "query_batch_size"
    ) or 1

    union_doc_ids = sorted({doc_id for qid in qids for doc_id in candidates[qid]})
    cache_root = Path(job["cache_root"])
    cache_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix=f"{task.name}-{tier}-", dir=cache_root) as cache_dir:
        try:
            index_started = time.perf_counter()
            index_stats = backend.index_documents(
                _verified_documents(corpus, files, inventory, union_doc_ids),
                Path(cache_dir),
                len(union_doc_ids),
            )
            index_stats["elapsed_seconds"] = time.perf_counter() - index_started
            print(f"[indexed] {model_spec.name} {task.name}/{tier}: {index_stats}", flush=True)
            if hasattr(backend, "score_batch") and query_batch_size > 1:
                processed = 0
                next_log = 10
                for start in range(0, len(qids), query_batch_size):
                    batch_qids = qids[start : start + query_batch_size]
                    batch_queries = [queries[qid] for qid in batch_qids]
                    batch_ids = [candidates[qid] for qid in batch_qids]
                    q_started = time.perf_counter()
                    batch_scores, batch_stats = backend.score_batch(
                        batch_queries, batch_ids, task.task_instruction
                    )
                    batch_elapsed = time.perf_counter() - q_started
                    if len(batch_scores) != len(batch_qids) or len(batch_stats) != len(batch_qids):
                        raise ValueError(
                            f"score_batch returned {len(batch_scores)} scores and {len(batch_stats)} stats "
                            f"for {len(batch_qids)} queries"
                        )
                    per_query_seconds = batch_elapsed / len(batch_qids)
                    for qid, ids, scores, q_stats in zip(batch_qids, batch_ids, batch_scores, batch_stats):
                        ranked, top_scores = _rank_top10(ids, scores)
                        rows.append(
                            {
                                "query_id": qid,
                                "candidate_count": len(ids),
                                "ranked_doc_ids": ranked,
                                "scores": top_scores,
                                "valid_output": True,
                                "query_encoding": q_stats,
                                "query_seconds": per_query_seconds,
                            }
                        )
                    processed += len(batch_qids)
                    if processed >= next_log or processed == len(qids):
                        print(
                            f"[{model_spec.name}] {task.name}/{tier}: {processed}/{len(qids)} queries",
                            flush=True,
                        )
                        while next_log <= processed:
                            next_log += 10
            else:
                for idx, qid in enumerate(qids, 1):
                    q_started = time.perf_counter()
                    ids = candidates[qid]
                    scores = backend.score(queries[qid], ids, task.task_instruction)
                    ranked, top_scores = _rank_top10(ids, scores)
                    rows.append(
                        {
                            "query_id": qid,
                            "candidate_count": len(ids),
                            "ranked_doc_ids": ranked,
                            "scores": top_scores,
                            "valid_output": True,
                            "query_encoding": getattr(backend, "last_query_stats", {}),
                            "query_seconds": time.perf_counter() - q_started,
                        }
                    )
                    if idx % 10 == 0 or idx == len(qids):
                        print(
                            f"[{model_spec.name}] {task.name}/{tier}: {idx}/{len(qids)} queries",
                            flush=True,
                        )
        finally:
            backend.release_index()

    qrels_split = {qid: qrels_all[qid] for qid in qids}
    cdir = cell_dir(job["output_root"], model_spec.name, split, task.name, tier)
    extra_summary: dict[str, Any] = {
        "model_path": model_spec.path,
        "index_stats": index_stats,
        "elapsed_seconds": time.perf_counter() - started,
    }
    batch_sizes = _batch_size_summary(backend_config)
    if batch_sizes:
        extra_summary["batch_sizes"] = batch_sizes
    return write_cell_results(
        cell_path=cdir,
        model=model_spec.name,
        model_kind=model_spec.kind,
        task=task,
        tier=tier,
        split=split,
        qrels_by_query=qrels_split,
        rows=rows,
        extra_summary=extra_summary,
    )


def _gpu_worker(
    model_name: str,
    gpu_id: str,
    jobs: list[dict],
    log_path: Path,
    query_batch_size: int | None = None,
    doc_batch_size: int | None = None,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    def _terminate(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _terminate)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            from dci_bench.models.neural import BACKEND_CLASSES

            spec = get_model(model_name)
            config = _resolve_model_config(
                spec, query_batch_size=query_batch_size, doc_batch_size=doc_batch_size
            )
            print(
                f"[worker] {spec.name} gpu={gpu_id} per-GPU batch sizes ({_format_batch_sizes(config)})",
                flush=True,
            )
            backend_cls = BACKEND_CLASSES[config["backend_class"]]
            backend = backend_cls(config)
            for job in jobs:
                summary = _evaluate_cell(job, backend=backend, model_spec=spec)
                print(
                    f"[done] {spec.name} {summary['task_id']}/{summary['tier']}: "
                    f"F1@10={100 * summary['f1_at_10']:.2f}%",
                    flush=True,
                )


def _estimate_work(job: dict) -> int:
    task = get_task(job["task_id"], data_root=job["data_root"])
    tier = job["tier"]
    data_root = Path(job["data_root"])
    cands = task.load_candidates(tier, split=job["split"], data_root=data_root)
    union_docs = {doc for ids in cands.values() for doc in ids}
    return len(union_docs) * (2 if job["kind"] == "reranker" else 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", "--suite", dest="data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", "--output", dest="output_root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--models", nargs="+", default=list(NEURAL_MODEL_NAMES))
    parser.add_argument("--tasks", nargs="+", help="Task IDs (default: all 20 tasks)")
    parser.add_argument("--tiers", nargs="+", choices=("lite", "full"), default=["lite", "full"])
    parser.add_argument("--split", choices=("smoke", "dev", "test"), default="test")
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=None,
        help="Per-GPU query batch size (default: model registry default)",
    )
    parser.add_argument(
        "--doc-batch-size",
        "--document-batch-size",
        dest="doc_batch_size",
        type=int,
        default=None,
        help="Per-GPU document batch size (default: model registry default)",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    for flag, value in (
        ("--query-batch-size", args.query_batch_size),
        ("--doc-batch-size", args.doc_batch_size),
    ):
        if value is not None and value < 1:
            parser.error(f"{flag} must be a positive integer")

    model_specs = [get_model(name) for name in args.models]
    for spec in model_specs:
        if spec.kind not in ("embedding", "reranker"):
            parser.error(f"{spec.name} is {spec.kind}, not an embedding/reranker baseline")
    task_specs = resolve_tasks(args.tasks, data_root=args.data_root)
    validate_selection(model_specs, task_specs)
    tiers = list(dict.fromkeys(args.tiers))
    gpu_ids = [v.strip() for v in args.gpus.split(",") if v.strip()]
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        parser.error("--gpus must contain distinct visible GPU IDs")

    for spec in model_specs:
        pending: list[dict] = []
        for task in task_specs:
            for tier in tiers:
                cdir = cell_dir(args.output_root, spec.name, args.split, task.name, tier)
                if not args.force and is_cell_complete(cdir):
                    print(f"[skip] {spec.name}/{args.split}/{task.name}/{tier}", flush=True)
                    continue
                pending.append(
                    {
                        "data_root": str(Path(args.data_root).resolve()),
                        "output_root": str(Path(args.output_root).resolve()),
                        "cache_root": str(Path(args.output_root).resolve() / "_cache" / spec.name),
                        "task_id": task.name,
                        "tier": tier,
                        "split": args.split,
                        "kind": spec.kind,
                    }
                )
        if not pending:
            continue
        resolved_cfg = _resolve_model_config(
            spec,
            query_batch_size=args.query_batch_size,
            doc_batch_size=args.doc_batch_size,
        )
        if not args.execute:
            print(
                f"[plan] {spec.name}: {len(pending)} cells pending across GPUs {gpu_ids} "
                f"(per-GPU {_format_batch_sizes(resolved_cfg)})",
                flush=True,
            )
            continue

        buckets: list[list[dict]] = [[] for _ in gpu_ids]
        loads = [0] * len(gpu_ids)
        for job in sorted(pending, key=lambda j: -_estimate_work(j)):
            worker = min(range(len(gpu_ids)), key=lambda idx: (loads[idx], idx))
            buckets[worker].append(job)
            loads[worker] += _estimate_work(job)

        log_root = Path(args.output_root).resolve() / "_logs" / spec.name / args.split
        ctx = multiprocessing.get_context("spawn")
        children = [
            ctx.Process(
                target=_gpu_worker,
                args=(
                    spec.name,
                    gpu_ids[idx],
                    bucket,
                    log_root / f"worker-gpu{gpu_ids[idx]}.log",
                    args.query_batch_size,
                    args.doc_batch_size,
                ),
            )
            for idx, bucket in enumerate(buckets)
            if bucket
        ]
        try:
            for child in children:
                child.start()
            for child in children:
                child.join()
                if child.exitcode != 0:
                    raise RuntimeError(f"{spec.name} GPU worker failed (exit {child.exitcode}); see {log_root}")
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
                if child.pid is not None:
                    child.join()

    if not args.execute:
        print("Plan only; pass --execute to run GPU inference.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
