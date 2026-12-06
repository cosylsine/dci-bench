#!/usr/bin/env python3
"""CPU BM25 baseline on consolidated DCI-Bench document tasks (cell-by-cell)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dci_bench.data.pipeline.retrieval import BM25Index
from dci_bench.runner import DEFAULT_RESULTS_ROOT, cell_dir, is_cell_complete, write_cell_results
from dci_bench.tasks.document import DEFAULT_DATA_ROOT, TIERS, get_task, resolve_tasks


def _evaluate_cell(job: dict) -> dict:
    started = time.perf_counter()
    task = get_task(job["task_id"], data_root=job["data_root"])
    tier = job["tier"]
    split = job["split"]
    capacity = TIERS[tier]
    data_root = Path(job["data_root"])

    candidates = task.load_candidates(tier, split=split, data_root=data_root)
    queries = task.load_queries(tier, data_root=data_root)
    inventory = task.load_inventory(tier, data_root=data_root)
    files = task.load_doc_id_files(tier, data_root=data_root)
    corpus = task.corpus_dir(data_root=data_root)
    qrels_all = task.load_qrels(tier, data_root=data_root)

    texts: dict[str, str] = {}
    rows: list[dict] = []
    qids = task.query_ids(split, data_root=data_root)
    for qid in qids:
        query_started = time.perf_counter()
        ids = candidates[qid]
        if len(ids) != capacity or len(set(ids)) != len(ids):
            raise ValueError(f"{task.name}/{qid}: candidate capacity mismatch ({len(ids)} != {capacity})")
        for doc_id in ids:
            if doc_id in texts:
                continue
            path = corpus / files[doc_id]
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Non-regular candidate: {path}")
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            expected = inventory[doc_id]
            if len(raw) != expected["bytes"] or digest != expected["sha256"]:
                raise ValueError(f"Candidate content mismatch: {path}")
            texts[doc_id] = raw.decode("utf-8")
        ranking_started = time.perf_counter()
        index = BM25Index({doc_id: texts[doc_id] for doc_id in ids})
        ranking = index.search(queries[qid], top_k=10)
        rows.append(
            {
                "query_id": qid,
                "candidate_count": len(ids),
                "ranked_doc_ids": ranking["ranked_doc_ids"],
                "scores": ranking["scores"],
                "valid_output": True,
                "index_and_search_seconds": time.perf_counter() - ranking_started,
                "elapsed_seconds": time.perf_counter() - query_started,
            }
        )

    qrels_split = {qid: qrels_all[qid] for qid in qids}
    cdir = cell_dir(job["output_root"], "BM25", split, task.name, tier)
    summary = write_cell_results(
        cell_path=cdir,
        model="BM25",
        model_kind="bm25",
        task=task,
        tier=tier,
        split=split,
        qrels_by_query=qrels_split,
        rows=rows,
        extra_summary={"elapsed_seconds": time.perf_counter() - started},
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", "--suite", dest="data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", "--output", dest="output_root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--split", choices=("smoke", "dev", "test"), default="test")
    parser.add_argument("--tasks", nargs="+", help="Task IDs (space or comma separated); default: all")
    parser.add_argument("--tiers", nargs="+", choices=("lite", "full"), default=["lite", "full"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    tasks = resolve_tasks(args.tasks, data_root=args.data_root)
    tiers = list(dict.fromkeys(args.tiers))
    jobs = []
    for task in tasks:
        for tier in tiers:
            cdir = cell_dir(args.output_root, "BM25", args.split, task.name, tier)
            if not args.force and is_cell_complete(cdir):
                print(f"[skip] BM25/{args.split}/{task.name}/{tier}", flush=True)
                continue
            jobs.append(
                {
                    "data_root": str(Path(args.data_root).resolve()),
                    "output_root": str(Path(args.output_root).resolve()),
                    "task_id": task.name,
                    "tier": tier,
                    "split": args.split,
                }
            )
    if not jobs:
        print("All selected BM25 cells already complete.", flush=True)
        return 0

    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as executor:
        futures = [executor.submit(_evaluate_cell, job) for job in jobs]
        for idx, future in enumerate(as_completed(futures), 1):
            summary = future.result()
            print(
                f"[{idx}/{len(jobs)}] BM25/{summary['task_id']}/{summary['tier']}: "
                f"F1@10={100 * summary['f1_at_10']:.2f}% "
                f"OracleF1={100 * summary['oracle_k_f1']:.2f}% "
                f"nDCG@10={100 * summary['ndcg_at_10']:.2f}%",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
