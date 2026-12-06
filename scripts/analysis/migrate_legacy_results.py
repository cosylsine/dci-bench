#!/usr/bin/env python3
"""Migrate the 7 validated legacy test result sets into the cell-by-cell layout.

Recomputes all metrics (including F1@Avg-K, Oracle-K F1 / R-Precision, Avg. K,
and k=1..10 PR curves) against the frozen qrels in ``dci_bench_v1`` and
verifies metric parity against legacy summaries before returning.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dci_bench.runner import DEFAULT_RESULTS_ROOT, cell_dir, write_cell_results
from dci_bench.tasks.document import DEFAULT_DATA_ROOT, get_task


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _migrate_predictions_rows(
    *,
    model: str,
    model_kind: str,
    rows: list[dict],
    data_root: Path,
    output_root: Path,
    split: str = "test",
) -> dict[tuple[str, str], dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["task_id"], row["tier"])].append(row)

    summaries: dict[tuple[str, str], dict] = {}
    for (task_id, tier), cell_rows in sorted(grouped.items()):
        task = get_task(task_id, data_root=data_root)
        qrels_all = task.load_qrels(tier, data_root=data_root)
        qids = task.query_ids(split, data_root=data_root)
        qrels_split = {qid: qrels_all[qid] for qid in qids}
        cdir = cell_dir(output_root, model, split, task_id, tier)
        normalized = []
        for r in cell_rows:
            normalized.append(
                {
                    "query_id": r["query_id"],
                    "ranked_doc_ids": r.get("ranked_doc_ids", []),
                    "scores": r.get("scores"),
                    "valid_output": bool(r.get("metrics", {}).get("valid_output", True)),
                    "candidate_count": r.get("candidate_count"),
                    "query_encoding": r.get("query_encoding"),
                    "query_seconds": r.get("query_seconds", r.get("elapsed_seconds")),
                }
            )
        summary = write_cell_results(
            cell_path=cdir,
            model=model,
            model_kind=model_kind,
            task=task,
            tier=tier,
            split=split,
            qrels_by_query=qrels_split,
            rows=normalized,
        )
        summaries[(task_id, tier)] = summary
    return summaries


def _migrate_llm_combined_summary(
    *,
    model: str,
    summary_path: Path,
    data_root: Path,
    output_root: Path,
    split: str = "test",
) -> dict[tuple[str, str], dict]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sample in payload["samples"]:
        grouped[(sample["task_id"], sample["tier"])].append(sample)

    summaries: dict[tuple[str, str], dict] = {}
    for (task_id, tier), samples in sorted(grouped.items()):
        task = get_task(task_id, data_root=data_root)
        qrels_all = task.load_qrels(tier, data_root=data_root)
        qids = task.query_ids(split, data_root=data_root)
        qrels_split = {qid: qrels_all[qid] for qid in qids}
        cdir = cell_dir(output_root, model, split, task_id, tier)
        samples_dst = cdir / "samples"
        samples_dst.mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []
        for s in samples:
            src_result = Path(s["result_path"])
            if not src_result.is_file():
                raise FileNotFoundError(f"Missing sample result file: {src_result}")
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
                    "query_id": s["query_id"],
                    "ranked_doc_ids": sample_data.get("ranked_doc_ids", []) if s["valid"] else [],
                    "valid_output": bool(s["valid"]),
                    "status": sample_data.get("status"),
                    "failure": s.get("failure"),
                    "usage": s.get("usage"),
                    "wall_seconds": s.get("wall_seconds"),
                    "trajectory_tokens": s.get("trajectory_tokens"),
                    "trajectory_token_method": s.get("trajectory_token_method"),
                    "execution": sample_data.get("execution"),
                    "result_path": str((dst_qdir / "result.json").resolve()),
                }
            )
        summary = write_cell_results(
            cell_path=cdir,
            model=model,
            model_kind="local_llm",
            task=task,
            tier=tier,
            split=split,
            qrels_by_query=qrels_split,
            rows=rows,
        )
        summaries[(task_id, tier)] = summary
    return summaries


def _expected_from_summary(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "f1_at_10": mean(
            data["tiers"][t]["macro"]["f1_at_10"]["estimate"] for t in ("lite", "full")
        ),
        "ndcg_at_10": mean(
            data["tiers"][t]["macro"]["ndcg_at_10"]["estimate"] for t in ("lite", "full")
        ),
        "recall_at_10": mean(
            data["tiers"][t]["macro"]["recall_at_10"]["estimate"] for t in ("lite", "full")
        ),
        "valid_rate": data["valid"] / data["completed"],
    }


def _verify_parity(
    model: str,
    migrated: dict[tuple[str, str], dict],
    expected_macro: dict[str, float],
    *,
    filter_tasks: set[str] | None = None,
) -> None:
    cells = [
        s for (t, _tier), s in migrated.items() if filter_tasks is None or t in filter_tasks
    ]
    actual_f1 = mean(s["f1_at_10"] for s in cells)
    actual_ndcg = mean(s["ndcg_at_10"] for s in cells)
    actual_recall = mean(s["recall_at_10"] for s in cells)
    actual_valid = mean(s["valid_rate"] for s in cells)
    for label, actual, expected in (
        ("f1_at_10", actual_f1, expected_macro["f1_at_10"]),
        ("ndcg_at_10", actual_ndcg, expected_macro["ndcg_at_10"]),
        ("recall_at_10", actual_recall, expected_macro["recall_at_10"]),
        ("valid_rate", actual_valid, expected_macro.get("valid_rate", actual_valid)),
    ):
        if abs(actual - expected) > 1e-6:
            raise AssertionError(
                f"Parity mismatch for {model} {label}: migrated={actual:.8f} vs expected={expected:.8f}"
            )
    print(
        f"[verified] {model:26s} cells={len(cells):2d} "
        f"F1@10={100 * actual_f1:.2f}% nDCG@10={100 * actual_ndcg:.2f}% "
        f"Recall@10={100 * actual_recall:.2f}% Valid={100 * actual_valid:.2f}%",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()

    # 1. BM25 (18 published tasks + enterprise_zh = 19 tasks)
    bm25_18 = (
        _load_jsonl(ROOT / "results/BM25/benchmark-v2-test-runs/20261129-pos10-test16-cpu8/predictions.jsonl")
        + _load_jsonl(ROOT / "results/BM25/benchmark-v2-test-runs/20261130-encyclopedia-cpu8/predictions.jsonl")
    )
    bm25_ent_zh = _load_jsonl(ROOT / "results/BM25/enterprise-zh-20261203/test/predictions.jsonl")
    bm25_tasks18 = {r["task_id"] for r in bm25_18}
    bm25_migrated = _migrate_predictions_rows(
        model="BM25",
        model_kind="bm25",
        rows=bm25_18 + bm25_ent_zh,
        data_root=data_root,
        output_root=output_root,
    )
    _verify_parity(
        "BM25 (18 tasks)",
        bm25_migrated,
        _expected_from_summary(ROOT / "results/analysis/test18-round3-20261130/bm25_18task_combined_summary.json"),
        filter_tasks=bm25_tasks18,
    )

    # 2. Neural baselines (18 tasks each)
    for model_name, kind in (
        ("Qwen3-Embedding-8B", "embedding"),
        ("KaLM-Reranker-V1-Large-R2", "reranker"),
    ):
        base = ROOT / "results/neural-baselines/test18-20261201-v1" / model_name
        rows = _load_jsonl(base / "predictions.jsonl")
        old_summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))["overall"]
        migrated = _migrate_predictions_rows(
            model=model_name,
            model_kind=kind,
            rows=rows,
            data_root=data_root,
            output_root=output_root,
        )
        _verify_parity(model_name, migrated, old_summary)

    # 3. Four local LLMs (18 tasks each)
    llm_sources = [
        ("gemma-4-31B-it", ROOT / "results/analysis/test18-round3-20261130/gemma4_18task_combined_summary.json"),
        ("Qwen3.8-27B", ROOT / "results/analysis/test18-round3-20261130/qwen38_18task_combined_summary.json"),
        ("Qwen3.6-35B-A3B", ROOT / "results/analysis/test18-round3-20261130/qwen36_18task_combined_summary.json"),
        ("gemma-4-E4B-it", ROOT / "results/gemma-4-E4B-it/test18-official-20261201/test/summary.json"),
    ]
    for model_name, path in llm_sources:
        migrated = _migrate_llm_combined_summary(
            model=model_name,
            summary_path=path,
            data_root=data_root,
            output_root=output_root,
        )
        _verify_parity(model_name, migrated, _expected_from_summary(path))

    print("All 7 legacy models migrated and verified successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
