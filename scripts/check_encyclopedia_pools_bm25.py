#!/usr/bin/env python3
"""Evaluate newly built encyclopedia pools with the exact DCI BM25 dev protocol.

Reads ``catalog-row.json`` artifacts under an independent pool root (without
modifying any existing frozen benchmark suite), derives strict nested
Lite200 ⊂ Full1000 pools on the seed-42 ``dev`` split (10 queries/source),
runs per-query BM25 (k1=1.2, b=0.75, Unicode + CJK bigrams), compares against
the historical saturated sources, and optionally executes a temporary
``prepare_benchmark_v2`` + ``audit_benchmark_v2`` integration dry-run.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import (  # noqa: E402
    FULL_CAPACITY,
    LITE_CAPACITY,
    audit_benchmark_v2,
    load_benchmark_config,
    prepare_benchmark_v2,
    sample_global_query_splits,
    select_nested_pools,
    sha256_file,
    stable_json_sha256,
)
from dci_bench.data.document_pools import verify_document_pool_suite  # noqa: E402
from dci_bench.data.pipeline.retrieval import BM25Index  # noqa: E402
from dci_bench.scoring.retrieval import score_query  # noqa: E402


DEFAULT_POOLS_ROOT = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/encyclopedia_20261123_v1/pools"
)
DEFAULT_SAMPLING_PREVIEW = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/encyclopedia_20261123_v1/sampling-preview.json"
)
DEFAULT_BASE_SUITE = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261116_pos10_v1"
)
METRICS = ("recall_at_10", "f1_at_10", "ndcg_at_10")

HISTORICAL_BASELINES = {
    "encyclopedia_miracl_zh_dev": {
        "task_id": "encyclopedia_zh",
        "old_source": "qa_cmrc2018_zh",
        "lite": {"recall_at_10": 1.0000, "f1_at_10": 0.1818, "ndcg_at_10": 0.9631},
        "full": {"recall_at_10": 1.0000, "f1_at_10": 0.1818, "ndcg_at_10": 0.9062},
    },
    "encyclopedia_musique_ans_dev": {
        "task_id": "encyclopedia_en",
        "old_source": "gapfill_mlqa_en",
        "lite": {"recall_at_10": 1.0000, "f1_at_10": 0.1818, "ndcg_at_10": 0.8323},
        "full": {"recall_at_10": 1.0000, "f1_at_10": 0.1818, "ndcg_at_10": 0.8893},
    },
    "encyclopedia_hotpotqa_beir_test": {
        "task_id": "encyclopedia_en",
        "old_source": "gapfill_mlqa_en",
        "lite": {"recall_at_10": 1.0000, "f1_at_10": 0.1818, "ndcg_at_10": 0.8323},
        "full": {"recall_at_10": 1.0000, "f1_at_10": 0.1818, "ndcg_at_10": 0.8893},
    },
}


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve_splits_for_source(
    source_id: str,
    full_pool: Path,
    sampling_preview_path: Path | None,
) -> dict[str, list[str]]:
    meta_dir = full_pool / "metadata" / source_id
    queries = [
        json.loads(line)
        for line in (meta_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    qids = {row["_id"] for row in queries}
    if sampling_preview_path is not None and sampling_preview_path.is_file():
        preview = _load_json(sampling_preview_path)
        splits = preview.get("splits", {}).get(source_id)
        if isinstance(splits, Mapping):
            dev = list(splits.get("dev", []))
            test = list(splits.get("test", []))
            smoke = list(splits.get("smoke", []))
            if set(dev).issubset(qids) and set(test).issubset(qids):
                return {"dev": dev, "test": test, "smoke": smoke}
    return sample_global_query_splits(
        {source_id: queries},
        source_context_by_task={source_id: {"source_id": source_id, "source_family": source_id}},
        dev_size=10,
        test_size=50,
        smoke_size=1,
        seed=42,
    )[source_id]


def _score_one_query_bm25(payload: tuple[str, str, dict[str, str], dict[str, float]]) -> dict[str, Any]:
    qid, query_text, doc_texts, gold = payload
    index = BM25Index({doc_id: doc_texts[doc_id] for doc_id in sorted(doc_texts)})
    ranking = index.search(query_text, top_k=10)
    metrics = score_query(ranking["ranked_doc_ids"], gold, k=10)
    if not metrics["valid_output"]:
        raise ValueError(f"invalid BM25 ranking for {qid}")
    return {
        "query_id": qid,
        "ranked_doc_ids": ranking["ranked_doc_ids"],
        "scores": ranking["scores"],
        "positive_count": sum(1 for v in gold.values() if float(v) > 0),
        "metrics": metrics,
    }


def evaluate_source_pools(
    catalog_row_path: Path,
    *,
    sampling_preview_path: Path | None = DEFAULT_SAMPLING_PREVIEW,
    workers: int = 4,
    verify_content_hashes: bool = True,
) -> dict[str, Any]:
    row = _load_json(catalog_row_path)
    source_id = row["source"]
    pools_by_cap = {int(item["capacity"]): Path(item["path"]) for item in row["pools"]}
    full_pool = pools_by_cap[FULL_CAPACITY]
    lite_pool = pools_by_cap[LITE_CAPACITY]

    verify_document_pool_suite(full_pool, task=source_id, verify_content_hashes=False)
    verify_document_pool_suite(lite_pool, task=source_id, verify_content_hashes=False)

    splits = _resolve_splits_for_source(source_id, full_pool, sampling_preview_path)
    selected_ids = sorted(set(splits["dev"]) | set(splits["test"]))
    dev_ids = sorted(splits["dev"])

    full_meta = full_pool / "metadata" / source_id
    from dci_bench.data.document_pools import _load_json as load_pool_json

    full_candidates = load_pool_json(full_meta / "candidate_pools.json", label="candidate pools")["pools"]
    qrels = _load_json(full_meta / "qrels.json")
    queries = {
        item["_id"]: item["text"]
        for item in (
            json.loads(line)
            for line in (full_meta / "queries.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    inventory = {
        item["alias"]: item
        for item in _load_json(full_meta / "file_inventory.json").values()
    }
    files = _load_json(full_meta / "doc_id_files.json")
    corpus_dir = full_pool / "workspaces" / source_id / "corpus"

    nested_pools: dict[str, dict[str, list[str]]] = {"lite": {}, "full": {}}
    kalm_diagnostics: dict[str, dict[str, Any]] = {"lite": {}, "full": {}}
    for qid in selected_ids:
        base = full_candidates[qid]
        selection = select_nested_pools(
            base["candidate_doc_ids"],
            qrels[qid],
            scores=base.get("candidate_scores"),
            lite_capacity=LITE_CAPACITY,
            full_capacity=FULL_CAPACITY,
        )
        if selection["lite"] is None or selection["full"] is None:
            raise ValueError(f"{source_id}/{qid}: cannot form nested Lite200/Full1000 pools")
        if not set(selection["lite"]) < set(selection["full"]):
            raise ValueError(f"{source_id}/{qid}: Lite200 is not a strict subset of Full1000")
        nested_pools["lite"][qid] = list(selection["lite"])
        nested_pools["full"][qid] = list(selection["full"])
        positives = {doc_id for doc_id, score in qrels[qid].items() if float(score) > 0}
        if not 1 <= len(positives) <= 10 or not positives.issubset(selection["lite"]):
            raise ValueError(f"{source_id}/{qid}: positive count or lite containment failed")

    # Compute KaLM natural recall / injection diagnostics from source-level pools on selected_ids.
    lite_meta_candidates = load_pool_json(
        lite_pool / "metadata" / source_id / "candidate_pools.json", label="lite candidate pools"
    )["pools"]
    for tier_name, src_pools in (("lite", lite_meta_candidates), ("full", full_candidates)):
        inj_queries = 0
        total_pos = 0
        natural_hits = 0
        for qid in selected_ids:
            audit = src_pools[qid]["audit"]
            inj = int(audit["injection_count"])
            pos_count = int(audit["positive_count"])
            inj_queries += 1 if inj > 0 else 0
            total_pos += pos_count
            natural_hits += pos_count - inj
        kalm_diagnostics[tier_name] = {
            "queries": len(selected_ids),
            "total_positives": total_pos,
            "natural_recall": natural_hits / total_pos if total_pos else 0.0,
            "queries_with_injection": inj_queries,
            "injected_positives": total_pos - natural_hits,
        }

    # Materialize verified texts only for dev10 Full1000 union.
    needed_aliases = sorted({alias for qid in dev_ids for alias in nested_pools["full"][qid]})
    texts: dict[str, str] = {}
    for alias in needed_aliases:
        path = corpus_dir / files[alias]
        raw = path.read_bytes()
        if len(raw) != inventory[alias]["bytes"]:
            raise ValueError(f"{source_id}: file size mismatch for {alias}")
        if verify_content_hashes and hashlib.sha256(raw).hexdigest() != inventory[alias]["sha256"]:
            raise ValueError(f"{source_id}: file sha256 mismatch for {alias}")
        texts[alias] = raw.decode("utf-8")

    tier_results: dict[str, Any] = {}
    for tier in ("lite", "full"):
        jobs = [
            (
                qid,
                queries[qid],
                {alias: texts[alias] for alias in nested_pools[tier][qid]},
                qrels[qid],
            )
            for qid in dev_ids
        ]
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
                scored = list(executor.map(_score_one_query_bm25, jobs))
        else:
            scored = [_score_one_query_bm25(job) for job in jobs]
        agg = {
            metric: sum(item["metrics"][metric] for item in scored) / len(scored)
            for metric in METRICS
        }
        tier_results[tier] = {
            "count": len(scored),
            **agg,
            "per_query": scored,
        }

    return {
        "source_id": source_id,
        "documents": row["documents"],
        "total_eligible_queries": row.get("total_eligible_queries", row["queries"]),
        "materialized_queries": row["queries"],
        "dev_queries": len(dev_ids),
        "test_queries": len(splits["test"]),
        "kalm_diagnostics": kalm_diagnostics,
        "bm25_dev": {
            tier: {k: v for k, v in tier_results[tier].items() if k != "per_query"}
            for tier in ("lite", "full")
        },
        "historical_baseline": HISTORICAL_BASELINES.get(source_id),
        "per_query": {tier: tier_results[tier]["per_query"] for tier in ("lite", "full")},
    }


def run_benchmark_v2_dry_run(
    catalog_rows: Mapping[str, Path],
    *,
    base_suite: Path = DEFAULT_BASE_SUITE,
    config_path: Path = ROOT / "configs/benchmark_v2.json",
) -> dict[str, Any]:
    """Verify new encyclopedia catalog rows freeze cleanly with the remaining 18 tasks."""

    assessment = _load_json(base_suite / "assessment.json")
    sources: list[dict[str, Any]] = []
    for task, item in sorted(assessment.items()):
        if task in ("encyclopedia_en", "encyclopedia_zh"):
            continue
        src = copy.deepcopy(item["source"])
        shared = _load_json(base_suite / "tasks" / task / "full/shared_corpus.json")
        full = Path(shared["source_pool"])
        old_full = next(Path(p["path"]) for p in src["pools"] if p["capacity"] == 1000)
        old_parent, new_parent = old_full.parent, full.parent
        for pool in src["pools"]:
            pool["path"] = str(new_parent / Path(pool["path"]).relative_to(old_parent))
            marker = Path(pool["path"]) / "metadata" / src.get("task", src["source"]) / "_COMPLETE.json"
            pool["completion_sha256"] = sha256_file(marker)
        sources.append(src)

    config = load_benchmark_config(config_path)
    config = copy.deepcopy(config)
    for task_id, cat_path in catalog_rows.items():
        row = _load_json(cat_path)
        sources.append(row)
        config["sources"][task_id] = {
            "status": "eligible",
            "candidates": [
                {
                    "source_id": row["source"],
                    "source_family": row["source"],
                    "provenance": "native",
                    "role": "preferred_native",
                    "evidence": str(cat_path),
                }
            ],
        }

    with tempfile.TemporaryDirectory(prefix="dci-enc-v2-dryrun-") as tmp:
        tmp_path = Path(tmp)
        cfg_file = tmp_path / "config.json"
        cat_file = tmp_path / "catalog.json"
        suite_dir = tmp_path / "suite"
        cfg_file.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cat_file.write_text(json.dumps({"sources": sources}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        prepare_benchmark_v2(output_dir=suite_dir, config_path=cfg_file, catalog_path=cat_file, seed=42)
        audit = audit_benchmark_v2(suite_dir, task_ids=sorted(catalog_rows))
        return {
            "ready_for_formal": audit["ready_for_formal"],
            "ready_tasks_count": len(audit["ready_tasks"]),
            "blocked_tasks": audit["blocked_tasks"],
            "audited_tasks": audit.get("audited_tasks"),
        }


def format_markdown_report(results: Sequence[Mapping[str, Any]], *, dry_run_audit: Mapping[str, Any] | None) -> str:
    lines = [
        "# Encyclopedia Pools BM25 Dev Acceptance Report",
        "",
        f"Generated at: {datetime.now(timezone.utc).isoformat()}",
        "BM25 settings: k1=1.2, b=0.75, Unicode words + CJK chars/bigrams, per-query candidate Markdown.",
        "",
        "| Source ID | Docs | Lite Recall@10 | Lite F1@10 | Lite nDCG@10 | Full Recall@10 | Full F1@10 | Full nDCG@10 | KaLM NatRec (L/F) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results:
        b = item["bm25_dev"]
        kd = item["kalm_diagnostics"]
        nat_l = 100 * kd["lite"]["natural_recall"]
        nat_f = 100 * kd["full"]["natural_recall"]
        lines.append(
            f"| {item['source_id']} | {item['documents']:,} | "
            f"{100*b['lite']['recall_at_10']:.2f} | {100*b['lite']['f1_at_10']:.2f} | {100*b['lite']['ndcg_at_10']:.2f} | "
            f"{100*b['full']['recall_at_10']:.2f} | {100*b['full']['f1_at_10']:.2f} | {100*b['full']['ndcg_at_10']:.2f} | "
            f"{nat_l:.1f}% / {nat_f:.1f}% |"
        )
        hist = item.get("historical_baseline")
        if hist:
            lines.append(
                f"| ↳ *old {hist['task_id']}* (`{hist['old_source']}`) | — | "
                f"{100*hist['lite']['recall_at_10']:.2f} | {100*hist['lite']['f1_at_10']:.2f} | {100*hist['lite']['ndcg_at_10']:.2f} | "
                f"{100*hist['full']['recall_at_10']:.2f} | {100*hist['full']['f1_at_10']:.2f} | {100*hist['full']['ndcg_at_10']:.2f} | — |"
            )
    if dry_run_audit is not None:
        lines.extend([
            "",
            "## Benchmark v2 Integration Dry-Run",
            f"- `ready_for_formal`: `{dry_run_audit['ready_for_formal']}`",
            f"- `ready_tasks_count`: `{dry_run_audit['ready_tasks_count']}`",
            f"- `audited_tasks`: `{dry_run_audit.get('audited_tasks')}`",
        ])
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools-root", type=Path, default=DEFAULT_POOLS_ROOT)
    parser.add_argument("--sampling-preview", type=Path, default=DEFAULT_SAMPLING_PREVIEW)
    parser.add_argument("--output-dir", type=Path, help="Optional directory to write report.md and summary.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-content-hashes", action="store_true")
    parser.add_argument("--benchmark-v2-dry-run", action="store_true")
    parser.add_argument("--base-suite", type=Path, default=DEFAULT_BASE_SUITE)
    parser.add_argument("--source", "--sources", dest="sources", action="append")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    if args.sources:
        catalog_paths = [args.pools_root / name / "catalog-row.json" for name in args.sources]
    else:
        catalog_paths = sorted(args.pools_root.glob("*/catalog-row.json"))
    if not catalog_paths:
        raise FileNotFoundError(f"no catalog-row.json found under {args.pools_root}")
    for path in catalog_paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing catalog-row.json: {path}")

    results = [
        evaluate_source_pools(
            path,
            sampling_preview_path=args.sampling_preview,
            workers=args.workers,
            verify_content_hashes=not args.skip_content_hashes,
        )
        for path in catalog_paths
    ]

    dry_run_audit = None
    if args.benchmark_v2_dry_run:
        by_source = {Path(p).parent.name: p for p in catalog_paths}
        mapping: dict[str, Path] = {}
        if "encyclopedia_miracl_zh_dev" in by_source:
            mapping["encyclopedia_zh"] = by_source["encyclopedia_miracl_zh_dev"]
        if "encyclopedia_musique_ans_dev" in by_source:
            mapping["encyclopedia_en"] = by_source["encyclopedia_musique_ans_dev"]
        elif "encyclopedia_hotpotqa_beir_test" in by_source:
            mapping["encyclopedia_en"] = by_source["encyclopedia_hotpotqa_beir_test"]
        if mapping:
            dry_run_audit = run_benchmark_v2_dry_run(mapping, base_suite=args.base_suite)

    report_md = format_markdown_report(results, dry_run_audit=dry_run_audit)
    summary = {
        "schema_version": "dci-encyclopedia-bm25-acceptance-v1",
        "elapsed_seconds": time.perf_counter() - started,
        "pools_root": str(args.pools_root),
        "sources": [{k: v for k, v in item.items() if k != "per_query"} for item in results],
        "benchmark_v2_dry_run": dry_run_audit,
    }
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.output_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
