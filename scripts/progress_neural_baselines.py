"""Read sealed neural baseline results into the existing progress-report schema.

The historical comparison and all evaluation artifacts remain read-only. Confidence
intervals use the same task-equal, query-group bootstrap as the November report.
"""
from __future__ import annotations

import copy
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from analyze_test18_round3 import (
    EXTENDED_METRICS,
    METRICS,
    collapse_tiers,
    compute_task_equal_diagnostics,
    paired_interval,
    precision_at_k,
    score_query,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = ROOT / "results/neural-baselines/test18-20261201-v1"
EMBEDDING = "Qwen3-Embedding-8B"
RERANKER = "KaLM-Reranker-V1-Large-R2"
NEW_PAIRS = [
    (RERANKER, EMBEDDING),
    (RERANKER, "Qwen3.8-27B"),
    (RERANKER, "BM25"),
    (EMBEDDING, "BM25"),
]


def add_neural_baselines(historical: dict[str, Any]) -> dict[str, Any]:
    data = copy.deepcopy(historical)
    tasks = data["tasks_18"]
    suite = Path(data["suite"])
    manifest = json.loads((suite / "manifest.json").read_text())
    analysis_dir = ROOT / "results/analysis/test18-round3-20261130"
    reference_samples = {
        name: json.loads((analysis_dir / filename).read_text())["samples"]
        for name, filename in [
            ("BM25", "bm25_18task_combined_summary.json"),
            ("Qwen3.8-27B", "qwen38_18task_combined_summary.json"),
        ]
    }
    key = lambda row: (row["task_id"], row["tier"], row["query_id"])
    reference_groups = {key(row): row["group_id"] for row in reference_samples["BM25"]}
    evidence = {}
    ceilings = []

    for name in (EMBEDDING, RERANKER):
        run = BASELINE_ROOT / name
        seal = json.loads((run / "_COMPLETE").read_text())
        for relative, digest in seal["artifacts_sha256"].items():
            if hashlib.sha256((run / relative).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Baseline artifact hash mismatch: {name}/{relative}")
        launch = json.loads((run / "launch.json").read_text())
        summary = json.loads((run / "summary.json").read_text())
        plan = launch["plan"]
        if (plan["suite"] != str(suite) or plan["split"] != data["split"]
                or set(plan["selected_tasks"]) != set(tasks)
                or summary["execution_count"] != 1800 or summary["valid_rankings"] != 1800):
            raise ValueError(f"Baseline scope differs from the report: {name}")
        rows = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
        if len(rows) != 1800 or {key(row) for row in rows} != set(reference_groups):
            raise ValueError(f"Unpaired baseline queries: {name}")
        metadata = {}
        for job in plan["jobs"]:
            directory = Path(job["pool"]) / "metadata" / job["task_id"]
            qrels_path = directory / "qrels.json"
            if hashlib.sha256(qrels_path.read_bytes()).hexdigest() != job["metadata_sha256"]["qrels.json"]:
                raise ValueError(f"Frozen qrels changed: {qrels_path}")
            metadata[(job["task_id"], job["tier"])] = (
                json.loads(qrels_path.read_text()),
                json.loads((directory / "candidate_pools.json").read_text())["pools"],
            )
        details, samples = [], []
        for row in rows:
            task, tier, query = key(row)
            gold_by_query, pools = metadata[(task, tier)]
            gold = gold_by_query[query]
            ranked = row["ranked_doc_ids"]
            pool = pools[query]["candidate_doc_ids"]
            if (len(ranked) != 10 or len(set(ranked)) != 10 or not set(ranked) <= set(pool)
                    or row["scored_candidate_count"] != len(pool)):
                raise ValueError(f"Incomplete full-pool ranking: {name}/{key(row)}")
            metrics = score_query(ranked, gold)
            if not metrics["valid_output"] or any(
                abs(metrics[metric] - row["metrics"][metric]) > 1e-12 for metric in METRICS
            ):
                raise ValueError(f"Score recomputation differs: {name}/{key(row)}")
            group = manifest["tasks"][task]["query_groups"][query]
            if group != reference_groups[key(row)]:
                raise ValueError(f"Bootstrap group differs: {key(row)}")
            metrics["precision_at_10"] = precision_at_k(ranked, gold, 10)
            samples.append(dict(task_id=task, tier=tier, query_id=query, group_id=group,
                                valid=True, metrics=metrics))
            details.append(dict(task_id=task, tier=tier, query_id=query, n_pred=10,
                                valid=True, **metrics))
            if name == EMBEDDING:
                positives = sum(gain > 0 for gain in gold.values())
                ceilings.append(2 * positives / (10 + positives))
        reference_samples[name] = samples
        system = {}
        for tier in ("lite", "full", "overall"):
            selected = collapse_tiers(samples) if tier == "overall" else [r for r in samples if r["tier"] == tier]
            intervals = {m: paired_interval(selected, None, metric=m, replicates=2000, seed=42) for m in METRICS}
            if tier == "overall":
                system[tier] = {
                    "valid": 1800, "samples": 1800, "valid_rate": 1.0,
                    **{m: (system["lite"]["macro_extended"][m] + system["full"]["macro_extended"][m]) / 2 for m in EXTENDED_METRICS},
                    "mean_pred_valid_macro": 10.0, "mean_pred_valid_pooled": 10.0,
                    "full_recall_pct": statistics.mean(system[t]["full_recall_pct"] for t in ("lite", "full")),
                    "zero_recall_pct": statistics.mean(system[t]["zero_recall_pct"] for t in ("lite", "full")),
                    "macro": intervals,
                    "full_minus_lite": {m: system["full"]["macro_extended"][m] - system["lite"]["macro_extended"][m] for m in METRICS},
                }
            else:
                diag = compute_task_equal_diagnostics(details, tasks, tier)
                system[tier] = {
                    "valid": 900, "samples": 900, "valid_rate": 1.0, "macro": intervals,
                    "macro_extended": diag["macro_all"], "valid_only_macro": diag["macro_valid_only"],
                    **{field: diag[field] for field in ("mean_pred_valid_macro", "mean_pred_valid_pooled", "full_recall_pct", "zero_recall_pct")},
                }
            stored = summary["overall"] if tier == "overall" else summary["tiers"][tier]
            if any(abs(intervals[m]["estimate"] - stored[m]) > 1e-12 for m in METRICS):
                raise ValueError(f"Summary macro differs: {name}/{tier}")
        data["macro_by_system"][name] = system
        for task in tasks:
            cells = {}
            for tier in ("lite", "full", "mean"):
                selected = [r for r in details if r["task_id"] == task and (tier == "mean" or r["tier"] == tier)]
                cells[tier] = {
                    "samples": len(selected), "valid": len(selected), "valid_rate": 1.0,
                    "mean_pred_valid": 10.0,
                    **{m: statistics.mean(r[m] for r in selected) for m in METRICS},
                }
            data["per_task"][task]["systems"][name] = cells
        for lang in ("en", "zh"):
            lang_tasks = [task for task in tasks if task.endswith(f"_{lang}")]
            data["languages"][lang][name] = {}
            for tier in ("lite", "full", "overall"):
                selected = [r for r in details if r["task_id"] in lang_tasks and (tier == "overall" or r["tier"] == tier)]
                data["languages"][lang][name][tier] = {
                    "valid_rate": 1.0, "mean_pred_valid": 10.0,
                    **{m: statistics.mean(r[m] for r in selected) for m in METRICS},
                }
        latencies = sorted(row["query_seconds"] for row in rows)
        data["efficiency"][name] = dict.fromkeys(data["efficiency"]["BM25"])
        data["efficiency"][name].update(
            valid_count=1800, total_count=1800, mean_pred_valid=10.0, median_pred_valid=10.0,
            pred_eq_1_pct=0.0, pred_le_3_pct=0.0, pred_eq_10_pct=1.0,
            p50_wall_seconds_valid=statistics.median(latencies),
            p95_wall_seconds_valid=latencies[min(len(latencies) - 1, int(.95 * len(latencies)))],
            elapsed_seconds_total=summary["elapsed_seconds_this_invocation"], failure_kinds={},
        )
        audits = [json.loads(path.read_text()) for path in (run / "index-audits").glob("*.json")]
        evidence[name] = {
            "run": str(run.relative_to(ROOT)), "selection_sha256": summary["selection_sha256"],
            "launch_sha256": hashlib.sha256((run / "launch.json").read_bytes()).hexdigest(),
            "seal_sha256": hashlib.sha256((run / "_COMPLETE").read_bytes()).hexdigest(),
            "verified_artifact_hashes": len(seal["artifacts_sha256"]),
            "scores_recomputed": len(rows), "query_groups_matched": True,
            "index_jobs": len(audits), "documents_encoded": sum(a["documents"] for a in audits),
            "truncated_documents": sum(a["truncated_documents"] for a in audits),
            "remaining_cache_files": sum(p.is_file() for p in (run / "cache").rglob("*")),
            "model_config": launch["identity"]["model"]["config"],
        }
        print(f"Verified and summarized {name}: 1800 rankings", flush=True)

    for left, right in NEW_PAIRS:
        comparison = {}
        for tier in ("overall", "lite", "full"):
            a = collapse_tiers(reference_samples[left]) if tier == "overall" else [r for r in reference_samples[left] if r["tier"] == tier]
            b = collapse_tiers(reference_samples[right]) if tier == "overall" else [r for r in reference_samples[right] if r["tier"] == tier]
            comparison[tier] = {m: paired_interval(a, b, metric=m, replicates=2000, seed=42) for m in METRICS}
        data["paired_differences"][f"{left}__vs__{right}"] = comparison
    data["neural_baselines"] = evidence
    data["fixed_top10_f1_ceiling"] = statistics.mean(ceilings)
    return data
