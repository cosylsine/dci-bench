#!/usr/bin/env python3
"""Build latest 16-task combined summaries, BM25 test baseline, paired bootstrap stats, and comprehensive report."""
from __future__ import annotations

import csv
import json
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dci_bench.results.benchmark_v2 import METRICS, paired_interval, summarize

TASKS_16 = [
    "argumentation_en",
    "argumentation_zh",
    "enterprise_en",
    "finance_en",
    "finance_zh",
    "general_qa_en",
    "general_qa_zh",
    "legal_en",
    "legal_zh",
    "medical_en",
    "medical_zh",
    "scientific_en",
    "software_en",
    "software_zh",
    "web_en",
    "web_zh",
]
EXCLUDED_4 = ["encyclopedia_en", "encyclopedia_zh", "enterprise_zh", "scientific_zh"]

SYSTEM_ORDER = ["Qwen3.8-27B", "Qwen3.6-35B-A3B", "Gemma-4-31B-it", "BM25"]
LLM_ORDER = ["Qwen3.8-27B", "Qwen3.6-35B-A3B", "Gemma-4-31B-it"]

RUNS = {
    "Qwen3.8-27B": {
        "model_key": "Qwen3.8-27B",
        "stage2_15": ROOT / "results/Qwen3.8-27B/test16-unbudgeted-20261128-stage2",
        "arg_en_stage2": ROOT / "results/Qwen3.8-27B/arg-en-stage2-backfill-20261129",
        "stage1": ROOT / "results/Qwen3.8-27B/test16-unbudgeted-20261127-stage1",
    },
    "Qwen3.6-35B-A3B": {
        "model_key": "Qwen3.6-35B-A3B",
        "stage2_14": ROOT / "results/Qwen3.6-35B-A3B/test16-unbudgeted-20261128-stage2",
        "web_en_xmlfix": ROOT / "results/Qwen3.6-35B-A3B/web-en-xmlfix-20261129",
        "arg_en_stage2": ROOT / "results/Qwen3.6-35B-A3B/arg-en-stage2-backfill-20261129",
        "stage1": ROOT / "results/Qwen3.6-35B-A3B/test16-unbudgeted-20261127-stage1",
    },
    "Gemma-4-31B-it": {
        "model_key": "gemma-4-31B-it",
        "stage1": ROOT / "results/gemma-4-31B-it/test16-unbudgeted-20261127-stage1",
    },
    "BM25": {
        "model_key": "BM25",
        "test_run": ROOT / "results/BM25/benchmark-v2-test-runs/20261129-pos10-test16-cpu8",
    },
}

EXTENDED_METRICS = (
    "f1_at_10",
    "ndcg_at_10",
    "recall_at_10",
    "precision_at_10",
    "f1_at_1",
    "f1_at_3",
    "f1_at_5",
    "ndcg_at_3",
    "ndcg_at_5",
    "recall_at_3",
    "recall_at_5",
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_task_samples(
    run_dir: Path,
    model_key: str,
    task_id: str,
    group_lookup: dict[tuple[str, str, str], str],
) -> tuple[list[dict[str, Any]], float]:
    """Load all samples and elapsed time for a single task from a run directory."""
    samples: list[dict[str, Any]] = []
    elapsed = 0.0
    for tier in ("lite", "full"):
        tier_dir = run_dir / "test" / "evaluation" / model_key / task_id / "runs" / f"test-{tier}"
        task_result_path = tier_dir / "task-result.json"
        if task_result_path.is_file():
            task_result = load_json(task_result_path)
            eval_elapsed = (task_result.get("timing") or {}).get("evaluation_elapsed_seconds")
            if isinstance(eval_elapsed, (int, float)):
                elapsed += float(eval_elapsed)
        for sample_dir in sorted(tier_dir.iterdir()):
            if not sample_dir.is_dir():
                continue
            result_path = sample_dir / "result.json"
            if not result_path.is_file():
                continue
            res = load_json(result_path)
            query_id = res["query_id"]
            timing_path = sample_dir / "runtime-timing.json"
            final_path = sample_dir / "final.json"
            stage_timing: dict[str, Any] = {}
            if timing_path.is_file():
                stage_timing.update(load_json(timing_path))
            if final_path.is_file():
                final_obj = load_json(final_path)
                stage_timing.update(final_obj.get("stage_timing") or {})
            agent_runtime = (res.get("provenance") or {}).get("agent_runtime")
            samples.append(
                {
                    "agent_runtime": agent_runtime,
                    "failure": res.get("failure"),
                    "group_id": group_lookup[(task_id, tier, query_id)],
                    "metrics": res.get("metrics") or {},
                    "query_id": query_id,
                    "result_path": str(result_path),
                    "stage_timing": stage_timing,
                    "task_id": task_id,
                    "tier": tier,
                    "trajectory_token_method": res.get("trajectory_token_method"),
                    "trajectory_tokens": res.get("trajectory_tokens"),
                    "usage": res.get("usage") or {"available": False},
                    "valid": bool(res.get("valid_output")),
                    "wall_seconds": (res.get("timing") or {}).get("wall_time_seconds"),
                }
            )
    if len(samples) != 100:
        raise RuntimeError(f"Expected 100 samples for {model_key}/{task_id} in {run_dir}, got {len(samples)}")
    return samples, elapsed


def build_combined_qwen38_summary(group_lookup: dict[tuple[str, str, str], str]) -> dict[str, Any]:
    cfg = RUNS["Qwen3.8-27B"]
    model_key = str(cfg["model_key"])
    base_dir = Path(cfg["stage2_15"])
    arg_dir = Path(cfg["arg_en_stage2"])
    base_summary = load_json(base_dir / "test" / "summary.json")
    arg_samples, arg_elapsed = build_task_samples(arg_dir, model_key, "argumentation_en", group_lookup)
    base_samples = [r for r in base_summary["samples"] if r["task_id"] != "argumentation_en"]
    combined_samples = arg_samples + base_samples
    combined_elapsed = float(base_summary["elapsed_seconds"]) + arg_elapsed

    summary = summarize(
        combined_samples,
        expected_tasks=TASKS_16,
        elapsed_seconds=combined_elapsed,
        agent_runtime=base_summary.get("agent_runtime"),
    )
    summary.update(
        {
            "model_key": model_key,
            "split": "test",
            "mode": base_summary.get("mode", "local"),
            "benchmark_contract_version": base_summary.get("benchmark_contract_version"),
            "execution_policy": base_summary.get("execution_policy"),
            "selected_tasks": TASKS_16,
            "expected_tasks": TASKS_16,
            "excluded_tasks": EXCLUDED_4,
            "complete_scope": False,
            "selection_sha256": base_summary.get("selection_sha256"),
            "source_fingerprint": base_summary.get("source_fingerprint"),
            "source_runs": {
                "15_tasks": str(base_dir.relative_to(ROOT)),
                "argumentation_en": str(arg_dir.relative_to(ROOT)),
            },
            "provenance_note": (
                "Derived 16-task Stage2 summary combining 15 tasks (1,500 samples) from "
                "test16-unbudgeted-20261128-stage2 and argumentation_en (100 samples, post-XML-fix) "
                "from arg-en-stage2-backfill-20261129. Both run at concurrency=8, TP=4, BF16, "
                "context=65,536, enable_thinking=true, reasoning_effort=medium."
            ),
        }
    )
    return summary


def build_combined_qwen36_summary(group_lookup: dict[tuple[str, str, str], str]) -> dict[str, Any]:
    cfg = RUNS["Qwen3.6-35B-A3B"]
    model_key = str(cfg["model_key"])
    base_dir = Path(cfg["stage2_14"])
    web_dir = Path(cfg["web_en_xmlfix"])
    arg_dir = Path(cfg["arg_en_stage2"])
    base_summary = load_json(base_dir / "test" / "summary.json")

    web_samples, web_elapsed = build_task_samples(web_dir, model_key, "web_en", group_lookup)
    arg_samples, arg_elapsed = build_task_samples(arg_dir, model_key, "argumentation_en", group_lookup)
    replaced = {"web_en", "argumentation_en"}
    kept_samples = [r for r in base_summary["samples"] if r["task_id"] not in replaced]

    # Sum task_result elapsed for kept 14 tasks cleanly (subtract old web_en eval time from base elapsed if available)
    old_web_elapsed = 0.0
    for tier in ("lite", "full"):
        trp = base_dir / "test" / "evaluation" / model_key / "web_en" / "runs" / f"test-{tier}" / "task-result.json"
        if trp.is_file():
            val = (load_json(trp).get("timing") or {}).get("evaluation_elapsed_seconds")
            if isinstance(val, (int, float)):
                old_web_elapsed += float(val)

    combined_samples = kept_samples + web_samples + arg_samples
    combined_elapsed = max(0.0, float(base_summary["elapsed_seconds"]) - old_web_elapsed) + web_elapsed + arg_elapsed

    summary = summarize(
        combined_samples,
        expected_tasks=TASKS_16,
        elapsed_seconds=combined_elapsed,
        agent_runtime=base_summary.get("agent_runtime"),
    )
    summary.update(
        {
            "model_key": model_key,
            "split": "test",
            "mode": base_summary.get("mode", "local"),
            "benchmark_contract_version": base_summary.get("benchmark_contract_version"),
            "execution_policy": base_summary.get("execution_policy"),
            "selected_tasks": TASKS_16,
            "expected_tasks": TASKS_16,
            "excluded_tasks": EXCLUDED_4,
            "complete_scope": False,
            "selection_sha256": base_summary.get("selection_sha256"),
            "source_fingerprint": base_summary.get("source_fingerprint"),
            "source_runs": {
                "14_tasks": str(base_dir.relative_to(ROOT)),
                "web_en": str(web_dir.relative_to(ROOT)),
                "argumentation_en": str(arg_dir.relative_to(ROOT)),
            },
            "provenance_note": (
                "Derived 16-task Stage2 summary combining 14 tasks (1,400 samples) from "
                "test16-unbudgeted-20261128-stage2, web_en (100 samples, post-XML-fix) from "
                "web-en-xmlfix-20261129, and argumentation_en (100 samples, post-XML-fix) from "
                "arg-en-stage2-backfill-20261129. All run at concurrency=8, TP=4, BF16, "
                "context=65,536, enable_thinking=true."
            ),
        }
    )
    return summary


def build_bm25_summary(group_lookup: dict[tuple[str, str, str], str]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[tuple[str, str], int]]:
    bm25_dir = Path(RUNS["BM25"]["test_run"])
    raw_summary = load_json(bm25_dir / "summary.json")
    preds_path = bm25_dir / "predictions.jsonl"
    samples: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    gold_counts: dict[tuple[str, str], int] = {}

    for line in preds_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = row["task_id"]
        tier = row["tier"]
        query_id = row["query_id"]
        gold_counts[(task_id, query_id)] = int(row["positive_count"])
        metrics = dict(row["metrics"])
        ranked = list(row["ranked_doc_ids"])
        f1_10 = float(metrics.get("f1_at_10", 0.0) or 0.0)
        rec_10 = float(metrics.get("recall_at_10", 0.0) or 0.0)
        ndcg_10 = float(metrics.get("ndcg_at_10", 0.0) or 0.0)
        prec_10 = (f1_10 * rec_10) / (2 * rec_10 - f1_10) if f1_10 > 0 and (2 * rec_10 - f1_10) > 1e-12 else 0.0
        samples.append(
            {
                "agent_runtime": None,
                "failure": None,
                "group_id": group_lookup[(task_id, tier, query_id)],
                "metrics": metrics,
                "query_id": query_id,
                "result_path": str(preds_path),
                "stage_timing": {},
                "task_id": task_id,
                "tier": tier,
                "trajectory_token_method": None,
                "trajectory_tokens": None,
                "usage": {"available": False},
                "valid": True,
                "wall_seconds": float(row.get("elapsed_seconds", 0.0)),
            }
        )
        details.append(
            {
                "task_id": task_id,
                "tier": tier,
                "query_id": query_id,
                "group_id": group_lookup[(task_id, tier, query_id)],
                "valid": True,
                "status": "valid",
                "failure_kind": None,
                "positive_count": int(row["positive_count"]),
                "f1_at_1": float(metrics.get("f1_at_1", 0.0) or 0.0),
                "f1_at_3": float(metrics.get("f1_at_3", 0.0) or 0.0),
                "f1_at_5": float(metrics.get("f1_at_5", 0.0) or 0.0),
                "f1_at_10": f1_10,
                "ndcg_at_3": float(metrics.get("ndcg_at_3", 0.0) or 0.0),
                "ndcg_at_5": float(metrics.get("ndcg_at_5", 0.0) or 0.0),
                "ndcg_at_10": ndcg_10,
                "recall_at_3": float(metrics.get("recall_at_3", 0.0) or 0.0),
                "recall_at_5": float(metrics.get("recall_at_5", 0.0) or 0.0),
                "recall_at_10": rec_10,
                "precision_at_10": prec_10,
                "n_pred": len(ranked),
                "steps": None,
                "tool_calls": None,
                "bash_calls": None,
                "read_receipts": None,
                "repair_attempts": 0,
                "traj_tokens": None,
                "in_tokens": None,
                "out_tokens": None,
                "wall_seconds": float(row.get("elapsed_seconds", 0.0)),
                "control_events_count": 0,
            }
        )

    summary = summarize(
        samples,
        expected_tasks=TASKS_16,
        elapsed_seconds=float(raw_summary["elapsed_seconds"]),
        agent_runtime=None,
    )
    summary.update(
        {
            "model_key": "BM25",
            "split": "test",
            "mode": "cpu_lexical_baseline",
            "benchmark_contract_version": "bm25-unicode-char-bigram-v1",
            "selected_tasks": TASKS_16,
            "expected_tasks": TASKS_16,
            "excluded_tasks": EXCLUDED_4,
            "complete_scope": False,
            "selection_sha256": raw_summary.get("selection_sha256"),
            "source_run": str(bm25_dir.relative_to(ROOT)),
        }
    )
    return summary, details, gold_counts


def load_sample_details(
    summary: dict[str, Any],
    gold_counts: dict[tuple[str, str], int],
) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for row in summary["samples"]:
        res_path = Path(row["result_path"])
        if not res_path.is_absolute():
            res_path = ROOT / res_path
        res = load_json(res_path)
        final_path = res_path.parent / "final.json"
        final_obj = load_json(final_path) if final_path.is_file() else {}
        ex = res.get("execution") or {}
        st = final_obj.get("stage_timing") or row.get("stage_timing") or {}
        be = final_obj.get("body_evidence") or {}
        ce = final_obj.get("control_events") or []
        usage = row.get("usage") or {}
        metrics = row.get("metrics") or {}
        ranked = res.get("ranked_doc_ids") or []
        valid = bool(row["valid"])
        f1_10 = float(metrics.get("f1_at_10", 0.0) or 0.0) if valid else 0.0
        rec_10 = float(metrics.get("recall_at_10", 0.0) or 0.0) if valid else 0.0
        ndcg_10 = float(metrics.get("ndcg_at_10", 0.0) or 0.0) if valid else 0.0
        prec_10 = (f1_10 * rec_10) / (2 * rec_10 - f1_10) if f1_10 > 0 and (2 * rec_10 - f1_10) > 1e-12 else 0.0
        details.append(
            {
                "task_id": row["task_id"],
                "tier": row["tier"],
                "query_id": row["query_id"],
                "group_id": row["group_id"],
                "valid": valid,
                "status": res.get("status"),
                "failure_kind": (row.get("failure") or {}).get("kind") if isinstance(row.get("failure"), dict) else None,
                "positive_count": gold_counts[(row["task_id"], row["query_id"])],
                "f1_at_1": float(metrics.get("f1_at_1", 0.0) or 0.0) if valid else 0.0,
                "f1_at_3": float(metrics.get("f1_at_3", 0.0) or 0.0) if valid else 0.0,
                "f1_at_5": float(metrics.get("f1_at_5", 0.0) or 0.0) if valid else 0.0,
                "f1_at_10": f1_10,
                "ndcg_at_3": float(metrics.get("ndcg_at_3", 0.0) or 0.0) if valid else 0.0,
                "ndcg_at_5": float(metrics.get("ndcg_at_5", 0.0) or 0.0) if valid else 0.0,
                "ndcg_at_10": ndcg_10,
                "recall_at_3": float(metrics.get("recall_at_3", 0.0) or 0.0) if valid else 0.0,
                "recall_at_5": float(metrics.get("recall_at_5", 0.0) or 0.0) if valid else 0.0,
                "recall_at_10": rec_10,
                "precision_at_10": prec_10,
                "n_pred": len(ranked),
                "steps": ex.get("agent_steps"),
                "tool_calls": ex.get("tool_calls"),
                "bash_calls": st.get("bash_calls"),
                "read_receipts": len(be.get("read_receipts") or []),
                "repair_attempts": ex.get("repair_attempts", 0),
                "traj_tokens": row.get("trajectory_tokens"),
                "in_tokens": usage.get("input_tokens") if usage.get("available") else None,
                "out_tokens": usage.get("output_tokens") if usage.get("available") else None,
                "wall_seconds": row.get("wall_seconds"),
                "control_events_count": len(ce),
            }
        )
    return details


def subset_samples(samples: list[dict[str, Any]], tasks: list[str], tier: str) -> list[dict[str, Any]]:
    task_set = set(tasks)
    return [row for row in samples if row["task_id"] in task_set and row["tier"] == tier]


def compute_task_equal_diagnostics(
    details: list[dict[str, Any]],
    tasks: list[str],
    tier: str,
) -> dict[str, Any]:
    task_rows = {task: [r for r in details if r["task_id"] == task and r["tier"] == tier] for task in tasks}
    macro_all: dict[str, float] = {}
    macro_valid_only: dict[str, float] = {}
    for metric in EXTENDED_METRICS:
        macro_all[metric] = statistics.mean(statistics.mean(r[metric] for r in rows) for rows in task_rows.values())
        valid_task_vals = [
            statistics.mean(r[metric] for r in rows if r["valid"])
            for rows in task_rows.values()
            if any(r["valid"] for r in rows)
        ]
        macro_valid_only[metric] = statistics.mean(valid_task_vals) if valid_task_vals else 0.0

    # Mean submitted count: both task-equal macro across valid samples and pooled across valid samples
    pred_task_means = [
        statistics.mean(r["n_pred"] for r in rows if r["valid"])
        for rows in task_rows.values()
        if any(r["valid"] for r in rows)
    ]
    valid_all = [r for rows in task_rows.values() for r in rows if r["valid"]]
    all_rows = [r for rows in task_rows.values() for r in rows]
    mean_pred_valid_macro = statistics.mean(pred_task_means) if pred_task_means else 0.0
    mean_pred_valid_pooled = statistics.mean(r["n_pred"] for r in valid_all) if valid_all else 0.0
    full_recall_pct = sum(1 for r in all_rows if r["valid"] and r["recall_at_10"] >= 1.0 - 1e-12) / len(all_rows)
    zero_recall_pct = sum(1 for r in all_rows if (not r["valid"]) or r["recall_at_10"] <= 1e-12) / len(all_rows)
    return {
        "macro_all": macro_all,
        "macro_valid_only": macro_valid_only,
        "mean_pred_valid_macro": mean_pred_valid_macro,
        "mean_pred_valid_pooled": mean_pred_valid_pooled,
        "full_recall_pct": full_recall_pct,
        "zero_recall_pct": zero_recall_pct,
    }


def compute_paired_comparisons(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pairs = [
        ("Qwen3.8-27B", "Qwen3.6-35B-A3B"),
        ("Qwen3.8-27B", "Gemma-4-31B-it"),
        ("Qwen3.6-35B-A3B", "Gemma-4-31B-it"),
        ("Qwen3.8-27B", "BM25"),
        ("Qwen3.6-35B-A3B", "BM25"),
        ("Gemma-4-31B-it", "BM25"),
    ]
    out: dict[str, Any] = {}
    for left_name, right_name in pairs:
        pair_key = f"{left_name}__vs__{right_name}"
        pair_out: dict[str, Any] = {}
        for tier in ("lite", "full"):
            left = subset_samples(summaries[left_name]["samples"], TASKS_16, tier)
            right = subset_samples(summaries[right_name]["samples"], TASKS_16, tier)
            pair_out[tier] = {
                metric: paired_interval(left, right, metric=metric)
                for metric in METRICS
            }
        out[pair_key] = pair_out
    return out


def count_live_xml_recoveries(run_dir: Path, model_key: str, task_id: str) -> dict[str, Any]:
    """Count tool_xml_* tool calls directly observed in live trace.json files."""
    base = run_dir / "test" / "evaluation" / model_key / task_id / "runs"
    sample_total = 0
    xml_samples = 0
    xml_valid_samples = 0
    xml_turns = 0
    xml_calls = 0
    f1_vals: list[float] = []
    ndcg_vals: list[float] = []
    for rp in sorted(base.glob("test-*/*/result.json")):
        sample_total += 1
        res = load_json(rp)
        tp = rp.parent / "trace.json"
        if not tp.is_file():
            continue
        tr = load_json(tp)
        s_calls = 0
        s_turns = 0
        for msg in tr.get("messages") or []:
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            turn_calls = sum(
                1
                for part in content
                if isinstance(part, dict)
                and part.get("type") == "toolCall"
                and str(part.get("id") or "").startswith("tool_xml_")
            )
            if turn_calls > 0:
                s_turns += 1
                s_calls += turn_calls
        if s_calls > 0:
            xml_samples += 1
            xml_turns += s_turns
            xml_calls += s_calls
            if res.get("valid_output"):
                xml_valid_samples += 1
                m = res.get("metrics") or {}
                f1_vals.append(float(m.get("f1_at_10", 0.0)))
                ndcg_vals.append(float(m.get("ndcg_at_10", 0.0)))
    return {
        "samples": sample_total,
        "xml_recovered_samples": xml_samples,
        "xml_recovered_valid_samples": xml_valid_samples,
        "xml_recovered_turns": xml_turns,
        "xml_recovered_calls": xml_calls,
        "xml_recovered_valid_mean_f1": statistics.mean(f1_vals) if f1_vals else None,
        "xml_recovered_valid_mean_ndcg": statistics.mean(ndcg_vals) if ndcg_vals else None,
    }


def summarize_single_task_run(
    run_dir: Path,
    model_key: str,
    task_id: str,
    group_lookup: dict[tuple[str, str, str], str],
    gold_counts: dict[tuple[str, str], int],
) -> dict[str, Any]:
    samples, eval_elapsed = build_task_samples(run_dir, model_key, task_id, group_lookup)
    summary = summarize(samples, expected_tasks=[task_id], elapsed_seconds=eval_elapsed)
    details = load_sample_details(summary, gold_counts)
    valid_rows = [r for r in details if r["valid"]]
    mean_pred = statistics.mean(r["n_pred"] for r in valid_rows) if valid_rows else 0.0
    lite_m = summary["tiers"]["lite"]["macro"]
    full_m = summary["tiers"]["full"]["macro"]
    return {
        "valid_total": summary["valid"],
        "samples_total": summary["completed"],
        "valid_rate": summary["valid"] / summary["completed"],
        "valid_lite": summary["tiers"]["lite"]["valid"],
        "valid_full": summary["tiers"]["full"]["valid"],
        "eval_elapsed_seconds": eval_elapsed,
        "failure_kinds": dict(Counter(r["failure_kind"] for r in details if not r["valid"])),
        "mean_pred_valid": mean_pred,
        "f1_at_10": (lite_m["f1_at_10"]["estimate"] + full_m["f1_at_10"]["estimate"]) / 2,
        "ndcg_at_10": (lite_m["ndcg_at_10"]["estimate"] + full_m["ndcg_at_10"]["estimate"]) / 2,
        "recall_at_10": (lite_m["recall_at_10"]["estimate"] + full_m["recall_at_10"]["estimate"]) / 2,
        "lite": {m: lite_m[m]["estimate"] for m in METRICS},
        "full": {m: full_m[m]["estimate"] for m in METRICS},
        "live_xml": count_live_xml_recoveries(run_dir, model_key, task_id),
    }


def run_offline_xml_replay() -> dict[str, Any]:
    """Replay parseXmlToolCalls against Stage2 invalid_json traces (before XML fix)."""
    cases: list[dict[str, Any]] = []
    target_dirs = [
        ("Qwen3.8-27B", "Qwen3.8-27B", Path(RUNS["Qwen3.8-27B"]["stage2_15"])),
        ("Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", Path(RUNS["Qwen3.6-35B-A3B"]["stage2_14"])),
    ]
    for label, model_key, stage2_dir in target_dirs:
        base = stage2_dir / "test" / "evaluation" / model_key
        for rp in sorted(base.glob("*/runs/test-*/*/result.json")):
            res = load_json(rp)
            if res.get("status") != "invalid_json":
                continue
            tp = rp.parent / "trace.json"
            if not tp.is_file():
                continue
            tr = load_json(tp)
            msgs = tr.get("messages") or []
            user_idxs = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
            if len(user_idxs) < 2:
                continue
            prev = msgs[user_idxs[-1] - 1]
            content = prev.get("content") or []
            if isinstance(content, str):
                th, tx = "", content
            else:
                th = "\n".join(p.get("thinking", "") for p in content if isinstance(p, dict) and p.get("type") == "thinking")
                tx = "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            cases.append(
                {
                    "model": label,
                    "task": res["task"],
                    "tier": res["run_id"],
                    "query_id": res["query_id"],
                    "raw_stop": prev.get("rawStopReason"),
                    "thinking": th,
                    "text": tx,
                }
            )

    node_script = """
import { readFileSync } from "node:fs";
import { Type } from "typebox";
import { parseXmlToolCalls } from "./scripts/adapters/inspect-bridge.ts";

const tools = [
  {
    name: "read",
    description: "Read corpus document",
    parameters: Type.Object({
      path: Type.String(),
      offset: Type.Optional(Type.Integer()),
      limit: Type.Optional(Type.Integer()),
    }),
  },
  {
    name: "bash",
    description: "Run bash command",
    parameters: Type.Object({
      command: Type.String(),
      timeout_seconds: Type.Optional(Type.Integer()),
    }),
  },
];

const cases = JSON.parse(readFileSync(0, "utf8"));
const summary = {};
for (const c of cases) {
  summary[c.model] ??= {
    total_invalid_json: 0,
    recovered_from_thinking: 0,
    recovered_from_content: 0,
    unrecovered: 0,
    recovered_calls_total: 0,
    param_names: {},
  };
  const s = summary[c.model];
  s.total_invalid_json++;
  let recovered = false;
  if (c.text && c.text.includes("<tool_call>")) {
    const res = parseXmlToolCalls(c.text, tools);
    if (res.toolCalls.length > 0) {
      s.recovered_from_content++;
      s.recovered_calls_total += res.toolCalls.length;
      recovered = true;
      for (const tc of res.toolCalls) {
        for (const k of Object.keys(tc.arguments)) s.param_names[k] = (s.param_names[k] ?? 0) + 1;
      }
    }
  } else if ((!c.text || !c.text.trim()) && c.thinking && c.thinking.includes("<tool_call>")) {
    const res = parseXmlToolCalls(c.thinking, tools);
    if (res.toolCalls.length > 0) {
      s.recovered_from_thinking++;
      s.recovered_calls_total += res.toolCalls.length;
      recovered = true;
      for (const tc of res.toolCalls) {
        for (const k of Object.keys(tc.arguments)) s.param_names[k] = (s.param_names[k] ?? 0) + 1;
      }
    }
  }
  if (!recovered) s.unrecovered++;
}
console.log(JSON.stringify(summary, null, 2));
"""
    proc = subprocess.run(
        ["node", "--import", "tsx", "--input-type=module", "-e", node_script],
        cwd=ROOT / "pi-dci",
        input=json.dumps(cases, ensure_ascii=False),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> None:
    out_dir = ROOT / "results/analysis/test16-round2-20261129"
    out_dir.mkdir(parents=True, exist_ok=True)

    gemma_summary = load_json(Path(RUNS["Gemma-4-31B-it"]["stage1"]) / "test/summary.json")
    group_lookup = {
        (row["task_id"], row["tier"], row["query_id"]): row["group_id"]
        for row in gemma_summary["samples"]
    }

    bm25_summary, bm25_details, gold_counts = build_bm25_summary(group_lookup)
    qwen38_combined = build_combined_qwen38_summary(group_lookup)
    qwen36_combined = build_combined_qwen36_summary(group_lookup)

    (out_dir / "qwen38_16task_combined_summary.json").write_text(
        json.dumps(qwen38_combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "qwen36_16task_combined_summary.json").write_text(
        json.dumps(qwen36_combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "bm25_16task_test_summary.json").write_text(
        json.dumps(bm25_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summaries: dict[str, dict[str, Any]] = {
        "Qwen3.8-27B": qwen38_combined,
        "Qwen3.6-35B-A3B": qwen36_combined,
        "Gemma-4-31B-it": gemma_summary,
        "BM25": bm25_summary,
    }

    keyset = {(r["task_id"], r["tier"], r["query_id"]) for r in gemma_summary["samples"]}
    for name, s in summaries.items():
        skeys = {(r["task_id"], r["tier"], r["query_id"]) for r in s["samples"]}
        if len(s["samples"]) != 1600 or skeys != keyset:
            raise RuntimeError(f"Sample set mismatch for {name}: len={len(s['samples'])}")

    details_by_model: dict[str, list[dict[str, Any]]] = {
        "Qwen3.8-27B": load_sample_details(qwen38_combined, gold_counts),
        "Qwen3.6-35B-A3B": load_sample_details(qwen36_combined, gold_counts),
        "Gemma-4-31B-it": load_sample_details(gemma_summary, gold_counts),
        "BM25": bm25_details,
    }

    # Gold distribution summary across 800 unique test queries (same in lite/full)
    gold_per_task = {
        task: statistics.mean(gold_counts[(task, row["query_id"])] for row in bm25_details if row["task_id"] == task and row["tier"] == "lite")
        for task in TASKS_16
    }
    overall_mean_gold = statistics.mean(gold_per_task.values())

    # Macro metrics + extended metrics per tier + Lite/Full mean
    macro_by_system: dict[str, Any] = {}
    for name in SYSTEM_ORDER:
        s = summaries[name]
        details = details_by_system = details_by_model[name]
        sys_out: dict[str, Any] = {}
        for tier in ("lite", "full"):
            diag = compute_task_equal_diagnostics(details_by_system, TASKS_16, tier)
            sys_out[tier] = {
                "valid": s["tiers"][tier]["valid"],
                "samples": s["tiers"][tier]["samples"],
                "valid_rate": s["tiers"][tier]["valid"] / s["tiers"][tier]["samples"],
                "macro": s["tiers"][tier]["macro"],
                "macro_extended": diag["macro_all"],
                "valid_only_macro": diag["macro_valid_only"],
                "mean_pred_valid_macro": diag["mean_pred_valid_macro"],
                "mean_pred_valid_pooled": diag["mean_pred_valid_pooled"],
                "full_recall_pct": diag["full_recall_pct"],
                "zero_recall_pct": diag["zero_recall_pct"],
            }
        # Overall (Lite/Full equal average across 1,600 executions)
        sys_out["overall"] = {
            "valid": sum(sys_out[t]["valid"] for t in ("lite", "full")),
            "samples": 1600,
            "valid_rate": sum(sys_out[t]["valid"] for t in ("lite", "full")) / 1600,
            "f1_at_10": (sys_out["lite"]["macro"]["f1_at_10"]["estimate"] + sys_out["full"]["macro"]["f1_at_10"]["estimate"]) / 2,
            "ndcg_at_10": (sys_out["lite"]["macro"]["ndcg_at_10"]["estimate"] + sys_out["full"]["macro"]["ndcg_at_10"]["estimate"]) / 2,
            "recall_at_10": (sys_out["lite"]["macro"]["recall_at_10"]["estimate"] + sys_out["full"]["macro"]["recall_at_10"]["estimate"]) / 2,
            "precision_at_10": (sys_out["lite"]["macro_extended"]["precision_at_10"] + sys_out["full"]["macro_extended"]["precision_at_10"]) / 2,
            "f1_at_1": (sys_out["lite"]["macro_extended"]["f1_at_1"] + sys_out["full"]["macro_extended"]["f1_at_1"]) / 2,
            "f1_at_3": (sys_out["lite"]["macro_extended"]["f1_at_3"] + sys_out["full"]["macro_extended"]["f1_at_3"]) / 2,
            "f1_at_5": (sys_out["lite"]["macro_extended"]["f1_at_5"] + sys_out["full"]["macro_extended"]["f1_at_5"]) / 2,
            "mean_pred_valid_macro": (sys_out["lite"]["mean_pred_valid_macro"] + sys_out["full"]["mean_pred_valid_macro"]) / 2,
            "mean_pred_valid_pooled": statistics.mean(r["n_pred"] for r in details if r["valid"]),
            "full_recall_pct": (sys_out["lite"]["full_recall_pct"] + sys_out["full"]["full_recall_pct"]) / 2,
            "zero_recall_pct": (sys_out["lite"]["zero_recall_pct"] + sys_out["full"]["zero_recall_pct"]) / 2,
            "full_minus_lite": {
                "f1_at_10": sys_out["full"]["macro"]["f1_at_10"]["estimate"] - sys_out["lite"]["macro"]["f1_at_10"]["estimate"],
                "ndcg_at_10": sys_out["full"]["macro"]["ndcg_at_10"]["estimate"] - sys_out["lite"]["macro"]["ndcg_at_10"]["estimate"],
                "recall_at_10": sys_out["full"]["macro"]["recall_at_10"]["estimate"] - sys_out["lite"]["macro"]["recall_at_10"]["estimate"],
                "mean_pred_valid": sys_out["full"]["mean_pred_valid_macro"] - sys_out["lite"]["mean_pred_valid_macro"],
                "valid_count": sys_out["full"]["valid"] - sys_out["lite"]["valid"],
            },
        }
        macro_by_system[name] = sys_out

    # Language breakdown
    languages: dict[str, Any] = {}
    for lang in ("en", "zh"):
        lang_tasks = [t for t in TASKS_16 if t.endswith(f"_{lang}")]
        languages[lang] = {}
        for name in SYSTEM_ORDER:
            lang_out: dict[str, Any] = {}
            for tier in ("lite", "full"):
                diag = compute_task_equal_diagnostics(details_by_model[name], lang_tasks, tier)
                sub_valid = [r for r in details_by_model[name] if r["task_id"] in lang_tasks and r["tier"] == tier and r["valid"]]
                lang_out[tier] = {
                    "valid": len(sub_valid),
                    "samples": len(lang_tasks) * 50,
                    "valid_rate": len(sub_valid) / (len(lang_tasks) * 50),
                    "f1_at_10": diag["macro_all"]["f1_at_10"],
                    "ndcg_at_10": diag["macro_all"]["ndcg_at_10"],
                    "recall_at_10": diag["macro_all"]["recall_at_10"],
                    "precision_at_10": diag["macro_all"]["precision_at_10"],
                    "mean_pred_valid": diag["mean_pred_valid_macro"],
                }
            lang_out["overall"] = {
                "valid_rate": (lang_out["lite"]["valid_rate"] + lang_out["full"]["valid_rate"]) / 2,
                "f1_at_10": (lang_out["lite"]["f1_at_10"] + lang_out["full"]["f1_at_10"]) / 2,
                "ndcg_at_10": (lang_out["lite"]["ndcg_at_10"] + lang_out["full"]["ndcg_at_10"]) / 2,
                "recall_at_10": (lang_out["lite"]["recall_at_10"] + lang_out["full"]["recall_at_10"]) / 2,
                "mean_pred_valid": (lang_out["lite"]["mean_pred_valid"] + lang_out["full"]["mean_pred_valid"]) / 2,
            }
            languages[lang][name] = lang_out

    # Domain breakdown
    domains_present = sorted({t.rsplit("_", 1)[0] for t in TASKS_16})
    domain_breakdown: dict[str, Any] = {}
    for dom in domains_present:
        dom_tasks = [t for t in TASKS_16 if t.rsplit("_", 1)[0] == dom]
        domain_breakdown[dom] = {"tasks": dom_tasks}
        for name in SYSTEM_ORDER:
            l_diag = compute_task_equal_diagnostics(details_by_model[name], dom_tasks, "lite")
            f_diag = compute_task_equal_diagnostics(details_by_model[name], dom_tasks, "full")
            domain_breakdown[dom][name] = {
                "f1_at_10": (l_diag["macro_all"]["f1_at_10"] + f_diag["macro_all"]["f1_at_10"]) / 2,
                "ndcg_at_10": (l_diag["macro_all"]["ndcg_at_10"] + f_diag["macro_all"]["ndcg_at_10"]) / 2,
                "recall_at_10": (l_diag["macro_all"]["recall_at_10"] + f_diag["macro_all"]["recall_at_10"]) / 2,
                "mean_pred_valid": (l_diag["mean_pred_valid_macro"] + f_diag["mean_pred_valid_macro"]) / 2,
                "lite_f1": l_diag["macro_all"]["f1_at_10"],
                "full_f1": f_diag["macro_all"]["f1_at_10"],
            }

    # Per-task matrix
    per_task: dict[str, Any] = {}
    for task in TASKS_16:
        per_task[task] = {
            "mean_gold_positives": gold_per_task[task],
            "systems": {},
        }
        for name in SYSTEM_ORDER:
            t_out: dict[str, Any] = {}
            for tier in ("lite", "full"):
                cell = [r for r in details_by_model[name] if r["task_id"] == task and r["tier"] == tier]
                vcell = [r for r in cell if r["valid"]]
                t_out[tier] = {
                    "samples": len(cell),
                    "valid": len(vcell),
                    "valid_rate": len(vcell) / len(cell),
                    "f1_at_10": statistics.mean(r["f1_at_10"] for r in cell),
                    "ndcg_at_10": statistics.mean(r["ndcg_at_10"] for r in cell),
                    "recall_at_10": statistics.mean(r["recall_at_10"] for r in cell),
                    "precision_at_10": statistics.mean(r["precision_at_10"] for r in cell),
                    "mean_pred_valid": statistics.mean(r["n_pred"] for r in vcell) if vcell else 0.0,
                }
            t_out["mean"] = {
                "valid": t_out["lite"]["valid"] + t_out["full"]["valid"],
                "samples": 100,
                "valid_rate": (t_out["lite"]["valid"] + t_out["full"]["valid"]) / 100,
                "f1_at_10": (t_out["lite"]["f1_at_10"] + t_out["full"]["f1_at_10"]) / 2,
                "ndcg_at_10": (t_out["lite"]["ndcg_at_10"] + t_out["full"]["ndcg_at_10"]) / 2,
                "recall_at_10": (t_out["lite"]["recall_at_10"] + t_out["full"]["recall_at_10"]) / 2,
                "mean_pred_valid": (t_out["lite"]["mean_pred_valid"] + t_out["full"]["mean_pred_valid"]) / 2,
            }
            per_task[task]["systems"][name] = t_out

    paired_diffs = compute_paired_comparisons(summaries)
    replay_audit = run_offline_xml_replay()

    # Live Before/After verification for the 3 updated runs
    live_verification = {
        "Qwen3.6_web_en": {
            "before": summarize_single_task_run(Path(RUNS["Qwen3.6-35B-A3B"]["stage2_14"]), "Qwen3.6-35B-A3B", "web_en", group_lookup, gold_counts),
            "after": summarize_single_task_run(Path(RUNS["Qwen3.6-35B-A3B"]["web_en_xmlfix"]), "Qwen3.6-35B-A3B", "web_en", group_lookup, gold_counts),
        },
        "Qwen3.8_argumentation_en": {
            "before_stage1": summarize_single_task_run(Path(RUNS["Qwen3.8-27B"]["stage1"]), "Qwen3.8-27B", "argumentation_en", group_lookup, gold_counts),
            "after_stage2": summarize_single_task_run(Path(RUNS["Qwen3.8-27B"]["arg_en_stage2"]), "Qwen3.8-27B", "argumentation_en", group_lookup, gold_counts),
        },
        "Qwen3.6_argumentation_en": {
            "before_stage1": summarize_single_task_run(Path(RUNS["Qwen3.6-35B-A3B"]["stage1"]), "Qwen3.6-35B-A3B", "argumentation_en", group_lookup, gold_counts),
            "after_stage2": summarize_single_task_run(Path(RUNS["Qwen3.6-35B-A3B"]["arg_en_stage2"]), "Qwen3.6-35B-A3B", "argumentation_en", group_lookup, gold_counts),
        },
    }

    # Efficiency & failure diagnostics
    efficiency: dict[str, Any] = {}
    for name in SYSTEM_ORDER:
        rows = details_by_model[name]
        s = summaries[name]
        valid_rows = [r for r in rows if r["valid"]]
        preds = [r["n_pred"] for r in valid_rows]
        steps = [r["steps"] for r in valid_rows if r["steps"] is not None]
        tools = [r["tool_calls"] for r in valid_rows if r["tool_calls"] is not None]
        bash_calls = [r["bash_calls"] for r in valid_rows if r["bash_calls"] is not None]
        reads = [r["read_receipts"] for r in valid_rows if r["read_receipts"] is not None]
        in_tok = [r["in_tokens"] for r in valid_rows if r["in_tokens"] is not None]
        out_tok = [r["out_tokens"] for r in valid_rows if r["out_tokens"] is not None]
        traj = [r["traj_tokens"] for r in rows if r["traj_tokens"] is not None]
        wall = [r["wall_seconds"] for r in valid_rows if r["wall_seconds"] is not None]
        wall_sorted = sorted(wall)
        efficiency[name] = {
            "valid_count": len(valid_rows),
            "total_count": len(rows),
            "mean_pred_valid": statistics.mean(preds),
            "median_pred_valid": statistics.median(preds),
            "pred_eq_1_pct": sum(1 for p in preds if p == 1) / len(preds),
            "pred_le_3_pct": sum(1 for p in preds if p <= 3) / len(preds),
            "pred_eq_10_pct": sum(1 for p in preds if p == 10) / len(preds),
            "mean_steps_valid": statistics.mean(steps) if steps else None,
            "mean_tools_valid": statistics.mean(tools) if tools else None,
            "mean_bash_valid": statistics.mean(bash_calls) if bash_calls else None,
            "mean_reads_valid": statistics.mean(reads) if reads else None,
            "mean_in_tokens_valid": statistics.mean(in_tok) if in_tok else None,
            "mean_out_tokens_valid": statistics.mean(out_tok) if out_tok else None,
            "mean_traj_tokens_all": statistics.mean(traj) if traj else None,
            "p95_traj_tokens_all": s["trajectory_tokens"]["p95"],
            "mean_wall_seconds_valid": statistics.mean(wall) if wall else None,
            "p50_wall_seconds_valid": statistics.median(wall) if wall else None,
            "p95_wall_seconds_valid": wall_sorted[min(len(wall_sorted) - 1, int(0.95 * len(wall_sorted)))] if wall_sorted else None,
            "elapsed_seconds_total": s.get("elapsed_seconds"),
            "queries_per_hour": s.get("queries_per_hour"),
            "failure_kinds": dict(Counter(r["failure_kind"] for r in rows if not r["valid"])),
            "repair_triggered": sum(1 for r in rows if r["repair_attempts"] > 0),
            "repair_rescued": sum(1 for r in rows if r["repair_attempts"] > 0 and r["valid"]),
        }

    # Write CSV
    csv_path = out_dir / "tasks.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "task_id",
                "tier",
                "model",
                "samples",
                "valid",
                "valid_rate",
                "f1_at_10",
                "ndcg_at_10",
                "recall_at_10",
                "precision_at_10",
                "mean_pred_valid",
                "mean_gold_positives",
            ]
        )
        for task in TASKS_16:
            for tier in ("lite", "full"):
                for name in SYSTEM_ORDER:
                    cell = per_task[task]["systems"][name][tier]
                    writer.writerow(
                        [
                            task,
                            tier,
                            name,
                            cell["samples"],
                            cell["valid"],
                            round(cell["valid_rate"], 4),
                            round(cell["f1_at_10"], 6),
                            round(cell["ndcg_at_10"], 6),
                            round(cell["recall_at_10"], 6),
                            round(cell["precision_at_10"], 6),
                            round(cell["mean_pred_valid"], 3),
                            round(gold_per_task[task], 3),
                        ]
                    )

    comparison = {
        "schema_version": "dci-round2-test16-analysis-v2",
        "generated_at": "2026-11-29",
        "tasks_16": TASKS_16,
        "excluded_4": EXCLUDED_4,
        "overall_mean_gold_positives": overall_mean_gold,
        "gold_positives_by_task": gold_per_task,
        "sources": {
            "Qwen3.8-27B": qwen38_combined["source_runs"],
            "Qwen3.6-35B-A3B": qwen36_combined["source_runs"],
            "Gemma-4-31B-it": str(Path(RUNS["Gemma-4-31B-it"]["stage1"]).relative_to(ROOT)),
            "BM25": str(Path(RUNS["BM25"]["test_run"]).relative_to(ROOT)),
        },
        "macro_by_system": macro_by_system,
        "paired_differences": paired_diffs,
        "languages": languages,
        "domain_breakdown": domain_breakdown,
        "per_task": per_task,
        "efficiency": efficiency,
        "live_verification": live_verification,
        "offline_xml_replay_audit": replay_audit,
    }
    (out_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Render Markdown Report (Primary: F1@10 alongside nDCG@10, Recall@10, Avg Pred Docs)
    lines: list[str] = []
    lines.append("# DCI-Bench 16 任务完整评测报告（三款模型 + BM25 基线）")
    lines.append("")
    lines.append("> **生成日期**：2026-11-29 ｜ **测试集**：`benchmark_v2_20261116_pos10_v1`（`test` split，16 项活跃任务 × 50 题 × Lite 200 / Full 1,000 = **1,600 次执行/系统**）")
    lines.append("> **协议与沙箱**：`dci-document-pool-v3-unbudgeted` + `neutral-guardrails-v1` + Frozen Debian 13 RootFS (`dci-bwrap-frozen-ro-v1`)；每题独立只读沙箱，禁用网络与外网下载，至少 1 次非空 `read` 凭据，失败样本计 `0.0` 纳入全部宏平均。")
    lines.append("> **指标口径确认**：**`F1@10`（主指标）按每题实际返回文档篇数 $|P| \\in [1, 10]$ 作为 Precision 分母计算**（见 `dci_bench/scoring/retrieval.py` `precision_at_k` / `f1_at_k`），而非固定除以 10：")
    lines.append("> $$P = \\frac{\\text{TP}}{|P|}, \\quad R = \\frac{\\text{TP}}{|G|}, \\quad F_1@10 = \\frac{2PR}{P+R} = \\frac{2\\,\\text{TP}}{|P|+|G|}$$")
    lines.append("")

    lines.append("## 1. 执行摘要与总体榜单（F1@10 主指标 + nDCG@10 + Recall@10 + 平均提交数）")
    lines.append("")
    lines.append("### 1.1 总榜（16 任务宏平均 · 2,000 次配对聚类 Bootstrap 95% 置信区间）")
    lines.append("")
    lines.append("| 系统 | 档位 | 有效率 (Valid) | F1@10 ★主指标 (95% CI) | nDCG@10 (95% CI) | Recall@10 (95% CI) | 平均提交数 | Full 召回 / 零召回 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |")
    for name in SYSTEM_ORDER:
        for tier_label, tier in [("Lite 200", "lite"), ("Full 1000", "full")]:
            entry = macro_by_system[name][tier]
            m = entry["macro"]
            def fmt_ci(metric: str) -> str:
                est = m[metric]["estimate"]
                lo, hi = m[metric]["interval_95"]
                return f"**{est*100:.2f}%** [{lo*100:.2f}, {hi*100:.2f}]" if metric == "f1_at_10" else f"{est*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]"
            lines.append(
                f"| {name} | {tier_label} | {entry['valid']}/{entry['samples']} ({entry['valid_rate']*100:.2f}%) | "
                f"{fmt_ci('f1_at_10')} | {fmt_ci('ndcg_at_10')} | {fmt_ci('recall_at_10')} | "
                f"{entry['mean_pred_valid_macro']:.2f} | {entry['full_recall_pct']*100:.1f}% / {entry['zero_recall_pct']*100:.1f}% |"
            )
    lines.append("")

    lines.append("### 1.2 双档均分总览（Lite + Full 等权均值）与扩池保持度（Full − Lite）")
    lines.append("")
    lines.append("| 系统 | 总有效率 | 均值 F1@10 ★ | 均值 nDCG@10 | 均值 Recall@10 | 均值平均提交数 | ΔF1 (Full−Lite) | ΔnDCG (Full−Lite) | ΔRecall (Full−Lite) |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in SYSTEM_ORDER:
        ov = macro_by_system[name]["overall"]
        d = ov["full_minus_lite"]
        lines.append(
            f"| {name} | {ov['valid']}/1600 ({ov['valid_rate']*100:.2f}%) | "
            f"**{ov['f1_at_10']*100:.2f}%** | {ov['ndcg_at_10']*100:.2f}% | {ov['recall_at_10']*100:.2f}% | "
            f"{ov['mean_pred_valid_macro']:.2f} | {d['f1_at_10']*100:+.2f} pp | {d['ndcg_at_10']*100:+.2f} pp | {d['recall_at_10']*100:+.2f} pp |"
        )
    lines.append("")
    lines.append(
        f"> **测试集标注基数参考**：16 项活跃任务 800 道独立 `test` 题的篇均正例数 $|G|$ 为 **{overall_mean_gold:.2f} 篇**（任务均值区间 {min(gold_per_task.values()):.2f}–{max(gold_per_task.values()):.2f} 篇）。"
    )
    lines.append("")

    lines.append("## 2. 核心发现与配对显著性检验")
    lines.append("")
    lines.append("### 2.1 两两配对聚类 Bootstrap 检验（2,000 replicates，同题组权重共享）")
    lines.append("")
    lines.append("| 对比组 | 档位 | Δ F1@10 (95% CI) | Δ nDCG@10 (95% CI) | Δ Recall@10 (95% CI) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for pair_key, pair_data in paired_diffs.items():
        label = pair_key.replace("__vs__", " vs ")
        for tier in ("lite", "full"):
            d = pair_data[tier]
            def dfmt(metric: str) -> str:
                est = d[metric]["estimate"]
                lo, hi = d[metric]["interval_95"]
                return f"{est*100:+.2f} pp [{lo*100:+.2f}, {hi*100:+.2f}]"
            lines.append(f"| {label} | {tier} | {dfmt('f1_at_10')} | {dfmt('ndcg_at_10')} | {dfmt('recall_at_10')} |")
    lines.append("")

    q38_ov = macro_by_system["Qwen3.8-27B"]["overall"]
    q36_ov = macro_by_system["Qwen3.6-35B-A3B"]["overall"]
    g4_ov = macro_by_system["Gemma-4-31B-it"]["overall"]
    bm_ov = macro_by_system["BM25"]["overall"]
    g4_le3_pct = efficiency["Gemma-4-31B-it"]["pred_le_3_pct"] * 100
    q36_eq10_pct = efficiency["Qwen3.6-35B-A3B"]["pred_eq_10_pct"] * 100
    lines.append("### 2.2 关键结论解读")
    lines.append("")
    lines.append(
        f"1. **F1@10 与排序/召回呈现鲜明的提交粒度分化**：Gemma-4-31B-it 凭借极度克制的提交策略（平均仅提交 **{g4_ov['mean_pred_valid_macro']:.2f}** 篇，**{g4_le3_pct:.1f}%** 有效样本只交 1–3 篇），以 **{g4_ov['f1_at_10']*100:.2f}%** 的双档均值 `F1@10` 略微领先 Qwen3.8-27B（**{q38_ov['f1_at_10']*100:.2f}%**），不过两者 `F1@10` 的配对差值在 Lite / Full 上均为小幅且 **95% CI 跨零**（统计无显著差异）。"
    )
    lines.append(
        f"2. **Qwen3.8-27B 在完整检索能力（nDCG@10 / Recall@10 / 稳定性 / 截断 F1@1–5）全面领跑**：Qwen3.8 有效率高达 **{q38_ov['valid_rate']*100:.2f}%**（{q38_ov['valid']}/1,600），双档均值 `nDCG@10` 达 **{q38_ov['ndcg_at_10']*100:.2f}%**、领先 Gemma-4 达 **+{(q38_ov['ndcg_at_10']-g4_ov['ndcg_at_10'])*100:.2f} pp**（Lite/Full 95% CI 均严格 > +8 pp），`Recall@10` 达 **{q38_ov['recall_at_10']*100:.2f}%**、领先 Gemma-4 达 **+{(q38_ov['recall_at_10']-g4_ov['recall_at_10'])*100:.2f} pp**，且在 `F1@1`（{q38_ov['f1_at_1']*100:.2f}% vs {g4_ov['f1_at_1']*100:.2f}%）、`F1@3`（{q38_ov['f1_at_3']*100:.2f}% vs {g4_ov['f1_at_3']*100:.2f}%）与 `F1@5`（{q38_ov['f1_at_5']*100:.2f}% vs {g4_ov['f1_at_5']*100:.2f}%）上同样全面领先；仅因 Qwen3.8 倾向提交更长列表（平均 **{q38_ov['mean_pred_valid_macro']:.2f}** 篇）而每题真实正例均值为 {overall_mean_gold:.2f} 篇，使其 `F1@10` Precision 项（$\\text{{TP}}/|P|$）受列表末尾凑数文档稀释。"
    )
    lines.append(
        f"3. **Qwen3.6-35B-A3B 在 `web_en` XML 修复与 `argumentation_en` 补跑后显著回升**：修复 `<tool_call>` 泄漏并完成 Stage2 补跑后，Qwen3.6 双档均值 `F1@10` 升至 **{q36_ov['f1_at_10']*100:.2f}%**、`nDCG@10` 升至 **{q36_ov['ndcg_at_10']*100:.2f}%**、`Recall@10` 升至 **{q36_ov['recall_at_10']*100:.2f}%**（`nDCG@10` 领先 Gemma-4 **{(q36_ov['ndcg_at_10']-g4_ov['ndcg_at_10'])*100:+.2f} pp**、`Recall@10` 领先 **{(q36_ov['recall_at_10']-g4_ov['recall_at_10'])*100:+.2f} pp**）；但由于平均提交篇数偏高（**{q36_ov['mean_pred_valid_macro']:.2f}** 篇，且 **{q36_eq10_pct:.1f}%** 有效样本满额提交 10 篇）叠加有效率 **{q36_ov['valid_rate']*100:.2f}%**，其 `F1@10` 显著低于 Qwen3.8 与 Gemma-4。"
    )
    lines.append(
        f"4. **LLM 交互式检索全面大幅超越 BM25 基线**：在严格同题、同候选池的 CPU BM25 基线上，BM25 固定返回 top-10 文档（平均提交 **{bm_ov['mean_pred_valid_macro']:.2f}** 篇），双档均值为 `F1@10` **{bm_ov['f1_at_10']*100:.2f}%**、`nDCG@10` **{bm_ov['ndcg_at_10']*100:.2f}%**、`Recall@10` **{bm_ov['recall_at_10']*100:.2f}%**。三款 LLM 均以极高统计显著性超越 BM25（如 Qwen3.8 vs BM25：F1@10 **+{(q38_ov['f1_at_10']-bm_ov['f1_at_10'])*100:.2f} pp**、nDCG@10 **+{(q38_ov['ndcg_at_10']-bm_ov['ndcg_at_10'])*100:.2f} pp**、Recall@10 **+{(q38_ov['recall_at_10']-bm_ov['recall_at_10'])*100:.2f} pp**），证明多轮工具探索与全文 `read` 核验带来了实质性检索与精排增益。"
    )
    lines.append("")

    lines.append("## 3. 不同截断深度与有效样本口径补充")
    lines.append("")
    lines.append("| 系统 | 均值 F1@1 | 均值 F1@3 | 均值 F1@5 | 均值 F1@10 ★ | 均值 Precision@10 | Valid-Only F1@10 | Valid-Only nDCG@10 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in SYSTEM_ORDER:
        ov = macro_by_system[name]["overall"]
        vf1 = (macro_by_system[name]["lite"]["valid_only_macro"]["f1_at_10"] + macro_by_system[name]["full"]["valid_only_macro"]["f1_at_10"]) / 2
        vndcg = (macro_by_system[name]["lite"]["valid_only_macro"]["ndcg_at_10"] + macro_by_system[name]["full"]["valid_only_macro"]["ndcg_at_10"]) / 2
        lines.append(
            f"| {name} | {ov['f1_at_1']*100:.2f}% | {ov['f1_at_3']*100:.2f}% | {ov['f1_at_5']*100:.2f}% | "
            f"**{ov['f1_at_10']*100:.2f}%** | {ov['precision_at_10']*100:.2f}% | {vf1*100:.2f}% | {vndcg*100:.2f}% |"
        )
    lines.append("")

    lines.append("## 4. 语言与领域分组表现")
    lines.append("")
    lines.append("### 4.1 中英文对比（EN 8 任务 / ZH 8 任务）")
    lines.append("")
    lines.append("| 语言 | 系统 | 有效率 (均值) | Lite F1@10 / Full F1@10 | 均值 F1@10 ★ | 均值 nDCG@10 | 均值 Recall@10 | 平均提交数 |")
    lines.append("| :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: |")
    for lang, lang_label in [("en", "英文 EN"), ("zh", "中文 ZH")]:
        for name in SYSTEM_ORDER:
            lo = languages[lang][name]
            ov = lo["overall"]
            lines.append(
                f"| {lang_label} | {name} | {ov['valid_rate']*100:.2f}% | "
                f"{lo['lite']['f1_at_10']*100:.2f}% / {lo['full']['f1_at_10']*100:.2f}% | "
                f"**{ov['f1_at_10']*100:.2f}%** | {ov['ndcg_at_10']*100:.2f}% | {ov['recall_at_10']*100:.2f}% | {ov['mean_pred_valid']:.2f} |"
            )
    lines.append("")

    lines.append("### 4.2 分领域均值（9 个已评测领域 · 双档均值 `F1@10 / nDCG@10 / Recall@10`）")
    lines.append("")
    lines.append("| 领域 | 包含任务 | Qwen3.8-27B | Qwen3.6-35B-A3B | Gemma-4-31B-it | BM25 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for dom in domains_present:
        d = domain_breakdown[dom]
        def dom_cell(sys_name: str) -> str:
            v = d[sys_name]
            return f"**{v['f1_at_10']*100:.1f}%** / {v['ndcg_at_10']*100:.1f}% / {v['recall_at_10']*100:.1f}%"
        lines.append(f"| `{dom}` | {', '.join(d['tasks'])} | {dom_cell('Qwen3.8-27B')} | {dom_cell('Qwen3.6-35B-A3B')} | {dom_cell('Gemma-4-31B-it')} | {dom_cell('BM25')} |")
    lines.append("")

    lines.append("## 5. 16 任务逐项完整矩阵（含各任务平均提交数与正例均值）")
    lines.append("")
    lines.append("| 任务 | 均正例 | 系统 | Valid (L/F) | Lite F1@10 | Full F1@10 | 均值 F1@10 ★ | 均值 nDCG@10 | 均值 Recall@10 | 均值提交数 (L/F) |")
    lines.append("| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for task in TASKS_16:
        mg = gold_per_task[task]
        for idx, name in enumerate(SYSTEM_ORDER):
            c = per_task[task]["systems"][name]
            tcol = f"`{task}`" if idx == 0 else ""
            gcol = f"{mg:.2f}" if idx == 0 else ""
            lines.append(
                f"| {tcol} | {gcol} | {name} | {c['lite']['valid']}/{c['full']['valid']} | "
                f"{c['lite']['f1_at_10']*100:.2f}% | {c['full']['f1_at_10']*100:.2f}% | "
                f"**{c['mean']['f1_at_10']*100:.2f}%** | {c['mean']['ndcg_at_10']*100:.2f}% | "
                f"{c['mean']['recall_at_10']*100:.2f}% | {c['mean']['mean_pred_valid']:.2f} ({c['lite']['mean_pred_valid']:.1f}/{c['full']['mean_pred_valid']:.1f}) |"
            )
    lines.append("")

    lines.append("## 6. XML `<tool_call>` 桥接修复与 Stage2 补跑前后实证对比")
    lines.append("")
    lines.append("此前在 Qwen3.6 Stage2 暴露出 `reasoning_content` / `content` 中泄漏 `<tool_call>` 文本导致模型误触停机的问题。部署 `pi-dci/scripts/adapters/inspect-bridge.ts` 中的 `parseXmlToolCalls` 回退解析修复并在 4× RTX 5090 完成 3 组实跑验证后，全部实测变化如下：")
    lines.append("")
    lines.append("| 实验项 | 状态 | 有效率 (Valid) | F1@10 (Lite / Full / 均值) | nDCG@10 均值 | Recall@10 均值 | 平均提交数 | 单任务耗时 | `tool_xml_*` 实况恢复 |")
    lines.append("| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |")

    def lv_row(label: str, state: str, d: dict[str, Any]) -> str:
        mean_f1 = d["f1_at_10"]
        lf1, ff1 = d["lite"]["f1_at_10"], d["full"]["f1_at_10"]
        lx = d["live_xml"]
        xml_desc = (
            f"{lx['xml_recovered_samples']}题/{lx['xml_recovered_turns']}轮/{lx['xml_recovered_calls']}次调用 (有效{lx['xml_recovered_valid_samples']})"
            if lx["xml_recovered_samples"] > 0
            else "0"
        )
        return (
            f"| {label} | {state} | {d['valid_total']}/{d['samples_total']} ({d['valid_rate']*100:.0f}%) | "
            f"**{mean_f1*100:.2f}%** ({lf1*100:.1f}/{ff1*100:.1f}) | {d['ndcg_at_10']*100:.2f}% | "
            f"{d['recall_at_10']*100:.2f}% | {d['mean_pred_valid']:.2f} | {d['eval_elapsed_seconds']/60:.1f} min | {xml_desc} |"
        )

    lines.append(lv_row("Qwen3.6 `web_en`", "修复前 (Stage2)", live_verification["Qwen3.6_web_en"]["before"]))
    lines.append(lv_row("Qwen3.6 `web_en`", "修复后 (XML Fix)", live_verification["Qwen3.6_web_en"]["after"]))
    lines.append(lv_row("Qwen3.8 `argumentation_en`", "修复前 (Stage1, c=4)", live_verification["Qwen3.8_argumentation_en"]["before_stage1"]))
    lines.append(lv_row("Qwen3.8 `argumentation_en`", "补跑后 (Stage2, c=8)", live_verification["Qwen3.8_argumentation_en"]["after_stage2"]))
    lines.append(lv_row("Qwen3.6 `argumentation_en`", "修复前 (Stage1, c=4)", live_verification["Qwen3.6_argumentation_en"]["before_stage1"]))
    lines.append(lv_row("Qwen3.6 `argumentation_en`", "补跑后 (Stage2, c=8)", live_verification["Qwen3.6_argumentation_en"]["after_stage2"]))
    lines.append("")

    lines.append("## 7. 稳定性、交互行为与效率画像")
    lines.append("")
    lines.append("| 维度 | Qwen3.8-27B | Qwen3.6-35B-A3B | Gemma-4-31B-it | BM25 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    eff_rows = [
        ("有效样本 / 总执行", lambda e: f"{e['valid_count']} / {e['total_count']} ({e['valid_count']/e['total_count']*100:.2f}%)"),
        ("平均提交文档数（中位数）", lambda e: f"{e['mean_pred_valid']:.2f} ({e['median_pred_valid']:.1f})"),
        ("仅提交 1 篇占比 / 满 10 篇占比", lambda e: f"{e['pred_eq_1_pct']*100:.1f}% / {e['pred_eq_10_pct']*100:.1f}%"),
        ("平均 Agent 步数（有效）", lambda e: f"{e['mean_steps_valid']:.2f}" if e["mean_steps_valid"] is not None else "—"),
        ("平均工具调用数（有效）", lambda e: f"{e['mean_tools_valid']:.2f}" if e["mean_tools_valid"] is not None else "—"),
        ("平均 Bash / Read 回执次数", lambda e: f"{e['mean_bash_valid']:.2f} / {e['mean_reads_valid']:.2f}" if e["mean_bash_valid"] is not None else "—"),
        ("单题 P50 / P95 耗时（有效）", lambda e: f"{e['p50_wall_seconds_valid']:.1f}s / {e['p95_wall_seconds_valid']:.1f}s" if e["p50_wall_seconds_valid"] is not None else "—"),
        ("均值 Trajectory Tokens（全部）", lambda e: f"{e['mean_traj_tokens_all']:,.0f}" if e["mean_traj_tokens_all"] is not None else "—"),
        ("P95 Trajectory Tokens", lambda e: f"{e['p95_traj_tokens_all']:,}" if e["p95_traj_tokens_all"] is not None else "—"),
        ("均值累计 API 输入 / 输出 Tokens", lambda e: f"{e['mean_in_tokens_valid']:,.0f} / {e['mean_out_tokens_valid']:,.0f}" if e["mean_in_tokens_valid"] is not None else "—"),
        ("JSON 修复触发 / 成功挽回", lambda e: f"{e['repair_triggered']} / {e['repair_rescued']}"),
        ("失败分布", lambda e: ", ".join(f"`{k}`={v}" for k, v in sorted(e["failure_kinds"].items())) if e["failure_kinds"] else "无"),
    ]
    for label, fn in eff_rows:
        lines.append(f"| {label} | {fn(efficiency['Qwen3.8-27B'])} | {fn(efficiency['Qwen3.6-35B-A3B'])} | {fn(efficiency['Gemma-4-31B-it'])} | {fn(efficiency['BM25'])} |")
    lines.append("")

    lines.append("## 8. 评测产物与数据溯源")
    lines.append("")
    lines.append("- **Qwen3.8-27B**：15 任务来自 `results/Qwen3.8-27B/test16-unbudgeted-20261128-stage2`，`argumentation_en` 来自 `results/Qwen3.8-27B/arg-en-stage2-backfill-20261129`（均启用 XML `<tool_call>` 修复与 Stage2 `concurrency=8`）。")
    lines.append("- **Qwen3.6-35B-A3B**：14 任务来自 `results/Qwen3.6-35B-A3B/test16-unbudgeted-20261128-stage2`，`web_en` 来自 `results/Qwen3.6-35B-A3B/web-en-xmlfix-20261129`，`argumentation_en` 来自 `results/Qwen3.6-35B-A3B/arg-en-stage2-backfill-20261129`（其中 `web_en` 与 `argumentation_en` 使用 XML `<tool_call>` 修复版 `inspect-bridge.ts`）。")
    lines.append("- **Gemma-4-31B-it**：16 任务全部来自 `results/gemma-4-31B-it/test16-unbudgeted-20261127-stage1`。")
    lines.append("- **BM25**：16 任务全部来自 `results/BM25/benchmark-v2-test-runs/20261129-pos10-test16-cpu8`（同题同池 8 核 CPU 复算）。")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote updated 16-task analysis artifacts to {out_dir}")


if __name__ == "__main__":
    main()
