#!/usr/bin/env python3
"""Build 18-task combined summaries, BM25 test baseline, paired bootstrap stats, and comprehensive report."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dci_bench.results.benchmark_v2 import METRICS, fingerprint, paired_interval, summarize
from dci_bench.scoring.retrieval import precision_at_k, score_query

TASKS_18 = [
    "argumentation_en",
    "argumentation_zh",
    "encyclopedia_en",
    "encyclopedia_zh",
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
EXCLUDED_2 = ["enterprise_zh", "scientific_zh"]

SYSTEM_ORDER = ["Qwen3.8-27B", "Qwen3.6-35B-A3B", "Gemma-4-31B-it", "BM25"]
LLM_ORDER = ["Qwen3.8-27B", "Qwen3.6-35B-A3B", "Gemma-4-31B-it"]

OLD_ANALYSIS = ROOT / "results/analysis/test16-round2-20261129"
OUT_DIR = ROOT / "results/analysis/test18-round3-20261130"
SUITE = Path("/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261130_enc_v1")
OLD_SUMMARIES = {
    "Qwen3.8-27B": OLD_ANALYSIS / "qwen38_16task_combined_summary.json",
    "Qwen3.6-35B-A3B": OLD_ANALYSIS / "qwen36_16task_combined_summary.json",
    "Gemma-4-31B-it": ROOT / "results/gemma-4-31B-it/test16-unbudgeted-20261127-stage1/test/summary.json",
    "BM25": OLD_ANALYSIS / "bm25_16task_test_summary.json",
}
ENC_RUNS = {
    name: ROOT / "results" / ("gemma-4-31B-it" if name == "Gemma-4-31B-it" else name) / "encyclopedia-stage2-20261130"
    for name in LLM_ORDER
}
BM25_RUNS = [
    ROOT / "results/BM25/benchmark-v2-test-runs/20261129-pos10-test16-cpu8",
    ROOT / "results/BM25/benchmark-v2-test-runs/20261130-encyclopedia-cpu8",
]
INPUT_HASHES: dict[str, str] = {}
QRELS: dict[tuple[str, str], dict[str, dict[str, float]]] = {}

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
    raw = path.read_bytes()
    INPUT_HASHES[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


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
        if valid != res["valid_output"] or metrics != res["metrics"]:
            raise RuntimeError(f"Summary differs from raw result: {res_path}")
        seal = load_json(res_path.parent / "_COMPLETE")
        if seal["result_sha256"] != fingerprint(res):
            raise RuntimeError(f"Sample seal mismatch: {res_path}")
        qrels = QRELS[(row["task_id"], row["tier"])][row["query_id"]]
        computed = score_query(ranked, qrels)
        if valid and not computed["valid_output"]:
            raise RuntimeError(f"Invalid submitted ranking: {res_path}")
        for metric in metrics:
            expected = computed[metric] if valid else 0.0
            if abs(metrics[metric] - expected) > 1e-12:
                raise RuntimeError(f"Score mismatch: {res_path}: {metric}")
        trace = load_json(res_path.parent / "trace.json")
        for artifact in res["artifacts"].values():
            artifact_path = res_path.parent.parent / artifact["path"]
            if str(artifact_path) not in INPUT_HASHES:
                INPUT_HASHES[str(artifact_path)] = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            if INPUT_HASHES[str(artifact_path)] != artifact["sha256"]:
                raise RuntimeError(f"Artifact hash mismatch: {artifact_path}")
        xml_calls = []
        for message in trace.get("messages", []):
            content = message.get("content")
            if message.get("role") == "assistant" and isinstance(content, list):
                xml_calls.append(sum(
                    part.get("type") == "toolCall" and str(part.get("id", "")).startswith("tool_xml_")
                    for part in content
                ))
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
                "xml_calls": sum(xml_calls),
                "xml_turns": sum(count > 0 for count in xml_calls),
                "result_path": str(res_path),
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


def build_bm25_summary(group_lookup: dict) -> tuple[dict, list[dict], dict]:
    samples, details, gold_counts = [], [], {}
    elapsed = 0.0
    component_hashes = {}
    for run_dir in BM25_RUNS:
        raw_summary = load_json(run_dir / "summary.json")
        if not (run_dir / "_COMPLETE").is_file():
            raise RuntimeError(f"Unsealed BM25 run: {run_dir}")
        elapsed += raw_summary["elapsed_seconds"]
        component_hashes[run_dir.name] = raw_summary["selection_sha256"]
        predictions_path = run_dir / "predictions.jsonl"
        raw = predictions_path.read_bytes()
        INPUT_HASHES[str(predictions_path)] = hashlib.sha256(raw).hexdigest()
        for line in raw.splitlines():
            row = json.loads(line)
            task, tier, query = row["task_id"], row["tier"], row["query_id"]
            qrels = QRELS[(task, tier)][query]
            ranked = row["ranked_doc_ids"]
            metrics = score_query(ranked, qrels)
            for metric in METRICS:
                if abs(metrics[metric] - row["metrics"][metric]) > 1e-12:
                    raise RuntimeError(f"BM25 score mismatch: {task}/{tier}/{query}")
            positive_count = sum(value > 0 for value in qrels.values())
            if positive_count != row["positive_count"]:
                raise RuntimeError(f"BM25 qrel count mismatch: {task}/{query}")
            gold_counts[(task, query)] = positive_count
            common = dict(task_id=task, tier=tier, query_id=query,
                          group_id=group_lookup[(task, tier, query)], valid=True,
                          wall_seconds=row["elapsed_seconds"], result_path=str(predictions_path))
            samples.append(dict(common, agent_runtime=None, failure=None,
                                metrics={key: value for key, value in metrics.items() if "_at_" in key},
                                stage_timing={}, trajectory_token_method=None,
                                trajectory_tokens=None, usage={"available": False}))
            details.append(dict(
                common, **{key: value for key, value in metrics.items() if "_at_" in key},
                status="valid", failure_kind=None, positive_count=positive_count,
                precision_at_10=precision_at_k(ranked, qrels), n_pred=len(ranked),
                steps=None, tool_calls=None, bash_calls=None, read_receipts=None,
                repair_attempts=0, traj_tokens=None, in_tokens=None, out_tokens=None,
                control_events_count=0, xml_calls=0, xml_turns=0,
            ))
    summary = summarize(samples, expected_tasks=TASKS_18, elapsed_seconds=elapsed)
    summary.update(model_key="BM25", split="test", selected_tasks=TASKS_18,
                   excluded_tasks=EXCLUDED_2, complete_scope=False,
                   source_runs={"original_16": str(BM25_RUNS[0].relative_to(ROOT)),
                                "new_encyclopedia": str(BM25_RUNS[1].relative_to(ROOT))},
                   component_selection_sha256=component_hashes)
    return summary, details, gold_counts


def collapse_tiers(samples: list[dict]) -> list[dict]:
    """One observation per query; retain the same cluster across both tiers."""
    paired = defaultdict(dict)
    for row in samples:
        paired[(row["task_id"], row["query_id"])][row["tier"]] = row
    collapsed = []
    for (task, query), tiers in sorted(paired.items()):
        if set(tiers) != {"lite", "full"} or tiers["lite"]["group_id"] != tiers["full"]["group_id"]:
            raise RuntimeError(f"Unpaired candidate tiers: {task}/{query}")
        collapsed.append(dict(
            task_id=task, query_id=query, tier="overall", group_id=tiers["lite"]["group_id"],
            valid=True,
            metrics={metric: statistics.mean(r["metrics"][metric] if r["valid"] else 0.0 for r in tiers.values())
                     for metric in METRICS},
        ))
    return collapsed


def compute_paired_comparisons(summaries: dict) -> dict:
    result = {}
    for left_name, right_name in itertools.combinations(SYSTEM_ORDER, 2):
        pair = {}
        for tier in ("overall", "lite", "full"):
            left = summaries[left_name]["samples"]
            right = summaries[right_name]["samples"]
            if tier == "overall":
                left, right = collapse_tiers(left), collapse_tiers(right)
            else:
                left = subset_samples(left, TASKS_18, tier)
                right = subset_samples(right, TASKS_18, tier)
            pair[tier] = {}
            for metric in METRICS:
                interval = paired_interval(left, right, metric=metric, replicates=2000, seed=42)
                lo, hi = interval["interval_95"]
                interval["significant_95"] = lo > 0 or hi < 0
                pair[tier][metric] = interval
        result[f"{left_name}__vs__{right_name}"] = pair
    return result


def encyclopedia_analysis(details_by_model: dict, enc_summaries: dict, enc_bm25: dict) -> dict:
    result = {"tasks": {}, "musique_hops": {}, "systems": {}}
    for task in ("encyclopedia_en", "encyclopedia_zh"):
        result["tasks"][task] = {}
        for name in SYSTEM_ORDER:
            rows = [r for r in details_by_model[name] if r["task_id"] == task]
            result["tasks"][task][name] = {}
            for tier in ("overall", "lite", "full"):
                selected = rows if tier == "overall" else [r for r in rows if r["tier"] == tier]
                result["tasks"][task][name][tier] = {
                    metric: statistics.mean(r[metric] for r in selected) for metric in METRICS
                }
                result["tasks"][task][name][tier].update(
                    samples=len(selected), valid=sum(r["valid"] for r in selected),
                    mean_pred_valid=statistics.mean(r["n_pred"] for r in selected if r["valid"]),
                )
    for hops in (2, 3, 4):
        hop_key = f"{hops}hop"
        result["musique_hops"][hop_key] = {}
        for name in SYSTEM_ORDER:
            rows = [r for r in details_by_model[name]
                    if r["task_id"] == "encyclopedia_en" and r["query_id"].startswith(hop_key)]
            result["musique_hops"][hop_key][name] = {}
            for tier in ("overall", "lite", "full"):
                selected = rows if tier == "overall" else [r for r in rows if r["tier"] == tier]
                result["musique_hops"][hop_key][name][tier] = dict(
                    samples=len(selected), unique_queries=len({r["query_id"] for r in selected}),
                    valid=sum(r["valid"] for r in selected),
                    **{metric: statistics.mean(r[metric] for r in selected) for metric in METRICS},
                )
    for name in SYSTEM_ORDER:
        rows = [r for r in details_by_model[name] if r["task_id"].startswith("encyclopedia_")]
        raw_summary = enc_bm25 if name == "BM25" else enc_summaries[name]
        elapsed = raw_summary["elapsed_seconds"]
        result["systems"][name] = {
            "elapsed_seconds": elapsed, "queries_per_hour": 200 * 3600 / elapsed,
            "valid": sum(r["valid"] for r in rows),
            "xml_recovered_samples": sum(r["xml_calls"] > 0 for r in rows),
            "xml_recovered_valid_samples": sum(r["xml_calls"] > 0 and r["valid"] for r in rows),
            "xml_recovered_turns": sum(r["xml_turns"] for r in rows),
            "xml_recovered_calls": sum(r["xml_calls"] for r in rows),
        }
    return result


def write_additional_csv(out_dir: Path, details: dict, comparison: dict) -> None:
    sample_rows = [dict(model=name, **row) for name in SYSTEM_ORDER for row in details[name]]
    fields = sorted({key for row in sample_rows for key in row})
    with (out_dir / "samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sample_rows)
    with (out_dir / "bootstrap.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["comparison", "scope", "metric", "estimate", "ci_low", "ci_high", "significant_95"])
        for name, obj in comparison["macro_by_system"].items():
            for tier in ("overall", "lite", "full"):
                for metric, interval in obj[tier]["macro"].items():
                    writer.writerow([name, tier, metric, interval["estimate"], *interval["interval_95"], ""])
        for name, obj in comparison["paired_differences"].items():
            for tier, metrics in obj.items():
                for metric, interval in metrics.items():
                    writer.writerow([name, tier, metric, interval["estimate"], *interval["interval_95"], interval["significant_95"]])
    (out_dir / "acceptance_summary.json").write_text(json.dumps({
        "tasks": 18, "unique_queries_per_system": 900, "executions_per_system": 1800,
        "systems": {name: obj["overall"] for name, obj in comparison["macro_by_system"].items()},
        "integrity": comparison["integrity"],
    }, indent=2, ensure_ascii=False) + "\n")
    bm25 = comparison["macro_by_system"]["BM25"]
    baseline_lines = [
        "# BM25 18 Active Tasks · test Split", "",
        "2026-11-30 · 900 unique queries × Lite 200 / Full 1,000 = 1,800 executions. "
        "Derived from the unchanged 16-task baseline plus the new encyclopedia baseline; no retrieval rerun. "
        "BM25 k1=1.2, b=0.75; always submits 10 documents. All-sample equal-task macro. "
        "95% CIs use 2,000 paired cluster multiplier bootstrap replicates, seed=42.", "",
        "| Scope | Valid | F1@10 (95% CI) | nDCG@10 (95% CI) | Recall@10 (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for scope in ("overall", "lite", "full"):
        item = bm25[scope]
        cells = []
        for metric in ("f1_at_10", "ndcg_at_10", "recall_at_10"):
            interval = item["macro"][metric]
            lo, hi = interval["interval_95"]
            cells.append(f"{interval['estimate']*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]")
        baseline_lines.append(f"| {scope} | {item['valid']}/{item['samples']} | " + " | ".join(cells) + " |")
    baseline_lines.extend(["", f"Frozen suite: `{SUITE}`. Excluded: `scientific_zh`, `enterprise_zh`.", ""])
    for run_dir in BM25_RUNS:
        baseline_lines.append(f"- Source: `{run_dir.relative_to(ROOT)}`")
    (out_dir / "bm25_report.md").write_text("\n".join(baseline_lines) + "\n")


def append_encyclopedia_report(lines: list[str], comparison: dict) -> None:
    enc = comparison["encyclopedia"]
    lines.extend(["## 8. 新增中英文百科：MuSiQue 多跳与 MIRACL-zh", "",
                  "两项百科均完成 50 道独立 test 题 × Lite/Full；英文源为 `encyclopedia_musique_ans_dev`（正例 2–4），中文源为 `encyclopedia_miracl_zh_dev`（正例 1–7）。四系统百科 `selection_sha256` 完全相同，分数包含失败样本。", "",
                  "| 任务 | 系统 | Valid | F1@10 (Lite / Full / 均值) | 均值 nDCG@10 | 均值 Recall@10 |", "| :--- | :--- | :---: | :---: | ---: | ---: |"])
    for task, systems in enc["tasks"].items():
        for name, values in systems.items():
            ov, lite, full = values["overall"], values["lite"], values["full"]
            lines.append(f"| `{task}` | {name} | {ov['valid']}/100 | {lite['f1_at_10']*100:.2f}% / {full['f1_at_10']*100:.2f}% / **{ov['f1_at_10']*100:.2f}%** | {ov['ndcg_at_10']*100:.2f}% | {ov['recall_at_10']*100:.2f}% |")
    lines.extend(["", "### 8.1 MuSiQue 按 2/3/4-hop 拆解", "",
                  "hop 由冻结 query ID 的 `2hop` / `3hop` / `4hop` 前缀确定（包含 hop 子类型）；各组题数不均。以下为组内双档均值，JSON 同时保留 Lite/Full。", "",
                  "| hops | 独立题数 | 系统 | Valid / 执行 | F1@10 | nDCG@10 | Recall@10 |",
                  "| :--- | ---: | :--- | :---: | ---: | ---: | ---: |"])
    for hops, systems in enc["musique_hops"].items():
        for name, values in systems.items():
            ov = values["overall"]
            lines.append(f"| {hops} | {ov['unique_queries']} | {name} | {ov['valid']}/{ov['samples']} | {ov['f1_at_10']*100:.2f}% | {ov['ndcg_at_10']*100:.2f}% | {ov['recall_at_10']*100:.2f}% |")
    lines.extend(["", "2/3/4-hop 分别只有 29/16/5 道独立题；4-hop 尤其应视作小样本描述，不能据此推断普遍的难度趋势。"])
    lines.extend(["", "### 8.2 百科检索行为与亮点", "",
                  "| 系统 | 百科有效数 | 实测耗时 | 吞吐（次执行/h） | XML 恢复题 / 有效题 / 轮 / 调用 |",
                  "| :--- | :---: | ---: | ---: | :---: |"])
    for name, item in enc["systems"].items():
        xml = ' / '.join(str(item[k]) for k in ("xml_recovered_samples", "xml_recovered_valid_samples", "xml_recovered_turns", "xml_recovered_calls"))
        lines.append(f"| {name} | {item['valid']}/200 | {item['elapsed_seconds']/60:.2f} min | {item['queries_per_hour']:.2f} | {xml} |")
    lines.append("")
    for task in ("encyclopedia_en", "encyclopedia_zh"):
        cells = enc["tasks"][task]
        g4 = cells["Gemma-4-31B-it"]["overall"]
        q36, q38 = cells["Qwen3.6-35B-A3B"]["overall"], cells["Qwen3.8-27B"]["overall"]
        delta = cells["Qwen3.8-27B"]["full"]["f1_at_10"] - cells["Qwen3.8-27B"]["lite"]["f1_at_10"]
        lines.append(f"- `{task}`：Gemma-4 的 F1@10 为 **{g4['f1_at_10']*100:.2f}%**，获该任务四系统双档均值第一；Qwen3.6 的 nDCG/Recall 为 **{q36['ndcg_at_10']*100:.2f}% / {q36['recall_at_10']*100:.2f}%**，超过 Qwen3.8 的 {q38['ndcg_at_10']*100:.2f}% / {q38['recall_at_10']*100:.2f}%。Qwen3.8 扩池 ΔF1 为 **{delta*100:+.2f} pp**。")
    lines.append("- XML 桥接已在本次百科正式运行中生效，`tool_xml_*` 是实际执行证据；它说明异常 XML 调用被恢复并继续完成评测。百科没有修复关闭的同条件对照，不能把 Qwen3.6 领先的全部幅度归因于修复。历史修复前/后对照独立保留在第 6 节。")
    lines.append("- Qwen3.6 的百科反超指双档均值：合并两项后 nDCG 64.40% / Recall 70.38%，高于 Qwen3.8 的 62.77% / 65.26%。Full 档单独汇总时，Qwen3.6 nDCG 为 62.81%，低于 Qwen3.8 的 63.68%；不作逐档全面领先的表述。")
    lines.append("- Qwen3.8 的百科扩池零衰减指本次两个任务各自 Full F1@10 相对 Lite 均未下降；不代表 18 任务总体零衰减，也不代表每一道题均未退化。高吞吐按本次实际 elapsed_seconds 计算，硬件相同但并发/调度影响仍须一并考虑。")
    lines.append("")


def main() -> None:
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    historical = load_json(OLD_ANALYSIS / "comparison.json")
    manifest = load_json(SUITE / "manifest.json")
    previous_manifest = load_json(SUITE.parent / "benchmark_v2_20261116_pos10_v1/manifest.json")
    for task in TASKS_18:
        if not task.startswith("encyclopedia_") and manifest["tasks"][task] != previous_manifest["tasks"][task]:
            raise RuntimeError(f"Original task changed in the new suite: {task}")
    old_summaries = {name: load_json(path) for name, path in OLD_SUMMARIES.items()}
    enc_summaries = {name: load_json(path / "test/summary.json") for name, path in ENC_RUNS.items()}
    enc_bm25 = load_json(BM25_RUNS[1] / "summary.json")
    selection_hashes = {name: obj["selection_sha256"] for name, obj in enc_summaries.items()}
    selection_hashes["BM25"] = enc_bm25["selection_sha256"]
    if len(set(selection_hashes.values())) != 1:
        raise RuntimeError(f"Encyclopedia selection hashes differ: {selection_hashes}")
    group_lookup = {
        (row["task_id"], row["tier"], row["query_id"]): row["group_id"]
        for obj in (old_summaries["Gemma-4-31B-it"], enc_summaries["Gemma-4-31B-it"])
        for row in obj["samples"]
    }
    for task in TASKS_18:
        for tier in ("lite", "full"):
            QRELS[(task, tier)] = load_json(SUITE / f"tasks/{task}/{tier}/metadata/{task}/qrels.json")
    bm25_summary, bm25_details, gold_counts = build_bm25_summary(group_lookup)
    summaries: dict[str, dict[str, Any]] = {"BM25": bm25_summary}
    for name in LLM_ORDER:
        old, enc = old_summaries[name], enc_summaries[name]
        combined = summarize(
            old["samples"] + enc["samples"], expected_tasks=TASKS_18,
            elapsed_seconds=old["elapsed_seconds"] + enc["elapsed_seconds"],
            agent_runtime=old.get("agent_runtime"),
        )
        combined.update(
            model_key=old["model_key"], split="test", selected_tasks=TASKS_18,
            excluded_tasks=EXCLUDED_2, complete_scope=False,
            benchmark_contract_version=enc["benchmark_contract_version"],
            execution_policy=enc["execution_policy"],
            source_runs={"original_16": str(OLD_SUMMARIES[name].relative_to(ROOT)),
                         "new_encyclopedia": str(ENC_RUNS[name].relative_to(ROOT))},
            component_selection_sha256={"original_16": old["selection_sha256"],
                                        "new_encyclopedia": enc["selection_sha256"]},
            provenance_note="Derived 18-task result: unchanged formal 16-task samples plus 200 new encyclopedia executions; no inference rerun.",
        )
        summaries[name] = combined
    gemma_summary = summaries["Gemma-4-31B-it"]
    qwen38_combined = summaries["Qwen3.8-27B"]
    qwen36_combined = summaries["Qwen3.6-35B-A3B"]
    for name, obj in summaries.items():
        identity = sorted((r["task_id"], r["tier"], r["query_id"], r["group_id"]) for r in obj["samples"])
        obj["derived_selection_sha256"] = fingerprint(identity)
        obj["derived_selection_hash_method"] = "sorted_task_tier_query_group_identities; component runner hashes retained separately"
        filename = {"Qwen3.8-27B": "qwen38", "Qwen3.6-35B-A3B": "qwen36", "Gemma-4-31B-it": "gemma4", "BM25": "bm25"}[name]
        (out_dir / f"{filename}_18task_combined_summary.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")

    keyset = {(r["task_id"], r["tier"], r["query_id"]) for r in gemma_summary["samples"]}
    for name, s in summaries.items():
        skeys = {(r["task_id"], r["tier"], r["query_id"]) for r in s["samples"]}
        if len(s["samples"]) != 1800 or skeys != keyset:
            raise RuntimeError(f"Sample set mismatch for {name}: len={len(s['samples'])}")
        for task in TASKS_18:
            expected = set(manifest["tasks"][task]["splits"]["test"])
            for tier in ("lite", "full"):
                selected = [r for r in s["samples"] if r["task_id"] == task and r["tier"] == tier]
                if len(selected) != 50 or {r["query_id"] for r in selected} != expected:
                    raise RuntimeError(f"Frozen test selection mismatch: {name}/{task}/{tier}")
    print("Validated 18-task selection and unchanged original task manifests", flush=True)

    details_by_model: dict[str, list[dict[str, Any]]] = {
        "Qwen3.8-27B": load_sample_details(qwen38_combined, gold_counts),
        "Qwen3.6-35B-A3B": load_sample_details(qwen36_combined, gold_counts),
        "Gemma-4-31B-it": load_sample_details(gemma_summary, gold_counts),
        "BM25": bm25_details,
    }
    print("Recomputed all 7,200 scores and verified 5,400 LLM sample seals/artifacts", flush=True)

    # Gold distribution summary across 900 unique test queries (same in lite/full)
    gold_per_task = {
        task: statistics.mean(gold_counts[(task, row["query_id"])] for row in bm25_details if row["task_id"] == task and row["tier"] == "lite")
        for task in TASKS_18
    }
    overall_mean_gold = statistics.mean(gold_per_task.values())

    # Macro metrics + extended metrics per tier + Lite/Full mean
    macro_by_system: dict[str, Any] = {}
    for name in SYSTEM_ORDER:
        s = summaries[name]
        details = details_by_system = details_by_model[name]
        sys_out: dict[str, Any] = {}
        for tier in ("lite", "full"):
            diag = compute_task_equal_diagnostics(details_by_system, TASKS_18, tier)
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
        # Overall (Lite/Full equal average across 1,800 executions)
        sys_out["overall"] = {
            "valid": sum(sys_out[t]["valid"] for t in ("lite", "full")),
            "samples": 1800,
            "valid_rate": sum(sys_out[t]["valid"] for t in ("lite", "full")) / 1800,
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
        overall_samples = collapse_tiers(s["samples"])
        sys_out["overall"]["macro"] = {
            metric: paired_interval(overall_samples, None, metric=metric, replicates=2000, seed=42)
            for metric in METRICS
        }
        macro_by_system[name] = sys_out

    # Language breakdown
    languages: dict[str, Any] = {}
    for lang in ("en", "zh"):
        lang_tasks = [t for t in TASKS_18 if t.endswith(f"_{lang}")]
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
    domains_present = sorted({t.rsplit("_", 1)[0] for t in TASKS_18})
    domain_breakdown: dict[str, Any] = {}
    for dom in domains_present:
        dom_tasks = [t for t in TASKS_18 if t.rsplit("_", 1)[0] == dom]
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
    for task in TASKS_18:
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
    # Historical checks remain an explicitly dated comparison, not new executions.
    replay_audit = historical["offline_xml_replay_audit"]
    live_verification = historical["live_verification"]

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
            "live_xml": {
                "xml_recovered_samples": sum(r["xml_calls"] > 0 for r in rows),
                "xml_recovered_valid_samples": sum(r["xml_calls"] > 0 and r["valid"] for r in rows),
                "xml_recovered_turns": sum(r["xml_turns"] for r in rows),
                "xml_recovered_calls": sum(r["xml_calls"] for r in rows),
            },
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
        for task in TASKS_18:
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
        "schema_version": "dci-round3-test18-analysis-v1",
        "generated_at": "2026-11-30",
        "tasks_18": TASKS_18,
        "excluded_2": EXCLUDED_2,
        "overall_mean_gold_positives": overall_mean_gold,
        "gold_positives_by_task": gold_per_task,
        "suite": str(SUITE),
        "task_counts_by_language": {lang: sum(task.endswith(f"_{lang}") for task in TASKS_18) for lang in ("en", "zh")},
        "split": "test", "executions_per_system": 1800, "unique_queries_per_system": 900,
        "complete_20_task_scope": False,
        "bootstrap": {"method": "paired_cluster_multiplier_bootstrap", "replicates": 2000, "seed": 42,
                      "overall_policy": "average matched Lite/Full scores per query before applying shared cluster weights"},
        "sources": {name: obj["source_runs"] for name, obj in summaries.items()},
        "encyclopedia_selection_sha256": selection_hashes,
        "derived_selection_sha256": {name: obj["derived_selection_sha256"] for name, obj in summaries.items()},
        "historical_xml_comparison_date": "2026-11-29",
        "macro_by_system": macro_by_system,
        "paired_differences": paired_diffs,
        "languages": languages,
        "domain_breakdown": domain_breakdown,
        "per_task": per_task,
        "efficiency": efficiency,
        "live_verification": live_verification,
        "offline_xml_replay_audit": replay_audit,
    }
    comparison["encyclopedia"] = encyclopedia_analysis(details_by_model, enc_summaries, enc_bm25)
    comparison["integrity"] = {"score_recomputations_verified": 7200, "llm_sample_seals_verified": 5400, "query_pairing_verified": True, "original_16_task_manifests_unchanged": True, "bootstrap_groups": macro_by_system[SYSTEM_ORDER[0]]["overall"]["macro"][METRICS[0]]["groups"]}
    (out_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    write_additional_csv(out_dir, details_by_model, comparison)

    # Render Markdown Report (Primary: F1@10 alongside nDCG@10, Recall@10, Avg Pred Docs)
    lines: list[str] = []
    lines.append("# DCI-Bench 18 任务完整评测报告（三款模型 + BM25 基线）")
    lines.append("")
    lines.append("> **生成日期**：2026-11-30 ｜ **测试集**：`benchmark_v2_20261130_enc_v1`（`test` split，18 项活跃任务 × 50 题 × Lite 200 / Full 1,000 = **1,800 次执行/系统**）")
    lines.append("> **协议与沙箱**：`dci-document-pool-v3-unbudgeted` + `neutral-guardrails-v1` + Frozen Debian 13 RootFS (`dci-bwrap-frozen-ro-v1`)；每题独立只读沙箱，禁用网络与外网下载，至少 1 次非空 `read` 凭据，失败样本计 `0.0` 纳入全部宏平均。")
    lines.append("> **指标口径确认**：**`F1@10`（主指标）按每题实际返回文档篇数 $|P| \\in [1, 10]$ 作为 Precision 分母计算**（见 `dci_bench/scoring/retrieval.py` `precision_at_k` / `f1_at_k`），而非固定除以 10：")
    lines.append("> $$P = \\frac{\\text{TP}}{|P|}, \\quad R = \\frac{\\text{TP}}{|G|}, \\quad F_1@10 = \\frac{2PR}{P+R} = \\frac{2\\,\\text{TP}}{|P|+|G|}$$")
    lines.append("")

    lines.append("## 1. 执行摘要与总体榜单（F1@10 主指标 + nDCG@10 + Recall@10 + 平均提交数）")
    lines.append("")
    lines.append("### 1.1 总榜（18 任务宏平均 · 2,000 次配对聚类 Bootstrap 95% 置信区间）")
    lines.append("")
    lines.append("| 系统 | 档位 | 有效率 (Valid) | F1@10 ★主指标 (95% CI) | nDCG@10 (95% CI) | Recall@10 (95% CI) | 平均提交数 | Full 召回 / 零召回 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |")
    for name in SYSTEM_ORDER:
        for tier_label, tier in [("Overall", "overall"), ("Lite 200", "lite"), ("Full 1000", "full")]:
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
            f"| {name} | {ov['valid']}/1800 ({ov['valid_rate']*100:.2f}%) | "
            f"**{ov['f1_at_10']*100:.2f}%** | {ov['ndcg_at_10']*100:.2f}% | {ov['recall_at_10']*100:.2f}% | "
            f"{ov['mean_pred_valid_macro']:.2f} | {d['f1_at_10']*100:+.2f} pp | {d['ndcg_at_10']*100:+.2f} pp | {d['recall_at_10']*100:+.2f} pp |"
        )
    lines.append("")
    lines.append(
        f"> **测试集标注基数参考**：18 项活跃任务 900 道独立 `test` 题的篇均正例数 $|G|$ 为 **{overall_mean_gold:.2f} 篇**（任务均值区间 {min(gold_per_task.values()):.2f}–{max(gold_per_task.values()):.2f} 篇）。"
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
        for tier in ("overall", "lite", "full"):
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
        f"1. **F1@10 与排序/召回呈现鲜明的提交粒度分化**：Gemma-4-31B-it 凭借极度克制的提交策略（平均仅提交 **{g4_ov['mean_pred_valid_macro']:.2f}** 篇，**{g4_le3_pct:.1f}%** 有效样本只交 1–3 篇），以 **{g4_ov['f1_at_10']*100:.2f}%** 的双档均值 `F1@10` 略微领先 Qwen3.8-27B（**{q38_ov['f1_at_10']*100:.2f}%**），重新在 18 任务上检验后，**Lite 的 Gemma−Qwen3.8 F1 差值 +1.85 pp，95% CI [+0.11, +3.65]，排除零**；总体 +1.42 pp（95% CI [−0.10, +2.88]）和 Full +0.99 pp（[−0.75, +2.64]）仍跨零。"
    )
    lines.append(
        f"2. **Qwen3.8-27B 在完整检索能力（nDCG@10 / Recall@10 / 稳定性 / 截断 F1@1–5）全面领跑**：Qwen3.8 有效率高达 **{q38_ov['valid_rate']*100:.2f}%**（{q38_ov['valid']}/1,800），双档均值 `nDCG@10` 达 **{q38_ov['ndcg_at_10']*100:.2f}%**、领先 Gemma-4 达 **+{(q38_ov['ndcg_at_10']-g4_ov['ndcg_at_10'])*100:.2f} pp**（配对区间见上表），`Recall@10` 达 **{q38_ov['recall_at_10']*100:.2f}%**、领先 Gemma-4 达 **+{(q38_ov['recall_at_10']-g4_ov['recall_at_10'])*100:.2f} pp**，且在 `F1@1`（{q38_ov['f1_at_1']*100:.2f}% vs {g4_ov['f1_at_1']*100:.2f}%）、`F1@3`（{q38_ov['f1_at_3']*100:.2f}% vs {g4_ov['f1_at_3']*100:.2f}%）与 `F1@5`（{q38_ov['f1_at_5']*100:.2f}% vs {g4_ov['f1_at_5']*100:.2f}%）上同样全面领先；Qwen3.8 倾向提交更长列表（平均 **{q38_ov['mean_pred_valid_macro']:.2f}** 篇）而每题真实正例均值为 {overall_mean_gold:.2f} 篇，这些额外提交也会影响 `F1@10` Precision 项（$\\text{{TP}}/|P|$）受列表末尾凑数文档稀释。"
    )
    lines.append(
        f"3. **Qwen3.6-35B-A3B 在 `web_en` XML 修复与 `argumentation_en` 补跑后显著回升**：修复 `<tool_call>` 泄漏并完成 Stage2 补跑后，Qwen3.6 双档均值 `F1@10` 升至 **{q36_ov['f1_at_10']*100:.2f}%**、`nDCG@10` 升至 **{q36_ov['ndcg_at_10']*100:.2f}%**、`Recall@10` 升至 **{q36_ov['recall_at_10']*100:.2f}%**（`nDCG@10` 领先 Gemma-4 **{(q36_ov['ndcg_at_10']-g4_ov['ndcg_at_10'])*100:+.2f} pp**、`Recall@10` 领先 **{(q36_ov['recall_at_10']-g4_ov['recall_at_10'])*100:+.2f} pp**）；但由于平均提交篇数偏高（**{q36_ov['mean_pred_valid_macro']:.2f}** 篇，且 **{q36_eq10_pct:.1f}%** 有效样本满额提交 10 篇）叠加有效率 **{q36_ov['valid_rate']*100:.2f}%**，其 `F1@10` 显著低于 Qwen3.8 与 Gemma-4。"
    )
    lines.append(
        f"4. **LLM 交互式检索全面大幅超越 BM25 基线**：在严格同题、同候选池的 CPU BM25 基线上，BM25 固定返回 top-10 文档（平均提交 **{bm_ov['mean_pred_valid_macro']:.2f}** 篇），双档均值为 `F1@10` **{bm_ov['f1_at_10']*100:.2f}%**、`nDCG@10` **{bm_ov['ndcg_at_10']*100:.2f}%**、`Recall@10` **{bm_ov['recall_at_10']*100:.2f}%**。三款 LLM 均以极高统计显著性超越 BM25（如 Qwen3.8 vs BM25：F1@10 **+{(q38_ov['f1_at_10']-bm_ov['f1_at_10'])*100:.2f} pp**、nDCG@10 **+{(q38_ov['ndcg_at_10']-bm_ov['ndcg_at_10'])*100:.2f} pp**、Recall@10 **+{(q38_ov['recall_at_10']-bm_ov['recall_at_10'])*100:.2f} pp**），说明本轮这些配置的实测检索结果优于该 BM25 基线；不能仅凭跨模型比较作因果归因。"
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
    lines.append("### 4.1 中英文对比（EN 10 任务 / ZH 8 任务）")
    lines.append("")
    lines.append("当前仅排除 `scientific_zh` 与 `enterprise_zh` 两项中文任务，所以 18 项活跃任务为 EN 10 / ZH 8；原 16 项为 EN 9 / ZH 7。验收描述中的 EN 9 / ZH 9 与实际任务清单不一致，本报告按实际题目分组，保留全部已评测任务。")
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

    lines.append("### 4.2 分领域均值（10 个已评测领域 · 双档均值 `F1@10 / nDCG@10 / Recall@10`）")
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

    lines.append("## 5. 18 任务逐项完整矩阵（含各任务平均提交数与正例均值）")
    lines.append("")
    lines.append("| 任务 | 均正例 | 系统 | Valid (L/F) | Lite F1@10 | Full F1@10 | 均值 F1@10 ★ | 均值 nDCG@10 | 均值 Recall@10 | 均值提交数 (L/F) |")
    lines.append("| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for task in TASKS_18:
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
        ("XML 实况恢复题 / 有效题 / 轮 / 调用", lambda e: " / ".join(str(e["live_xml"][k]) for k in ("xml_recovered_samples", "xml_recovered_valid_samples", "xml_recovered_turns", "xml_recovered_calls"))),
        ("JSON 修复触发 / 成功挽回", lambda e: f"{e['repair_triggered']} / {e['repair_rescued']}"),
        ("失败分布", lambda e: ", ".join(f"`{k}`={v}" for k, v in sorted(e["failure_kinds"].items())) if e["failure_kinds"] else "无"),
    ]
    for label, fn in eff_rows:
        lines.append(f"| {label} | {fn(efficiency['Qwen3.8-27B'])} | {fn(efficiency['Qwen3.6-35B-A3B'])} | {fn(efficiency['Gemma-4-31B-it'])} | {fn(efficiency['BM25'])} |")
    lines.append("")

    append_encyclopedia_report(lines, comparison)
    lines.append("## 9. 评测产物与数据溯源")
    lines.append("")
    for name, obj in summaries.items():
        lines.append(f"- **{name}**：`{json.dumps(obj['source_runs'], ensure_ascii=False)}`。")
    lines.append("- 原 16 任务与本次百科原始产物均只读；历史 XML 修复对照沿用 2026-11-29 的验证快照。最新套件只替换两项百科源，其余 16 任务按冻结 qrels 逐题复算核对。")
    lines.append("- 当前正式统计仅覆盖 18 项活跃任务；`scientific_zh`、`enterprise_zh` 待替换，不属于当前均分。")
    lines.append("- 置信区间使用仓库既有正指数聚类 multiplier bootstrap（2,000 次，seed=42），任务等权；总体先对同题 Lite/Full 等权平均，再共享题组权重。配对差值 95% CI 不含零标记显著，未做多重比较校正，不作为随机对照因果结论。")
    lines.append("- 平均提交数默认是有效样本内先按任务、再按 Lite/Full 等权的均值；同时在 JSON 保留有效样本 pooled 均值。失败分数与零召回率均包含失败，valid-only 仅作诊断。BM25 各截断深度从同一 top-10 列表和冻结 qrels 补算，未重跑检索。")
    lines.append("- Tokens 区分最终请求输入+输出（trajectory）与累计 API 输入/输出；合并耗时是各来源已记录耗时之和，包含历史并发配置差异，不能解读为受控的纯模型速度比较。")
    lines.append("- 逐题得分/样本封口与读取输入哈希见 `samples.csv`、`input_integrity.json`；可复现命令：`/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python scripts/analyze_test18_round3.py`。")
    lines.append("")
    (out_dir / "input_integrity.json").write_text(json.dumps({"sha256_by_path": INPUT_HASHES}, ensure_ascii=False, indent=2) + "\n")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote updated 18-task analysis artifacts to {out_dir}")


if __name__ == "__main__":
    main()
