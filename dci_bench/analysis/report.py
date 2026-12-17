"""Publish versioned, self-contained Chinese reports from verified offline jobs."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
import os
from pathlib import Path
from statistics import mean
from uuid import uuid4

from dci_bench.analysis.charts import chart_svgs, ordered
from dci_bench.analysis.common import (
    content_hash, file_hash, implementation_hash, read_json,
    write_json, write_jsonl, write_text,
)
from dci_bench.analysis.findings import import_finding, load_findings
from dci_bench.analysis.narrative import executive_summary, render_report
from dci_bench.analysis.portal import build_portal
from dci_bench.analysis.semantics import reliability_tables
from dci_bench.models.display import display_model_names
from dci_bench.analysis.workflow import CATALOG, job_context, job_status, load_snapshot, status

__all__ = ["annotation_quality", "import_finding", "merge", "validate_report"]


def annotation_quality(directory: Path, plan: dict, accepted: list[dict], *,
                       tables: dict | None = None) -> dict:
    """Summarize original independent agreement before adjudication and amendments."""
    if tables is None or "reviewed_packets" not in tables:
        tables = reliability_tables(directory, plan)
    reviewed = tables["reviewed_packets"]
    groups = {}
    for name, random_review in (("random", True), ("additional", False)):
        rows = [row for row in reviewed if row["random_review"] == random_review]
        count = sum(row["calls"] for row in rows)
        matched = sum(row["matched_calls"] for row in rows)
        fractions = [row["matched_calls"] / row["calls"] for row in rows if row["calls"]]
        groups[name] = {
            "packets": len(rows), "calls": count, "matched_calls": matched,
            "call_agreement": matched / count if count else None,
            "mean_packet_agreement": mean(fractions) if fractions else None,
            "strategy_set_agreement": mean(row["strategy_set_agrees"] for row in rows) if rows else None,
        }
    return {
        "planned_packets": len(plan["annotations"]),
        "planned_random_reviews": sum(row["review_required"] for row in plan["annotations"]),
        "independently_reviewed_packets": len(reviewed),
        "adjudicated_packets": sum(row["adjudicated"] for row in reviewed),
        "accepted_calls": len(accepted),
        "accepted_confidence": dict(Counter(row["confidence"] for row in accepted)),
        "initial_agreement": groups,
        **{key: tables[key] for key in ("reviewed_packets", "reliability", "strategy_reliability",
                                        "intent_confusion_matrix")},
        "interpretation": "原始一致率衡量裁定、勘误前的标注一致性，不能衡量准确率。定向复核不能估计总体信度。",
    }


def _previous_coverage(previous: Path, snapshot_id: str, replicates: int) -> dict:
    # An archived A–G report belongs to its own implementation, even when the
    # current statistics have changed. Check the original publication receipt.
    for receipt in sorted((previous / "reports").glob("*/_COMPLETE")):
        path = receipt.parent / "coverage.json"
        if receipt.parent.is_symlink():
            continue
        if file_hash(path) != read_json(receipt)["artifacts"]["coverage.json"]:
            raise ValueError(f"Previous report coverage changed: {path}")
        data = read_json(path)
        if data["snapshot_id"] == snapshot_id and data["complete"]:
            return data
    return status(previous, replicates=replicates)


def _comparison(before: list[dict], after: list[dict], old: dict, current: dict) -> dict:
    def identity(row):
        return row["task"], row["tier"], row["query_id"], content_hash(row["data_identity"])

    by_model = defaultdict(lambda: ({}, {}))
    for index, cohort in enumerate((before, after)):
        for row in cohort:
            by_model[row["model"]][index][identity(row)] = row["metrics"]

    def task_mean(rows, metric):
        values = defaultdict(list)
        for (task, *_), metrics in rows.items():
            if metrics.get(metric) is not None:
                values[task].append(metrics[metric])
        return mean(mean(group) for group in values.values()) if values else None

    changes = []
    for model, (left, right) in sorted(by_model.items()):
        shared = left.keys() & right.keys()
        for scope in ("all_available", "matched_data"):
            if scope == "matched_data":
                left, right = ({k: rows[k] for k in shared} for rows in (left, right))
            for metric in ("f1_at_10", "precision_at_10", "recall_at_10", "ndcg_at_10"):
                a, b = task_mean(left, metric), task_mean(right, metric)
                changes.append({
                    "model": model, "scope": scope, "metric": metric,
                    "before_n": len(left), "after_n": len(right), "before": a, "after": b,
                    "delta": b - a if a is not None and b is not None else None,
                })
    old_ids = {row["sample_id"] for row in before}
    new_ids = {row["sample_id"] for row in after}
    keys = ("complete", "completed_jobs", "samples")
    return {
        "previous_snapshot": old["snapshot_id"], "current_snapshot": current["snapshot_id"],
        "retained_samples": len(old_ids & new_ids), "added_samples": len(new_ids - old_ids),
        "removed_or_changed_samples": len(old_ids - new_ids),
        "coverage_before": {k: old.get(k) for k in keys}, "coverage_after": {k: current.get(k) for k in keys},
        "metric_changes": changes,
        "interpretation": "分别比较全部执行及任务、档位、题号、数据标识一致的交集。任务组成变化会影响总均值。",
    }


def _export_tables(output: Path, results: dict) -> None:
    for key, result in results.items():
        # Keep complete machine-readable statistics in the report. Compact JSON
        # reduces the space needed for per-pair and per-execution records.
        write_text(output / f"{key}.json",
                   json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        for table, rows in result["tables"].items():
            buffer = io.StringIO(newline="")
            keys = sorted({k for row in rows for k in row})
            writer = csv.DictWriter(buffer, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                                 for k, v in row.items()})
            write_text(output / f"{key}-{table}.csv", buffer.getvalue())


def _figures(output: Path, overview: list[dict], tables: dict) -> list[str]:
    figures = chart_svgs(overview, tables)
    for name, svg in figures.items():
        write_text(output / name, svg)
    return list(figures)


def validate_report(output: Path, snapshot_id: str) -> dict:
    receipt = read_json(output / "_COMPLETE")
    for name, digest in receipt["artifacts"].items():
        path = output / name
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError(f"Published report artifact changed: {name}")
    manifest = read_json(output / "manifest.json")
    if manifest["snapshot_id"] != snapshot_id or manifest["report_id"] != output.resolve().name:
        raise ValueError("Report belongs to a different snapshot or publication")
    return {"report_id": manifest["report_id"], "artifacts_checked": len(receipt["artifacts"]),
            "complete": manifest["complete"]}


def _publish_latest(output: Path) -> None:
    latest = output.parent / "latest"
    if latest.is_symlink() and latest.readlink() == Path(output.name):
        return
    if latest.exists() and not latest.is_symlink():
        raise FileExistsError(f"Refusing to replace non-symlink: {latest}")
    temporary = latest.with_name(f".latest-{uuid4().hex}")
    temporary.symlink_to(output.name, target_is_directory=True)
    os.replace(temporary, latest)


def merge(directory: Path, *, replicates: int = 2000, allow_partial: bool = False,
          previous: Path | None = None) -> dict:
    context = job_context(directory, replicates=replicates, verify=True, include_behaviors=False)
    plan, samples, _, annotations, annotation_coverage, _ = context
    coverage = job_status(directory, *context, verified=True)
    if not coverage["complete"] and not allow_partial:
        raise ValueError("Coverage is incomplete; finish pending work or explicitly use --allow-partial")
    snapshot_id = plan["snapshot_id"]
    findings = load_findings(directory, snapshot_id)
    paths, result_inputs = {}, []
    for job in coverage["jobs"]:
        path = Path(job["result_path"])
        job["result_path"] = path.relative_to(directory).as_posix()
        job["root"] = "analysis-dir"
        _, job["name"], job["boundary"] = CATALOG[job["analysis_id"]]
        job.pop("input_sample_ids", None)
        job.pop("output_directory", None)
        if path.is_file():
            paths[job["analysis_id"]] = path
            result_inputs.append({"root": "analysis-dir", "path": job["result_path"], "sha256": file_hash(path)})
    coverage["annotations"] = [{k: v for k, v in row.items() if k != "packet"} for row in annotation_coverage]
    change = None
    if previous is not None:
        old, old_samples = load_snapshot(previous)
        old_scope = _previous_coverage(previous, old["snapshot_id"], replicates)
        change = _comparison(old_samples, samples, old_scope, coverage)

    version = implementation_hash("report.py", "findings.py", "narrative.py", "charts.py", "chart_slices.py",
                                  "../models/display.py", "portal.py", "trajectory.py",
                                  "web/portal.js", "web/portal.css", "web/portal.html")
    report_id = content_hash([version, snapshot_id, coverage, result_inputs, findings, change])[:20]
    output = directory / "reports" / report_id
    reused = (output / "_COMPLETE").exists()
    if reused:
        validate_report(output, snapshot_id)
    else:
        results = {key: read_json(path) for key, path in paths.items()}
        tables = {key: result["tables"] for key, result in results.items()}
        if "annotation_coverage" in tables.get("C", {}):
            tables["C"]["annotation_coverage"] = coverage["annotations"]
        efficiency = {r["model"]: r for r in tables.get("F", {}).get("model_efficiency", [])}
        overview = ordered([{**efficiency.get(r["model"], {}), **r}
                            for r in tables.get("A", {}).get("baseline_fair_comparison", [])])
        quality = annotation_quality(directory, plan, annotations, tables=tables.get("C"))
        write_json(output / "coverage.json", coverage)
        write_json(output / "annotation-quality.json", quality)
        write_json(output / "overview.json", overview)
        write_jsonl(output / "findings.jsonl", findings)
        if change:
            write_json(output / "changes.json", change)
        _export_tables(output, results)
        figures = _figures(output, overview, tables)
        summary = executive_summary(overview, tables)
        for card in findings:
            if card.get("reader_title") and card["scope_level"] == "cohort_final" and not card.get("superseded_by"):
                summary.append({"title": card["reader_title"], "text": card["statement"],
                                "view": "trajectories" if card["analysis_id"] in ("B", "C") else "leaderboard",
                                "highlight": True})
        report = render_report(overview, results, findings, quality, coverage, change, figures, summary,
                               seed=plan["seed"], replicates=replicates)
        write_text(output / "report.md", display_model_names(report))
        write_json(output / "manifest.json", {
            "report_id": report_id, "snapshot_id": snapshot_id, "complete": coverage["complete"],
            "implementation": version, "job_inputs": result_inputs,
            "finding_ids": [r["finding_id"] for r in findings], "changes": change,
            "seed": plan["seed"], "replicates": replicates, "multiple_comparisons_adjusted": False,
        })
        build_portal(output, overview, tables, summary, plan, samples, annotations, annotation_coverage,
                     coverage, replicates=replicates)
        artifacts = {path.relative_to(output).as_posix(): file_hash(path)
                     for path in sorted(output.rglob("*")) if path.is_file() and not path.name.startswith(".")}
        write_json(output / "_COMPLETE", {"artifacts": artifacts})
    if coverage["complete"]:
        _publish_latest(output)
    return {"report_id": report_id, "report": str(output / "report.md"), "portal": str(output / "index.html"),
            "reader": str(output / "reader.html"), "complete": coverage["complete"], "reused": reused}
