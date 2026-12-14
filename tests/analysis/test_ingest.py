import hashlib
import json
from pathlib import Path

from dci_bench.analysis.ingest import discover_cells, inspect_cell
from dci_bench.results.protocol import build_sample_result, sha256_file
from dci_bench.scoring.retrieval import score_query, zero_metrics


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _fixture_data(root: Path, *, task: str = "toy", tier: str = "lite") -> Path:
    task_root = root / "tasks" / task
    metadata = task_root / tier / "metadata" / task
    _write_json(
        task_root / "splits.json",
        {
            "query_ids": {"test": ["q1"]},
            "query_groups": {"q1": "group-1"},
            "domain": "toy",
            "language": "en",
            "translated": False,
        },
    )
    metadata.mkdir(parents=True, exist_ok=True)
    (metadata / "queries.jsonl").write_text('{"_id":"q1","text":"find alpha"}\n', encoding="utf-8")
    _write_json(metadata / "qrels.json", {"q1": {"d1": 1, "d2": 0}})
    _write_json(
        metadata / "candidate_pools.json",
        {"pools": {"q1": {"candidate_doc_ids": ["d1", "d2"]}}},
    )
    _write_json(
        metadata / "file_inventory.json",
        {
            "corpus/d1.md": {"alias": "d1", "bytes": 10},
            "corpus/d2.md": {"alias": "d2", "bytes": 20},
        },
    )
    return root


def _canonical_cell(
    results_root: Path,
    data_root: Path,
    *,
    valid: bool = True,
    model: str = "BM25",
    task: str = "toy",
    tier: str = "lite",
) -> Path:
    cell = results_root / "runs" / model / "test" / task / tier
    cell.mkdir(parents=True, exist_ok=True)
    qrels = {"d1": 1.0, "d2": 0.0}
    ranking = ["d1", "d2"] if valid else []
    metrics = zero_metrics((10,), gold_k=1) if not valid else score_query({"ranked_doc_ids": ranking}, qrels, k=10)
    prediction = {
        "query_id": "q1",
        "ranked_doc_ids": ranking,
        "valid_output": valid,
        "task_id": task,
        "tier": tier,
        "split": "test",
        "metrics": metrics,
    }
    predictions_path = cell / "predictions.jsonl"
    predictions_path.write_text(json.dumps(prediction, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "dci-benchmark-v2-summary",
        "model": model,
        "model_kind": "bm25",
        "task_id": task,
        "split": "test",
        "tier": tier,
        "total_queries": 1,
        "valid_queries": int(valid),
        "invalid_queries": int(not valid),
        "valid_rate": float(valid),
    }
    summary_path = cell / "summary.json"
    _write_json(summary_path, summary)
    marker = {
        "schema_version": "dci-cell-result-v1",
        "model": model,
        "task_id": task,
        "split": "test",
        "tier": tier,
        "artifacts_sha256": {
            "summary.json": sha256_file(summary_path),
            "predictions.jsonl": sha256_file(predictions_path),
        },
    }
    _write_json(cell / "_COMPLETE", marker)
    return cell


def _llm_cell(results_root: Path, data_root: Path) -> Path:
    cell = results_root / "runs" / "api-model" / "test" / "toy" / "lite"
    sample_root = cell / "samples" / "~q~71"
    sample_root.mkdir(parents=True, exist_ok=True)
    final_path = sample_root / "final.json"
    trace_path = sample_root / "trace.json"
    final_path.write_text("{}", encoding="utf-8")
    trace_path.write_text("{}", encoding="utf-8")
    qsha = hashlib.sha256(b"find alpha").hexdigest()
    qrels = {"d1": 1.0, "d2": 0.0}
    score = score_query({"ranked_doc_ids": ["d1"]}, qrels, k=10)
    sample_result = build_sample_result(
        run_id="run-1",
        task="toy",
        query_id="q1",
        query_sha256=qsha,
        valid_output=True,
        ranked_doc_ids=["d1"],
        metric_ks=[10],
        metrics={key: value for key, value in score.items() if "_at_" in key},
        usage={
            "available": True,
            "input_tokens": 3,
            "output_tokens": 2,
            "total_tokens": 5,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "by_model": {},
        },
        timing={
            "started_at": "2026-01-01T00:00:00Z",
            "ended_at": "2026-01-01T00:00:01Z",
            "wall_time_seconds": 1.0,
            "working_time_seconds": 1.0,
        },
        execution={"agent_steps": 1, "tool_calls": 0, "model_calls": 1, "repair_attempts": 0, "repair_reasons": []},
        artifacts={
            "final": {"path": "~q~71/final.json", "sha256": sha256_file(final_path)},
            "trace": {"path": "~q~71/trace.json", "sha256": sha256_file(trace_path)},
        },
    )
    result_path = sample_root / "result.json"
    _write_json(result_path, sample_result)
    _write_json(
        sample_root / "_COMPLETE",
        {"schema_version": "dci-query-result-complete-v1", "query_id": "q1", "result_sha256": hashlib.sha256(json.dumps(sample_result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()},
    )
    prediction = {
        "query_id": "q1",
        "ranked_doc_ids": ["d1"],
        "valid_output": True,
        "status": "success",
        "usage": sample_result["usage"],
        "execution": sample_result["execution"],
        "wall_seconds": 1.0,
        "result_path": str(result_path),
        "task_id": "toy",
        "tier": "lite",
        "split": "test",
        "metrics": sample_result["metrics"],
    }
    predictions_path = cell / "predictions.jsonl"
    predictions_path.write_text(json.dumps(prediction, sort_keys=True) + "\n", encoding="utf-8")
    summary_path = cell / "summary.json"
    _write_json(
        summary_path,
        {
            "schema_version": "dci-benchmark-v2-summary",
            "model": "api-model",
            "model_kind": "api_llm",
            "task_id": "toy",
            "split": "test",
            "tier": "lite",
            "total_queries": 1,
            "valid_queries": 1,
            "invalid_queries": 0,
            "valid_rate": 1.0,
        },
    )
    _write_json(
        cell / "_COMPLETE",
        {
            "schema_version": "dci-cell-result-v1",
            "artifacts_sha256": {
                "summary.json": sha256_file(summary_path),
                "predictions.jsonl": sha256_file(predictions_path),
            },
        },
    )
    return cell


def test_discover_explicit_cells_includes_missing_and_staging(tmp_path: Path) -> None:
    root = tmp_path / "results"
    (root / "runs" / "_staging" / "m" / "test" / "t" / "lite").mkdir(parents=True)
    records = discover_cells(root, models=["m"], tasks=["t"])
    assert {(row["tier"], row["status"]) for row in records} == {
        ("lite", "staging"),
        ("full", "missing"),
    }
    assert all(row["cell_path"] == row["path"] for row in records)


def test_inspect_canonical_recomputes_metrics_and_exposes_identity(tmp_path: Path) -> None:
    data_root = _fixture_data(tmp_path / "data")
    cell = _canonical_cell(tmp_path / "results", data_root)
    inspected = inspect_cell(cell, data_root)
    assert inspected["admission"]["status"] == "admitted"
    sample = inspected["samples"][0]
    assert sample["metrics"]["recall_at_10"] == 1.0
    assert sample["candidate_doc_ids"] == ["d1", "d2"]
    assert sample["query_chars"] == len("find alpha")
    assert sample["gold_mean_bytes"] == 10
    assert sample["pool_mean_bytes"] == 15
    assert sample["sample_id"]
    assert inspected["admission"]["check_counts"]["inputs_mismatched"] == 0


def test_sealed_invalid_sample_is_admitted_as_zero(tmp_path: Path) -> None:
    data_root = _fixture_data(tmp_path / "data")
    cell = _canonical_cell(tmp_path / "results", data_root, valid=False)
    inspected = inspect_cell(cell, data_root)
    assert inspected["admission"]["status"] == "admitted"
    sample = inspected["samples"][0]
    assert sample["valid"] is False
    assert sample["ranked_doc_ids"] == []
    assert all(value == 0.0 for key, value in sample["metrics"].items() if key.endswith("_at_10"))


def test_llm_declared_result_path_and_sample_seal_are_verified(tmp_path: Path) -> None:
    data_root = _fixture_data(tmp_path / "data")
    cell = _llm_cell(tmp_path / "results", data_root)
    inspected = inspect_cell(cell, data_root)
    assert inspected["admission"]["status"] == "admitted"
    sample = inspected["samples"][0]
    assert sample["result_path"].endswith("/samples/~q~71/result.json")
    assert sample["run_id"] == "run-1"
    assert sample["trace_sha256"]
    assert sample["result_content_sha256"]


def test_damaged_cell_artifact_is_rejected(tmp_path: Path) -> None:
    data_root = _fixture_data(tmp_path / "data")
    cell = _canonical_cell(tmp_path / "results", data_root)
    (cell / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    inspected = inspect_cell(cell, data_root)
    assert inspected["admission"]["status"] == "rejected"
    assert any("artifact hash mismatch" in reason for reason in inspected["admission"]["reasons"])
