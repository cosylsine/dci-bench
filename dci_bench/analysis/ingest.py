"""Read-only discovery and admission of saved DCI-Bench results.

The analysis package deliberately reads result cells and frozen suite metadata
without importing a runner or exposing any resume/finalize operation.  A cell
is admitted only after the completion marker, its declared artifacts, the
frozen query split, and the per-query scores agree.  Invalid *sealed* samples
remain samples and receive zero metrics; an absent or damaged artifact is an
admission failure and is never silently converted into a zero.

Two on-disk result shapes are understood:

* the original cell shape (``summary.json``, ``predictions.jsonl`` and
  ``_COMPLETE``), normally under ``runs/<model>/<split>/<task>/<tier>``;
* the protocol v1 run shape (``run-manifest.json``, ``task-result.json`` and
  per-query ``result.json`` files).  The latter is an adapter for inspection
  and does not call protocol finalization APIs.  Protocol discovery is bounded
  to a run directory itself or one/two levels below a ``runs`` directory;
  protocol admission requires explicit split and pool tier metadata (or those
  path components), the versioned validators, and a valid run ``_COMPLETE``
  marker.  Ambiguous protocol runs are surfaced as such and rejected by
  ``inspect_cell`` rather than assigned default dimensions.

All returned paths are absolute strings so the output is JSON-compatible and
can be persisted by callers.  Input fingerprints intentionally include only
files read by this module; a baseline rescoring pass therefore reports a
``rescore_only`` attestation level rather than claiming that the original
corpus was independently audited.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from dci_bench.results.protocol import (
    ResultIntegrityError,
    ResultValidationError,
    sample_directory_name,
    sha256_file,
    sha256_json,
    validate_run_manifest,
    validate_sample_result,
    validate_task_result,
)
from dci_bench.scoring.retrieval import score_query, zero_metrics
from dci_bench.tasks.document import DOCUMENT_TASKS, get_task


DEFAULT_DATA_ROOT = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/dci_bench_v1"
)
DEFAULT_TIERS = ("lite", "full")
_RESERVED_RESULT_DIRS = frozenset({"_cache", "_debug", "_logs", "_staging"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SUMMARY_METRICS = (
    "recall_at_10",
    "precision_at_10",
    "f1_at_10",
    "ndcg_at_10",
    "r_precision",
    "oracle_k_f1",
)
_DATA_FILES = (
    "candidate_pools.json",
    "doc_id_files.json",
    "file_inventory.json",
    "manifest.json",
    "original_qrels.json",
    "qrels.json",
    "queries.jsonl",
    "source_doc_ids.json",
    "source_identity.json",
    "_COMPLETE.json",
    "shared_corpus.json",
)


def _as_path(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError("path arguments must be strings or pathlib.Path values")
    return Path(value).expanduser().resolve()


def _normalise_selection(values: Sequence[str] | None, name: str) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a list of strings or None")
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must contain non-empty strings")
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _results_scan_root(results_root: Path) -> Path:
    """Accept either ``results/runs`` or the containing ``results`` root."""

    if (results_root / "runs").is_dir() and not (results_root / "_COMPLETE").exists():
        return results_root / "runs"
    return results_root


def _path_is_staging(path: Path) -> bool:
    return any(part in _RESERVED_RESULT_DIRS - {"_staging"} or part == "_staging" for part in path.parts)


def _cell_metadata(path: Path, *, model: str, task: str, split: str, tier: str) -> dict[str, Any]:
    marker = path / "_COMPLETE"
    summary = path / "summary.json"
    predictions = path / "predictions.jsonl"
    if _path_is_staging(path):
        status = "staging"
    elif not path.exists():
        status = "missing"
    elif marker.is_file():
        status = "complete"
    else:
        status = "incomplete"
    return {
        "path": str(path),
        "cell_path": str(path),
        "model": model,
        "task": task,
        "split": split,
        "tier": tier,
        "format": "canonical_cell_v1",
        "status": status,
        "completion_status": status,
        "complete": status == "complete",
        "marker_path": str(marker),
        "summary_path": str(summary),
        "predictions_path": str(predictions),
    }


def _protocol_dimensions(path: Path, manifest: Mapping[str, Any]) -> tuple[str, str]:
    contract = manifest.get("benchmark_contract")
    data = manifest.get("data")
    sources: list[Mapping[str, Any]] = [manifest]
    if isinstance(data, Mapping):
        sources.append(data)
    if isinstance(contract, Mapping):
        sources.append(contract)
    split: str | None = None
    tier: str | None = None
    for source in sources:
        if split is None and isinstance(source.get("split"), str) and source["split"]:
            split = source["split"]
        for key in ("tier", "pool_tier", "candidate_pool_tier"):
            if tier is None and isinstance(source.get(key), str) and source[key]:
                tier = source[key]
    for part in path.parts:
        if split is None and part in {"smoke", "dev", "test"}:
            split = part
        if tier is None and part in DEFAULT_TIERS:
            tier = part
    return split or "unknown", tier or "unknown"


def _protocol_run_metadata(path: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    model_value = manifest.get("model_key")
    model_info = manifest.get("model")
    if not isinstance(model_value, str) or not model_value:
        model_value = model_info.get("name") if isinstance(model_info, Mapping) else None
    model = str(model_value or path.parent.name)
    task = str(manifest.get("task") or path.parent.name)
    split, tier = _protocol_dimensions(path, manifest)
    marker = path / "_COMPLETE"
    if split == "unknown" or tier == "unknown":
        status = "ambiguous"
    elif marker.is_file():
        status = "complete"
    else:
        status = "incomplete"
    return {
        "path": str(path),
        "cell_path": str(path),
        "model": model,
        "task": task,
        "split": split,
        "tier": tier,
        "format": "protocol_run_v1",
        "status": status,
        "completion_status": status,
        "complete": status == "complete",
        "marker_path": str(marker),
        "manifest_path": str(path / "run-manifest.json"),
        "task_result_path": str(path / "task-result.json"),
    }


def _find_protocol_runs(scan_root: Path, models: list[str] | None, tasks: list[str] | None, split: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not scan_root.is_dir():
        return records
    model_names = models
    if model_names is None:
        model_names = sorted(
            child.name for child in scan_root.iterdir()
            if child.is_dir() and child.name not in _RESERVED_RESULT_DIRS and not child.name.startswith(".")
        )
    manifest_paths: set[Path] = set()
    for model in model_names:
        model_root = scan_root / model
        if not model_root.is_dir():
            continue
        task_names = tasks
        if task_names is None:
            task_names = sorted(
                child.name for child in model_root.iterdir()
                if child.is_dir() and child.name not in _RESERVED_RESULT_DIRS
            )
        bases = {
            model_root,
            model_root / split,
            *(model_root / task for task in task_names),
            *(model_root / split / task for task in task_names),
            model_root / "runs",
            model_root / split / "runs",
            *(model_root / task / "runs" for task in task_names),
            *(model_root / split / task / "runs" for task in task_names),
        }
        for base in bases:
            if not base.is_dir() or _path_is_staging(base):
                continue
            # Protocol runs are supported at the run directory itself or one
            # or two levels below a directory named ``runs``.  This bounded
            # scan avoids traversing large canonical artifact trees.
            for pattern in ("run-manifest.json", "*/run-manifest.json", "*/*/run-manifest.json"):
                manifest_paths.update(path for path in base.glob(pattern) if path.is_file())
    for manifest_path in sorted(manifest_paths):
        run_root = manifest_path.parent
        try:
            manifest = _read_json(manifest_path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, Mapping):
            continue
        record = _protocol_run_metadata(run_root, manifest)
        if record["split"] not in {split, "unknown"}:
            continue
        if models is not None and record["model"] not in models:
            continue
        if tasks is not None and record["task"] not in tasks:
            continue
        records.append(record)
    return records


def discover_cells(
    results_root: Path,
    models: list[str] | None = None,
    tasks: list[str] | None = None,
    split: str = "test",
) -> list[dict[str, Any]]:
    """Discover canonical cells and protocol runs without reading result data.

    Explicit model/task selections produce a cross-product over the standard
    ``lite`` and ``full`` tiers, including records whose path is absent.  With
    no selection, only paths present under the result root are enumerated.
    A sibling ``_staging`` tree is reported as ``staging`` when a requested
    canonical cell is absent, so callers cannot mistake it for a zero-score
    result.
    """

    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string")
    selected_models = _normalise_selection(models, "models")
    selected_tasks = _normalise_selection(tasks, "tasks")
    root = _results_scan_root(_as_path(results_root))
    if selected_models is None:
        selected_models = sorted(
            child.name
            for child in root.iterdir()
            if child.is_dir() and child.name not in _RESERVED_RESULT_DIRS and not child.name.startswith(".")
        ) if root.is_dir() else []
    existing: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for model in selected_models:
        model_root = root / model
        split_root = model_root / split
        if not split_root.is_dir():
            continue
        task_names = selected_tasks
        if task_names is None:
            task_names = sorted(child.name for child in split_root.iterdir() if child.is_dir())
        for task in task_names:
            task_root = split_root / task
            if not task_root.is_dir():
                continue
            tiers = sorted({child.name for child in task_root.iterdir() if child.is_dir()})
            if selected_tasks is not None:
                tiers = sorted(set(DEFAULT_TIERS).union(tiers))
            for tier in tiers:
                path = task_root / tier
                existing[(model, task, split, tier)] = _cell_metadata(
                    path, model=model, task=task, split=split, tier=tier
                )

    if selected_tasks is not None:
        for model in selected_models:
            for task in selected_tasks:
                for tier in DEFAULT_TIERS:
                    key = (model, task, split, tier)
                    if key in existing:
                        continue
                    path = root / model / split / task / tier
                    staging_path = root / "_staging" / model / split / task / tier
                    if staging_path.exists():
                        existing[key] = _cell_metadata(
                            staging_path, model=model, task=task, split=split, tier=tier
                        )
                    else:
                        existing[key] = _cell_metadata(
                            path, model=model, task=task, split=split, tier=tier
                        )

    records = list(existing.values())
    records.extend(_find_protocol_runs(root, selected_models, selected_tasks, split))
    records.sort(key=lambda row: (row["model"], row["task"], row["tier"], row["format"], row["path"]))
    return records


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, Mapping):
                raise ValueError(f"{path}:{number} is not a JSON object")
            rows.append(dict(value))
    return rows


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _close(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return left == right
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)


def _add_input(inputs: dict[str, dict[str, Any]], path: Path, *, expected: str | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    key = str(resolved)
    if key in inputs:
        row = inputs[key]
        if expected is not None:
            row["expected_sha256"] = expected
            row["hash_matches"] = row.get("sha256") == expected
        return row
    if resolved.is_file():
        actual = sha256_file(resolved)
        row: dict[str, Any] = {"path": key, "sha256": actual}
        if expected is not None and actual != expected:
            row["expected_sha256"] = expected
            row["hash_matches"] = False
        else:
            row["hash_matches"] = True
    else:
        row = {"path": key, "sha256": None, "hash_matches": False}
        if expected is not None:
            row["expected_sha256"] = expected
    inputs[key] = row
    return row


def _check_digest(value: Any, name: str) -> str:
    if not _is_sha256(value):
        raise ResultIntegrityError(f"{name} must be a lowercase SHA-256 digest")
    return str(value)


def _safe_join(root: Path, relative: str, name: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ResultIntegrityError(f"{name} path is missing")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ResultIntegrityError(f"{name} path escapes its result root")
    return candidate


def _infer_model_kind(model: str, summary: Mapping[str, Any]) -> str:
    kind = summary.get("model_kind")
    if isinstance(kind, str) and kind:
        return kind
    lowered = model.casefold()
    if lowered == "bm25":
        return "bm25"
    if "rerank" in lowered or "kalm" in lowered:
        return "reranker"
    if "embed" in lowered or "jina" in lowered or "nemotron" in lowered:
        return "embedding"
    return "api_llm"


def _contract_without_sample_timeout(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _contract_without_sample_timeout(item)
            for key, item in value.items()
            if key != "sample_timeout_seconds"
        }
    if isinstance(value, list):
        return [_contract_without_sample_timeout(item) for item in value]
    return value


def _contract_provenance(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    full = dict(value)
    return {
        "benchmark_contract": full,
        "benchmark_contract_sha256": sha256_json(_contract_without_sample_timeout(full)),
    }


def _load_data_context(task_name: str, tier: str, split: str, data_root: Path, inputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Load the frozen query/qrel/pool view and record all source files read."""

    root = data_root.resolve()
    task_dir = root / "tasks" / task_name
    metadata_dir = task_dir / tier / "metadata" / task_name
    splits_path = task_dir / "splits.json"
    _add_input(inputs, splits_path)
    try:
        task = get_task(task_name, data_root=root)
    except ValueError:
        task = None
    if task is not None:
        split_payload = task.splits(root)
        query_ids = task.query_ids(split, data_root=root)
        groups = task.query_groups(data_root=root)
        query_map = task.load_queries(tier, data_root=root)
        qrels_map = task.load_qrels(tier, data_root=root)
        candidate_map = task.load_candidates(tier, split, data_root=root)
    else:
        if not splits_path.is_file():
            raise FileNotFoundError(splits_path)
        split_payload = _read_json(splits_path)
        query_ids = list(split_payload["query_ids"][split])
        groups = dict(split_payload.get("query_groups", {}))
        query_map = {
            row["_id"]: row["text"]
            for row in (json.loads(line) for line in (metadata_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
        }
        qrels_map = _read_json(metadata_dir / "qrels.json")
        pools = _read_json(metadata_dir / "candidate_pools.json")["pools"]
        candidate_map = {query_id: sorted(pools[query_id]["candidate_doc_ids"]) for query_id in query_ids}
    for filename in _DATA_FILES:
        path = metadata_dir / filename if filename != "shared_corpus.json" else task_dir / tier / filename
        if path.is_file():
            _add_input(inputs, path)
    for filename in ("manifest.json", "benchmark-manifest.json", "config.json"):
        path = root / filename
        if path.is_file():
            _add_input(inputs, path)
    if not isinstance(query_ids, list) or not all(isinstance(query_id, str) for query_id in query_ids):
        raise ValueError("frozen split query_ids must be a list of strings")
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("frozen split query_ids contain duplicates")
    if not isinstance(query_map, Mapping) or not isinstance(qrels_map, Mapping) or not isinstance(candidate_map, Mapping):
        raise ValueError("frozen metadata maps are malformed")
    missing = [query_id for query_id in query_ids if query_id not in query_map or query_id not in qrels_map or query_id not in candidate_map]
    if missing:
        raise ValueError(f"frozen metadata is missing query IDs: {missing[:5]}")
    task_spec = DOCUMENT_TASKS.get(task_name)
    domain = split_payload.get("domain") if isinstance(split_payload, Mapping) else None
    language = split_payload.get("language") if isinstance(split_payload, Mapping) else None
    translated = split_payload.get("translated") if isinstance(split_payload, Mapping) else None
    if task_spec is not None:
        domain = task_spec.domain if domain is None else domain
        language = task_spec.language if language is None else language
        translated = task_spec.translated if translated is None else translated
    qrels: dict[str, dict[str, float]] = {}
    candidates: dict[str, list[str]] = {}
    for query_id in query_ids:
        raw_qrels = qrels_map[query_id]
        if not isinstance(raw_qrels, Mapping):
            raise ValueError(f"qrels for {query_id!r} are not an object")
        qrels[query_id] = {str(doc_id): float(score) for doc_id, score in raw_qrels.items()}
        raw_candidates = candidate_map[query_id]
        if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes)):
            raise ValueError(f"candidate pool for {query_id!r} is not a list")
        candidates[query_id] = [str(doc_id) for doc_id in raw_candidates]
        if len(set(candidates[query_id])) != len(candidates[query_id]):
            raise ValueError(f"candidate pool for {query_id!r} contains duplicates")
    metadata_complete = metadata_dir / "_COMPLETE.json"
    complete_payload: Mapping[str, Any] | None = None
    if metadata_complete.is_file():
        complete_payload = _read_json(metadata_complete)
        if not isinstance(complete_payload, Mapping):
            raise ValueError("frozen metadata completion marker is not an object")
        declared = complete_payload.get("metadata_hashes")
        if isinstance(declared, Mapping):
            for filename, expected in declared.items():
                if not isinstance(filename, str):
                    raise ValueError("metadata hash name is not a string")
                expected_hash = _check_digest(expected, f"metadata_hashes.{filename}")
                record = _add_input(inputs, metadata_dir / filename, expected=expected_hash)
                if record.get("sha256") != expected_hash:
                    raise ResultIntegrityError(f"frozen metadata input hash mismatch: {filename}")
    query_sha = {query_id: hashlib.sha256(str(query_map[query_id]).encode("utf-8")).hexdigest() for query_id in query_ids}
    qrels_sha = {query_id: sha256_json(qrels[query_id]) for query_id in query_ids}
    pool_sha = {query_id: sha256_json(candidates[query_id]) for query_id in query_ids}
    data_identity = {
        query_id: {
            "query_sha256": query_sha[query_id],
            "qrels_sha256": qrels_sha[query_id],
            "pool_sha256": pool_sha[query_id],
            "fingerprint": sha256_json({
                "query_sha256": query_sha[query_id],
                "qrels_sha256": qrels_sha[query_id],
                "pool_sha256": pool_sha[query_id],
            }),
        }
        for query_id in query_ids
    }
    source_identity = {}
    source_identity_path = metadata_dir / "source_identity.json"
    if source_identity_path.is_file():
        source_identity = _read_json(source_identity_path)
        if not isinstance(source_identity, Mapping):
            source_identity = {}
    original_available = bool(
        source_identity.get("corpus_files_sha256")
        or source_identity.get("source_manifest_sha256")
        or (complete_payload and complete_payload.get("shared_corpus_sha256"))
    )
    inventory_sizes: dict[str, int] = {}
    inventory_path = metadata_dir / "file_inventory.json"
    if inventory_path.is_file():
        inventory_payload = _read_json(inventory_path)
        if isinstance(inventory_payload, Mapping):
            for record in inventory_payload.values():
                if not isinstance(record, Mapping):
                    continue
                alias = record.get("alias")
                size = record.get("bytes")
                if isinstance(alias, str) and isinstance(size, int) and size >= 0:
                    inventory_sizes[alias] = size

    def mean_doc_bytes(doc_ids: Iterable[str]) -> float | None:
        values = list(doc_ids)
        sizes = [inventory_sizes[doc_id] for doc_id in values if doc_id in inventory_sizes]
        if len(sizes) != len(values) or not values:
            return None
        return sum(sizes) / len(sizes)

    query_stats = {
        query_id: {
            "query_chars": len(str(query_map[query_id])),
            "gold_mean_bytes": mean_doc_bytes(
                [doc_id for doc_id, relevance in qrels[query_id].items() if relevance > 0]
            ),
            "pool_mean_bytes": mean_doc_bytes(candidates[query_id]),
        }
        for query_id in query_ids
    }
    return {
        "task": task_name,
        "tier": tier,
        "split": split,
        "query_ids": query_ids,
        "query_text": {query_id: str(query_map[query_id]) for query_id in query_ids},
        "query_groups": {query_id: str(groups.get(query_id, query_id)) for query_id in query_ids},
        "qrels": qrels,
        "candidates": candidates,
        "data_identity": data_identity,
        "query_stats": query_stats,
        "domain": domain,
        "language": language,
        "translated": translated,
        "provenance": {
            "attestation_level": "rescore_only" if original_available else "metadata_only",
            "original_provenance_available": original_available,
            "original_corpus_verified": False,
            "source_identity": dict(source_identity),
        },
    }


def _metric_payload(payload: Any, qrels: Mapping[str, float], valid: bool) -> dict[str, Any]:
    gold_k = sum(1 for value in qrels.values() if float(value) > 0)
    if not valid:
        return {"valid_output": False, "failure_reason": None, **zero_metrics((10,), gold_k=gold_k)}
    return score_query(payload, qrels, k=10)


def _check_metric_agreement(raw_metrics: Any, recomputed: Mapping[str, Any], *, name: str) -> None:
    if raw_metrics is None:
        return
    if not isinstance(raw_metrics, Mapping):
        raise ResultIntegrityError(f"{name} metrics are not an object")
    for key, expected in recomputed.items():
        if key not in raw_metrics or key in {"valid_output", "failure_reason"}:
            continue
        if not _close(raw_metrics[key], expected):
            raise ResultIntegrityError(f"{name} metric mismatch for {key}")


def _canonical_row(
    row: Mapping[str, Any],
    *,
    model: str,
    model_kind: str,
    data: Mapping[str, Any],
    query_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    qrels = data["qrels"][query_id]
    candidates = data["candidates"][query_id]
    declared_valid = row.get("valid_output", row.get("valid", True))
    if not isinstance(declared_valid, bool):
        raise ResultIntegrityError(f"prediction {query_id!r} valid_output is not boolean")
    ranking = row.get("ranked_doc_ids", [])
    if not isinstance(ranking, list):
        raise ResultIntegrityError(f"prediction {query_id!r} ranked_doc_ids is not a list")
    ranking = [str(doc_id) for doc_id in ranking]
    if declared_valid and any(doc_id not in candidates for doc_id in ranking):
        raise ResultIntegrityError(f"prediction {query_id!r} contains a document outside its candidate pool")
    recomputed = _metric_payload({"ranked_doc_ids": ranking}, qrels, declared_valid)
    _check_metric_agreement(row.get("metrics"), recomputed, name=f"prediction {query_id!r}")
    valid = bool(recomputed["valid_output"]) if declared_valid else False
    failure_value = row.get("failure_reason", row.get("failure"))
    if valid:
        failure_value = None
    if not valid and failure_value is None:
        failure_value = recomputed.get("failure_reason") or "sealed invalid output"
    sample = {
        "model": model,
        "model_kind": model_kind,
        "task": str(row.get("task_id", data["task"])),
        "split": data["split"],
        "tier": data["tier"],
        "query_id": query_id,
        "group_id": data["query_groups"][query_id],
        "query_text": data["query_text"][query_id],
        "valid": valid,
        "failure": failure_value,
        "ranked_doc_ids": ranking if valid else [],
        "qrels": dict(qrels),
        "metrics": {key: value for key, value in recomputed.items() if key not in {"valid_output", "failure_reason"}},
        "returned_k": int(recomputed["returned_k"]),
        "gold_k": int(recomputed["gold_k"]),
        "wall_seconds": row.get("query_seconds", row.get("wall_seconds")),
        "trajectory_tokens": row.get("trajectory_tokens"),
        "usage": dict(row.get("usage", {})) if isinstance(row.get("usage", {}), Mapping) else {},
        "execution": dict(row.get("execution", {})) if isinstance(row.get("execution", {}), Mapping) else {},
        "result_path": None,
        "trace_path": None,
        "trace_sha256": None,
        "query_sha256": data["data_identity"][query_id]["query_sha256"],
        "data_identity": dict(data["data_identity"][query_id]),
        "candidate_doc_ids": list(candidates),
        **dict(data.get("query_stats", {}).get(query_id, {})),
        "provenance": dict(data["provenance"]),
        "domain": data.get("domain"),
        "language": data.get("language"),
        "translated": data.get("translated"),
        "candidate_count": len(candidates),
        "run_id": row.get("run_id"),
        "run_identity": row.get("run_id"),
        "prediction_content_sha256": _prediction_content_hash(row),
        "result_content_sha256": None,
    }
    return sample, recomputed


def _sample_id(sample: Mapping[str, Any]) -> str:
    return sha256_json({
        "model": sample["model"],
        "task": sample["task"],
        "split": sample["split"],
        "tier": sample["tier"],
        "query_id": sample["query_id"],
        "query_sha256": sample["query_sha256"],
        "data_identity": sample["data_identity"],
        "valid": sample["valid"],
        "ranked_doc_ids": sample["ranked_doc_ids"],
        "run_identity": sample.get("run_identity"),
        "prediction_content_sha256": sample.get("prediction_content_sha256"),
        "result_content_sha256": sample.get("result_content_sha256"),
        "trace_sha256": sample.get("trace_sha256"),
    })


def _prediction_content_hash(row: Mapping[str, Any]) -> str:
    """Hash prediction content while ignoring relocatable artifact paths."""

    return sha256_json({
        str(key): value
        for key, value in row.items()
        if key not in {"result_path", "trace_path"}
    })


def _verify_canonical_marker(cell: Path, marker: Mapping[str, Any], inputs: dict[str, dict[str, Any]]) -> None:
    if marker.get("schema_version") != "dci-cell-result-v1":
        raise ResultIntegrityError("cell completion marker has unsupported schema_version")
    artifacts = marker.get("artifacts_sha256")
    if not isinstance(artifacts, Mapping):
        raise ResultIntegrityError("cell completion marker has no artifacts_sha256 map")
    _add_input(inputs, cell / "_COMPLETE")
    for filename in ("summary.json", "predictions.jsonl"):
        expected = _check_digest(artifacts.get(filename), f"artifacts_sha256.{filename}")
        path = _safe_join(cell, filename, filename)
        record = _add_input(inputs, path, expected=expected)
        if record.get("sha256") != expected:
            raise ResultIntegrityError(f"cell artifact hash mismatch: {filename}")


def _sample_result_path(samples_root: Path, query_id: str, row: Mapping[str, Any] | None = None) -> Path:
    cell_root = samples_root.parent.resolve()
    declared = row.get("result_path") if isinstance(row, Mapping) else None
    if isinstance(declared, str) and declared:
        declared_path = Path(declared).expanduser()
        if declared_path.is_absolute():
            candidate = declared_path.resolve()
            if candidate.is_relative_to(cell_root) and candidate.is_file():
                return candidate
        else:
            candidate = (cell_root / declared).resolve()
            if candidate.is_relative_to(cell_root) and candidate.is_file():
                return candidate
    canonical = samples_root / sample_directory_name(query_id) / "result.json"
    if canonical.is_file():
        return canonical
    matches: list[Path] = []
    if samples_root.is_dir():
        for result_path in sorted(samples_root.glob("*/result.json")):
            try:
                payload = _read_json(result_path)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, Mapping) and payload.get("query_id") == query_id:
                matches.append(result_path)
    if len(matches) != 1:
        raise ResultIntegrityError(f"cannot resolve exactly one result.json for query {query_id!r}")
    return matches[0]


def _verify_sample_artifacts(
    result_path: Path,
    payload: Mapping[str, Any],
    inputs: dict[str, dict[str, Any]],
) -> tuple[Path | None, str | None]:
    sample_root = result_path.parent
    marker_path = sample_root / "_COMPLETE"
    _add_input(inputs, result_path)
    _add_input(inputs, marker_path)
    marker = _read_json(marker_path)
    if not isinstance(marker, Mapping) or marker.get("schema_version") != "dci-query-result-complete-v1":
        raise ResultIntegrityError(f"invalid sample completion marker: {marker_path}")
    if marker.get("query_id") != payload.get("query_id"):
        raise ResultIntegrityError(f"sample marker query ID mismatch: {result_path}")
    expected_result = _check_digest(marker.get("result_sha256"), "sample result_sha256")
    if sha256_json(payload) != expected_result:
        raise ResultIntegrityError(f"sample result canonical hash mismatch: {result_path}")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ResultIntegrityError(f"sample artifacts are missing: {result_path}")
    trace_path: Path | None = None
    trace_sha: str | None = None
    for artifact_name, artifact in artifacts.items():
        if not isinstance(artifact, Mapping):
            raise ResultIntegrityError(f"sample artifact {artifact_name!r} is not an object")
        relative = artifact.get("path")
        artifact_path = _safe_join(samples_root := sample_root.parent, str(relative), f"artifact {artifact_name}")
        expected = _check_digest(artifact.get("sha256"), f"artifact {artifact_name}.sha256")
        record = _add_input(inputs, artifact_path, expected=expected)
        if record.get("sha256") != expected:
            raise ResultIntegrityError(f"sample artifact hash mismatch: {artifact_name}")
        if artifact_name == "trace":
            trace_path = artifact_path
            trace_sha = expected
    return trace_path, trace_sha


def _llm_row(
    row: Mapping[str, Any],
    result_path: Path,
    sample_result: Mapping[str, Any],
    trace_path: Path | None,
    trace_sha: str | None,
    *,
    model: str,
    model_kind: str,
    data: Mapping[str, Any],
    query_id: str,
    inputs: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    qrels = data["qrels"][query_id]
    candidates = data["candidates"][query_id]
    if sample_result.get("query_id") != query_id:
        raise ResultIntegrityError(f"sample result query ID mismatch for {query_id!r}")
    if sample_result.get("task") != data["task"]:
        raise ResultIntegrityError(f"sample result task mismatch for {query_id!r}")
    expected_query_sha = data["data_identity"][query_id]["query_sha256"]
    if sample_result.get("query_sha256") != expected_query_sha:
        raise ResultIntegrityError(f"sample result query hash mismatch for {query_id!r}")
    if row.get("query_sha256") is not None and row.get("query_sha256") != expected_query_sha:
        raise ResultIntegrityError(f"prediction query hash mismatch for {query_id!r}")
    if row.get("task_id") is not None and row.get("task_id") != data["task"]:
        raise ResultIntegrityError(f"prediction task mismatch for {query_id!r}")
    if row.get("split") is not None and row.get("split") != data["split"]:
        raise ResultIntegrityError(f"prediction split mismatch for {query_id!r}")
    if row.get("tier") is not None and row.get("tier") != data["tier"]:
        raise ResultIntegrityError(f"prediction tier mismatch for {query_id!r}")
    sample_valid = sample_result.get("valid_output")
    if not isinstance(sample_valid, bool):
        raise ResultIntegrityError(f"sample {query_id!r} valid_output is not boolean")
    ranking = sample_result.get("ranked_doc_ids", [])
    if not isinstance(ranking, list):
        raise ResultIntegrityError(f"sample {query_id!r} ranked_doc_ids is not a list")
    ranking = [str(doc_id) for doc_id in ranking]
    if sample_valid and any(doc_id not in candidates for doc_id in ranking):
        raise ResultIntegrityError(f"sample {query_id!r} contains a document outside its candidate pool")
    recomputed = _metric_payload({"ranked_doc_ids": ranking}, qrels, sample_valid)
    _check_metric_agreement(sample_result.get("metrics"), recomputed, name=f"sample {query_id!r}")
    if row.get("valid_output", sample_valid) != sample_valid:
        raise ResultIntegrityError(f"prediction/sample validity mismatch for {query_id!r}")
    row_ranking = row.get("ranked_doc_ids", [])
    if list(row_ranking) != ranking:
        raise ResultIntegrityError(f"prediction/sample ranking mismatch for {query_id!r}")
    _check_metric_agreement(row.get("metrics"), recomputed, name=f"prediction {query_id!r}")
    for field in ("usage", "execution"):
        if field in row and row.get(field) != sample_result.get(field):
            raise ResultIntegrityError(f"prediction/sample {field} mismatch for {query_id!r}")
    if "trajectory_tokens" in row and row.get("trajectory_tokens") != sample_result.get("trajectory_tokens"):
        raise ResultIntegrityError(f"prediction/sample trajectory token mismatch for {query_id!r}")
    sample_timing = sample_result.get("timing")
    if isinstance(sample_timing, Mapping) and row.get("wall_seconds") is not None:
        if not _close(row.get("wall_seconds"), sample_timing.get("wall_time_seconds")):
            raise ResultIntegrityError(f"prediction/sample wall time mismatch for {query_id!r}")
    failure_value = sample_result.get("failure")
    if sample_valid:
        failure_value = None
    if not sample_valid and failure_value is None:
        failure_value = "sealed invalid output"
    timing = sample_result.get("timing")
    timing_map = dict(timing) if isinstance(timing, Mapping) else {}
    usage = sample_result.get("usage")
    execution = sample_result.get("execution")
    sample = {
        "model": model,
        "model_kind": model_kind,
        "task": str(sample_result.get("task", data["task"])),
        "split": data["split"],
        "tier": data["tier"],
        "query_id": query_id,
        "group_id": data["query_groups"][query_id],
        "query_text": data["query_text"][query_id],
        "valid": sample_valid,
        "failure": failure_value,
        "ranked_doc_ids": ranking if sample_valid else [],
        "qrels": dict(qrels),
        "metrics": {key: value for key, value in recomputed.items() if key not in {"valid_output", "failure_reason"}},
        "returned_k": int(recomputed["returned_k"]),
        "gold_k": int(recomputed["gold_k"]),
        "wall_seconds": timing_map.get("wall_time_seconds"),
        "trajectory_tokens": sample_result.get("trajectory_tokens"),
        "usage": dict(usage) if isinstance(usage, Mapping) else {},
        "execution": dict(execution) if isinstance(execution, Mapping) else {},
        "result_path": str(result_path.resolve()),
        "trace_path": str(trace_path.resolve()) if trace_path is not None else None,
        "trace_sha256": trace_sha,
        "query_sha256": data["data_identity"][query_id]["query_sha256"],
        "data_identity": dict(data["data_identity"][query_id]),
        "candidate_doc_ids": list(candidates),
        **dict(data.get("query_stats", {}).get(query_id, {})),
        "provenance": dict(sample_result.get("provenance", {})) if isinstance(sample_result.get("provenance", {}), Mapping) else {},
        "domain": data.get("domain"),
        "language": data.get("language"),
        "translated": data.get("translated"),
        "candidate_count": len(candidates),
        "run_id": str(sample_result["run_id"]),
        "run_identity": sha256_json({
            "run_id": sample_result["run_id"],
            "result_content_sha256": sha256_json(dict(sample_result)),
            "prediction_content_sha256": _prediction_content_hash(row),
            "trace_sha256": trace_sha,
        }),
        "prediction_content_sha256": _prediction_content_hash(row),
        "result_content_sha256": sha256_json(dict(sample_result)),
    }
    sample["provenance"].update({
        "data_attestation_level": data["provenance"]["attestation_level"],
        "original_provenance_available": data["provenance"]["original_provenance_available"],
    })
    artifact_records = sample_result.get("artifacts")
    if isinstance(artifact_records, Mapping):
        sample["provenance"]["artifact_sha256"] = {
            str(name): record.get("sha256")
            for name, record in artifact_records.items()
            if isinstance(record, Mapping) and record.get("sha256") is not None
        }
    sample["provenance"].update(_contract_provenance(sample_result.get("benchmark_contract")))
    return sample, recomputed


def _summary_consistency(summary: Mapping[str, Any], samples: Sequence[Mapping[str, Any]], expected_ids: Sequence[str]) -> None:
    planned = summary.get("total_queries", summary.get("planned", summary.get("counts", {}).get("planned") if isinstance(summary.get("counts"), Mapping) else None))
    if planned is None:
        raise ResultIntegrityError("summary planned count is missing")
    if int(planned) != len(expected_ids):
        raise ResultIntegrityError("summary planned count disagrees with frozen split")
    summary_ids = summary.get("query_ids")
    if summary_ids is not None and list(summary_ids) != list(expected_ids):
        raise ResultIntegrityError("summary query IDs disagree with frozen split")
    valid_count = sum(bool(sample["valid"]) for sample in samples)
    invalid_count = len(samples) - valid_count
    for key, expected in (("valid_queries", valid_count), ("valid", valid_count), ("invalid_queries", invalid_count), ("invalid", invalid_count)):
        if key in summary and int(summary[key]) != expected:
            raise ResultIntegrityError(f"summary {key} disagrees with samples")
    if "valid_rate" in summary and not _close(summary["valid_rate"], valid_count / len(samples) if samples else 0.0):
        raise ResultIntegrityError("summary valid_rate disagrees with samples")
    for metric in _SUMMARY_METRICS:
        if metric not in summary:
            continue
        values = [float(sample["metrics"].get(metric, 0.0)) for sample in samples]
        expected = sum(values) / len(values) if values else 0.0
        if not _close(summary[metric], expected):
            raise ResultIntegrityError(f"summary {metric} disagrees with recomputed samples")


def _admission(
    *,
    reasons: list[str],
    inputs: Mapping[str, Mapping[str, Any]],
    samples: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any],
    checks: Mapping[str, bool],
) -> dict[str, Any]:
    input_rows = list(inputs.values())
    missing = sum(1 for row in input_rows if row.get("sha256") is None)
    mismatched = sum(1 for row in input_rows if row.get("hash_matches") is False and row.get("sha256") is not None)
    return {
        "status": "admitted" if not reasons else "rejected",
        "reasons": list(dict.fromkeys(reasons)),
        "provenance": dict(provenance),
        "checks": dict(checks),
        "check_counts": {
            "inputs": len(input_rows),
            "inputs_verified": sum(1 for row in input_rows if row.get("sha256") is not None and row.get("hash_matches") is not False),
            "inputs_missing": missing,
            "inputs_mismatched": mismatched,
            "samples": len(samples),
            "valid_samples": sum(bool(sample.get("valid")) for sample in samples),
            "invalid_samples": sum(not bool(sample.get("valid")) for sample in samples),
        },
        "attestation_level": provenance.get("attestation_level", "unknown"),
    }


def _inspect_canonical_cell(cell: Path, data_root: Path) -> dict[str, Any]:
    inputs: dict[str, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    reasons: list[str] = []
    checks: dict[str, bool] = {}
    if not cell.is_dir():
        return {"admission": _admission(reasons=["missing_cell"], inputs=inputs, samples=samples, provenance={}, checks={"cell_exists": False}), "samples": samples, "inputs": list(inputs.values())}
    if _path_is_staging(cell):
        return {"admission": _admission(reasons=["staging_cell"], inputs=inputs, samples=samples, provenance={}, checks={"cell_exists": True, "staging": False}), "samples": samples, "inputs": list(inputs.values())}
    summary_path = cell / "summary.json"
    predictions_path = cell / "predictions.jsonl"
    marker_path = cell / "_COMPLETE"
    marker_payload: Mapping[str, Any] | None = None
    summary: Mapping[str, Any] | None = None
    try:
        marker_payload = _read_json(marker_path)
        if not isinstance(marker_payload, Mapping):
            raise ResultIntegrityError("cell completion marker is not an object")
        _verify_canonical_marker(cell, marker_payload, inputs)
        summary_value = _read_json(summary_path)
        if not isinstance(summary_value, Mapping):
            raise ResultIntegrityError("cell summary is not an object")
        summary = summary_value
        predictions = _read_jsonl(predictions_path)
        model = str(summary.get("model", cell.parents[2].name if len(cell.parents) > 2 else "unknown"))
        task = str(summary.get("task_id", cell.parents[1].name if len(cell.parents) > 1 else "unknown"))
        split = str(summary.get("split", cell.parents[2].parent.name if len(cell.parents) > 2 else "test"))
        tier = str(summary.get("tier", cell.name))
        if marker_payload.get("model") not in {None, model}:
            raise ResultIntegrityError("cell marker/model mismatch")
        if marker_payload.get("task_id") not in {None, task}:
            raise ResultIntegrityError("cell marker/task mismatch")
        if marker_payload.get("split") not in {None, split}:
            raise ResultIntegrityError("cell marker/split mismatch")
        if marker_payload.get("tier") not in {None, tier}:
            raise ResultIntegrityError("cell marker/tier mismatch")
        data = _load_data_context(task, tier, split, data_root, inputs)
        checks["cell_exists"] = True
        checks["completion_marker"] = True
        checks["frozen_split"] = True
        expected_ids = data["query_ids"]
        row_ids = [row.get("query_id") for row in predictions]
        if len(predictions) != len(expected_ids):
            raise ResultIntegrityError("prediction count disagrees with frozen split")
        if row_ids != expected_ids:
            raise ResultIntegrityError("prediction query ID order disagrees with frozen split")
        model_kind = _infer_model_kind(model, summary)
        llm = model_kind == "api_llm" or (cell / "samples").is_dir()
        if llm:
            for row, query_id in zip(predictions, expected_ids):
                result_path = _sample_result_path(cell / "samples", query_id, row)
                result_payload = _read_json(result_path)
                if not isinstance(result_payload, Mapping):
                    raise ResultIntegrityError(f"sample result is not an object: {result_path}")
                validate_sample_result(result_payload)
                trace_path, trace_sha = _verify_sample_artifacts(result_path, result_payload, inputs)
                sample, _ = _llm_row(row, result_path, result_payload, trace_path, trace_sha, model=model, model_kind=model_kind, data=data, query_id=query_id, inputs=inputs)
                samples.append(sample)
        else:
            for row, query_id in zip(predictions, expected_ids):
                sample, _ = _canonical_row(row, model=model, model_kind=model_kind, data=data, query_id=query_id)
                sample["run_id"] = summary.get("run_id") or marker_payload.get("run_id")
                sample["run_identity"] = sha256_json({
                    "run_id": sample["run_id"],
                    "cell_marker": dict(marker_payload),
                })
                samples.append(sample)
        for sample in samples:
            sample["sample_id"] = _sample_id(sample)
        _summary_consistency(summary, samples, expected_ids)
        checks["summary_consistency"] = True
        checks["prediction_recomputation"] = True
        checks["sample_artifacts"] = not llm or all(sample["result_path"] for sample in samples)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, ResultValidationError) as exc:
        reasons.append(str(exc))
        checks.setdefault("cell_exists", True)
    provenance = {}
    if summary is not None:
        provenance.update({
            "model": summary.get("model"),
            "model_kind": summary.get("model_kind"),
            "data": dict(summary.get("data", {})) if isinstance(summary.get("data"), Mapping) else {},
        })
        provenance.update(_contract_provenance(summary.get("benchmark_contract")))
    if samples:
        provenance.update(samples[0].get("provenance", {}))
        provenance.setdefault("attestation_level", samples[0].get("provenance", {}).get("data_attestation_level", "unknown"))
    result = {
        "admission": _admission(reasons=reasons, inputs=inputs, samples=samples, provenance=provenance, checks=checks),
        "samples": samples,
        "inputs": list(inputs.values()),
    }
    return result


def _protocol_sample_path(run_root: Path, reference: Mapping[str, Any]) -> Path:
    relative = reference.get("path")
    if not isinstance(relative, str):
        raise ResultIntegrityError("protocol result reference has no relative path")
    return _safe_join(run_root, relative, "protocol result")


def _inspect_protocol_run(run_root: Path, data_root: Path) -> dict[str, Any]:
    inputs: dict[str, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    reasons: list[str] = []
    checks: dict[str, bool] = {}
    manifest_path = run_root / "run-manifest.json"
    task_result_path = run_root / "task-result.json"
    complete_path = run_root / "_COMPLETE"
    try:
        manifest = _read_json(manifest_path)
        task_result = _read_json(task_result_path)
        if not isinstance(manifest, Mapping) or not isinstance(task_result, Mapping):
            raise ResultIntegrityError("protocol manifest/task-result must be objects")
        _add_input(inputs, manifest_path)
        _add_input(inputs, task_result_path)
        complete = _read_json(complete_path)
        _add_input(inputs, complete_path)
        if not isinstance(complete, Mapping) or complete.get("schema_version") != "dci-run-complete-v1":
            raise ResultIntegrityError("protocol run completion marker is invalid")
        validate_run_manifest(manifest)
        validate_task_result(task_result)
        if manifest.get("run_id") != task_result.get("run_id"):
            raise ResultIntegrityError("protocol manifest/task-result run ID mismatch")
        if manifest.get("task") != task_result.get("task"):
            raise ResultIntegrityError("protocol manifest/task-result task mismatch")
        expected_task_hash = _check_digest(complete.get("task_result_sha256"), "run completion task_result_sha256")
        if sha256_json(task_result) != expected_task_hash:
            raise ResultIntegrityError("protocol task-result completion hash mismatch")
        if complete.get("run_id") != manifest.get("run_id"):
            raise ResultIntegrityError("protocol completion marker run ID mismatch")
        model = str(manifest["model_key"])
        task = str(manifest["task"])
        query_ids = list(manifest["query_ids"])
        split, tier = _protocol_dimensions(run_root, manifest)
        if split == "unknown" or tier == "unknown":
            raise ResultIntegrityError("protocol run split/tier is ambiguous")
        data = _load_data_context(task, tier, split, data_root, inputs)
        if query_ids != data["query_ids"]:
            raise ResultIntegrityError("protocol manifest query IDs disagree with frozen split")
        indexed = task_result.get("samples")
        if not isinstance(indexed, list) or len(indexed) != len(query_ids):
            raise ResultIntegrityError("protocol task-result samples disagree with manifest")
        for index, query_id in enumerate(query_ids):
            index_row = indexed[index]
            if not isinstance(index_row, Mapping):
                raise ResultIntegrityError(f"protocol sample index {index} is not an object")
            result_ref = index_row.get("result")
            trace_ref = index_row.get("trace")
            if not isinstance(result_ref, Mapping):
                raise ResultIntegrityError(f"protocol result reference missing for {query_id!r}")
            result_path = _protocol_sample_path(run_root, result_ref)
            payload = _read_json(result_path)
            if not isinstance(payload, Mapping):
                raise ResultIntegrityError(f"protocol sample result is not an object: {result_path}")
            expected_result = _check_digest(result_ref.get("sha256"), "protocol result reference.sha256")
            if sha256_json(payload) != expected_result:
                raise ResultIntegrityError(f"protocol result hash mismatch: {result_path}")
            _add_input(inputs, result_path)
            trace_path: Path | None = None
            trace_sha: str | None = None
            if isinstance(trace_ref, Mapping):
                trace_path = _protocol_sample_path(run_root, trace_ref)
                expected_trace = trace_ref.get("sha256")
                if expected_trace is not None:
                    trace_sha = _check_digest(expected_trace, "protocol trace reference.sha256")
                    record = _add_input(inputs, trace_path, expected=trace_sha)
                    if record.get("sha256") != trace_sha:
                        raise ResultIntegrityError(f"protocol trace hash mismatch: {trace_path}")
                else:
                    _add_input(inputs, trace_path)
                    if not trace_path.is_file():
                        raise ResultIntegrityError(f"protocol trace artifact is missing: {trace_path}")
            validate_sample_result(payload)
            synthetic_row = {"query_id": query_id, "valid_output": payload.get("valid_output"), "ranked_doc_ids": payload.get("ranked_doc_ids", []), "metrics": payload.get("metrics", {})}
            sample, _ = _llm_row(synthetic_row, result_path, payload, trace_path, trace_sha, model=model, model_kind="api_llm", data=data, query_id=query_id, inputs=inputs)
            sample["provenance"].update(_contract_provenance(manifest.get("benchmark_contract")))
            sample["provenance"].update({
                "protocol_profile": dict(manifest.get("backend", {})) if isinstance(manifest.get("backend"), Mapping) else {},
                "run_manifest_sha256": sha256_file(manifest_path),
                "task_result_sha256": sha256_file(task_result_path),
            })
            sample["sample_id"] = _sample_id(sample)
            samples.append(sample)
        checks.update({"completion_marker": True, "manifest": True, "task_result": True, "frozen_split": True, "sample_recomputation": True})
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, ResultValidationError) as exc:
        reasons.append(str(exc))
    provenance = dict(samples[0].get("provenance", {})) if samples else {}
    provenance.setdefault("attestation_level", "protocol_result_only")
    return {
        "admission": _admission(reasons=reasons, inputs=inputs, samples=samples, provenance=provenance, checks=checks),
        "samples": samples,
        "inputs": list(inputs.values()),
    }


def inspect_cell(cell: Path, data_root: Path) -> dict[str, Any]:
    """Inspect one immutable result cell and return normalized sample rows.

    Malformed or damaged cells are returned with ``admission.status`` set to
    ``rejected`` and an explicit reason.  The function catches only expected
    input/validation errors; programming errors are allowed to surface.
    """

    cell_path = _as_path(cell)
    root = _as_path(data_root)
    if (cell_path / "run-manifest.json").is_file() or (cell_path / "task-result.json").is_file():
        return _inspect_protocol_run(cell_path, root)
    return _inspect_canonical_cell(cell_path, root)


__all__ = ["discover_cells", "inspect_cell"]
