#!/usr/bin/env python3
"""Consolidate the 20-task DCI-Bench v2 suite into a self-contained directory.

Copies all referenced corpus files into ``<target>/tasks/<task_id>/corpus/``
with byte-length and SHA256 verification, rewrites ``shared_corpus.json`` to
point strictly inside the consolidated directory, reseals ``_COMPLETE.json``,
writes lightweight per-task ``splits.json``, and updates top-level manifests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import _manifest_sha256, audit_benchmark_v2, sha256_file
from dci_bench.data.document_pools import verify_document_pool_suite


DEFAULT_SOURCE = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1"
)
DEFAULT_TARGET = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/dci_bench_v1"
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _copy_and_verify_file(item: tuple[Path, Path, int, str]) -> None:
    src, dst, expected_bytes, expected_sha256 = item
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"Non-regular source corpus file: {src}")
    raw = src.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if len(raw) != expected_bytes or actual_sha != expected_sha256:
        raise ValueError(
            f"Corpus file verification failed for {src}: "
            f"bytes={len(raw)}/{expected_bytes}, sha={actual_sha}/{expected_sha256}"
        )
    dst.write_bytes(raw)


def consolidate_task(
    source_root: Path,
    target_root: Path,
    task_id: str,
    task_manifest_row: dict,
    *,
    workers: int,
) -> dict[str, str]:
    src_task_dir = source_root / "tasks" / task_id
    dst_task_dir = target_root / "tasks" / task_id
    dst_corpus_dir = dst_task_dir / "corpus"
    dst_corpus_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify lite inventory is a subset of full inventory and copy corpus files once.
    full_inv_path = src_task_dir / "full" / "metadata" / task_id / "file_inventory.json"
    lite_inv_path = src_task_dir / "lite" / "metadata" / task_id / "file_inventory.json"
    full_inv = json.loads(full_inv_path.read_text(encoding="utf-8"))
    lite_inv = json.loads(lite_inv_path.read_text(encoding="utf-8"))
    if not set(lite_inv).issubset(set(full_inv)):
        raise ValueError(f"{task_id}: lite file_inventory is not a subset of full file_inventory")
    for key, row in lite_inv.items():
        if full_inv[key] != row:
            raise ValueError(f"{task_id}: lite/full inventory mismatch for {key}")

    src_shared = json.loads((src_task_dir / "full" / "shared_corpus.json").read_text(encoding="utf-8"))
    src_corpus_dir = Path(src_shared["corpus"])
    if not src_corpus_dir.is_dir():
        raise ValueError(f"{task_id}: missing source corpus dir {src_corpus_dir}")

    copy_jobs: list[tuple[Path, Path, int, str]] = []
    for rel_key, row in full_inv.items():
        filename = Path(rel_key).name
        if not filename or filename != f"{row['alias']}.md":
            # Also check doc_id_files mapping if needed, here all keys end with <alias>.md
            raise ValueError(f"{task_id}: unexpected inventory key {rel_key!r} for alias {row['alias']!r}")
        copy_jobs.append(
            (
                src_corpus_dir / filename,
                dst_corpus_dir / filename,
                int(row["bytes"]),
                str(row["sha256"]),
            )
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(_copy_and_verify_file, copy_jobs):
            pass

    # 2. Copy lite and full metadata/workspaces, rewrite shared_corpus.json and reseal _COMPLETE.json
    pool_hashes: dict[str, str] = {}
    for tier in ("lite", "full"):
        src_tier = src_task_dir / tier
        dst_tier = dst_task_dir / tier
        shutil.copytree(src_tier / "metadata", dst_tier / "metadata", symlinks=False)
        shutil.copytree(src_tier / "workspaces", dst_tier / "workspaces", symlinks=False)
        shared_payload = {
            "schema_version": "dci-shared-pool-corpus-v2",
            "task": task_id,
            "corpus": str(dst_corpus_dir.resolve()),
        }
        shared_path = dst_tier / "shared_corpus.json"
        _write_json(shared_path, shared_payload)

        complete_path = dst_tier / "metadata" / task_id / "_COMPLETE.json"
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        complete["shared_corpus_sha256"] = sha256_file(shared_path)
        _write_json(complete_path, complete)
        pool_hashes[tier] = sha256_file(complete_path)

    # 3. Write lightweight per-task splits.json
    full_manifest = json.loads(
        (dst_task_dir / "full" / "metadata" / task_id / "manifest.json").read_text(encoding="utf-8")
    )
    splits_payload = {
        "schema_version": "dci-task-splits-v1",
        "task": task_id,
        "domain": task_manifest_row["domain"],
        "language": task_manifest_row["language"],
        "dataset": full_manifest.get("dataset", ""),
        "translated": task_id in {"enterprise_zh", "scientific_zh"},
        "task_instruction": full_manifest.get("task_instruction", ""),
        "corpus": str(dst_corpus_dir.resolve()),
        "corpus_size": len(full_inv),
        "tiers": {
            "lite": {"capacity": 200, "suite": f"tasks/{task_id}/lite"},
            "full": {"capacity": 1000, "suite": f"tasks/{task_id}/full"},
        },
        "query_ids": task_manifest_row["query_ids"],
        "query_groups": task_manifest_row["query_groups"],
    }
    _write_json(dst_task_dir / "splits.json", splits_payload)
    print(f"[ok] {task_id:18s} corpus={len(full_inv):5d} files", flush=True)
    return pool_hashes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    source = args.source.resolve()
    target = args.target.resolve()
    if target.exists():
        raise FileExistsError(f"Target directory already exists: {target}")

    src_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    target.mkdir(parents=True)
    shutil.copy2(source / "config.json", target / "config.json")
    if (source / "assessment.json").is_file():
        shutil.copy2(source / "assessment.json", target / "assessment.json")

    updated_manifest = json.loads(json.dumps(src_manifest, ensure_ascii=False))
    for task_id in sorted(updated_manifest["tasks"]):
        row = updated_manifest["tasks"][task_id]
        pool_hashes = consolidate_task(source, target, task_id, row, workers=args.workers)
        for tier in ("lite", "full"):
            row["pools"][tier]["pool_sha256"] = pool_hashes[tier]

    if "assembly" in updated_manifest and isinstance(updated_manifest["assembly"], dict):
        updated_manifest["assembly"] = {
            "version": updated_manifest["assembly"].get("version", "accepted-20-tasks-20261203-v1"),
            "self_contained": True,
            "consolidated_from": str(source),
            "translated_tasks": updated_manifest["assembly"].get("translated_tasks", ["enterprise_zh", "scientific_zh"]),
            "unchanged_tasks": updated_manifest["assembly"].get("unchanged_tasks", []),
        }
    updated_manifest["overall_sha256"] = _manifest_sha256(updated_manifest)
    _write_json(target / "manifest.json", updated_manifest)
    _write_json(target / "benchmark-manifest.json", updated_manifest)

    print("Running audit_benchmark_v2 on consolidated directory...", flush=True)
    audit = audit_benchmark_v2(target)
    if not audit.get("ready_for_formal"):
        raise ValueError(f"Consolidated audit not ready_for_formal: {audit}")

    # Verify zero external shared_corpus references
    for sc in sorted((target / "tasks").glob("*/*/shared_corpus.json")):
        payload = json.loads(sc.read_text(encoding="utf-8"))
        corpus_path = Path(payload["corpus"]).resolve()
        if not corpus_path.is_relative_to(target):
            raise ValueError(f"External corpus reference remains: {sc} -> {corpus_path}")

    # Spot-check full content hashes on representative tasks including translated & legacy
    for spot_task in ("argumentation_en", "enterprise_zh", "scientific_zh", "software_zh"):
        for tier in ("lite", "full"):
            verify_document_pool_suite(
                target / "tasks" / spot_task / tier,
                task=spot_task,
                verify_content_hashes=True,
            )
            print(f"[verified content hashes] {spot_task}/{tier}", flush=True)

    print(f"Consolidated 20-task suite verified at: {target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
