#!/usr/bin/env python3
"""Streamlined multi-GPU KaLM candidate-pool builder for encyclopedia releases.

Designed for million-scale releases (MIRACL-zh 4.93M, HotpotQA 5.23M) as well
as MuSiQue-Ans (21.1k) without materializing millions of full-corpus markdown
files on AFS.  Document texts are streamed directly from the immutable cleaned
release ``documents.jsonl`` using ``render_doc_markdown`` and canonical
``build_document_id_map`` short IDs, encoded across all visible CUDA GPUs in
isolated worker shard caches, searched in a single streaming GPU pass via
``dense_search_streaming``, and published as standard
``dci-document-pools-20261021-v1`` suites containing only the pooled document
union on disk.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback
from typing import Any, Iterable, Iterator, Mapping, Sequence
import uuid

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import sample_global_query_splits  # noqa: E402
from dci_bench.data.document_ids import (  # noqa: E402
    DOCUMENT_ID_POLICY,
    build_document_id_map,
    remap_qrels,
    reverse_document_id_map,
)
from dci_bench.data.document_pools import (  # noqa: E402
    POOL_SCHEMA_VERSION,
    RANKINGS_SCHEMA_VERSION,
    _METADATA_FILES,
    build_source_identity,
    compact_candidate_payload,
    select_candidate_ids,
    sha256_file,
    stable_json_sha256,
    verify_document_pool_suite,
)
from dci_bench.data.pipeline.core import PIPELINE_VERSION, read_json  # noqa: E402
from dci_bench.data.pipeline.retrieval import (  # noqa: E402
    DEFAULT_DOCUMENT_PROMPT,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_QUERY_PROMPT,
    EmbeddingConfig,
    EmbeddingShardCache,
    SentenceTransformerEncoder,
    _component_identity,
    _matrix_rows,
    model_weight_identity,
)
from dci_bench.data.workspace_builder import doc_id_to_filename, render_doc_markdown  # noqa: E402
from dci_bench.protocol.contracts import MAX_CORPUS_DOCUMENT_BYTES  # noqa: E402


DEFAULT_RELEASE_ROOT = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/encyclopedia_20261123_v1/releases"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/encyclopedia_20261123_v1/pools"
)
DEFAULT_SAMPLING_PREVIEW = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/encyclopedia_20261123_v1/sampling-preview.json"
)
REQUIRED_PYTHON = "/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090_kalm451/bin/python"
MODEL_PATH = DEFAULT_EMBEDDING_MODEL_PATH
QUERY_PROMPT = DEFAULT_QUERY_PROMPT
DOCUMENT_PROMPT = DEFAULT_DOCUMENT_PROMPT
MAX_LENGTH = 8192
DEFAULT_BATCH_SIZE = 128
DEFAULT_SHARD_SIZE = 32768
DEFAULT_QUERY_BLOCK_SIZE = 512
DEFAULT_IO_WORKERS = 16
POOL_CAPACITIES = (200, 1000)
SEED = 42
SCHEMA = "dci-encyclopedia-pool-builder-v1"
INDEX_SCHEMA = "dci-encyclopedia-corpus-index-v1"
SMOKE_MAX_ABS_TOL = 5e-4
SMOKE_MIN_COSINE = 0.99999

_LEAKAGE_GROUP_FIELDS = (
    "group_id",
    "leakage_group",
    "parallel_group",
    "translation_group",
    "equivalent_group",
    "query_group",
    "source_query_id",
    "original_query_id",
    "equivalent_query_id",
    "parallel_query_id",
)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    language: str
    default_query_subset: int | None
    default_batch_size: int = DEFAULT_BATCH_SIZE


SOURCE_SPECS: dict[str, SourceSpec] = {
    "encyclopedia_musique_ans_dev": SourceSpec(
        name="encyclopedia_musique_ans_dev",
        language="en",
        default_query_subset=None,
    ),
    "encyclopedia_miracl_zh_dev": SourceSpec(
        name="encyclopedia_miracl_zh_dev",
        language="zh",
        default_query_subset=None,
    ),
    "encyclopedia_hotpotqa_beir_test": SourceSpec(
        name="encyclopedia_hotpotqa_beir_test",
        language="en",
        default_query_subset=200,
    ),
}
DEFAULT_SOURCES = ("encyclopedia_musique_ans_dev", "encyclopedia_miracl_zh_dev")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_digest(value: Any) -> str:
    return stable_json_sha256(value)


def write_json_new(path: Path, value: Any, *, compact: bool = False) -> None:
    """Write a new JSON file without replacing an existing artifact."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        if compact:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        else:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def write_json_atomic(path: Path, value: Any, *, compact: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as handle:
            if compact:
                json.dump(value, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            else:
                json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("torch", "transformers", "sentence-transformers", "numpy", "pyarrow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def runtime_provenance(
    *,
    visible_devices: Sequence[str] | None = None,
    gpu_info: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    slots = (
        list(visible_devices)
        if visible_devices is not None
        else [item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    )
    return {
        "schema_version": "dci-encyclopedia-runtime-provenance-v1",
        "at": now_utc(),
        "python": sys.executable,
        "recommended_python": REQUIRED_PYTHON,
        "packages": package_versions(),
        "cuda_visible_devices": slots,
        "gpu_info": [dict(row) for row in (gpu_info or [])],
        "logical_encoder_device": "cuda:0",
        "output_dtype": "float32",
        "cache_identity_runtime_bound": False,
        "cache_identity_excludes": ["package_versions", "CUDA_VISIBLE_DEVICES", "GPU_name", "GPU_compute_capability"],
    }


def _resolve_gpu_slots(*, gpu_count_override: int | None = None) -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None and raw.strip():
        slots = [item.strip() for item in raw.split(",") if item.strip()]
        if any(item == "-1" for item in slots) or len(set(slots)) != len(slots):
            raise RuntimeError(f"invalid CUDA_VISIBLE_DEVICES: {raw!r}")
        if gpu_count_override is not None:
            if gpu_count_override <= 0 or gpu_count_override > len(slots):
                raise ValueError(f"--gpu-count {gpu_count_override} exceeds visible slots {slots}")
            return slots[:gpu_count_override]
        return slots
    if gpu_count_override is not None:
        if gpu_count_override <= 0:
            raise ValueError("--gpu-count must be positive")
        return [str(index) for index in range(gpu_count_override)]
    try:
        import torch
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            if count > 0:
                return [str(index) for index in range(count)]
    except Exception:
        pass
    return [str(index) for index in range(4)]


def verify_release_fast(release_dir: Path, *, verify_content_hashes: bool = False) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Validate an immutable release directory without loading documents.jsonl into RAM."""

    release_dir = Path(release_dir)
    if release_dir.is_symlink() or not release_dir.is_dir():
        raise ValueError(f"Release must be a real directory: {release_dir}")
    marker = release_dir / "_COMPLETE.json"
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_nlink != 1:
        raise ValueError(f"Missing or invalid release completion marker: {marker}")
    complete = read_json(marker)
    if complete.get("schema_version") != PIPELINE_VERSION:
        raise ValueError(f"Unknown pipeline release schema: {complete.get('schema_version')!r}")
    recorded_files = complete.get("files")
    if not isinstance(recorded_files, Mapping):
        raise ValueError("Release _COMPLETE.json missing files inventory")
    for name, expected in recorded_files.items():
        path = release_dir / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing/invalid release file: {path}")
        if not isinstance(expected, Mapping) or path.stat().st_size != expected.get("bytes"):
            raise ValueError(f"Release file size mismatch: {path}")
        if verify_content_hashes and sha256_file(path) != expected.get("sha256"):
            raise ValueError(f"Release file SHA-256 mismatch: {path}")

    manifest = read_json(release_dir / "manifest.json")
    if manifest.get("state") != "labels_ready":
        raise ValueError(f"Release state is not labels_ready: {manifest.get('state')!r}")
    if manifest.get("automatic_labels"):
        raise ValueError("Refusing automatic labels in encyclopedia release")
    bundle_meta = read_json(release_dir / "bundle_metadata.json")
    queries: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    with (release_dir / "queries.jsonl").open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("_id")
            if not isinstance(qid, str) or not qid or qid in seen_qids:
                raise ValueError(f"Invalid or duplicate query ID in {release_dir / 'queries.jsonl'}")
            seen_qids.add(qid)
            queries.append(row)
    raw_qrels = read_json(release_dir / "qrels.json")
    if not isinstance(raw_qrels, Mapping) or set(raw_qrels) != seen_qids:
        raise ValueError(f"Release qrels/queries mismatch in {release_dir}")
    qrels: dict[str, dict[str, float]] = {}
    for qid, docs in raw_qrels.items():
        if not isinstance(docs, Mapping) or not docs:
            raise ValueError(f"Invalid qrels for query {qid!r}")
        qrels[qid] = {str(doc_id): float(score) for doc_id, score in docs.items()}
    if len(queries) != manifest.get("num_queries"):
        raise ValueError(f"Release query count mismatch in {release_dir}")
    return manifest, bundle_meta, queries, qrels


def _project_exported_queries(queries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Strip host-only answer/evidence metadata, matching export_dci."""

    exported: list[dict[str, Any]] = []
    for row in queries:
        group_fields = {**(row.get("metadata") or {}), **row}
        item: dict[str, Any] = {"_id": row["_id"], "text": row["text"]}
        for key in _LEAKAGE_GROUP_FIELDS:
            if key in group_fields and group_fields[key] is not None:
                item[key] = group_fields[key]
        exported.append(item)
    return exported


def _incremental_string_map_sha256(pairs: Sequence[tuple[str, str]]) -> str:
    """Compute stable_json_sha256({k: v}) in O(1) extra memory for pre-sorted keys."""

    digest = hashlib.sha256()
    digest.update(b"{")
    first = True
    prev_key = None
    for key, value in pairs:
        if prev_key is not None and key <= prev_key:
            raise ValueError("pairs must be strictly sorted by key for incremental hashing")
        prev_key = key
        if not first:
            digest.update(b",")
        first = False
        digest.update(json.dumps(key, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        digest.update(b":")
        digest.update(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    digest.update(b"}")
    return digest.hexdigest()


class ReleaseCorpusIndex:
    """Bounded-memory random-access index over a release's documents.jsonl.

    Produces canonical short IDs, rendered Markdown bytes, compatibility
    exclusions, and source_identity hashes identical to ``export_dci`` +
    ``build_document_task`` without writing millions of raw ``.md`` files.
    """

    def __init__(self, index_dir: Path, release_dir: Path, *, verify_release_hashes: bool = False) -> None:
        self.index_dir = Path(index_dir)
        self.release_dir = Path(release_dir)
        self.verify_release_hashes = verify_content_hashes = verify_release_hashes
        del verify_content_hashes
        self.meta = read_json(self.index_dir / "index_meta.json")
        if self.meta.get("schema_version") != INDEX_SCHEMA:
            raise ValueError(f"Unsupported corpus index schema: {self.meta.get('schema_version')!r}")
        if self.meta.get("release_completion_sha256") != sha256_file(self.release_dir / "_COMPLETE.json"):
            raise ValueError(f"Corpus index release completion hash mismatch: {self.index_dir}")
        self.offsets = np.load(self.index_dir / "offsets.npy", mmap_mode="r")
        self.doc_bytes = np.load(self.index_dir / "doc_sizes.npy", mmap_mode="r")
        self.doc_sha256_path = self.index_dir / "doc_sha256.bin"
        self.source_doc_ids: dict[str, str] = read_json(self.index_dir / "source_doc_ids.json")
        self.compatible_aliases: list[str] = [
            line.rstrip("\n")
            for line in (self.index_dir / "compatible_aliases.txt").open("r", encoding="utf-8")
            if line.strip()
        ]
        if len(self.compatible_aliases) != len(self.offsets) or len(self.compatible_aliases) != len(self.doc_bytes):
            raise ValueError(f"Corrupt corpus index arrays in {self.index_dir}")
        self._alias_to_pos: dict[str, int] | None = None
        self._doc_sha256_mmap: bytes | memoryview | None = None

    @property
    def document_count(self) -> int:
        return len(self.compatible_aliases)

    @property
    def compatible_queries(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with (self.index_dir / "compatible_queries.jsonl").open("r", encoding="utf-8", newline="") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    @property
    def compatible_original_qrels(self) -> dict[str, dict[str, float]]:
        return read_json(self.index_dir / "compatible_original_qrels.json")

    @property
    def compatible_canonical_qrels(self) -> dict[str, dict[str, float]]:
        return read_json(self.index_dir / "compatible_canonical_qrels.json")

    @property
    def source_identity(self) -> dict[str, Any]:
        return dict(self.meta["source_identity"])

    @property
    def alias_to_pos(self) -> dict[str, int]:
        if self._alias_to_pos is None:
            self._alias_to_pos = {alias: idx for idx, alias in enumerate(self.compatible_aliases)}
        return self._alias_to_pos

    def _load_sha256_bytes(self) -> bytes:
        if self._doc_sha256_mmap is None:
            self._doc_sha256_mmap = self.doc_sha256_path.read_bytes()
        return self._doc_sha256_mmap  # type: ignore[return-value]

    def alias_metadata(self, alias: str) -> tuple[int, str]:
        pos = self.alias_to_pos[alias]
        size = int(self.doc_bytes[pos])
        raw = self._load_sha256_bytes()[pos * 32 : (pos + 1) * 32]
        return size, raw.hex()

    def texts_for_shard(self, shard_index: int, shard_size: int) -> list[str]:
        if isinstance(shard_index, bool) or not isinstance(shard_index, int) or shard_index < 0:
            raise ValueError(f"invalid shard_index: {shard_index!r}")
        start = shard_index * shard_size
        if start >= self.document_count:
            raise ValueError(f"shard_index {shard_index} out of range for {self.document_count} docs")
        stop = min(start + shard_size, self.document_count)
        texts: list[str] = []
        docs_path = self.release_dir / "documents.jsonl"
        with docs_path.open("rb") as handle:
            for pos in range(start, stop):
                offset = int(self.offsets[pos, 0])
                length = int(self.offsets[pos, 1])
                handle.seek(offset)
                raw_line = handle.read(length)
                row = json.loads(raw_line.decode("utf-8"))
                rendered = render_doc_markdown(row.get("title", ""), row["text"])
                texts.append(rendered)
        return texts

    def render_doc_bytes_by_pos(self, pos: int, handle: Any | None = None) -> tuple[bytes, str]:
        offset = int(self.offsets[pos, 0])
        length = int(self.offsets[pos, 1])
        if handle is None:
            with (self.release_dir / "documents.jsonl").open("rb") as stream:
                stream.seek(offset)
                raw_line = stream.read(length)
        else:
            handle.seek(offset)
            raw_line = handle.read(length)
        row = json.loads(raw_line.decode("utf-8"))
        data = render_doc_markdown(row.get("title", ""), row["text"]).encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        expected_size = int(self.doc_bytes[pos])
        expected_hash = self._load_sha256_bytes()[pos * 32 : (pos + 1) * 32].hex()
        if len(data) != expected_size or digest != expected_hash:
            raise ValueError(f"Rendered document bytes mismatch index at pos={pos}")
        return data, digest

    @classmethod
    def ensure_built(
        cls,
        index_dir: Path,
        release_dir: Path,
        *,
        task: str,
        verify_release_hashes: bool = False,
    ) -> "ReleaseCorpusIndex":
        index_dir = Path(index_dir)
        complete_marker = index_dir / "_INDEX_COMPLETE.json"
        if complete_marker.is_file():
            return cls(index_dir, release_dir, verify_release_hashes=verify_release_hashes)

        manifest, bundle_meta, queries, qrels = verify_release_fast(
            release_dir, verify_content_hashes=verify_release_hashes
        )
        provenance = bundle_meta.get("provenance", {}) if isinstance(bundle_meta.get("provenance"), Mapping) else {}
        docs_path = release_dir / "documents.jsonl"

        print(f"[{task}] Building streaming corpus index from {docs_path}...", flush=True)
        raw_offsets: dict[str, tuple[int, int]] = {}
        with docs_path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line.decode("utf-8"))
                doc_id = row.get("_id")
                title = row.get("title", "")
                text = row.get("text")
                if not isinstance(doc_id, str) or not doc_id or doc_id in raw_offsets:
                    raise ValueError(f"Empty or duplicate corpus ID in {docs_path}: {doc_id!r}")
                if not isinstance(title, str) or not isinstance(text, str):
                    raise ValueError(f"Document title/text must be strings for {doc_id!r}")
                raw_offsets[doc_id] = (offset, len(line))

        if len(raw_offsets) != manifest.get("num_documents"):
            raise ValueError(f"Document count {len(raw_offsets)} != manifest num_documents {manifest.get('num_documents')}")

        original_to_alias = build_document_id_map(raw_offsets.keys())
        source_doc_ids = reverse_document_id_map(original_to_alias)

        doc_exclusions: list[dict[str, Any]] = []
        compatible_rows: list[tuple[str, str, int, int, int, bytes]] = []
        with docs_path.open("rb") as handle:
            processed = 0
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line.decode("utf-8"))
                original_id = row["_id"]
                alias = original_to_alias[original_id]
                text = row["text"]
                title = row.get("title", "")
                source_bytes = len(text.encode("utf-8"))
                if source_bytes > MAX_CORPUS_DOCUMENT_BYTES:
                    doc_exclusions.append({
                        "document_id": original_id,
                        "reason": "document_exceeds_1MB",
                        "source_text_bytes": source_bytes,
                    })
                    continue
                rendered_bytes = render_doc_markdown(title, text).encode("utf-8")
                reason = (
                    "document_exceeds_1MB"
                    if len(rendered_bytes) > MAX_CORPUS_DOCUMENT_BYTES
                    else "empty_document"
                    if not rendered_bytes.strip()
                    else None
                )
                if reason is not None:
                    doc_exclusions.append({
                        "document_id": original_id,
                        "reason": reason,
                        "rendered_bytes": len(rendered_bytes),
                    })
                    continue
                digest_bytes = hashlib.sha256(rendered_bytes).digest()
                compatible_rows.append((alias, original_id, offset, len(line), len(rendered_bytes), digest_bytes))
                processed += 1
                if processed % 1_000_000 == 0:
                    print(f"[{task}] Indexed {processed:,} / {len(raw_offsets):,} documents...", flush=True)

        if not compatible_rows:
            raise ValueError(f"No compatible corpus documents in {release_dir}")
        compatible_rows.sort(key=lambda item: item[0])
        compatible_originals = {item[1] for item in compatible_rows}

        compatible_queries: list[dict[str, Any]] = []
        query_exclusions: list[dict[str, Any]] = []
        original_qrels: dict[str, dict[str, float]] = {}
        for query in queries:
            qid = query["_id"]
            gold = qrels[qid]
            missing = sorted(doc_id for doc_id in gold if doc_id not in compatible_originals)
            if missing:
                query_exclusions.append({
                    "query_id": qid,
                    "reason": "positive_document_outside_compatible_corpus",
                    "document_ids": missing,
                })
                continue
            compatible_queries.append(query)
            original_qrels[qid] = dict(sorted(gold.items()))

        if not compatible_queries:
            raise ValueError(f"No compatible queries remaining in {release_dir}")

        exported_queries = _project_exported_queries(compatible_queries)
        sorted_exported_queries = sorted(exported_queries, key=lambda row: row["_id"])
        remapped_qrels = remap_qrels(original_qrels, original_to_alias)
        canonical_qrels = {
            qid: {alias: float(score) for alias, score in sorted(row.items())}
            for qid, row in sorted(remapped_qrels.items())
        }

        alias_hash_pairs = [(item[0], item[5].hex()) for item in compatible_rows]
        alias_orig_pairs = sorted(source_doc_ids.items())
        corpus_files_sha256 = _incremental_string_map_sha256(alias_hash_pairs)
        source_doc_ids_hash = _incremental_string_map_sha256(alias_orig_pairs)
        queries_hash = stable_json_sha256(sorted_exported_queries)
        release_manifest_sha256 = sha256_file(release_dir / "manifest.json")
        release_completion_sha256 = sha256_file(release_dir / "_COMPLETE.json")
        source_identity = {
            "queries_hash": queries_hash,
            "corpus_files_sha256": corpus_files_sha256,
            "source_doc_ids_hash": source_doc_ids_hash,
            "source_manifest_sha256": release_manifest_sha256,
            "source_inventory_sha256": corpus_files_sha256,
        }

        stage = index_dir.parent / f".{index_dir.name}.staging-{uuid.uuid4().hex[:8]}"
        stage.mkdir(parents=True, exist_ok=False)
        try:
            offsets_arr = np.asarray([(item[2], item[3]) for item in compatible_rows], dtype=np.uint64)
            sizes_arr = np.asarray([item[4] for item in compatible_rows], dtype=np.uint64)
            with (stage / "offsets.npy").open("xb") as handle:
                np.save(handle, offsets_arr, allow_pickle=False)
            with (stage / "doc_sizes.npy").open("xb") as handle:
                np.save(handle, sizes_arr, allow_pickle=False)
            with (stage / "doc_sha256.bin").open("xb") as handle:
                for item in compatible_rows:
                    handle.write(item[5])
            with (stage / "compatible_aliases.txt").open("x", encoding="utf-8") as handle:
                for item in compatible_rows:
                    handle.write(item[0] + "\n")
            write_json_new(stage / "source_doc_ids.json", source_doc_ids, compact=True)
            with (stage / "compatible_queries.jsonl").open("x", encoding="utf-8") as handle:
                for row in exported_queries:
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            write_json_new(stage / "compatible_original_qrels.json", original_qrels, compact=True)
            write_json_new(stage / "compatible_canonical_qrels.json", canonical_qrels, compact=True)

            source_meta = manifest.get("source", {})
            index_meta = {
                "schema_version": INDEX_SCHEMA,
                "task": task,
                "dataset": str(source_meta.get("dataset", task)),
                "revision": str(source_meta.get("revision", "unknown")),
                "resolved_revision": str(source_meta.get("resolved_revision", source_meta.get("revision", "unknown"))),
                "task_instruction": str(provenance.get("task_instruction", "")),
                "document_id_policy": DOCUMENT_ID_POLICY,
                "release_dir": str(release_dir),
                "release_manifest_sha256": release_manifest_sha256,
                "release_completion_sha256": release_completion_sha256,
                "num_raw_documents": len(raw_offsets),
                "num_compatible_documents": len(compatible_rows),
                "num_raw_queries": len(queries),
                "num_compatible_queries": len(exported_queries),
                "doc_exclusions": doc_exclusions,
                "query_exclusions": query_exclusions,
                "qrels_hash": stable_json_sha256(canonical_qrels),
                "original_qrels_hash": stable_json_sha256(original_qrels),
                "queries_hash": queries_hash,
                "source_doc_ids_hash": source_doc_ids_hash,
                "corpus_files_sha256": corpus_files_sha256,
                "source_identity": source_identity,
            }
            write_json_new(stage / "index_meta.json", index_meta)
            write_json_new(stage / "_INDEX_COMPLETE.json", {
                "schema_version": INDEX_SCHEMA,
                "task": task,
                "release_completion_sha256": release_completion_sha256,
                "index_meta_sha256": sha256_file(stage / "index_meta.json"),
                "created_at": now_utc(),
            })
            os.replace(stage, index_dir)
        except BaseException:
            if stage.exists():
                import shutil
                shutil.rmtree(stage, ignore_errors=True)
            raise
        print(
            f"[{task}] Index ready: {len(compatible_rows):,} compatible docs / {len(exported_queries):,} queries",
            flush=True,
        )
        return cls(index_dir, release_dir, verify_release_hashes=verify_release_hashes)


def _embedding_config(
    *,
    model_path: str = MODEL_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    weight_identity: str | None = None,
) -> EmbeddingConfig:
    return EmbeddingConfig(
        model_path=model_path,
        trust_remote_code=True,
        query_prompt=QUERY_PROMPT,
        document_prompt=DOCUMENT_PROMPT,
        max_length=MAX_LENGTH,
        pooling="mean",
        normalize=True,
        truncation_unit="tokens",
        character_max_length=None,
        device="cuda:0",
        batch_size=batch_size,
        chunk_size=4096,
        weight_identity=weight_identity,
    )


def _source_root(output_root: Path, source: str) -> Path:
    return Path(output_root) / source


def _read_existing_weight_identity(cache_dir: Path) -> str | None:
    shards_root = Path(cache_dir) / "shards"
    if not shards_root.is_dir():
        return None
    found: set[str] = set()
    for path in sorted(shards_root.glob("*/document-*.npz")):
        try:
            with np.load(path, allow_pickle=False) as payload:
                raw = payload["metadata"]
                metadata = json.loads(str(raw.item() if hasattr(raw, "item") else raw))
            value = metadata.get("identity", {}).get("weight_identity")
            if isinstance(value, str) and value:
                found.add(value)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"existing embedding cache metadata is unreadable: {path}") from exc
    if len(found) > 1:
        raise ValueError(f"existing embedding cache has conflicting weight identities: {cache_dir}")
    return next(iter(found), None)


def _resolve_weight_identity(model_path: str, cache_dir: Path, *, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    existing = _read_existing_weight_identity(cache_dir)
    if existing:
        return existing
    return model_weight_identity(model_path)


def _validate_canonical_shards_from_index(
    index: ReleaseCorpusIndex,
    *,
    cache_dir: Path,
    config: EmbeddingConfig,
    shard_size: int,
) -> list[int]:
    cache = EmbeddingShardCache(cache_dir, config, shard_size, weight_identity=config.weight_identity)
    total = (index.document_count + shard_size - 1) // shard_size
    complete: list[int] = []
    for shard_idx in range(total):
        if not cache._path("document", shard_idx).exists():
            continue
        shard_texts = index.texts_for_shard(shard_idx, shard_size)
        if cache.get_shard(shard_texts, kind="document", shard_index=shard_idx) is not None:
            complete.append(shard_idx)
    return complete


def _check_existing_shard_files_fast(
    total_docs: int,
    *,
    cache_dir: Path,
    config: EmbeddingConfig,
    shard_size: int,
) -> list[int]:
    """Read-only shard presence/header check when corpus index is not built yet."""

    cache = EmbeddingShardCache(cache_dir, config, shard_size, weight_identity=config.weight_identity)
    total = (total_docs + shard_size - 1) // shard_size
    present: list[int] = []
    for shard_idx in range(total):
        if cache._path("document", shard_idx).is_file():
            present.append(shard_idx)
    return present


def completed_source_status(
    source: str,
    output_root: Path,
    *,
    verify_content_hashes: bool = False,
) -> dict[str, Any] | None:
    root = _source_root(output_root, source)
    receipt_path = root / "catalog-row.json"
    if not receipt_path.exists():
        return None
    value = read_json(receipt_path)
    if value.get("source") != source or value.get("task") != source:
        raise ValueError(f"completed source receipt identity mismatch: {receipt_path}")
    ranking = Path(value.get("ranking", ""))
    if ranking != root / "ranking.json" or not ranking.is_file():
        raise ValueError(f"completed source ranking path mismatch: {receipt_path}")
    if sha256_file(ranking) != value.get("ranking_sha256"):
        raise ValueError(f"completed source ranking changed: {ranking}")
    pools = value.get("pools")
    if not isinstance(pools, list) or len(pools) != len(POOL_CAPACITIES):
        raise ValueError(f"completed source pool receipt incomplete: {receipt_path}")
    by_cap = {row.get("capacity"): row for row in pools if isinstance(row, Mapping)}
    checked: list[dict[str, Any]] = []
    for cap in POOL_CAPACITIES:
        row = by_cap.get(cap)
        if row is None:
            raise ValueError(f"completed source missing pool capacity {cap}: {receipt_path}")
        target = Path(row.get("path", ""))
        if target != root / f"pools-{cap}":
            raise ValueError(f"completed source pool path mismatch: {target}")
        completion = target / "metadata" / source / "_COMPLETE.json"
        expected = row.get("completion_sha256")
        if not completion.is_file() or not isinstance(expected, str) or sha256_file(completion) != expected:
            raise ValueError(f"completed source pool changed: {target}")
        verify_document_pool_suite(target, task=source, verify_content_hashes=verify_content_hashes)
        checked.append({"capacity": cap, "path": str(target), "completion_sha256": expected})
    return {"status": "complete", "receipt": str(receipt_path), "ranking": str(ranking), "pools": checked}


def partition_missing_shards(
    sources: Sequence[Mapping[str, Any]], *, worker_count: int,
) -> dict[int, list[dict[str, Any]]]:
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    workers = {index: [] for index in range(worker_count)}
    for source_index, entry in enumerate(sources):
        if entry.get("status") == "complete":
            continue
        pending = sorted(int(value) for value in entry.get("missing_shards", []))
        for shard_index in pending:
            owner = (source_index + shard_index) % worker_count
            workers[owner].append({"source": entry["source"], "shard": shard_index})
    return workers


def select_materialized_query_ids(
    source_id: str,
    compatible_queries: Sequence[Mapping[str, Any]],
    *,
    query_subset_size: int | None,
    sampling_preview_path: Path | None,
    seed: int = SEED,
) -> tuple[list[str], dict[str, Any]]:
    """Select all queries or a deterministic seed-42 preview + reserve subset."""

    all_ids = [row["_id"] for row in compatible_queries]
    all_set = set(all_ids)
    if query_subset_size is None or query_subset_size <= 0 or query_subset_size >= len(all_ids):
        return sorted(all_ids), {
            "mode": "all_eligible_queries",
            "seed": seed,
            "total_eligible_queries": len(all_ids),
            "materialized_query_count": len(all_ids),
            "preview_query_ids": [],
            "reserve_query_ids": [],
        }

    preview_ids: list[str] = []
    preview_source = "none"
    if sampling_preview_path is not None and Path(sampling_preview_path).is_file():
        preview = read_json(Path(sampling_preview_path))
        splits = preview.get("splits", {}).get(source_id)
        if isinstance(splits, Mapping):
            preview_ids = sorted(set(splits.get("dev", [])) | set(splits.get("test", [])))
            preview_source = str(sampling_preview_path)
    if not preview_ids:
        records = [{"_id": row["_id"], "text": row["text"], **{k: row[k] for k in _LEAKAGE_GROUP_FIELDS if k in row}} for row in compatible_queries]
        splits = sample_global_query_splits(
            {source_id: records},
            source_context_by_task={source_id: {"source_id": source_id, "source_family": source_id}},
            dev_size=10,
            test_size=50,
            smoke_size=1,
            seed=seed,
        )[source_id]
        preview_ids = sorted(set(splits["dev"]) | set(splits["test"]))
        preview_source = "computed_sample_global_query_splits"

    missing_preview = sorted(set(preview_ids) - all_set)
    if missing_preview:
        raise ValueError(f"{source_id}: sampling preview references incompatible query IDs: {missing_preview[:5]}")
    if query_subset_size < len(preview_ids):
        raise ValueError(
            f"{source_id}: query_subset_size={query_subset_size} is smaller than seed-42 preview ({len(preview_ids)})"
        )
    remaining = sorted(all_set - set(preview_ids))
    need_reserve = query_subset_size - len(preview_ids)
    scope_digest = hashlib.sha256(f"encyclopedia-reserve-v1:{seed}:{source_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(scope_digest, "big"))
    reserve_ids = sorted(rng.sample(remaining, need_reserve)) if need_reserve else []
    selected = sorted(set(preview_ids) | set(reserve_ids))
    return selected, {
        "mode": "seed42_preview_plus_deterministic_reserve",
        "seed": seed,
        "preview_source": preview_source,
        "total_eligible_queries": len(all_ids),
        "materialized_query_count": len(selected),
        "preview_query_count": len(preview_ids),
        "reserve_query_count": len(reserve_ids),
        "preview_query_ids": preview_ids,
        "reserve_query_ids": reserve_ids,
    }


def build_plan(
    *,
    release_root: Path = DEFAULT_RELEASE_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    source_names: Sequence[str] = DEFAULT_SOURCES,
    visible_devices: Sequence[str] | None = None,
    state_root: Path | None = None,
    model_path: str = MODEL_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shard_size: int = DEFAULT_SHARD_SIZE,
    query_subset_size: int | None = None,
    use_default_subsets: bool = True,
    sampling_preview: Path = DEFAULT_SAMPLING_PREVIEW,
    verify_release_hashes: bool = False,
    weight_identity: str | None = None,
    read_only: bool = True,
) -> dict[str, Any]:
    release_root = Path(release_root).absolute()
    output_root = Path(output_root).absolute()
    names = list(source_names)
    if not names or len(set(names)) != len(names) or any(name not in SOURCE_SPECS for name in names):
        raise ValueError(f"invalid or duplicate source list: {names}")
    slots = list(visible_devices) if visible_devices is not None else _resolve_gpu_slots()
    if not slots or len(set(slots)) != len(slots):
        raise ValueError(f"visible_devices must be non-empty distinct GPU slots: {slots}")
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"local embedding model directory does not exist: {model_path}")
    state_root = Path(state_root or (output_root / ".encyclopedia_pool_state")).absolute()

    entries: list[dict[str, Any]] = []
    for source in names:
        spec = SOURCE_SPECS[source]
        release_dir = release_root / source
        manifest, _, queries, _ = verify_release_fast(
            release_dir, verify_content_hashes=verify_release_hashes
        )
        effective_subset = (
            spec.default_query_subset if (query_subset_size is None and use_default_subsets)
            else None if (query_subset_size is not None and query_subset_size <= 0)
            else query_subset_size
        )
        completed = completed_source_status(source, output_root, verify_content_hashes=False)
        root = _source_root(output_root, source)
        cache_dir = root / "embedding-cache"
        index_dir = root / "source-index"
        base = {
            "source": source,
            "task": source,
            "language": spec.language,
            "release_dir": str(release_dir),
            "source_root": str(root),
            "index_dir": str(index_dir),
            "canonical_cache_dir": str(cache_dir),
            "state_root": str(state_root),
            "model_path": model_path,
            "batch_size": batch_size,
            "shard_size": shard_size,
            "max_length": MAX_LENGTH,
            "normalize": True,
            "query_prompt": QUERY_PROMPT,
            "document_prompt": DOCUMENT_PROMPT,
            "logical_device": "cuda:0",
            "query_subset_size": effective_subset,
        }
        if completed is not None:
            entries.append({
                **base,
                "status": "complete",
                "completed": completed,
                "documents": manifest.get("num_documents"),
                "queries": manifest.get("num_queries"),
                "total_shards": 0,
                "completed_shards": [],
                "missing_shards": [],
                "weight_identity": None,
            })
            continue

        resolved_weight_id = weight_identity or _read_existing_weight_identity(cache_dir)
        if not read_only:
            index = ReleaseCorpusIndex.ensure_built(
                index_dir, release_dir, task=source, verify_release_hashes=verify_release_hashes
            )
            doc_count = index.document_count
            query_count = len(index.compatible_queries)
            if resolved_weight_id is None:
                resolved_weight_id = model_weight_identity(model_path)
            cfg = _embedding_config(
                model_path=model_path, batch_size=batch_size, weight_identity=resolved_weight_id
            )
            completed_shards = _validate_canonical_shards_from_index(
                index, cache_dir=cache_dir, config=cfg, shard_size=shard_size
            )
        elif (index_dir / "_INDEX_COMPLETE.json").is_file():
            index = ReleaseCorpusIndex(index_dir, release_dir, verify_release_hashes=verify_release_hashes)
            doc_count = index.document_count
            query_count = len(index.compatible_queries)
            if resolved_weight_id is None:
                # In check-only mode avoid hashing multi-GB model weights unless shards exist.
                resolved_weight_id = _read_existing_weight_identity(cache_dir)
            if resolved_weight_id is not None:
                cfg = _embedding_config(
                    model_path=model_path, batch_size=batch_size, weight_identity=resolved_weight_id
                )
                completed_shards = _validate_canonical_shards_from_index(
                    index, cache_dir=cache_dir, config=cfg, shard_size=shard_size
                )
            else:
                completed_shards = []
        else:
            doc_count = int(manifest["num_documents"])
            query_count = len(queries)
            if resolved_weight_id is not None:
                cfg = _embedding_config(
                    model_path=model_path, batch_size=batch_size, weight_identity=resolved_weight_id
                )
                completed_shards = _check_existing_shard_files_fast(
                    doc_count, cache_dir=cache_dir, config=cfg, shard_size=shard_size
                )
            else:
                completed_shards = []

        total_shards = (doc_count + shard_size - 1) // shard_size
        completed_set = set(completed_shards)
        entries.append({
            **base,
            "status": "pending",
            "documents": doc_count,
            "queries": query_count,
            "total_shards": total_shards,
            "completed_shards": completed_shards,
            "missing_shards": [idx for idx in range(total_shards) if idx not in completed_set],
            "weight_identity": resolved_weight_id,
            "index_built": (index_dir / "_INDEX_COMPLETE.json").is_file(),
        })

    worker_tasks = partition_missing_shards(entries, worker_count=len(slots))
    plan = {
        "schema_version": SCHEMA,
        "mode": "check-only-plan" if read_only else "prepared-plan",
        "release_root": str(release_root),
        "output_root": str(output_root),
        "state_root": str(state_root),
        "sampling_preview": str(Path(sampling_preview).absolute()) if sampling_preview else None,
        "source_names": names,
        "parameters": {
            "recommended_python": REQUIRED_PYTHON,
            "model_path": model_path,
            "max_length": MAX_LENGTH,
            "normalize": True,
            "pooling": "mean",
            "query_prompt": QUERY_PROMPT,
            "document_prompt": DOCUMENT_PROMPT,
            "batch_size": batch_size,
            "shard_size": shard_size,
            "seed": SEED,
            "gpu_count": len(slots),
            "logical_device": "cuda:0",
            "output_dtype": "float32",
        },
        "visible_devices": slots,
        "sources": entries,
        "workers": [
            {
                "worker_index": idx,
                "physical_gpu": slots[idx],
                "logical_device": "cuda:0",
                "environment": {"CUDA_VISIBLE_DEVICES": slots[idx]},
                "tasks": worker_tasks[idx],
                "cache_root": str(state_root / "workers" / f"worker-{idx:02d}"),
            }
            for idx in range(len(slots))
        ],
        "runtime_provenance": runtime_provenance(visible_devices=slots),
        "boundary": "CPU/metadata preflight only" if read_only else "full plan",
    }
    return plan


class BatchedSentenceTransformerEncoder(SentenceTransformerEncoder):
    """SentenceTransformerEncoder with batched tokenizer truncation counting."""

    @staticmethod
    def _token_truncation_count(model: Any, texts: Sequence[str], max_length: int | None) -> int | None:
        if max_length is None:
            return 0
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return None
        text_list = list(texts)
        if not text_list:
            return 0
        try:
            count = 0
            batch_size = 1024
            for start in range(0, len(text_list), batch_size):
                batch = text_list[start : start + batch_size]
                encoded = tokenizer(
                    batch,
                    add_special_tokens=True,
                    truncation=False,
                    return_attention_mask=False,
                    return_length=True,
                )
                if not isinstance(encoded, Mapping):
                    raise TypeError("batched tokenizer did not return a mapping")
                lengths = encoded.get("length")
                if isinstance(lengths, list) and len(lengths) == len(batch) and all(
                    isinstance(item, int) and not isinstance(item, bool) for item in lengths
                ):
                    count += sum(1 for item in lengths if item > max_length)
                    continue
                input_ids = encoded.get("input_ids")
                if isinstance(input_ids, list) and len(input_ids) == len(batch) and all(
                    isinstance(item, list) for item in input_ids
                ):
                    count += sum(1 for item in input_ids if len(item) > max_length)
                    continue
                raise TypeError("batched tokenizer returned an unexpected shape")
            return count
        except Exception:
            return SentenceTransformerEncoder._token_truncation_count(model, text_list, max_length)


def dense_search_streaming(
    query_vectors: Any,
    document_chunks: Iterable[tuple[int, Any]],
    document_ids: Sequence[str],
    *,
    query_ids: Sequence[str] | None = None,
    top_k: int = 10,
    gold_doc_ids: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
    qrels: Mapping[str, Mapping[str, Any]] | None = None,
    normalize: bool = False,
    search_device: str = "cpu",
    query_block_size: int = 512,
) -> dict[str, dict[str, Any]]:
    """Search dense vectors in a single document-major pass over streamed chunks."""

    if query_ids is None:
        if qrels is not None and isinstance(qrels, Mapping):
            query_ids = list(qrels)
        elif isinstance(gold_doc_ids, Mapping):
            query_ids = list(gold_doc_ids)
    doc_ids = list(document_ids)
    if not doc_ids or len(set(doc_ids)) != len(doc_ids):
        raise ValueError("document_ids must be a non-empty sequence of unique IDs")
    q_ids, queries = _matrix_rows(query_vectors, query_ids, name="query")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(search_device, str) or not search_device:
        raise ValueError("search_device must be a non-empty device string")
    if isinstance(query_block_size, bool) or not isinstance(query_block_size, int) or query_block_size <= 0:
        raise ValueError("query_block_size must be a positive integer")
    if normalize:
        query_norms = np.linalg.norm(queries, axis=1, keepdims=True)
        if np.any(query_norms == 0):
            raise ValueError("cannot normalize zero vectors")
        queries = queries / query_norms
    if gold_doc_ids is not None and qrels is not None:
        raise ValueError("pass gold_doc_ids or qrels, not both")
    if qrels is not None:
        unknown_queries = sorted(set(qrels) - set(q_ids))
        if unknown_queries:
            raise ValueError(f"qrels contain unknown query IDs: {unknown_queries[:5]}")
        gold_doc_ids = {
            query_id: [doc_id for doc_id, label in row.items() if float(label) > 0]
            for query_id, row in qrels.items()
        }
    if gold_doc_ids is None:
        gold_mapping = {query_id: [] for query_id in q_ids}
    elif isinstance(gold_doc_ids, Mapping):
        gold_mapping = {query_id: list(gold_doc_ids.get(query_id, [])) for query_id in q_ids}
    else:
        gold_mapping = {query_id: list(gold_doc_ids) for query_id in q_ids}
    known_docs = set(doc_ids)
    for query_id, gold in gold_mapping.items():
        if len(set(gold)) != len(gold) or any(doc_id not in known_docs for doc_id in gold):
            raise ValueError(f"gold document IDs are invalid for query {query_id!r}")

    doc_positions = {doc_id: index for index, doc_id in enumerate(doc_ids)}
    gold_by_pos: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for q_idx, query_id in enumerate(q_ids):
        for doc_id in gold_mapping[query_id]:
            gold_by_pos[doc_positions[doc_id]].append((q_idx, doc_id))

    num_docs = len(doc_ids)
    num_queries = len(q_ids)
    effective_top_k = min(top_k, num_docs)
    best_indices = [np.empty(0, dtype="int64") for _ in range(num_queries)]
    best_scores = [np.empty(0, dtype="float32") for _ in range(num_queries)]
    score_maps: list[dict[str, float]] = [{} for _ in range(num_queries)]

    def stable_row_topk(scores_row: Any, start: int, limit: int) -> tuple[Any, Any]:
        count = int(scores_row.shape[0])
        if count == 0 or limit <= 0:
            return np.empty(0, dtype="int64"), np.empty(0, dtype="float32")
        limit = min(limit, count)
        global_indices = np.arange(start, start + count, dtype="int64")
        if limit < count:
            cutoff = np.partition(scores_row, count - limit)[count - limit]
            candidates = np.flatnonzero(scores_row >= cutoff)
        else:
            candidates = np.arange(count, dtype="int64")
        order = np.lexsort((global_indices[candidates], -scores_row[candidates]))[:limit]
        chosen = candidates[order]
        return global_indices[chosen], scores_row[chosen]

    def merge_row_topk(q_idx: int, cand_indices: Any, cand_scores: Any) -> None:
        if len(cand_indices) == 0:
            return
        merged_indices = np.concatenate((best_indices[q_idx], np.asarray(cand_indices, dtype="int64")))
        merged_scores = np.concatenate((best_scores[q_idx], np.asarray(cand_scores, dtype="float32")))
        order = np.lexsort((merged_indices, -merged_scores))[:effective_top_k]
        best_indices[q_idx] = merged_indices[order]
        best_scores[q_idx] = merged_scores[order]

    def validate_chunk(start: int, raw_chunk: Any, expected_start: int) -> Any:
        if start != expected_start:
            raise ValueError(f"document_chunks out of order: expected start {expected_start}, got {start}")
        chunk = np.asarray(raw_chunk, dtype="float32")
        if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] != queries.shape[1]:
            raise ValueError("document chunk matrix has invalid shape or dimension")
        if start + chunk.shape[0] > num_docs or not np.isfinite(chunk).all():
            raise ValueError("document chunk exceeds document_ids length or contains non-finite values")
        if normalize:
            doc_norms = np.linalg.norm(chunk, axis=1, keepdims=True)
            if np.any(doc_norms == 0):
                raise ValueError("cannot normalize zero vectors")
            chunk = chunk / doc_norms
        return chunk

    expected_start = 0
    chunk_sizes: list[int] = []
    if search_device == "cpu":
        for start, raw_chunk in document_chunks:
            chunk = validate_chunk(start, raw_chunk, expected_start)
            chunk_len = int(chunk.shape[0])
            chunk_sizes.append(chunk_len)
            stop = start + chunk_len
            chunk_golds = [pos for pos in range(start, stop) if pos in gold_by_pos]
            for qs in range(0, num_queries, query_block_size):
                qe = min(qs + query_block_size, num_queries)
                scores_block = queries[qs:qe] @ chunk.T
                for local_q in range(qe - qs):
                    q_idx = qs + local_q
                    cand_idx, cand_val = stable_row_topk(scores_block[local_q], start, effective_top_k)
                    merge_row_topk(q_idx, cand_idx, cand_val)
                for pos in chunk_golds:
                    local_d = pos - start
                    for q_idx, doc_id in gold_by_pos[pos]:
                        if qs <= q_idx < qe:
                            score_maps[q_idx][doc_id] = float(scores_block[q_idx - qs, local_d])
            expected_start = stop
        effective_query_batch_size = query_block_size
    else:
        if not search_device.startswith("cuda"):
            raise ValueError("search_device must be 'cpu' or a CUDA device such as 'cuda:0'")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA dense search requested but unavailable: {search_device}")
        device = torch.device(search_device)
        if device.type != "cuda":
            raise ValueError("search_device must be 'cpu' or a CUDA device")
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        precision_getter = getattr(torch, "get_float32_matmul_precision", None)
        precision_setter = getattr(torch, "set_float32_matmul_precision", None)
        old_precision = precision_getter() if precision_getter is not None else None
        effective_query_batch_size = min(query_block_size, num_queries) if num_queries else query_block_size
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            if precision_setter is not None:
                precision_setter("highest")
            with torch.inference_mode():
                for start, raw_chunk in document_chunks:
                    chunk = validate_chunk(start, raw_chunk, expected_start)
                    chunk_len = int(chunk.shape[0])
                    chunk_sizes.append(chunk_len)
                    stop = start + chunk_len
                    chunk_golds = [pos for pos in range(start, stop) if pos in gold_by_pos]
                    doc_chunk_gpu = torch.as_tensor(chunk, dtype=torch.float32, device=device)
                    try:
                        qs = 0
                        while qs < num_queries:
                            qe = min(qs + effective_query_batch_size, num_queries)
                            batch_count = qe - qs
                            batch_queries_gpu = None
                            try:
                                batch_queries_gpu = torch.as_tensor(
                                    queries[qs:qe], dtype=torch.float32, device=device
                                )
                                scores_gpu = batch_queries_gpu @ doc_chunk_gpu.transpose(0, 1)
                                limit = min(effective_top_k, chunk_len)
                                if limit < chunk_len:
                                    top_vals_gpu, top_idx_gpu = torch.topk(
                                        scores_gpu, limit, dim=1, largest=True, sorted=True
                                    )
                                    cutoff_gpu = top_vals_gpu[:, -1:]
                                    ge_counts = (scores_gpu >= cutoff_gpu).sum(dim=1).cpu().numpy()
                                    top_vals_np = top_vals_gpu.float().cpu().numpy()
                                    top_idx_np = top_idx_gpu.cpu().numpy()
                                else:
                                    ge_counts = None
                                    top_vals_np = None
                                    top_idx_np = None
                                    full_scores_np = scores_gpu.float().cpu().numpy()
                                for pos in chunk_golds:
                                    local_d = pos - start
                                    for q_idx, doc_id in gold_by_pos[pos]:
                                        if qs <= q_idx < qe:
                                            score_maps[q_idx][doc_id] = float(
                                                scores_gpu[q_idx - qs, local_d].item()
                                            )
                                for local_q in range(batch_count):
                                    q_idx = qs + local_q
                                    if limit == chunk_len:
                                        cand_idx, cand_val = stable_row_topk(
                                            full_scores_np[local_q], start, limit
                                        )
                                    elif int(ge_counts[local_q]) == limit:
                                        cand_idx = start + top_idx_np[local_q].astype("int64")
                                        cand_val = top_vals_np[local_q].astype("float32")
                                        order = np.lexsort((cand_idx, -cand_val))
                                        cand_idx = cand_idx[order]
                                        cand_val = cand_val[order]
                                    else:
                                        cutoff_val = float(top_vals_np[local_q, -1])
                                        mask_idx = torch.nonzero(
                                            scores_gpu[local_q] >= cutoff_val, as_tuple=False
                                        ).squeeze(-1)
                                        mask_vals = scores_gpu[local_q, mask_idx].float().cpu().numpy()
                                        cand_idx = start + mask_idx.cpu().numpy().astype("int64")
                                        order = np.lexsort((cand_idx, -mask_vals))[:limit]
                                        cand_idx = cand_idx[order]
                                        cand_val = mask_vals[order].astype("float32")
                                    merge_row_topk(q_idx, cand_idx, cand_val)
                            except RuntimeError as exc:
                                if batch_count <= 1 or "out of memory" not in str(exc).lower():
                                    raise
                                effective_query_batch_size = max(1, batch_count // 2)
                                if batch_queries_gpu is not None:
                                    del batch_queries_gpu
                                torch.cuda.empty_cache()
                                continue
                            if batch_queries_gpu is not None:
                                del batch_queries_gpu
                            qs = qe
                    finally:
                        del doc_chunk_gpu
                    expected_start = stop
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
            if precision_setter is not None and old_precision is not None:
                precision_setter(old_precision)

    if expected_start != num_docs:
        raise ValueError(f"document_chunks covered {expected_start} docs, expected {num_docs}")

    output: dict[str, dict[str, Any]] = {}
    for q_idx, query_id in enumerate(q_ids):
        selected_indices = best_indices[q_idx]
        selected_scores = best_scores[q_idx]
        selected_ids = [doc_ids[int(index)] for index in selected_indices]
        score_map = score_maps[q_idx]
        for index, value in zip(selected_indices, selected_scores):
            score_map.setdefault(doc_ids[int(index)], float(value))
        output_scores: dict[str, float] = {doc_id: score_map[doc_id] for doc_id in selected_ids}
        for doc_id in gold_mapping[query_id]:
            if doc_id not in output_scores:
                output_scores[doc_id] = score_map[doc_id]
        output[query_id] = {
            "ranked_doc_ids": selected_ids,
            "scores": output_scores,
            "top_k": top_k,
            "gold_doc_ids": gold_mapping[query_id],
            "similarity": "dot_product" if not normalize else "cosine",
            "chunk_size": max(chunk_sizes, default=0),
            "search_device": search_device,
            "search_query_batch_size": query_block_size,
            "search_query_batch_size_effective": effective_query_batch_size,
        }
    return output


def _encoder_for(entry: Mapping[str, Any], encoder_factory: Any | None = None):
    if encoder_factory is None:
        encoder_factory = BatchedSentenceTransformerEncoder
    cfg = _embedding_config(
        model_path=str(entry["model_path"]),
        batch_size=int(entry["batch_size"]),
        weight_identity=entry.get("weight_identity"),
    )
    encoder = encoder_factory(cfg)
    expected = entry.get("weight_identity")
    if expected and hasattr(encoder, "_weight_identity"):
        encoder._weight_identity = expected
    return encoder, cfg


def encode_document_shards(
    entry: Mapping[str, Any],
    shard_indices: Sequence[int],
    *,
    encoder_factory: Any | None = None,
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    source = str(entry["source"])
    index = ReleaseCorpusIndex(Path(entry["index_dir"]), Path(entry["release_dir"]))
    shard_size = int(entry["shard_size"])
    cache_dir = Path(entry.get("worker_cache_dir") or entry["canonical_cache_dir"])
    cfg = _embedding_config(
        model_path=str(entry["model_path"]),
        batch_size=int(entry["batch_size"]),
        weight_identity=entry.get("weight_identity"),
    )
    cache = EmbeddingShardCache(cache_dir, cfg, shard_size, weight_identity=entry.get("weight_identity"))
    wanted = sorted(set(int(idx) for idx in shard_indices))
    total = (index.document_count + shard_size - 1) // shard_size
    if any(idx < 0 or idx >= total for idx in wanted):
        raise ValueError(f"invalid shard index in {wanted} for {source} (total={total})")

    reused: list[int] = []
    missing: list[int] = []
    for shard_idx in wanted:
        shard_texts = index.texts_for_shard(shard_idx, shard_size)
        if cache.get_shard(shard_texts, kind="document", shard_index=shard_idx) is None:
            missing.append(shard_idx)
        else:
            reused.append(shard_idx)

    encoded: list[int] = []
    if missing:
        encoder, _ = _encoder_for(entry, encoder_factory)
        started = time.monotonic()
        for pos_idx, shard_idx in enumerate(missing, 1):
            shard_texts = index.texts_for_shard(shard_idx, shard_size)
            values = np.asarray(encoder.encode(shard_texts, kind="document"), dtype="float32")
            if values.ndim != 2 or values.shape[0] != len(shard_texts) or not np.isfinite(values).all():
                raise ValueError(f"encoder returned invalid float32 matrix for {source} shard {shard_idx}")
            meta = getattr(encoder, "last_metadata", {})
            audit = {
                "truncation": meta.get("truncation", {}),
                "requested_batch_size": int(entry["batch_size"]),
                "effective_batch_size": int(meta.get("effective_batch_size", entry["batch_size"])),
                "oom_retries": int(meta.get("oom_retries", 0)),
                "runtime": dict(runtime or {}),
                "logical_device": "cuda:0",
                "output_dtype": "float32",
            }
            cache.set_shard(shard_texts, values, kind="document", shard_index=shard_idx, audit=audit)
            encoded.append(shard_idx)
            elapsed = time.monotonic() - started
            rate = pos_idx / elapsed if elapsed > 0 else 0.0
            eta = (len(missing) - pos_idx) / rate if rate > 0 else 0.0
            print(
                f"[worker:{source}] shard {shard_idx} ({pos_idx}/{len(missing)}) done | "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
    return {
        "source": source,
        "cache_dir": str(cache_dir),
        "reused_shards": reused,
        "encoded_shards": encoded,
        "requested_shards": wanted,
    }


def merge_document_shards(
    entry: Mapping[str, Any],
    worker_shard_indices: Mapping[int, Sequence[int]],
    *,
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    source = str(entry["source"])
    index = ReleaseCorpusIndex(Path(entry["index_dir"]), Path(entry["release_dir"]))
    shard_size = int(entry["shard_size"])
    cfg = _embedding_config(
        model_path=str(entry["model_path"]),
        batch_size=int(entry["batch_size"]),
        weight_identity=entry.get("weight_identity"),
    )
    canonical = EmbeddingShardCache(
        Path(entry["canonical_cache_dir"]), cfg, shard_size, weight_identity=entry.get("weight_identity")
    )
    merged: list[int] = []
    reused: list[int] = []
    for worker_index in sorted(worker_shard_indices):
        worker_cache_dir = Path(entry["state_root"]) / "workers" / f"worker-{worker_index:02d}" / source / "embedding-cache"
        worker_cache = EmbeddingShardCache(
            worker_cache_dir, cfg, shard_size, weight_identity=entry.get("weight_identity")
        )
        for shard_idx in sorted(set(int(v) for v in worker_shard_indices[worker_index])):
            shard_texts = index.texts_for_shard(shard_idx, shard_size)
            existing_vec, _ = canonical.get_shard(
                shard_texts, kind="document", shard_index=shard_idx, with_metadata=True
            )
            if existing_vec is not None:
                reused.append(shard_idx)
                continue
            vectors, metadata = worker_cache.get_shard(
                shard_texts, kind="document", shard_index=shard_idx, with_metadata=True
            )
            if vectors is None or metadata is None:
                raise FileNotFoundError(f"worker {worker_index} did not produce {source} shard {shard_idx}")
            audit = dict(metadata.get("audit", {})) if isinstance(metadata.get("audit"), Mapping) else {}
            audit["merged_at"] = now_utc()
            audit["merge_runtime"] = dict(runtime or {})
            canonical.set_shard(shard_texts, vectors, kind="document", shard_index=shard_idx, audit=audit)
            merged.append(shard_idx)
            print(f"[merge:{source}] shard={shard_idx} published from worker={worker_index}", flush=True)

    total_shards = (index.document_count + shard_size - 1) // shard_size
    for shard_idx in range(total_shards):
        if not canonical._path("document", shard_idx).is_file():
            raise ValueError(f"canonical cache missing shard {shard_idx} for {source}")
        if canonical.get_shard(index.texts_for_shard(shard_idx, shard_size), kind="document", shard_index=shard_idx) is None:
            raise ValueError(f"canonical cache invalid shard {shard_idx} for {source}")
    return {
        "source": source,
        "merged_shards": sorted(merged),
        "reused_shards": sorted(reused),
        "total_shards": total_shards,
        "cache_dir": str(entry["canonical_cache_dir"]),
    }


def compare_embedding_vectors(expected: Any, actual: Any) -> dict[str, Any]:
    expected = np.asarray(expected, dtype="float32")
    actual = np.asarray(actual, dtype="float32")
    if expected.shape != actual.shape or expected.ndim != 2 or not expected.size:
        raise ValueError(f"smoke vector shape mismatch: expected={expected.shape}, actual={actual.shape}")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("smoke vectors contain non-finite values")
    max_abs = float(np.abs(expected - actual).max())
    expected_norm = np.linalg.norm(expected, axis=1)
    actual_norm = np.linalg.norm(actual, axis=1)
    if np.any(expected_norm == 0) or np.any(actual_norm == 0):
        raise ValueError("smoke vectors contain zero norm")
    cosine = np.sum(expected * actual, axis=1) / (expected_norm * actual_norm)
    min_cosine_observed = float(cosine.min())
    passed = max_abs <= SMOKE_MAX_ABS_TOL and min_cosine_observed >= SMOKE_MIN_COSINE
    result = {
        "rows": int(expected.shape[0]),
        "dimensions": int(expected.shape[1]),
        "max_abs_diff": max_abs,
        "min_cosine": min_cosine_observed,
        "max_abs_tolerance": SMOKE_MAX_ABS_TOL,
        "min_cosine_threshold": SMOKE_MIN_COSINE,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"cached-vector compatibility smoke failed: max_abs_diff={max_abs:.8g}, "
            f"min_cosine={min_cosine_observed:.8g}"
        )
    return result


def _smoke_source(plan: Mapping[str, Any], source: str, *, encoder_factory: Any | None = None) -> dict[str, Any]:
    entry = next(row for row in plan["sources"] if row["source"] == source)
    index = ReleaseCorpusIndex(Path(entry["index_dir"]), Path(entry["release_dir"]))
    shard_size = int(entry["shard_size"])
    texts = index.texts_for_shard(0, shard_size)[:2]
    if not texts:
        raise ValueError(f"cannot smoke empty source: {source}")
    encoder, cfg = _encoder_for(entry, encoder_factory)
    cache = EmbeddingShardCache(
        Path(entry["canonical_cache_dir"]), cfg, shard_size, weight_identity=entry.get("weight_identity")
    )
    compared = None
    compared_shard = None
    cached_runtime = None
    for shard_idx in sorted(int(v) for v in entry.get("completed_shards", [])):
        shard_texts = index.texts_for_shard(shard_idx, shard_size)
        saved, metadata = cache.get_shard(shard_texts, kind="document", shard_index=shard_idx, with_metadata=True)
        if saved is None or metadata is None:
            continue
        audit = metadata.get("audit") if isinstance(metadata, Mapping) else None
        if isinstance(audit, Mapping) and isinstance(audit.get("runtime"), Mapping):
            cached_runtime = dict(audit["runtime"])
        sample_count = min(2, len(shard_texts))
        fresh = np.asarray(encoder.encode(shard_texts[:sample_count], kind="document"), dtype="float32")
        compared = compare_embedding_vectors(saved[:sample_count], fresh)
        compared_shard = shard_idx
        break
    if compared is None:
        fresh = np.asarray(encoder.encode(texts, kind="document"), dtype="float32")
        if fresh.ndim != 2 or fresh.shape[0] != len(texts) or not np.isfinite(fresh).all():
            raise ValueError(f"smoke encoder returned invalid matrix for {source}")
    return {
        "source": source,
        "documents": int(fresh.shape[0]),
        "shape": list(fresh.shape),
        "dtype": str(fresh.dtype),
        "inference_executed": True,
        "device": "cuda:0",
        "cached_vector_comparison": compared or {
            "status": "not_applicable",
            "reason": "no completed canonical document shard was available for comparison",
        },
        "cached_vector_runtime_provenance": cached_runtime or {
            "status": "unrecorded",
            "reason": "no prior cached shard runtime provenance",
        },
        "cached_shard": compared_shard,
        "runtime_provenance": runtime_provenance(visible_devices=[os.environ.get("CUDA_VISIBLE_DEVICES", "unknown")]),
    }


def rank_source_streaming(
    entry: Mapping[str, Any],
    *,
    encoder_factory: Any | None = None,
    search_device: str = "cuda:0",
    query_block_size: int = DEFAULT_QUERY_BLOCK_SIZE,
) -> Path:
    """Encode queries and run single-pass streaming dense retrieval over cached shards."""

    source = str(entry["source"])
    root = Path(entry["source_root"])
    ranking_path = root / "ranking.json"
    if ranking_path.is_file():
        print(f"[rank:{source}] Reusing existing {ranking_path}", flush=True)
        return ranking_path

    index = ReleaseCorpusIndex(Path(entry["index_dir"]), Path(entry["release_dir"]))
    shard_size = int(entry["shard_size"])
    encoder, cfg = _encoder_for(entry, encoder_factory)
    cache_dir = Path(entry["canonical_cache_dir"])
    cache = EmbeddingShardCache(cache_dir, cfg, shard_size, weight_identity=entry.get("weight_identity"))

    queries = index.compatible_queries
    query_ids = [row["_id"] for row in queries]
    query_texts = [row["text"] for row in queries]
    original_qrels = index.compatible_original_qrels
    corpus_ids = [index.source_doc_ids[alias] for alias in index.compatible_aliases]

    print(f"[rank:{source}] Encoding {len(query_texts):,} queries...", flush=True)
    qv = encoder.encode_with_cache(
        query_texts,
        kind="query",
        cache_dir=cache_dir,
        cache_shard_size=shard_size,
    )
    query_audit = dict(getattr(encoder, "last_metadata", {}))

    total_shards = (index.document_count + shard_size - 1) // shard_size
    doc_trunc_total = 0
    doc_trunc_known = True
    eff_batches: list[int] = []
    oom_retries = 0

    def chunk_iterator() -> Iterator[tuple[int, np.ndarray]]:
        nonlocal doc_trunc_total, doc_trunc_known, oom_retries
        for shard_idx in range(total_shards):
            start = shard_idx * shard_size
            shard_texts = index.texts_for_shard(shard_idx, shard_size)
            vectors, metadata = cache.get_shard(
                shard_texts, kind="document", shard_index=shard_idx, with_metadata=True
            )
            if vectors is None or metadata is None:
                raise FileNotFoundError(f"missing canonical document shard {shard_idx} for {source}")
            audit = metadata.get("audit", {}) if isinstance(metadata, Mapping) else {}
            trunc = audit.get("truncation", {}) if isinstance(audit, Mapping) else {}
            if isinstance(trunc.get("count"), int):
                doc_trunc_total += int(trunc["count"])
            else:
                doc_trunc_known = False
            if isinstance(audit.get("effective_batch_size"), int):
                eff_batches.append(int(audit["effective_batch_size"]))
            if isinstance(audit.get("oom_retries"), int):
                oom_retries += int(audit["oom_retries"])
            yield start, np.asarray(vectors, dtype="float32")

    print(
        f"[rank:{source}] Running streaming dense search ({len(query_ids):,} queries × {len(corpus_ids):,} docs, device={search_device})...",
        flush=True,
    )
    started = time.monotonic()
    results = dense_search_streaming(
        qv,
        chunk_iterator(),
        corpus_ids,
        query_ids=query_ids,
        top_k=1000,
        qrels=original_qrels,
        normalize=False,
        search_device=search_device,
        query_block_size=query_block_size,
    )
    elapsed = time.monotonic() - started
    print(f"[rank:{source}] Dense search completed in {elapsed:.1f}s", flush=True)

    rankings_map: dict[str, list[str]] = {}
    scores_map: dict[str, dict[str, float]] = {}
    for qid in query_ids:
        row = results[qid]
        rankings_map[qid] = list(row["ranked_doc_ids"])
        scores_map[qid] = {doc_id: float(val) for doc_id, val in row["scores"].items()}

    weight_id = entry.get("weight_identity") or model_weight_identity(cfg.model_path)
    model_payload = cfg.to_dict()
    model_payload["path"] = cfg.model_path
    model_payload["weight_identity"] = weight_id
    model_payload["tokenizer_identity"] = _component_identity(cfg.model_path, component="tokenizer")
    model_payload["model_config_identity"] = _component_identity(cfg.model_path, component="model_config")

    payload = {
        "schema_version": RANKINGS_SCHEMA_VERSION,
        "task": source,
        "model": model_payload,
        "source_identity": index.source_identity,
        "rankings": rankings_map,
        "scores": scores_map,
        "encoding_audit": {
            "documents": {
                "shard_count": total_shards,
                "shard_size": shard_size,
                "requested_batch_size": int(entry["batch_size"]),
                "effective_batch_size": min(eff_batches, default=int(entry["batch_size"])),
                "oom_retries": oom_retries,
                "truncation": {
                    "max_length": MAX_LENGTH,
                    "unit": "tokens",
                    "count": doc_trunc_total if doc_trunc_known else None,
                },
            },
            "queries": query_audit,
        },
        "search_audit": {
            "algorithm": "dense_search_streaming",
            "search_device": search_device,
            "query_block_size": query_block_size,
            "elapsed_seconds": elapsed,
            "tf32": False if search_device.startswith("cuda") else None,
        },
        "verification_audit": {
            "verification_policy": "content-hashes-verified",
            "content_hashes_verified": True,
            "weight_identity": weight_id,
        },
    }
    write_json_atomic(ranking_path, payload, compact=True)
    return ranking_path


def publish_pools_from_ranking(
    entry: Mapping[str, Any],
    *,
    ranking_path: Path,
    sampling_preview_path: Path | None,
    io_workers: int = DEFAULT_IO_WORKERS,
    verify_pool_hashes: bool = True,
    runtime_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select Lite200/Full1000 pools and materialize only pooled document files."""

    started = time.monotonic()
    source = str(entry["source"])
    root = Path(entry["source_root"])
    index = ReleaseCorpusIndex(Path(entry["index_dir"]), Path(entry["release_dir"]))
    compatible_queries = index.compatible_queries
    query_map = {row["_id"]: row for row in compatible_queries}
    original_qrels = index.compatible_original_qrels
    canonical_qrels = index.compatible_canonical_qrels
    corpus_ids = [index.source_doc_ids[alias] for alias in index.compatible_aliases]
    corpus_ids_set = set(corpus_ids)
    original_to_alias = {orig: alias for alias, orig in index.source_doc_ids.items()}

    subset_size = entry.get("query_subset_size")
    selected_qids, selection_meta = select_materialized_query_ids(
        source,
        compatible_queries,
        query_subset_size=subset_size,
        sampling_preview_path=sampling_preview_path,
        seed=SEED,
    )
    selection_path = root / "materialized_query_selection.json"
    if not selection_path.exists():
        write_json_new(selection_path, selection_meta)

    ranking_payload = read_json(ranking_path)
    if ranking_payload.get("schema_version") != RANKINGS_SCHEMA_VERSION or ranking_payload.get("task") != source:
        raise ValueError(f"invalid ranking payload in {ranking_path}")
    if ranking_payload.get("source_identity") != index.source_identity:
        raise ValueError(f"ranking source_identity mismatch in {ranking_path}")
    rankings = ranking_payload["rankings"]
    scores = ranking_payload["scores"]

    selected_query_rows = sorted((query_map[qid] for qid in selected_qids), key=lambda row: row["_id"])
    selected_original_qrels = {qid: original_qrels[qid] for qid in selected_qids}
    selected_canonical_qrels = {qid: canonical_qrels[qid] for qid in selected_qids}
    pool_queries_hash = stable_json_sha256(selected_query_rows)
    pool_qrels_hash = stable_json_sha256(selected_canonical_qrels)
    pool_original_qrels_hash = stable_json_sha256(selected_original_qrels)
    pool_source_identity = {
        **index.source_identity,
        "queries_hash": pool_queries_hash,
    }

    doc_id_files = {alias: doc_id_to_filename(alias) for alias in index.compatible_aliases}
    source_doc_ids_bytes = (index.index_dir / "source_doc_ids.json").read_bytes()
    doc_id_files_bytes = (
        json.dumps(doc_id_files, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")
    queries_bytes = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for row in selected_query_rows
    ).encode("utf-8")
    original_qrels_bytes = (
        json.dumps(selected_original_qrels, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")
    canonical_qrels_bytes = (
        json.dumps(selected_canonical_qrels, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")

    pool_rows: list[dict[str, Any]] = []
    pool_stats: dict[str, Any] = {}
    for capacity in POOL_CAPACITIES:
        target = root / f"pools-{capacity}"
        if target.exists():
            print(f"[pool:{source}] Verifying existing {target}...", flush=True)
            verify_document_pool_suite(target, task=source, verify_content_hashes=verify_pool_hashes)
            completion = target / "metadata" / source / "_COMPLETE.json"
            pool_rows.append({"capacity": capacity, "path": str(target), "completion_sha256": sha256_file(completion)})
            continue

        print(f"[pool:{source}] Building pools-{capacity} for {len(selected_qids):,} queries...", flush=True)
        stage = root / f".pools-{capacity}.staging-{uuid.uuid4().hex[:8]}"
        metadata_dir = stage / "metadata" / source
        workspace_dir = stage / "workspaces" / source
        shared_corpus = workspace_dir / "corpus"
        metadata_dir.mkdir(parents=True, exist_ok=False)
        shared_corpus.mkdir(parents=True, exist_ok=False)

        try:
            pool_records: dict[str, dict[str, Any]] = {}
            selected_aliases_union: set[str] = set()
            injection_counts: list[int] = []
            for qid in selected_qids:
                selected_original, audit = _select_via_validated(
                    corpus_ids,
                    corpus_ids_set,
                    rankings[qid],
                    selected_original_qrels[qid],
                    scores=scores[qid],
                    capacity=capacity,
                    seed=SEED,
                    task=source,
                    query_id=qid,
                )
                # Keep memory bounded: select_candidate_ids is fast for <= 30k docs,
                # whereas _select_candidate_ids_validated avoids O(N) set creation per query for 5M docs.
                canonical_aliases = [original_to_alias[doc_id] for doc_id in selected_original]
                selected_aliases_union.update(canonical_aliases)
                injection_counts.append(int(audit["injection_count"]))
                pool_records[qid] = {
                    "query_id": qid,
                    "candidate_doc_ids": canonical_aliases,
                    "candidate_original_doc_ids": list(selected_original),
                    "candidate_scores": audit["selected_scores"],
                    "ordering": audit["ordering"],
                    "num_docs": len(canonical_aliases),
                    "audit": audit,
                }

            sorted_union = sorted(selected_aliases_union)
            print(
                f"[pool:{source}] Materializing {len(sorted_union):,} pooled documents into {shared_corpus}...",
                flush=True,
            )
            inventory: dict[str, dict[str, Any]] = {}
            alias_to_pos = index.alias_to_pos

            # Group selected positions in ascending file-offset order for fast sequential reads.
            ordered_by_offset = sorted(
                ((int(index.offsets[alias_to_pos[alias], 0]), alias_to_pos[alias], alias) for alias in sorted_union),
                key=lambda item: item[0],
            )

            def write_batch(batch_items: Sequence[tuple[int, int, str]]) -> list[tuple[str, dict[str, Any]]]:
                out: list[tuple[str, dict[str, Any]]] = []
                with (index.release_dir / "documents.jsonl").open("rb") as stream:
                    for _, pos, alias in batch_items:
                        data, digest = index.render_doc_bytes_by_pos(pos, handle=stream)
                        filename = doc_id_files[alias]
                        dest = shared_corpus / filename
                        with dest.open("xb") as out_handle:
                            out_handle.write(data)
                        relative_suite = f"workspaces/{source}/corpus/{filename}"
                        out.append((
                            relative_suite,
                            {
                                "alias": alias,
                                "original_id": index.source_doc_ids[alias],
                                "bytes": len(data),
                                "sha256": digest,
                            },
                        ))
                return out

            chunk_len = max(1, (len(ordered_by_offset) + io_workers - 1) // io_workers)
            batches = [
                ordered_by_offset[i : i + chunk_len]
                for i in range(0, len(ordered_by_offset), chunk_len)
            ]
            with ThreadPoolExecutor(max_workers=min(io_workers, len(batches) or 1)) as pool:
                for batch_result in pool.map(write_batch, batches):
                    for rel, row in batch_result:
                        inventory[rel] = row

            (metadata_dir / "original_qrels.json").write_bytes(original_qrels_bytes)
            (metadata_dir / "source_doc_ids.json").write_bytes(source_doc_ids_bytes)
            (metadata_dir / "doc_id_files.json").write_bytes(doc_id_files_bytes)
            (metadata_dir / "queries.jsonl").write_bytes(queries_bytes)
            (metadata_dir / "qrels.json").write_bytes(canonical_qrels_bytes)
            write_json_new(metadata_dir / "source_identity.json", pool_source_identity)
            write_json_new(metadata_dir / "file_inventory.json", inventory, compact=True)

            candidate_payload: dict[str, Any] = {
                "schema_version": POOL_SCHEMA_VERSION,
                "task": source,
                "pool_size": f"capacity-{capacity}",
                "capacity": capacity,
                "seed": SEED,
                "source_identity": pool_source_identity,
                "source_release": {
                    "source_manifest_sha256": index.meta["release_manifest_sha256"],
                    "source_inventory_sha256": index.meta["corpus_files_sha256"],
                },
                "shared_corpus": "corpus",
                "num_queries": len(selected_qids),
                "corpus_size": len(corpus_ids),
                "pools": pool_records,
            }
            if len(selected_qids) > 500:
                candidate_payload = compact_candidate_payload(candidate_payload, index.source_doc_ids)
            write_json_new(metadata_dir / "candidate_pools.json", candidate_payload, compact=True)

            manifest = {
                "schema_version": POOL_SCHEMA_VERSION,
                "task": source,
                "dataset": index.meta["dataset"],
                "revision": index.meta["revision"],
                "resolved_revision": index.meta["resolved_revision"],
                "task_instruction": index.meta["task_instruction"],
                "document_id_policy": DOCUMENT_ID_POLICY,
                "pool_size": f"capacity-{capacity}",
                "capacity": capacity,
                "seed": SEED,
                "num_queries": len(selected_qids),
                "corpus_size": len(corpus_ids),
                "qrels_hash": pool_qrels_hash,
                "queries_hash": pool_queries_hash,
                "source_doc_ids_hash": index.meta["source_doc_ids_hash"],
                "original_qrels_hash": pool_original_qrels_hash,
                "source_manifest_sha256": index.meta["release_manifest_sha256"],
                "source_inventory_sha256": index.meta["corpus_files_sha256"],
                "source_identity": pool_source_identity,
                "metadata_dir": f"metadata/{source}",
                "workspace_dir": f"workspaces/{source}",
                "shared_corpus_dir": f"workspaces/{source}/corpus",
                "rankings_schema_version": RANKINGS_SCHEMA_VERSION,
                "rankings_path": str(ranking_path),
                "verification_policy": "content-hashes-verified" if verify_pool_hashes else "declared-source-digests",
                "content_hashes_verified": verify_pool_hashes,
                "materialized_query_scope": selection_meta["mode"],
            }
            write_json_new(metadata_dir / "manifest.json", manifest)

            metadata_hashes = {name: sha256_file(metadata_dir / name) for name in _METADATA_FILES}
            workspace_hashes = {rel: row["sha256"] for rel, row in sorted(inventory.items())}
            completion = {
                "schema_version": POOL_SCHEMA_VERSION,
                "task": source,
                "metadata_hashes": metadata_hashes,
                "workspace_hashes": workspace_hashes,
                "file_inventory_sha256": sha256_file(metadata_dir / "file_inventory.json"),
                "verification_policy": "content-hashes-verified" if verify_pool_hashes else "declared-source-digests",
                "content_hashes_verified": verify_pool_hashes,
            }
            write_json_new(metadata_dir / "_COMPLETE.json", completion)

            del pool_records, candidate_payload, inventory, metadata_hashes, workspace_hashes, completion
            verify_document_pool_suite(stage, task=source, verify_content_hashes=verify_pool_hashes)
            stage.rename(target)
        except BaseException as exc:
            if stage.exists():
                complete_file = metadata_dir / "_COMPLETE.json"
                if complete_file.is_file():
                    complete_file.rename(stage / "_UNPUBLISHED_COMPLETE.json")
                try:
                    write_json_new(stage / "_FAILED.json", {"stage": "publish-pools", "exception": type(exc).__name__})
                except BaseException:
                    pass
            raise

        pool_rows.append({
            "capacity": capacity,
            "path": str(target),
            "completion_sha256": sha256_file(target / "metadata" / source / "_COMPLETE.json"),
        })
        pool_stats[str(capacity)] = {
            "queries": len(selected_qids),
            "union_documents": len(sorted_union),
            "queries_with_injection": sum(1 for c in injection_counts if c > 0),
            "total_injected_positives": sum(injection_counts),
        }

    receipt = {
        "content_hashes_verified": verify_pool_hashes,
        "documents": index.document_count,
        "elapsed_seconds": time.monotonic() - started,
        "export": str(index.release_dir),
        "materialized_queries": len(selected_qids),
        "materialized_query_scope": selection_meta["mode"],
        "pool_stats": pool_stats,
        "pools": pool_rows,
        "queries": len(selected_qids),
        "ranking": str(ranking_path),
        "ranking_sha256": sha256_file(ranking_path),
        "runtime_provenance": dict(runtime_info or {}),
        "source": source,
        "task": source,
        "total_eligible_queries": len(compatible_queries),
    }
    receipt_path = root / "catalog-row.json"
    if not receipt_path.exists():
        write_json_new(receipt_path, receipt)
    return receipt


def _select_via_validated(
    corpus_ids: Sequence[str],
    corpus_ids_set: set[str],
    ranked_ids: Sequence[str],
    qrels: Mapping[str, float],
    *,
    scores: Mapping[str, float],
    capacity: int,
    seed: int,
    task: str,
    query_id: str,
) -> tuple[list[str], dict[str, Any]]:
    from dci_bench.data.document_pools import _select_candidate_ids_validated

    return _select_candidate_ids_validated(
        corpus_ids,
        corpus_ids_set,
        ranked_ids,
        qrels,
        scores=scores,
        capacity=capacity,
        seed=seed,
        task=task,
        query_id=query_id,
    )


def _gpu_preflight(visible_devices: Sequence[str]) -> list[dict[str, Any]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run on a GPU node (e.g. 4xRTX 5090)")
    count = torch.cuda.device_count()
    if count != len(visible_devices):
        raise RuntimeError(f"expected {len(visible_devices)} visible CUDA GPUs, torch sees {count}")
    info: list[dict[str, Any]] = []
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        val = (torch.ones(2, device=f"cuda:{idx}") + 1).sum().item()
        if val != 4:
            raise RuntimeError(f"CUDA tensor preflight failed on logical GPU {idx}")
        info.append({
            "logical_index": idx,
            "name": str(props.name),
            "capability": [int(props.major), int(props.minor)],
            "total_memory": int(props.total_memory),
            "physical_slot": visible_devices[idx],
        })
    return info


def _worker_command(plan_path: Path, worker_index: int) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--plan",
        str(plan_path),
        "--worker-index",
        str(worker_index),
    ]


def _run_worker(plan_path: Path, worker_index: int) -> dict[str, Any]:
    plan = read_json(plan_path)
    worker = next(row for row in plan["workers"] if int(row["worker_index"]) == worker_index)
    physical = str(worker["physical_gpu"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical:
        raise RuntimeError(
            f"worker {worker_index} must see single GPU {physical!r}, got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    runtime = runtime_provenance(visible_devices=[physical])
    by_source = {row["source"]: row for row in plan["sources"]}
    results: list[dict[str, Any]] = []
    for source in sorted({task["source"] for task in worker["tasks"]}):
        entry = dict(by_source[source])
        indices = [int(task["shard"]) for task in worker["tasks"] if task["source"] == source]
        entry["worker_cache_dir"] = str(Path(worker["cache_root"]) / source / "embedding-cache")
        results.append(encode_document_shards(entry, indices, runtime=runtime))
    receipt = {
        "schema_version": SCHEMA,
        "worker_index": worker_index,
        "physical_gpu": physical,
        "logical_device": "cuda:0",
        "tasks": worker["tasks"],
        "results": results,
        "runtime_provenance": runtime,
        "at": now_utc(),
    }
    write_json_new(plan_path.parent / f"worker-{worker_index:02d}.json", receipt)
    return receipt


def _launch_workers(plan: Mapping[str, Any], plan_path: Path) -> dict[int, dict[str, Any]]:
    attempt_dir = plan_path.parent
    logs = attempt_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    processes: dict[int, tuple[subprocess.Popen[Any], Any, str]] = {}
    for worker in plan["workers"]:
        if not worker["tasks"]:
            continue
        idx = int(worker["worker_index"])
        log_path = logs / f"worker-{idx:02d}-gpu-{worker['physical_gpu']}.log"
        log_handle = log_path.open("x", encoding="utf-8")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(worker["physical_gpu"])
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        proc = subprocess.Popen(
            _worker_command(plan_path, idx),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes[idx] = (proc, log_handle, str(log_path))
    failures: dict[int, str] = {}
    receipts: dict[int, dict[str, Any]] = {}
    try:
        for idx, (proc, log_handle, log_path) in processes.items():
            code = proc.wait()
            log_handle.close()
            if code != 0:
                failures[idx] = f"exit_code={code}, log={log_path}"
            else:
                receipt_path = attempt_dir / f"worker-{idx:02d}.json"
                if not receipt_path.is_file():
                    failures[idx] = f"missing worker receipt, log={log_path}"
                else:
                    receipts[idx] = read_json(receipt_path)
    except BaseException:
        for proc, log_handle, _ in processes.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc, log_handle, _ in processes.values():
            if proc.poll() is None:
                proc.wait()
            if not log_handle.closed:
                log_handle.close()
        raise
    if failures:
        raise RuntimeError(f"worker failures preserved in {attempt_dir}: {failures}")
    return receipts


def run_full(
    plan: dict[str, Any],
    *,
    visible_devices: Sequence[str],
    sampling_preview_path: Path | None,
    io_workers: int,
    query_block_size: int,
    verify_pool_hashes: bool,
    pool_only: bool = False,
) -> dict[str, Any]:
    pending = [row for row in plan["sources"] if row.get("status") != "complete"]
    if not pending:
        return {
            "status": "complete",
            "skipped": [row["source"] for row in plan["sources"]],
            "boundary": "all selected encyclopedia sources already complete and verified",
        }
    gpu_info = [] if pool_only else _gpu_preflight(visible_devices)
    state_root = Path(plan["state_root"])
    attempt = state_root / "attempts" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    attempt.mkdir(parents=True, exist_ok=False)
    full_plan = {
        **plan,
        "mode": "pool-only" if pool_only else "full",
        "attempt_root": str(attempt),
        "runtime_provenance": runtime_provenance(visible_devices=visible_devices, gpu_info=gpu_info),
    }
    full_plan["plan_sha256"] = stable_digest({k: v for k, v in full_plan.items() if k != "plan_sha256"})
    plan_path = attempt / "plan.json"
    write_json_new(plan_path, full_plan)

    worker_receipts: dict[int, dict[str, Any]] = {}
    if not pool_only:
        needs_encoding = [row for row in pending if row.get("missing_shards")]
        needs_ranking = [
            row for row in pending if not (Path(row["source_root"]) / "ranking.json").is_file()
        ]
        smoke_sources = needs_encoding or needs_ranking
        if smoke_sources:
            smoke_source = smoke_sources[0]["source"]
            smoke_log = (attempt / "smoke.log").open("x", encoding="utf-8")
            smoke_env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(visible_devices[0]),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
            )
            smoke_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--smoke",
                "--plan",
                str(plan_path),
                "--smoke-source",
                smoke_source,
            ]
            try:
                proc = subprocess.run(smoke_cmd, env=smoke_env, stdout=smoke_log, stderr=subprocess.STDOUT, check=False)
            finally:
                smoke_log.close()
            if proc.returncode != 0:
                raise RuntimeError(f"real encoder smoke failed; inspect {attempt / 'smoke.log'}")
            lines = [line for line in (attempt / "smoke.log").read_text(encoding="utf-8").splitlines() if line.strip()]
            smoke_result = json.loads(lines[-1])
            write_json_new(attempt / "smoke.json", {"source": smoke_source, "result": smoke_result})

        if needs_encoding:
            worker_receipts = _launch_workers(full_plan, plan_path)

        merge_rows: list[dict[str, Any]] = []
        for entry in pending:
            assignments = {
                int(worker["worker_index"]): [
                    int(task["shard"]) for task in worker["tasks"] if task["source"] == entry["source"]
                ]
                for worker in full_plan["workers"]
            }
            merge_rows.append(
                merge_document_shards(entry, assignments, runtime=full_plan["runtime_provenance"])
            )
        write_json_new(attempt / "merge.json", {"sources": merge_rows, "at": now_utc()})

    final_rows: list[dict[str, Any]] = []
    for entry in pending:
        ranking_path = Path(entry["source_root"]) / "ranking.json"
        if not pool_only:
            ranking_path = rank_source_streaming(
                entry,
                search_device="cuda:0",
                query_block_size=query_block_size,
            )
        elif not ranking_path.is_file():
            raise FileNotFoundError(f"--pool-only requires existing {ranking_path}")
        receipt = publish_pools_from_ranking(
            entry,
            ranking_path=ranking_path,
            sampling_preview_path=sampling_preview_path,
            io_workers=io_workers,
            verify_pool_hashes=verify_pool_hashes,
            runtime_info=full_plan["runtime_provenance"],
        )
        final_rows.append(receipt)

    result = {
        "status": "complete",
        "sources": final_rows,
        "skipped": [row["source"] for row in plan["sources"] if row.get("status") == "complete"],
        "attempt_root": str(attempt),
        "worker_receipts": worker_receipts,
        "runtime_provenance": full_plan["runtime_provenance"],
    }
    write_json_new(attempt / "_COMPLETE.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Read-only preflight and plan")
    parser.add_argument("--merge-only", action="store_true", help="CPU merge of completed worker shards from --plan")
    parser.add_argument("--pool-only", action="store_true", help="Publish pools on CPU from existing ranking.json")
    parser.add_argument("--release-root", type=Path, default=DEFAULT_RELEASE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--state-root", type=Path)
    parser.add_argument("--sampling-preview", type=Path, default=DEFAULT_SAMPLING_PREVIEW)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--query-block-size", type=int, default=DEFAULT_QUERY_BLOCK_SIZE)
    parser.add_argument("--io-workers", type=int, default=DEFAULT_IO_WORKERS)
    parser.add_argument("--gpu-count", type=int, help="Override visible GPU count (helpful in --check-only)")
    parser.add_argument(
        "--query-subset-size",
        type=int,
        default=None,
        help="Materialize N queries (0 for all); defaults to HotpotQA=200 and full for MuSiQue/MIRACL-zh",
    )
    parser.add_argument("--verify-release-hashes", action="store_true")
    parser.add_argument("--skip-verify-pool-hashes", action="store_true")
    parser.add_argument(
        "--source",
        "--sources",
        dest="sources",
        action="append",
        choices=sorted(SOURCE_SPECS),
        help="Encyclopedia source ID to build (default: MuSiQue + MIRACL-zh)",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plan", type=Path, help="Saved plan.json for --worker/--smoke/--merge-only")
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--smoke-source", dest="smoke_source", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.merge_only:
        if args.plan is None:
            raise ValueError("--merge-only requires --plan")
        saved = read_json(args.plan)
        rows = []
        for entry in saved["sources"]:
            if entry.get("status") == "complete":
                continue
            assignments = {
                int(w["worker_index"]): [int(t["shard"]) for t in w["tasks"] if t["source"] == entry["source"]]
                for w in saved["workers"]
            }
            rows.append(merge_document_shards(entry, assignments, runtime=runtime_provenance(visible_devices=[])))
        print(json.dumps({"status": "merged", "sources": rows}, ensure_ascii=False, indent=2), flush=True)
        return 0
    if args.worker:
        if args.plan is None or args.worker_index is None:
            raise ValueError("--worker requires --plan and --worker-index")
        receipt = _run_worker(args.plan, args.worker_index)
        print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
        return 0
    if args.smoke:
        if args.plan is None:
            raise ValueError("--smoke requires --plan")
        saved = read_json(args.plan)
        source = args.smoke_source or next(row["source"] for row in saved["sources"] if row.get("status") != "complete")
        print(json.dumps(_smoke_source(saved, source), ensure_ascii=False, sort_keys=True), flush=True)
        return 0

    source_names = tuple(args.sources or DEFAULT_SOURCES)
    slots = _resolve_gpu_slots(gpu_count_override=args.gpu_count)
    dry_run = args.check_only or os.environ.get("DRY_RUN") == "1"
    plan = build_plan(
        release_root=args.release_root,
        output_root=args.output_root,
        source_names=source_names,
        visible_devices=slots,
        state_root=args.state_root,
        model_path=args.model_path,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        query_subset_size=args.query_subset_size,
        use_default_subsets=args.query_subset_size is None,
        sampling_preview=args.sampling_preview,
        verify_release_hashes=args.verify_release_hashes,
        read_only=dry_run,
    )
    if dry_run:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2), flush=True)
        return 0
    result = run_full(
        plan,
        visible_devices=slots,
        sampling_preview_path=args.sampling_preview,
        io_workers=args.io_workers,
        query_block_size=args.query_block_size,
        verify_pool_hashes=not args.skip_verify_pool_hashes,
        pool_only=args.pool_only,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, BrokenPipeError):
        raise SystemExit(130)
    except Exception as exc:
        print(f"encyclopedia pool builder failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
