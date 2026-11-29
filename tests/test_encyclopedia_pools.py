from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import (  # noqa: E402
    TASK_IDS,
    audit_benchmark_v2,
    load_benchmark_config,
    prepare_benchmark_v2,
)
from dci_bench.data.document_pools import (  # noqa: E402
    verify_document_pool_suite,
)
from dci_bench.data.document_runtime import load_pool_for_runtime  # noqa: E402
from dci_bench.data.pipeline.core import export_dci, publish_bundle  # noqa: E402
from dci_bench.data.pipeline.retrieval import (  # noqa: E402
    dense_search,
)
from scripts import build_encyclopedia_pools as enc_builder  # noqa: E402
from scripts import check_encyclopedia_pools_bm25 as bm25_check  # noqa: E402
from scripts.build_encyclopedia_pools import (  # noqa: E402
    BatchedSentenceTransformerEncoder,
    dense_search_streaming,
)


def _make_fake_model_dir(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (model_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text('{"max_length": 8192}', encoding="utf-8")
    (model_dir / "weights.safetensors").write_bytes(b"fake-kalm-weights-v1")
    return model_dir


def _make_synthetic_bundle(num_docs: int, num_queries: int) -> dict:
    documents = [
        {
            "_id": f"orig_doc_{i:05d}",
            "title": f"Encyclopedia Entry {i}" if i % 2 == 0 else f"百科条目 {i}",
            "text": (
                f"Alpha topic {i % 37} beta detail {i}. "
                + ("中文测试段落内容。" if i % 2 else "English encyclopedia passage content.")
            ),
            "language": "zh" if i % 2 else "en",
        }
        for i in range(num_docs)
    ]
    queries = []
    qrels = {}
    judgments = []
    for q in range(num_queries):
        qid = f"q_{q:04d}"
        pos1 = f"orig_doc_{(q * 7) % num_docs:05d}"
        pos2 = f"orig_doc_{(q * 7 + 13) % num_docs:05d}"
        queries.append({
            "_id": qid,
            "text": f"Question about topic {(q * 7) % 37} and entry {q}?",
            "language": "en",
            "group_id": f"grp_{q}",
            "metadata": {
                "answer": f"SECRET_ANSWER_{q}",
                "supporting_facts": {"title": [f"Entry {q}"]},
                "question_decomposition": [{"id": q, "question": "subq"}],
            },
        })
        qrels[qid] = {pos1: 1, pos2: 1}
        judgments.append({"query_id": qid, "doc_id": pos1, "score": 1, "status": "judged", "source": "human"})
        judgments.append({"query_id": qid, "doc_id": pos2, "score": 1, "status": "judged", "source": "human"})
    return {
        "schema_version": "dci-data-bundle-v1",
        "input_kind": "retrieval",
        "source": {"dataset": "synthetic/encyclopedia", "revision": "rev-1", "connector": "generic_jsonl"},
        "documents": documents,
        "queries": queries,
        "qrels": qrels,
        "evidence": [],
        "judgments": judgments,
        "provenance": {
            "source_id": "synthetic_enc",
            "domain": "encyclopedia",
            "language": "en",
            "translation_status": "native",
            "annotation_source": "human",
            "task_instruction": "Retrieve encyclopedia passages.",
        },
    }


class _DeterministicEncoder:
    def __init__(self, config):
        self.config = config
        self.last_metadata = {}
        self.encode_calls = []

    def encode(self, texts, *, kind: str):
        self.encode_calls.append((kind, len(texts)))
        rows = []
        for text in texts:
            vec = np.zeros(16, dtype="float32")
            for idx, byte in enumerate(text.encode("utf-8")[:64]):
                vec[idx % 16] += (byte % 31 + 1) / 31.0
            norm = float(np.linalg.norm(vec))
            rows.append(vec / (norm if norm > 0 else 1.0))
        matrix = np.stack(rows).astype("float32")
        self.last_metadata = {
            "kind": kind,
            "requested_batch_size": self.config.batch_size,
            "effective_batch_size": self.config.batch_size,
            "oom_retries": 0,
            "truncation": {"max_length": self.config.max_length, "unit": "tokens", "count": 0},
        }
        return matrix

    def encode_with_cache(self, texts, *, kind: str, cache_dir, cache_shard_size: int = 0):
        return self.encode(texts, kind=kind)


def test_release_corpus_index_matches_export_dci_byte_for_byte(tmp_path):
    release_dir = tmp_path / "release"
    export_dir = tmp_path / "exported"
    index_dir = tmp_path / "index"
    bundle = _make_synthetic_bundle(num_docs=25, num_queries=6)
    publish_bundle(bundle, release_dir)
    export_dci(release_dir, export_dir, "synthetic_enc")

    index = enc_builder.ReleaseCorpusIndex.ensure_built(index_dir, release_dir, task="synthetic_enc")
    assert index.document_count == 25

    exported_source_doc_ids = json.loads((export_dir / "metadata/synthetic_enc/source_doc_ids.json").read_text())
    assert index.source_doc_ids == exported_source_doc_ids

    from dci_bench.data.pipeline.retrieval import load_prepared_source

    exported_bundle = load_prepared_source(export_dir, "synthetic_enc")
    exported_identity = exported_bundle["provenance"]["source_identity"]
    assert index.source_identity["source_doc_ids_hash"] == exported_identity["source_doc_ids_hash"]
    assert index.source_identity["corpus_files_sha256"] == exported_identity["corpus_files_sha256"]
    assert index.source_identity["queries_hash"] == exported_identity["queries_hash"]

    shard_texts = index.texts_for_shard(0, 100)
    assert len(shard_texts) == 25
    for pos, alias in enumerate(index.compatible_aliases):
        expected_bytes = (export_dir / f"workspaces/synthetic_enc/corpus/{alias}.md").read_bytes()
        rendered_bytes, digest = index.render_doc_bytes_by_pos(pos)
        assert rendered_bytes == expected_bytes
        assert shard_texts[pos].encode("utf-8") == expected_bytes
        assert index.alias_metadata(alias) == (len(expected_bytes), digest)

    # Host-only answer/supporting_facts fields must be stripped in compatible_queries.
    for row in index.compatible_queries:
        assert "answer" not in row
        assert "supporting_facts" not in row
        assert "question_decomposition" not in row
        assert "group_id" in row


def test_dense_search_streaming_exact_parity_with_dense_search():
    rng = np.random.default_rng(7)
    docs = rng.normal(size=(53, 12)).astype("float32")
    # Inject exact ties across chunk boundaries.
    docs[5] = docs[0]
    docs[22] = docs[0]
    docs[41] = docs[0]
    queries = rng.normal(size=(7, 12)).astype("float32")
    queries[0] = docs[0]  # guarantees exact ties at top-1
    doc_ids = [f"doc_{i:03d}" for i in range(53)]
    query_ids = [f"q_{j}" for j in range(7)]
    qrels = {
        "q_0": {"doc_052": 1.0, "doc_000": 1.0},  # doc_052 likely outside top_k
        "q_3": {"doc_011": 1.0, "doc_049": 1.0},
    }

    ref = dense_search(
        queries,
        docs,
        doc_ids,
        query_ids=query_ids,
        top_k=5,
        qrels=qrels,
        chunk_size=13,
        normalize=True,
        search_device="cpu",
    )

    chunks = [(start, docs[start : min(start + 10, len(docs))]) for start in range(0, len(docs), 10)]
    streamed = dense_search_streaming(
        queries,
        chunks,
        doc_ids,
        query_ids=query_ids,
        top_k=5,
        qrels=qrels,
        normalize=True,
        search_device="cpu",
        query_block_size=2,
    )

    assert set(streamed) == set(ref)
    for qid in query_ids:
        assert streamed[qid]["ranked_doc_ids"] == ref[qid]["ranked_doc_ids"]
        assert set(streamed[qid]["scores"]) == set(ref[qid]["scores"])
        for doc_id, val in ref[qid]["scores"].items():
            assert streamed[qid]["scores"][doc_id] == pytest.approx(val, abs=1e-6)


def test_token_truncation_count_batched_and_fallback():
    class BatchTokenizer:
        def __call__(self, texts, **kwargs):
            if isinstance(texts, list):
                return {"length": [len(t.split()) + 2 for t in texts]}
            raise AssertionError("should have used batched path")

    class LegacyTokenizer:
        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                raise TypeError("no list support")
            return {"input_ids": [1] * (len(text.split()) + 2)}

    class Model:
        def __init__(self, tok):
            self.tokenizer = tok

    samples = ["one two", "a b c d e f", "x"]
    assert BatchedSentenceTransformerEncoder._token_truncation_count(Model(BatchTokenizer()), samples, 5) == 1
    assert BatchedSentenceTransformerEncoder._token_truncation_count(Model(LegacyTokenizer()), samples, 5) == 1


def test_end_to_end_pool_build_resume_bm25_and_benchmark_v2(tmp_path, monkeypatch):
    source_id = "encyclopedia_musique_ans_dev"
    release_root = tmp_path / "releases"
    output_root = tmp_path / "pools"
    model_dir = _make_fake_model_dir(tmp_path / "kalm-fake")

    bundle = _make_synthetic_bundle(num_docs=1200, num_queries=70)
    publish_bundle(bundle, release_root / source_id)

    monkeypatch.setattr(enc_builder, "EXPECTED_EMBEDDING_MODEL_PATH", str(model_dir), raising=False)
    from dci_bench.data import document_pools

    monkeypatch.setattr(document_pools, "EXPECTED_EMBEDDING_MODEL_PATH", str(model_dir))

    # 1. Read-only preflight must create no files under output_root.
    plan_ro = enc_builder.build_plan(
        release_root=release_root,
        output_root=output_root,
        source_names=[source_id],
        visible_devices=["0", "1"],
        model_path=str(model_dir),
        batch_size=32,
        shard_size=600,
        read_only=True,
    )
    assert not output_root.exists()
    assert plan_ro["sources"][0]["total_shards"] == 2
    assert len(plan_ro["workers"]) == 2

    # 2. Full plan + worker shard encoding with resume simulation.
    plan = enc_builder.build_plan(
        release_root=release_root,
        output_root=output_root,
        source_names=[source_id],
        visible_devices=["0", "1"],
        model_path=str(model_dir),
        batch_size=32,
        shard_size=600,
        query_subset_size=65,
        use_default_subsets=False,
        sampling_preview=tmp_path / "missing-preview.json",
        read_only=False,
    )
    entry = dict(plan["sources"][0])
    worker0_entry = {**entry, "worker_cache_dir": str(Path(plan["workers"][0]["cache_root"]) / source_id / "embedding-cache")}
    worker1_entry = {**entry, "worker_cache_dir": str(Path(plan["workers"][1]["cache_root"]) / source_id / "embedding-cache")}

    res0_first = enc_builder.encode_document_shards(worker0_entry, [0], encoder_factory=_DeterministicEncoder)
    assert res0_first["encoded_shards"] == [0]
    res0_resume = enc_builder.encode_document_shards(worker0_entry, [0], encoder_factory=_DeterministicEncoder)
    assert res0_resume["reused_shards"] == [0]
    assert res0_resume["encoded_shards"] == []

    res1 = enc_builder.encode_document_shards(worker1_entry, [1], encoder_factory=_DeterministicEncoder)
    assert res1["encoded_shards"] == [1]

    merge_res = enc_builder.merge_document_shards(entry, {0: [0], 1: [1]})
    assert merge_res["merged_shards"] == [0, 1]

    ranking_path = enc_builder.rank_source_streaming(
        entry, encoder_factory=_DeterministicEncoder, search_device="cpu", query_block_size=16
    )
    assert ranking_path.is_file()

    receipt = enc_builder.publish_pools_from_ranking(
        entry,
        ranking_path=ranking_path,
        sampling_preview_path=tmp_path / "missing-preview.json",
        io_workers=4,
        verify_pool_hashes=True,
    )
    assert receipt["queries"] == 65
    assert receipt["total_eligible_queries"] == 70

    # 3. Verify strict pool suite invariants & materialized subset file count.
    pools_200 = Path(receipt["pools"][0]["path"])
    pools_1000 = Path(receipt["pools"][1]["path"])
    verify_document_pool_suite(pools_200, task=source_id, verify_content_hashes=True)
    verify_document_pool_suite(pools_1000, task=source_id, verify_content_hashes=True)
    files_200 = list((pools_200 / "workspaces" / source_id / "corpus").iterdir())
    assert len(files_200) < 1200  # subset materialization did not materialize full corpus
    assert all(not p.is_symlink() and p.stat().st_nlink == 1 for p in files_200)

    # 4. Verify runtime loader accepts the generated pool.
    runtime_pool = load_pool_for_runtime(
        pools_200 / "metadata",
        pools_200 / "workspaces",
        source_id,
        {"candidate_pool": {"schema_version": "document-pool-v2", "tier": "capacity-200", "capacity": 200}},
    )
    assert runtime_pool is not None and len(runtime_pool["pools"]) == 65

    # 5. Verify completed_source_status reports complete.
    done = enc_builder.completed_source_status(source_id, output_root, verify_content_hashes=True)
    assert done is not None and done["status"] == "complete"

    # 6. Verify BM25 dev acceptance script works on these pools.
    bm25_report = bm25_check.evaluate_source_pools(
        output_root / source_id / "catalog-row.json",
        sampling_preview_path=None,
        workers=1,
        verify_content_hashes=True,
    )
    assert bm25_report["dev_queries"] == 10
    assert bm25_report["test_queries"] == 50
    assert 0.0 <= bm25_report["bm25_dev"]["lite"]["recall_at_10"] <= 1.0

    # 7. Verify prepare_benchmark_v2 + audit_benchmark_v2 accepts this catalog row.
    cfg = copy.deepcopy(load_benchmark_config(ROOT / "configs/benchmark_v2.json"))
    for tid in TASK_IDS:
        if tid == "encyclopedia_en":
            cfg["sources"][tid] = {
                "status": "eligible",
                "candidates": [{"source_id": source_id, "source_family": "MuSiQue", "provenance": "native"}],
            }
        else:
            cfg["sources"][tid]["status"] = "blocked"
            cfg["sources"][tid]["blocked_reason"] = "test_only"
    cfg_path = tmp_path / "bench_cfg.json"
    cat_path = tmp_path / "bench_cat.json"
    suite_out = tmp_path / "bench_suite"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    cat_path.write_text(json.dumps({"sources": [receipt]}, indent=2), encoding="utf-8")
    prepare_benchmark_v2(output_dir=suite_out, config_path=cfg_path, catalog_path=cat_path, seed=42)
    audit = audit_benchmark_v2(suite_out, task_ids=["encyclopedia_en"])
    assert audit["ready_tasks"] == ["encyclopedia_en"]
