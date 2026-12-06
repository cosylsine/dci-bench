"""Regressions for cell-by-cell neural baseline evaluation, pool verification, and skip/force."""
import hashlib
import json
from pathlib import Path

import pytest

from dci_bench.models.registry import get_model
from scripts.eval import run_neural_baselines as baseline


@pytest.fixture
def pool_data_root(tmp_path):
    root = tmp_path / "data"
    tdir = root / "tasks" / "argumentation_en"
    corpus = tdir / "corpus"
    corpus.mkdir(parents=True)
    ids = [f"d{i:06d}" for i in range(201)]
    inventory = {}
    files = {}
    for i, doc in enumerate(ids):
        raw = f"# Title {i}\n\nFull document body {i}.\n".encode()
        (corpus / f"{doc}.md").write_bytes(raw)
        inventory[f"workspaces/argumentation_en/corpus/{doc}.md"] = dict(
            alias=doc, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
        )
        files[doc] = f"{doc}.md"
    candidates = {"q0": {"candidate_doc_ids": ids[:200]}, "q1": {"candidate_doc_ids": ids[1:]}}
    (tdir / "splits.json").write_text(
        json.dumps(
            {
                "task": "argumentation_en",
                "domain": "argumentation",
                "language": "en",
                "dataset": "ArguAna",
                "translated": False,
                "task_instruction": "Retrieve counterarguments to the query argument.",
                "query_ids": {"smoke": ["q0"], "dev": ["q0", "q1"], "test": ["q0", "q1"]},
                "query_groups": {"q0": "g0", "q1": "g1"},
            }
        )
    )
    meta = tdir / "lite" / "metadata" / "argumentation_en"
    meta.mkdir(parents=True)
    for name, value in [
        ("candidate_pools.json", {"pools": candidates}),
        ("file_inventory.json", inventory),
        ("doc_id_files.json", files),
        ("qrels.json", {"q0": {ids[0]: 1}, "q1": {ids[-1]: 2}}),
    ]:
        (meta / name).write_text(json.dumps(value))
    (meta / "queries.jsonl").write_text("\n".join(json.dumps(dict(_id=q, text=q)) for q in candidates))
    return root


class RecordingBackend:
    def __init__(self, fail_query=None):
        self.indexes = []
        self.scored = []
        self.released = 0
        self.fail_query = fail_query
        self.last_query_stats = {"truncated": False}

    def index_documents(self, documents, directory, count):
        self.indexes.append(list(documents))
        assert len(self.indexes[-1]) == count
        (directory / "temporary-index").write_bytes(b"large index placeholder")
        return {"documents": count}

    def score(self, query, ids, instruction):
        assert instruction == "Retrieve counterarguments to the query argument."
        if query == self.fail_query:
            raise RuntimeError("specific regression fixture failure")
        self.scored.append((query, list(ids)))
        return [float(int(alias[1:])) for alias in ids]

    def release_index(self):
        self.released += 1


def test_evaluate_cell_writes_sealed_cell_with_new_metrics(pool_data_root, tmp_path):
    out_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    backend = RecordingBackend()
    spec = get_model("Qwen3-Embedding-8B")
    job = {
        "data_root": str(pool_data_root),
        "output_root": str(out_root),
        "cache_root": str(cache_root),
        "task_id": "argumentation_en",
        "tier": "lite",
        "split": "test",
        "kind": spec.kind,
    }
    summary = baseline._evaluate_cell(job, backend=backend, model_spec=spec)
    assert len(backend.indexes) == 1
    assert len(backend.indexes[0]) == 201
    assert backend.released == 1
    assert list(cache_root.iterdir()) == []
    cdir = out_root / spec.name / "test" / "argumentation_en" / "lite"
    assert (cdir / "_COMPLETE").is_file()
    assert (cdir / "predictions.jsonl").is_file()
    assert summary["total_queries"] == 2
    assert summary["avg_k"] == 10.0
    assert summary["avg_gold_k"] == 1.0
    assert "oracle_k_f1" in summary
    assert len(summary["pr_curve"]) == 10


def test_corpus_content_is_verified_before_encoding(pool_data_root, tmp_path):
    (pool_data_root / "tasks/argumentation_en/corpus/d000000.md").write_text("tampered")
    backend = RecordingBackend()
    spec = get_model("Qwen3-Embedding-8B")
    job = {
        "data_root": str(pool_data_root),
        "output_root": str(tmp_path / "runs"),
        "cache_root": str(tmp_path / "cache"),
        "task_id": "argumentation_en",
        "tier": "lite",
        "split": "test",
        "kind": spec.kind,
    }
    with pytest.raises(ValueError, match="Candidate content mismatch"):
        baseline._evaluate_cell(job, backend=backend, model_spec=spec)
    assert backend.scored == []
    assert backend.released == 1


@pytest.mark.parametrize("scores", [[1.0], [float("nan")] * 12, [float("inf")] * 12])
def test_incomplete_or_nonfinite_scores_are_rejected(scores):
    with pytest.raises(ValueError, match="every candidate"):
        baseline._rank_top10([f"d{i:02}" for i in range(12)], scores)


def test_top10_ties_use_document_alias():
    ids = [f"d{i:02}" for i in reversed(range(15))]
    ranking, values = baseline._rank_top10(ids, [0] * 15)
    assert ranking == sorted(ids)[:10]
    assert values == [0] * 10


def test_resolve_model_config_for_all_neural_models():
    # Embeddings: doc_batch_size and query_batch_size are independent
    qwen_default = baseline._resolve_model_config(get_model("Qwen3-Embedding-8B"))
    assert qwen_default["doc_batch_size"] == 1
    assert qwen_default["batch_size"] == 1
    assert qwen_default["query_batch_size"] == 1

    jina_override = baseline._resolve_model_config(
        get_model("jina-embeddings-v5-text-small"), query_batch_size=16, doc_batch_size=4
    )
    assert jina_override["doc_batch_size"] == 4
    assert jina_override["batch_size"] == 4
    assert jina_override["query_batch_size"] == 16

    nemo_e_query_only = baseline._resolve_model_config(
        get_model("Nemotron-3.5-Embed-8B"), query_batch_size=8
    )
    assert nemo_e_query_only["doc_batch_size"] == 1
    assert nemo_e_query_only["query_batch_size"] == 8

    # KaLMReranker: doc_batch_size -> encoder batch_size; query_batch_size -> score_batch_size
    kalm_override = baseline._resolve_model_config(
        get_model("KaLM-Reranker-V1-Large-R2"), query_batch_size=12, doc_batch_size=4
    )
    assert kalm_override["doc_batch_size"] == 4
    assert kalm_override["batch_size"] == 4
    assert kalm_override["score_batch_size"] == 12
    assert "query_batch_size" not in kalm_override

    # Cross-encoder rerankers: doc_batch_size preferred over query_batch_size; query_batch_size honored alone
    for name in ("Qwen3-Reranker-8B", "Nemotron-3.5-Rerank-8B"):
        spec = get_model(name)
        assert baseline._resolve_model_config(spec)["score_batch_size"] == 4
        assert baseline._resolve_model_config(spec, query_batch_size=10)["score_batch_size"] == 10
        assert baseline._resolve_model_config(spec, doc_batch_size=2)["score_batch_size"] == 2
        assert baseline._resolve_model_config(spec, query_batch_size=32, doc_batch_size=2)["score_batch_size"] == 2


@pytest.mark.parametrize("bad_value", [0, -2, True])
def test_resolve_model_config_rejects_invalid_batch_sizes(bad_value):
    spec = get_model("Qwen3-Embedding-8B")
    with pytest.raises(ValueError, match="positive integer"):
        baseline._resolve_model_config(spec, query_batch_size=bad_value)
    with pytest.raises(ValueError, match="positive integer"):
        baseline._resolve_model_config(spec, doc_batch_size=bad_value)


class BatchedRecordingBackend:
    def __init__(self, doc_batch_size=4, query_batch_size=2):
        self.config = {"doc_batch_size": doc_batch_size, "query_batch_size": query_batch_size}
        self.score_batches = []
        self.released = 0

    def index_documents(self, documents, directory, count):
        del directory
        docs = list(documents)
        assert len(docs) == count
        return {"documents": count, "doc_batch_size": self.config["doc_batch_size"]}

    def score_batch(self, queries, document_ids_list, instruction):
        assert instruction == "Retrieve counterarguments to the query argument."
        self.score_batches.append((list(queries), [list(ids) for ids in document_ids_list]))
        scores = [[float(int(alias[1:])) for alias in ids] for ids in document_ids_list]
        stats = [{"original_tokens": len(q) + 1, "truncated": False} for q in queries]
        return scores, stats

    def release_index(self):
        self.released += 1


def test_evaluate_cell_uses_score_batch_and_records_batch_sizes(pool_data_root, tmp_path):
    out_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    backend = BatchedRecordingBackend(doc_batch_size=4, query_batch_size=2)
    spec = get_model("Qwen3-Embedding-8B")
    job = {
        "data_root": str(pool_data_root),
        "output_root": str(out_root),
        "cache_root": str(cache_root),
        "task_id": "argumentation_en",
        "tier": "lite",
        "split": "test",
        "kind": spec.kind,
    }
    summary = baseline._evaluate_cell(job, backend=backend, model_spec=spec)
    assert len(backend.score_batches) == 1
    assert backend.score_batches[0][0] == ["q0", "q1"]
    assert backend.released == 1
    assert summary["batch_sizes"] == {"doc_batch_size": 4, "query_batch_size": 2}
    cdir = out_root / spec.name / "test" / "argumentation_en" / "lite"
    pred_rows = [json.loads(line) for line in (cdir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["query_encoding"]["original_tokens"] for r in pred_rows] == [3, 3]


def test_run_neural_baselines_cli_plan_and_validation(pool_data_root, tmp_path, capsys):
    out_root = tmp_path / "runs"
    code = baseline.main(
        [
            "--data-root",
            str(pool_data_root),
            "--output-root",
            str(out_root),
            "--models",
            "Qwen3-Embedding-8B",
            "--tasks",
            "argumentation_en",
            "--tiers",
            "lite",
            "--split",
            "test",
            "--gpus",
            "0,1",
            "--query-batch-size",
            "16",
            "--document-batch-size",
            "4",
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "doc_batch_size=4" in stdout
    assert "query_batch_size=16" in stdout

    with pytest.raises(SystemExit) as exc:
        baseline.main(["--models", "Qwen3-Embedding-8B", "--query-batch-size", "0"])
    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc:
        baseline.main(["--models", "Qwen3-Embedding-8B", "--doc-batch-size", "-1"])
    assert exc.value.code == 2
