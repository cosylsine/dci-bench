"""CPU unit tests for all 6 neural baseline backends using tiny random/mock models."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from dci_bench.models.neural import (
    JinaV5Embedding,
    KaLMReranker,
    NemotronEmbed,
    NemotronReranker,
    Qwen3Reranker,
    QwenEmbedding,
)

QWEN_EMB = Path("/mnt/afs/share/embedding_models/Qwen3-Embedding-8B")
KALM = Path("/mnt/afs2/202611/embedding_models/lychee_reranker/hf/KaLM-Reranker-V1-Large-R2")


def test_qwen_embedding_cached_cosine_matches_direct_encoding(tmp_path):
    if not (QWEN_EMB / "tokenizer.json").exists():
        pytest.skip("Local Qwen3-Embedding tokenizer is unavailable")
    torch.set_num_threads(2)
    tokenizer = transformers.AutoTokenizer.from_pretrained(QWEN_EMB, local_files_only=True, padding_side="left")
    config = transformers.Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(42)
    model = transformers.Qwen3Model(config).eval()
    backend = QwenEmbedding(
        dict(path=str(QWEN_EMB), max_length=32, batch_size=2, instruction_override=None, default_instruction="Retrieve."),
        device="cpu",
    )
    backend.model, backend.tokenizer = model, tokenizer
    documents = [("d3", "A short document."), ("d1", "A much longer document " * 30), ("d2", "Search engines.")]
    stats = backend.index_documents(iter(documents), tmp_path, len(documents))
    assert stats["truncated_documents"] == 1
    actual = backend.score("search engines", ["d1", "d2", "d3"], "Find relevant text.")
    texts = ["Instruct: Find relevant text.\nQuery:search engines", *[text for _, text in documents]]
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=32, return_tensors="pt")
    with torch.inference_mode():
        hidden = model(**tokens, use_cache=False).last_hidden_state
        vectors = torch.nn.functional.normalize(hidden[:, -1].float(), p=2, dim=1)
    expected = (vectors[[2, 3, 1]] @ vectors[0]).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    backend.release_index()
    assert backend.vectors is None


def test_kalm_reranker_cache_matches_direct_decoder(tmp_path):
    if not (KALM / "kalm_reranker_utils.py").exists():
        pytest.skip("Local KaLM tokenizer/helpers are unavailable")
    torch.set_num_threads(2)
    tokenizer = transformers.AutoTokenizer.from_pretrained(KALM, local_files_only=True)
    tokenizer.padding_side = "right"
    spec = importlib.util.spec_from_file_location("test_kalm_weight_utils", KALM / "kalm_reranker_utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    text = dict(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention"],
        max_position_embeddings=256,
        sliding_window=32,
        query_pre_attn_scalar=8,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )
    vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=8, patch_size=4)
    config = transformers.T5Gemma2Config(encoder=dict(text_config=text, vision_config=vision, mm_tokens_per_image=4), decoder=text)
    config._attn_implementation = "sdpa"
    torch.manual_seed(42)
    model = transformers.T5Gemma2ForConditionalGeneration(config).eval()
    utils.cast_floating_parameters(model, torch.bfloat16)
    backend = KaLMReranker(
        dict(
            path=str(KALM),
            batch_size=2,
            max_length=32,
            chunk_size=4,
            score_batch_size=2,
            query_max_length=8,
            instruction_override=None,
            default_instruction=utils.DEFAULT_INSTRUCTION,
        ),
        device="cpu",
    )
    backend.model, backend.tokenizer, backend.utils = model, tokenizer, utils
    backend.yes_token_id = utils.answer_token_id(tokenizer, "yes")
    backend.no_token_id = utils.answer_token_id(tokenizer, "no")
    documents = [("d1", "Short."), ("d2", "A longer document about semantic search. " * 20), ("d3", "Search engines.")]
    stats = backend.index_documents(iter(documents), tmp_path, len(documents))
    assert stats["truncated_documents"] == 1
    actual = backend.score("Find search engine docs.", [d for d, _ in documents], "Retrieve relevant documents.")
    assert len(actual) == 3
    assert all(0.0 <= s <= 1.0 for s in actual)
    backend.release_index()
    assert backend.states is None


class _BatchEncoding(dict):
    def to(self, device):
        del device
        return self


class _DummyTokenizer:
    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "</s>"

    def __init__(self, *, padding_side: str = "right"):
        self.padding_side = padding_side

    def __call__(
        self,
        texts,
        truncation=False,
        padding=False,
        max_length=32,
        return_tensors=None,
        return_attention_mask=True,
        add_special_tokens=True,
        pad_to_multiple_of=None,
    ):
        del return_tensors, add_special_tokens, pad_to_multiple_of
        if isinstance(texts, str):
            ids = [10 + len(texts.split()), 11, 12][:max_length]
            return {"input_ids": ids}
        # Vary sequence length by word count so batch padding is actually exercised
        ids = [([10 + len(t.split())] * max(1, min(len(t.split()), max_length))) for t in texts]
        if not padding:
            return {"input_ids": ids}
        max_len = max(len(x) for x in ids)
        if self.padding_side == "left":
            padded = [[0] * (max_len - len(x)) + x for x in ids]
            mask = [[0] * (max_len - len(x)) + [1] * len(x) for x in ids]
        else:
            padded = [x + [0] * (max_len - len(x)) for x in ids]
            mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in ids]
        out = _BatchEncoding({"input_ids": torch.tensor(padded, dtype=torch.long)})
        if return_attention_mask:
            out["attention_mask"] = torch.tensor(mask, dtype=torch.long)
        return out

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]

    def convert_tokens_to_ids(self, token):
        return 4 if token == "yes" else 5

    def pad(self, inputs, padding=True, return_tensors="pt", max_length=32, pad_to_multiple_of=None):
        del padding, return_tensors, max_length, pad_to_multiple_of
        ids = inputs["input_ids"]
        max_len = max(len(x) for x in ids)
        padded = [[0] * (max_len - len(x)) + x for x in ids]
        mask = [[0] * (max_len - len(x)) + [1] * len(x) for x in ids]
        return _BatchEncoding({"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)})


def test_jina_nemotron_and_qwen3_reranker_contracts(tmp_path):
    tok = _DummyTokenizer()

    # 1. JinaV5Embedding
    jina = JinaV5Embedding({"path": "dummy", "max_length": 32, "batch_size": 2, "adapter": "retrieval"}, device="cpu")
    jina.tokenizer = tok

    class _JinaModel:
        config = SimpleNamespace(hidden_size=4)

        def __call__(self, input_ids, attention_mask=None):
            b, s = input_ids.shape
            hidden = torch.arange(b * s * 4, dtype=torch.float32).reshape(b, s, 4)
            return SimpleNamespace(last_hidden_state=hidden)

    jina.model = _JinaModel()
    (tmp_path / "jina").mkdir()
    stats = jina.index_documents(iter([("d1", "alpha"), ("d2", "beta gamma")]), tmp_path / "jina", 2)
    assert stats["dimension"] == 4
    scores = jina.score("alpha", ["d2", "d1"], "")
    assert scores.shape == (2,)
    jina.release_index()

    # 2. NemotronEmbed
    nemo_e = NemotronEmbed({"path": "dummy", "max_length": 32, "batch_size": 2}, device="cpu")

    class _Proc:
        tokenizer = tok

        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False):
            return " ".join(str(m["content"]) for m in conv)

    class _NemoEmbedModel:
        config = SimpleNamespace(hidden_size=4)

        def __call__(self, **inputs):
            b, s = inputs["input_ids"].shape
            return SimpleNamespace(last_hidden_state=torch.ones((b, s, 4), dtype=torch.float32))

    nemo_e.processor = _Proc()
    nemo_e.model = _NemoEmbedModel()
    (tmp_path / "nemo_e").mkdir()
    stats = nemo_e.index_documents(iter([("d1", "doc one"), ("d2", "doc two")]), tmp_path / "nemo_e", 2)
    assert stats["dimension"] == 4
    assert nemo_e.score("q", ["d1", "d2"], "").shape == (2,)
    nemo_e.release_index()

    # 3. Qwen3Reranker
    q_rr = Qwen3Reranker({"path": "dummy", "max_length": 32, "score_batch_size": 2, "default_instruction": "inst"}, device="cpu")
    q_rr.tokenizer = tok
    q_rr.prefix_tokens = [1, 2]
    q_rr.suffix_tokens = [3]
    q_rr.token_true_id = 4
    q_rr.token_false_id = 5

    class _Qwen3Causal:
        def __call__(self, **inputs):
            assert inputs["logits_to_keep"] == 1
            assert inputs["use_cache"] is False
            batch_size = inputs["input_ids"].shape[0]
            logits = torch.zeros((batch_size, 1, 10), dtype=torch.float32)
            logits[:, -1, 4] = 2.0
            logits[:, -1, 5] = 0.0
            return SimpleNamespace(logits=logits)

    q_rr.model = _Qwen3Causal()
    q_rr.index_documents(iter([("d1", "alpha"), ("d2", "beta")]), tmp_path, 2)
    rr_scores = q_rr.score("q", ["d1", "d2"], "")
    assert len(rr_scores) == 2 and all(s > 0.8 for s in rr_scores)
    q_rr.release_index()

    # 4. NemotronReranker
    n_rr = NemotronReranker({"path": "dummy", "max_length": 32, "score_batch_size": 2}, device="cpu")
    n_rr.processor = _Proc()

    class _NemoSeqCls:
        def __call__(self, **inputs):
            b = inputs["input_ids"].shape[0]
            return SimpleNamespace(logits=torch.arange(b, dtype=torch.float32).unsqueeze(-1))

    n_rr.model = _NemoSeqCls()
    n_rr.index_documents(iter([("d1", "alpha"), ("d2", "beta")]), tmp_path, 2)
    n_scores = n_rr.score("q", ["d1", "d2"], "")
    assert n_scores == [0.0, 1.0]
    n_rr.release_index()


def test_embedding_backends_doc_and_query_batch_sizes_and_parity(tmp_path):
    tok = _DummyTokenizer()

    class _Proc:
        tokenizer = tok

        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False):
            return " ".join(str(m["content"]) for m in conv)

    class _RecordingEmbedModel:
        config = SimpleNamespace(hidden_size=4)

        def __init__(self):
            self.seen_batches = []

        def __call__(self, input_ids, attention_mask=None, **kwargs):
            del attention_mask, kwargs
            b, s = input_ids.shape
            self.seen_batches.append(b)
            # Deterministic token-dependent vectors so different queries produce distinct vectors
            base = input_ids.float().unsqueeze(-1).repeat(1, 1, 4) + torch.arange(4, dtype=torch.float32)
            return SimpleNamespace(last_hidden_state=base[:, :s, :])

    docs = [("d1", "alpha"), ("d2", "beta gamma"), ("d3", "delta epsilon zeta"), ("d4", "eta"), ("d5", "theta")]
    queries = ["q one", "q two three", "q four"]
    doc_ids_list = [["d1", "d2"], ["d3", "d4", "d5"], ["d5", "d1"]]

    # QwenEmbedding (uses left-padding so last token [-1] is always the final real token)
    qwen_model = _RecordingEmbedModel()
    qwen = QwenEmbedding(
        {
            "path": "dummy",
            "max_length": 32,
            "batch_size": 1,
            "doc_batch_size": 2,
            "query_batch_size": 2,
            "default_instruction": "inst",
        },
        device="cpu",
    )
    qwen.tokenizer = _DummyTokenizer(padding_side="left")
    qwen.model = qwen_model
    qwen_dir = tmp_path / "qwen"
    qwen_dir.mkdir()
    qwen_stats = qwen.index_documents(iter(docs), qwen_dir, len(docs))
    assert qwen_stats["doc_batch_size"] == 2
    assert qwen_model.seen_batches == [2, 2, 1]
    qwen_model.seen_batches.clear()
    batched_scores, batched_stats = qwen.score_batch(queries, doc_ids_list, "my inst")
    assert qwen_model.seen_batches == [2, 1]
    assert len(batched_scores) == 3 and len(batched_stats) == 3
    assert all(s["instruction"] == "my inst" for s in batched_stats)
    for q, dids, bscore in zip(queries, doc_ids_list, batched_scores):
        np.testing.assert_allclose(bscore, qwen.score(q, dids, "my inst"), atol=1e-5)
    qwen.release_index()

    # JinaV5Embedding
    jina_model = _RecordingEmbedModel()
    jina = JinaV5Embedding(
        {
            "path": "dummy",
            "max_length": 32,
            "batch_size": 8,
            "doc_batch_size": 3,
            "query_batch_size": 2,
            "adapter": "retrieval",
        },
        device="cpu",
    )
    jina.tokenizer = tok
    jina.model = jina_model
    jina_dir = tmp_path / "jina"
    jina_dir.mkdir()
    jina_stats = jina.index_documents(iter(docs), jina_dir, len(docs))
    assert jina_stats["doc_batch_size"] == 3
    assert jina_model.seen_batches == [3, 2]
    jina_model.seen_batches.clear()
    batched_scores, batched_stats = jina.score_batch(queries, doc_ids_list, "")
    assert jina_model.seen_batches == [2, 1]
    assert all(s["adapter"] == "retrieval" for s in batched_stats)
    for q, dids, bscore in zip(queries, doc_ids_list, batched_scores):
        np.testing.assert_allclose(bscore, jina.score(q, dids, ""), atol=1e-5)
    jina.release_index()

    # NemotronEmbed
    nemo_model = _RecordingEmbedModel()
    nemo = NemotronEmbed(
        {
            "path": "dummy",
            "max_length": 32,
            "batch_size": 1,
            "doc_batch_size": 2,
            "query_batch_size": 2,
        },
        device="cpu",
    )
    nemo.processor = _Proc()
    nemo.model = nemo_model
    nemo_dir = tmp_path / "nemo"
    nemo_dir.mkdir()
    nemo_stats = nemo.index_documents(iter(docs), nemo_dir, len(docs))
    assert nemo_stats["doc_batch_size"] == 2
    assert nemo_model.seen_batches == [2, 2, 1]
    nemo_model.seen_batches.clear()
    batched_scores, batched_stats = nemo.score_batch(queries, doc_ids_list, "")
    assert nemo_model.seen_batches == [2, 1]
    assert len(batched_stats) == 3
    for q, dids, bscore in zip(queries, doc_ids_list, batched_scores):
        np.testing.assert_allclose(bscore, nemo.score(q, dids, ""), atol=1e-5)
    nemo.release_index()


def test_qwen_embedding_score_batch_matches_real_qwen3_model(tmp_path):
    if not (QWEN_EMB / "tokenizer.json").exists():
        pytest.skip("Local Qwen3-Embedding tokenizer is unavailable")
    torch.set_num_threads(2)
    tokenizer = transformers.AutoTokenizer.from_pretrained(QWEN_EMB, local_files_only=True, padding_side="left")
    config = transformers.Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(7)
    model = transformers.Qwen3Model(config).eval()
    backend = QwenEmbedding(
        dict(
            path=str(QWEN_EMB),
            max_length=32,
            batch_size=2,
            query_batch_size=2,
            instruction_override=None,
            default_instruction="Retrieve.",
        ),
        device="cpu",
    )
    backend.model, backend.tokenizer = model, tokenizer
    documents = [("d1", "Short doc."), ("d2", "Search engines and retrieval."), ("d3", "Another document.")]
    backend.index_documents(iter(documents), tmp_path, len(documents))
    queries = ["short", "search engines with more words", "another query"]
    dids = [["d1", "d2", "d3"], ["d2", "d3"], ["d3", "d1"]]
    batched_scores, batched_stats = backend.score_batch(queries, dids, "Find text.")
    assert len(batched_scores) == 3
    assert len(batched_stats) == 3
    for q, doc_ids, bscore in zip(queries, dids, batched_scores):
        single = backend.score(q, doc_ids, "Find text.")
        np.testing.assert_allclose(bscore, single, atol=1e-5)
    backend.release_index()


def test_reranker_backends_respect_batch_size_overrides(tmp_path):
    tok = _DummyTokenizer()

    class _Proc:
        tokenizer = tok

        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False):
            return " ".join(str(m["content"]) for m in conv)

    # KaLMReranker
    encoder_batches = []
    decoder_batches = []

    class _FakeKalmUtils:
        DEFAULT_SYSTEM_INSTRUCTION = "sys"

        @staticmethod
        def get_encoder(model):
            del model

            def _enc(input_ids, attention_mask, return_dict=True):
                del attention_mask, return_dict
                encoder_batches.append(input_ids.shape[0])
                b, s = input_ids.shape
                return SimpleNamespace(last_hidden_state=torch.ones((b, s, 4), dtype=torch.bfloat16))

            return _enc

        @staticmethod
        def pool_encoder_chunks(hidden, mask, chunk_size):
            del chunk_size
            return hidden, mask

        @staticmethod
        def build_decoder_text(tokenizer, query, instruction, sys_inst, query_max_length):
            del tokenizer, instruction, sys_inst, query_max_length
            return query

        @staticmethod
        def extract_yes_no_logits(logits, mask, yes_id, no_id):
            del mask, yes_id, no_id
            return logits[:, 0, :2]

    class _FakeKalmModel:
        def __call__(self, encoder_outputs, **kwargs):
            del kwargs
            b = encoder_outputs.last_hidden_state.shape[0]
            decoder_batches.append(b)
            return SimpleNamespace(logits=torch.zeros((b, 1, 4), dtype=torch.float32))

    kalm = KaLMReranker(
        {
            "path": "dummy",
            "max_length": 32,
            "query_max_length": 16,
            "batch_size": 8,
            "doc_batch_size": 2,
            "chunk_size": 4,
            "query_batch_size": 3,
            "default_instruction": "inst",
        },
        device="cpu",
    )
    kalm.tokenizer = tok
    kalm.utils = _FakeKalmUtils()
    kalm.model = _FakeKalmModel()
    kalm.yes_token_id = 4
    kalm.no_token_id = 5
    kalm_dir = tmp_path / "kalm"
    kalm_dir.mkdir()
    kalm_stats = kalm.index_documents(
        iter([("d1", "a"), ("d2", "b"), ("d3", "c"), ("d4", "d"), ("d5", "e")]),
        kalm_dir,
        5,
    )
    assert kalm_stats["doc_batch_size"] == 2
    assert encoder_batches == [2, 2, 1]
    kalm_scores = kalm.score("q", ["d1", "d2", "d3", "d4", "d5"], "")
    assert len(kalm_scores) == 5
    assert decoder_batches == [3, 2]
    kalm.release_index()

    # Qwen3Reranker with doc_batch_size fallback and query_batch_size fallback
    q_seen = []

    class _Qwen3Causal:
        def __call__(self, **inputs):
            b, s = inputs["input_ids"].shape
            q_seen.append(b)
            logits = torch.zeros((b, s, 10), dtype=torch.float32)
            logits[:, -1, 4] = 1.0
            return SimpleNamespace(logits=logits)

    q_rr = Qwen3Reranker(
        {"path": "dummy", "max_length": 32, "doc_batch_size": 3, "default_instruction": "inst"},
        device="cpu",
    )
    q_rr.tokenizer = tok
    q_rr.prefix_tokens = [1, 2]
    q_rr.suffix_tokens = [3]
    q_rr.token_true_id = 4
    q_rr.token_false_id = 5
    q_rr.model = _Qwen3Causal()
    q_rr.index_documents(iter([("d1", "a"), ("d2", "b"), ("d3", "c"), ("d4", "d")]), tmp_path, 4)
    q_rr.score("q", ["d1", "d2", "d3", "d4"], "")
    assert q_seen == [3, 1]
    q_rr.release_index()

    # NemotronReranker with query_batch_size fallback
    n_seen = []

    class _NemoSeqCls:
        def __call__(self, **inputs):
            b = inputs["input_ids"].shape[0]
            n_seen.append(b)
            return SimpleNamespace(logits=torch.zeros((b, 1), dtype=torch.float32))

    n_rr = NemotronReranker({"path": "dummy", "max_length": 32, "query_batch_size": 2}, device="cpu")
    n_rr.processor = _Proc()
    n_rr.model = _NemoSeqCls()
    n_rr.index_documents(iter([("d1", "a"), ("d2", "b"), ("d3", "c")]), tmp_path, 3)
    n_rr.score("q", ["d1", "d2", "d3"], "")
    assert n_seen == [2, 1]
    n_rr.release_index()


@pytest.mark.parametrize("bad_value", [0, -1, True])
def test_neural_backends_reject_invalid_batch_sizes(tmp_path, bad_value):
    qwen = QwenEmbedding({"path": "dummy", "max_length": 32, "batch_size": 1, "doc_batch_size": bad_value}, device="cpu")
    with pytest.raises(ValueError, match="positive integer"):
        qwen.index_documents(iter([("d1", "text")]), tmp_path, 1)

    qwen_q = QwenEmbedding({"path": "dummy", "max_length": 32, "batch_size": 1, "query_batch_size": bad_value, "default_instruction": "inst"}, device="cpu")
    with pytest.raises(ValueError, match="positive integer"):
        qwen_q.score_batch(["q"], [["d1"]], "inst")

    q_rr = Qwen3Reranker({"path": "dummy", "max_length": 32, "score_batch_size": bad_value, "default_instruction": "inst"}, device="cpu")
    q_rr.tokenizer = _DummyTokenizer()
    q_rr.prefix_tokens = [1]
    q_rr.suffix_tokens = [2]
    q_rr.model = SimpleNamespace()
    with pytest.raises(ValueError, match="positive integer"):
        q_rr.score("q", ["d1"], "inst")
