"""Local GPU backends for the frozen-pool neural baselines (embeddings & rerankers).

Imported only by GPU workers. Indexes live on the host/disk, not in GPU memory.
"""
from __future__ import annotations

from collections.abc import Iterable
import importlib.util
from pathlib import Path

import numpy as np
import torch


def _resolve_attention(requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _resolve_batch_size(config: dict, *keys: str, default: int | None = None, name: str | None = None) -> int:
    label = name or keys[0]
    for key in keys:
        if key in config and config[key] is not None:
            return _positive_int(config[key], label)
    if default is not None:
        return _positive_int(default, label)
    raise KeyError(keys[-1])


def _score_embedding_queries(
    *,
    queries: list[str],
    document_ids_list: list[list[str]],
    query_batch_size: int,
    max_length: int,
    vectors_memmap: np.ndarray,
    document_rows: dict[str, int],
    encode_fn,
    extra_stats: dict,
) -> tuple[list[np.ndarray], list[dict]]:
    if len(queries) != len(document_ids_list):
        raise ValueError("queries and document_ids_list must have the same length")
    if not queries:
        return [], []
    all_scores: list[np.ndarray] = []
    all_stats: list[dict] = []
    for start in range(0, len(queries), query_batch_size):
        chunk = queries[start : start + query_batch_size]
        doc_ids_chunk = document_ids_list[start : start + query_batch_size]
        query_vectors, lengths = encode_fn(chunk)
        for offset, doc_ids in enumerate(doc_ids_chunk):
            rows = [document_rows[doc_id] for doc_id in doc_ids]
            all_scores.append(vectors_memmap[rows] @ query_vectors[offset])
            all_stats.append(
                {
                    "original_tokens": lengths[offset],
                    "truncated": lengths[offset] > max_length,
                    **extra_stats,
                }
            )
    return all_scores, all_stats


class QwenEmbedding:
    def __init__(self, config: dict, *, device: str = "cuda:0"):
        self.config = config
        self.device = device
        self.model = None
        self.vectors = None
        self.document_rows: dict[str, int] = {}
        self.last_query_stats: dict = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["path"], local_files_only=True, padding_side="left"
        )
        self.model = AutoModel.from_pretrained(
            self.config["path"],
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=_resolve_attention(self.config.get("attention", "sdpa")),
            device_map=self.device,
        ).eval()
        self.model.config.use_cache = False

    def _encode(self, texts: list[str]) -> tuple[np.ndarray, list[int]]:
        self._load()
        tokenized = self.tokenizer(texts, truncation=False, padding=False)["input_ids"]
        lengths = [len(ids) for ids in tokenized]
        # Let the tokenizer truncate before applying its post-processor: slicing
        # the completed IDs would drop Qwen's trailing endoftext pooling token.
        batch = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.config["max_length"],
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch, use_cache=False, return_dict=True).last_hidden_state
            vectors = torch.nn.functional.normalize(hidden[:, -1].float(), p=2, dim=1)
        values = vectors.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite Qwen embeddings")
        return values, lengths

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        doc_batch_size = _resolve_batch_size(self.config, "doc_batch_size", "batch_size", name="doc_batch_size")
        self._load()
        self.vectors = np.lib.format.open_memmap(
            directory / "vectors.npy",
            mode="w+",
            dtype=np.float32,
            shape=(count, self.model.config.hidden_size),
        )
        self.document_rows = {}
        batch_ids, texts = [], []
        truncated = 0
        tokens = 0
        maximum = 0
        for position, (doc_id, text) in enumerate(documents, 1):
            batch_ids.append(doc_id)
            texts.append(text)
            if len(texts) < doc_batch_size and position != count:
                continue
            values, lengths = self._encode(texts)
            start = len(self.document_rows)
            self.vectors[start : start + len(values)] = values
            self.document_rows.update((alias, start + offset) for offset, alias in enumerate(batch_ids))
            truncated += sum(length > self.config["max_length"] for length in lengths)
            tokens += sum(lengths)
            maximum = max(maximum, max(lengths))
            batch_ids.clear()
            texts.clear()
            if len(self.document_rows) % 1000 == 0 or position == count:
                print(f"[Qwen documents] {len(self.document_rows)}/{count}", flush=True)
        if len(self.document_rows) != count:
            raise ValueError("Document iterator count differs from Qwen index size")
        self.vectors.flush()
        return dict(
            documents=count,
            index_bytes=(directory / "vectors.npy").stat().st_size,
            original_document_tokens=tokens,
            max_original_document_tokens=maximum,
            truncated_documents=truncated,
            max_length=self.config["max_length"],
            doc_batch_size=doc_batch_size,
            dimension=self.vectors.shape[1],
        )

    def score_batch(
        self, queries: list[str], document_ids_list: list[list[str]], instruction: str
    ) -> tuple[list[np.ndarray], list[dict]]:
        query_batch_size = _resolve_batch_size(self.config, "query_batch_size", default=1, name="query_batch_size")
        instruction = self.config.get("instruction_override") or instruction or self.config["default_instruction"]
        prompt = f"Instruct: {instruction}\nQuery:"
        scores, stats = _score_embedding_queries(
            queries=queries,
            document_ids_list=document_ids_list,
            query_batch_size=query_batch_size,
            max_length=self.config["max_length"],
            vectors_memmap=self.vectors,
            document_rows=self.document_rows,
            encode_fn=lambda chunk: self._encode([prompt + query for query in chunk]),
            extra_stats={"instruction": instruction},
        )
        if stats:
            self.last_query_stats = stats[-1]
        return scores, stats

    def score(self, query: str, document_ids: list[str], instruction: str) -> np.ndarray:
        scores, _ = self.score_batch([query], [document_ids], instruction)
        return scores[0]

    def release_index(self) -> None:
        self.vectors = None
        self.document_rows.clear()
        torch.cuda.empty_cache()


class JinaV5Embedding:
    """Jina Embeddings v5 Text Small (LoRA retrieval adapter + last-token pooling)."""

    def __init__(self, config: dict, *, device: str = "cuda:0"):
        self.config = config
        self.device = device
        self.model = None
        self.tokenizer = None
        self.vectors = None
        self.document_rows: dict[str, int] = {}
        self.last_query_stats: dict = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["path"], local_files_only=True, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            self.config["path"],
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        ).to(self.device).eval()
        adapter = self.config.get("adapter", "retrieval")
        self.model.set_adapter([adapter])

    def _encode(self, texts: list[str], *, prompt_name: str) -> tuple[np.ndarray, list[int]]:
        self._load()
        prefix = "Query: " if prompt_name == "query" else "Document: "
        prefixed = [f"{prefix}{text}" for text in texts]
        tokenized = self.tokenizer(prefixed, truncation=False, padding=False)["input_ids"]
        lengths = [len(ids) for ids in tokenized]
        batch = self.tokenizer(
            prefixed,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config["max_length"],
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.inference_mode():
            outputs = self.model(**batch)
            hidden = outputs.last_hidden_state
            mask = batch.get("attention_mask")
            if mask is None:
                pooled = hidden[:, -1]
            else:
                seq_lengths = mask.sum(dim=1) - 1
                pooled = hidden[
                    torch.arange(hidden.shape[0], device=hidden.device),
                    seq_lengths,
                ]
            vectors = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        values = vectors.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite Jina v5 embeddings")
        return values, lengths

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        doc_batch_size = _resolve_batch_size(self.config, "doc_batch_size", "batch_size", name="doc_batch_size")
        self._load()
        hidden_size = int(self.model.config.hidden_size)
        self.vectors = np.lib.format.open_memmap(
            directory / "vectors.npy",
            mode="w+",
            dtype=np.float32,
            shape=(count, hidden_size),
        )
        self.document_rows = {}
        batch_ids, texts = [], []
        truncated = 0
        tokens = 0
        maximum = 0
        for position, (doc_id, text) in enumerate(documents, 1):
            batch_ids.append(doc_id)
            texts.append(text)
            if len(texts) < doc_batch_size and position != count:
                continue
            values, lengths = self._encode(texts, prompt_name="document")
            start = len(self.document_rows)
            self.vectors[start : start + len(values)] = values
            self.document_rows.update((alias, start + offset) for offset, alias in enumerate(batch_ids))
            truncated += sum(length > self.config["max_length"] for length in lengths)
            tokens += sum(lengths)
            maximum = max(maximum, max(lengths))
            batch_ids.clear()
            texts.clear()
            if len(self.document_rows) % 1000 == 0 or position == count:
                print(f"[JinaV5 documents] {len(self.document_rows)}/{count}", flush=True)
        if len(self.document_rows) != count:
            raise ValueError("Document iterator count differs from JinaV5 index size")
        self.vectors.flush()
        return dict(
            documents=count,
            index_bytes=(directory / "vectors.npy").stat().st_size,
            original_document_tokens=tokens,
            max_original_document_tokens=maximum,
            truncated_documents=truncated,
            max_length=self.config["max_length"],
            doc_batch_size=doc_batch_size,
            dimension=self.vectors.shape[1],
        )

    def score_batch(
        self, queries: list[str], document_ids_list: list[list[str]], instruction: str
    ) -> tuple[list[np.ndarray], list[dict]]:
        del instruction
        query_batch_size = _resolve_batch_size(self.config, "query_batch_size", default=1, name="query_batch_size")
        scores, stats = _score_embedding_queries(
            queries=queries,
            document_ids_list=document_ids_list,
            query_batch_size=query_batch_size,
            max_length=self.config["max_length"],
            vectors_memmap=self.vectors,
            document_rows=self.document_rows,
            encode_fn=lambda chunk: self._encode(chunk, prompt_name="query"),
            extra_stats={"adapter": self.config.get("adapter", "retrieval")},
        )
        if stats:
            self.last_query_stats = stats[-1]
        return scores, stats

    def score(self, query: str, document_ids: list[str], instruction: str) -> np.ndarray:
        scores, _ = self.score_batch([query], [document_ids], instruction)
        return scores[0]

    def release_index(self) -> None:
        self.vectors = None
        self.document_rows.clear()
        torch.cuda.empty_cache()


class NemotronEmbed:
    """NVIDIA Nemotron-3.5-Embed-8B-BF16 text bi-encoder via AutoProcessor."""

    def __init__(self, config: dict, *, device: str = "cuda:0"):
        self.config = config
        self.device = device
        self.model = None
        self.processor = None
        self.vectors = None
        self.document_rows: dict[str, int] = {}
        self.last_query_stats: dict = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.config["path"], local_files_only=True)
        self.model = AutoModel.from_pretrained(
            self.config["path"],
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            attn_implementation=_resolve_attention(self.config.get("attention", "sdpa")),
        ).eval()

    def _encode(self, texts: list[str], *, prefix: str) -> tuple[np.ndarray, list[int]]:
        self._load()
        conversations = [
            [
                {"role": "system", "content": prefix},
                {"role": "user", "content": [{"type": "text", "text": text}]},
            ]
            for text in texts
        ]
        rendered = [
            self.processor.apply_chat_template(conv, tokenize=False)
            for conv in conversations
        ]
        raw_lengths = [
            len(ids)
            for ids in self.processor.tokenizer(rendered, truncation=False, padding=False)["input_ids"]
        ]
        inputs = self.processor.tokenizer(
            rendered,
            truncation=True,
            max_length=self.config["max_length"],
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        values = vectors.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite Nemotron embeddings")
        return values, raw_lengths

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        doc_batch_size = _resolve_batch_size(self.config, "doc_batch_size", "batch_size", name="doc_batch_size")
        self._load()
        hidden_size = int(getattr(self.model.config, "hidden_size", None) or self.model.config.text_config.hidden_size)
        self.vectors = np.lib.format.open_memmap(
            directory / "vectors.npy",
            mode="w+",
            dtype=np.float32,
            shape=(count, hidden_size),
        )
        self.document_rows = {}
        batch_ids, texts = [], []
        truncated = 0
        tokens = 0
        maximum = 0
        for position, (doc_id, text) in enumerate(documents, 1):
            batch_ids.append(doc_id)
            texts.append(text)
            if len(texts) < doc_batch_size and position != count:
                continue
            values, lengths = self._encode(texts, prefix="passage:")
            start = len(self.document_rows)
            self.vectors[start : start + len(values)] = values
            self.document_rows.update((alias, start + offset) for offset, alias in enumerate(batch_ids))
            truncated += sum(length > self.config["max_length"] for length in lengths)
            tokens += sum(lengths)
            maximum = max(maximum, max(lengths))
            batch_ids.clear()
            texts.clear()
            if len(self.document_rows) % 1000 == 0 or position == count:
                print(f"[NemotronEmbed documents] {len(self.document_rows)}/{count}", flush=True)
        if len(self.document_rows) != count:
            raise ValueError("Document iterator count differs from NemotronEmbed index size")
        self.vectors.flush()
        return dict(
            documents=count,
            index_bytes=(directory / "vectors.npy").stat().st_size,
            original_document_tokens=tokens,
            max_original_document_tokens=maximum,
            truncated_documents=truncated,
            max_length=self.config["max_length"],
            doc_batch_size=doc_batch_size,
            dimension=self.vectors.shape[1],
        )

    def score_batch(
        self, queries: list[str], document_ids_list: list[list[str]], instruction: str
    ) -> tuple[list[np.ndarray], list[dict]]:
        del instruction
        query_batch_size = _resolve_batch_size(self.config, "query_batch_size", default=1, name="query_batch_size")
        scores, stats = _score_embedding_queries(
            queries=queries,
            document_ids_list=document_ids_list,
            query_batch_size=query_batch_size,
            max_length=self.config["max_length"],
            vectors_memmap=self.vectors,
            document_rows=self.document_rows,
            encode_fn=lambda chunk: self._encode(chunk, prefix="query:"),
            extra_stats={},
        )
        if stats:
            self.last_query_stats = stats[-1]
        return scores, stats

    def score(self, query: str, document_ids: list[str], instruction: str) -> np.ndarray:
        scores, _ = self.score_batch([query], [document_ids], instruction)
        return scores[0]

    def release_index(self) -> None:
        self.vectors = None
        self.document_rows.clear()
        torch.cuda.empty_cache()


class KaLMReranker:
    """Cache compressed encoder states; query scoring still runs the decoder."""

    def __init__(self, config: dict, *, device: str = "cuda:0"):
        self.config = config
        self.device = device
        self.model = None
        self.states = None
        self.document_offsets: dict[str, tuple[int, int, int]] = {}
        self.last_query_stats: dict = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        spec = importlib.util.spec_from_file_location(
            "dci_kalm_weight_utils", Path(self.config["path"]) / "kalm_reranker_utils.py"
        )
        self.utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.utils)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config["path"], local_files_only=True)
        self.tokenizer.padding_side = "right"
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config["path"],
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map=self.device,
            attn_implementation=_resolve_attention(self.config.get("attention", "sdpa")),
        ).eval()
        self.utils.cast_floating_parameters(self.model, torch.bfloat16)
        self.model.config.use_cache = False
        self.yes_token_id = self.utils.answer_token_id(self.tokenizer, "yes")
        self.no_token_id = self.utils.answer_token_id(self.tokenizer, "no")

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        doc_batch_size = _resolve_batch_size(self.config, "doc_batch_size", "batch_size", name="doc_batch_size")
        self._load()
        index_path = directory / "encoder-states.bf16"
        self.document_offsets = {}
        aliases, token_ids = [], []
        offset = 0
        truncated = 0
        total_tokens = 0
        maximum = 0
        with index_path.open("wb") as handle:
            for position, (doc_id, text) in enumerate(documents, 1):
                ids = self.tokenizer(
                    f"<Document>: {text}", add_special_tokens=False, truncation=False
                )["input_ids"]
                total_tokens += len(ids)
                maximum = max(maximum, len(ids))
                truncated += len(ids) > self.config["max_length"]
                aliases.append(doc_id)
                token_ids.append(ids[: self.config["max_length"]])
                if len(aliases) < doc_batch_size and position != count:
                    continue
                batch = self.tokenizer.pad(
                    {"input_ids": token_ids}, padding=True, return_tensors="pt"
                ).to(self.device)
                with torch.inference_mode():
                    encoded = self.utils.get_encoder(self.model)(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        return_dict=True,
                    )
                    pooled, mask = self.utils.pool_encoder_chunks(
                        encoded.last_hidden_state,
                        batch["attention_mask"],
                        self.config["chunk_size"],
                    )
                    lengths = mask.sum(dim=1).cpu().tolist()
                    for i, alias in enumerate(aliases):
                        hidden = pooled[i, : int(lengths[i])].to(dtype=torch.bfloat16).contiguous().cpu()
                        bits = hidden.view(torch.uint16).numpy()
                        bits.tofile(handle)
                        self.document_offsets[alias] = (offset, hidden.shape[0], hidden.shape[1])
                        offset += hidden.numel()
                aliases.clear()
                token_ids.clear()
                if len(self.document_offsets) % 1000 == 0 or position == count:
                    print(f"[KaLM documents] {len(self.document_offsets)}/{count}", flush=True)
        if len(self.document_offsets) != count:
            raise ValueError("Document iterator count differs from KaLM index size")
        self.states = np.memmap(index_path, dtype=np.uint16, mode="r")
        return dict(
            documents=count,
            index_bytes=index_path.stat().st_size,
            original_document_tokens=total_tokens,
            max_original_document_tokens=maximum,
            truncated_documents=truncated,
            max_length=self.config["max_length"],
            chunk_size=self.config["chunk_size"],
            doc_batch_size=doc_batch_size,
            cache_dtype="bfloat16",
        )

    def score(self, query: str, document_ids: list[str], instruction: str) -> list[float]:
        from transformers.modeling_outputs import BaseModelOutput

        score_batch_size = _resolve_batch_size(
            self.config, "score_batch_size", "query_batch_size", default=8, name="score_batch_size"
        )
        instruction = self.config.get("instruction_override") or instruction or self.config["default_instruction"]
        query_tokens = self.tokenizer(query, add_special_tokens=False, truncation=False)["input_ids"]
        decoder_text = self.utils.build_decoder_text(
            self.tokenizer,
            query,
            instruction,
            self.utils.DEFAULT_SYSTEM_INSTRUCTION,
            self.config["query_max_length"],
        )
        scores = []
        for start in range(0, len(document_ids), score_batch_size):
            aliases = document_ids[start : start + score_batch_size]
            locations = [self.document_offsets[alias] for alias in aliases]
            max_length = max(length for _, length, _ in locations)
            dimension = locations[0][2]
            hidden = torch.zeros((len(aliases), max_length, dimension), dtype=torch.bfloat16, device=self.device)
            mask = torch.zeros((len(aliases), max_length), dtype=torch.long, device=self.device)
            for i, (offset, length, dim) in enumerate(locations):
                bits = np.array(self.states[offset : offset + length * dim], copy=True).reshape(length, dim)
                hidden[i, :length] = torch.from_numpy(bits).view(torch.bfloat16).to(self.device)
                mask[i, :length] = 1
            decoder = self.tokenizer(
                [decoder_text] * len(aliases),
                padding=True,
                pad_to_multiple_of=8,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                final_position = decoder["attention_mask"].sum(dim=1)[:1] - 1
                output = self.model(
                    encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                    attention_mask=mask,
                    decoder_input_ids=decoder["input_ids"],
                    decoder_attention_mask=decoder["attention_mask"],
                    logits_to_keep=final_position,
                    use_cache=False,
                    return_dict=True,
                )
                logits = self.utils.extract_yes_no_logits(
                    output.logits,
                    torch.ones_like(decoder["attention_mask"][:, :1]),
                    self.yes_token_id,
                    self.no_token_id,
                )
                scores.extend(torch.softmax(logits, dim=-1)[:, 0].cpu().tolist())
        self.last_query_stats = dict(
            original_tokens=len(query_tokens),
            truncated=len(query_tokens) > self.config["query_max_length"],
            instruction=instruction,
        )
        return scores

    def release_index(self) -> None:
        self.states = None
        self.document_offsets.clear()
        torch.cuda.empty_cache()


class Qwen3Reranker:
    """Qwen3-Reranker-8B causal-LM yes/no log-probability scorer."""

    PREFIX = (
        '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
        'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        '<|im_start|>user\n'
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, config: dict, *, device: str = "cuda:0"):
        self.config = config
        self.device = device
        self.model = None
        self.tokenizer = None
        self.documents: dict[str, str] = {}
        self.last_query_stats: dict = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["path"], local_files_only=True, padding_side="left"
        )
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config["path"],
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=_resolve_attention(self.config.get("attention", "sdpa")),
            device_map=self.device,
        ).eval()
        self.model.config.use_cache = False
        self.prefix_tokens = self.tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.SUFFIX, add_special_tokens=False)
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        del directory
        self._load()
        self.documents = {}
        total_chars = 0
        for doc_id, text in documents:
            self.documents[doc_id] = text
            total_chars += len(text)
        if len(self.documents) != count:
            raise ValueError("Document iterator count differs from Qwen3Reranker index size")
        return dict(
            documents=count,
            total_chars=total_chars,
            max_length=self.config["max_length"],
            storage="host_text_cache",
        )

    def score(self, query: str, document_ids: list[str], instruction: str) -> list[float]:
        self._load()
        instruction = self.config.get("instruction_override") or instruction or self.config["default_instruction"]
        max_length = int(self.config["max_length"])
        inner_max = max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if inner_max <= 0:
            raise ValueError("max_length too small for Qwen3Reranker prompt wrapper")
        batch_size = _resolve_batch_size(
            self.config, "score_batch_size", "doc_batch_size", "query_batch_size", default=4, name="score_batch_size"
        )
        scores: list[float] = []
        for start in range(0, len(document_ids), batch_size):
            aliases = document_ids[start : start + batch_size]
            pairs = [
                f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {self.documents[alias]}"
                for alias in aliases
            ]
            inputs = self.tokenizer(
                pairs,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=inner_max,
            )
            inputs["input_ids"] = [
                self.prefix_tokens + ele + self.suffix_tokens for ele in inputs["input_ids"]
            ]
            padded = self.tokenizer.pad(
                inputs, padding=True, return_tensors="pt", max_length=max_length
            )
            padded = {k: v.to(self.device) for k, v in padded.items()}
            with torch.inference_mode():
                logits = self.model(
                    **padded, use_cache=False, return_dict=True, logits_to_keep=1
                ).logits[:, -1, :]
                true_vec = logits[:, self.token_true_id]
                false_vec = logits[:, self.token_false_id]
                stacked = torch.stack([false_vec, true_vec], dim=1).float()
                probs = torch.nn.functional.log_softmax(stacked, dim=1)[:, 1].exp().cpu().tolist()
                scores.extend(probs)
        q_tokens = len(self.tokenizer.encode(query, add_special_tokens=False))
        self.last_query_stats = dict(
            original_tokens=q_tokens,
            truncated=q_tokens > max_length,
            instruction=instruction,
        )
        return scores

    def release_index(self) -> None:
        self.documents.clear()
        torch.cuda.empty_cache()


class NemotronReranker:
    """NVIDIA Nemotron-3.5-Rerank-8B-BF16 sequence-classification cross-encoder."""

    def __init__(self, config: dict, *, device: str = "cuda:0"):
        self.config = config
        self.device = device
        self.model = None
        self.processor = None
        self.documents: dict[str, str] = {}
        self.last_query_stats: dict = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.config["path"], local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.config["path"],
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            attn_implementation=_resolve_attention(self.config.get("attention", "sdpa")),
        ).eval()

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        del directory
        self._load()
        self.documents = {}
        total_chars = 0
        for doc_id, text in documents:
            self.documents[doc_id] = text
            total_chars += len(text)
        if len(self.documents) != count:
            raise ValueError("Document iterator count differs from NemotronReranker index size")
        return dict(
            documents=count,
            total_chars=total_chars,
            max_length=self.config["max_length"],
            storage="host_text_cache",
        )

    def score(self, query: str, document_ids: list[str], instruction: str) -> list[float]:
        del instruction
        self._load()
        max_length = int(self.config["max_length"])
        batch_size = _resolve_batch_size(
            self.config, "score_batch_size", "doc_batch_size", "query_batch_size", default=4, name="score_batch_size"
        )
        scores: list[float] = []
        for start in range(0, len(document_ids), batch_size):
            aliases = document_ids[start : start + batch_size]
            conversations = [
                [
                    {"role": "query", "content": [{"type": "text", "text": query}]},
                    {"role": "document", "content": [{"type": "text", "text": self.documents[alias]}]},
                ]
                for alias in aliases
            ]
            rendered = [
                self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
                for conv in conversations
            ]
            inputs = self.processor.tokenizer(
                rendered,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self.model(**inputs).logits.squeeze(-1).float().cpu().tolist()
                if isinstance(logits, float):
                    logits = [logits]
                scores.extend(float(v) for v in logits)
        self.last_query_stats = dict(
            original_tokens=len(self.processor.tokenizer.encode(query, add_special_tokens=False)),
            truncated=False,
        )
        return scores

    def release_index(self) -> None:
        self.documents.clear()
        torch.cuda.empty_cache()


BACKEND_CLASSES = {
    "QwenEmbedding": QwenEmbedding,
    "JinaV5Embedding": JinaV5Embedding,
    "NemotronEmbed": NemotronEmbed,
    "KaLMReranker": KaLMReranker,
    "Qwen3Reranker": Qwen3Reranker,
    "NemotronReranker": NemotronReranker,
}
