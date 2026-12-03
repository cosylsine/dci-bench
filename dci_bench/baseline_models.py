"""Local GPU backends for the frozen-pool neural baselines.

Imported only by GPU workers. Indexes live on the host/disk, not in GPU memory.
"""
from __future__ import annotations

from collections.abc import Iterable
import importlib.util
from pathlib import Path

import numpy as np
import torch


class QwenEmbedding:
    def __init__(self, config: dict, *, device: str = 'cuda:0'):
        self.config = config
        self.device = device
        self.model = None
        self.vectors = None
        self.document_rows = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['path'], local_files_only=True, padding_side='left')
        self.model = AutoModel.from_pretrained(
            self.config['path'], local_files_only=True, dtype=torch.bfloat16,
            attn_implementation=self.config['attention'], device_map=self.device).eval()
        self.model.config.use_cache = False

    def _encode(self, texts: list[str]) -> tuple[np.ndarray, list[int]]:
        self._load()
        tokenized = self.tokenizer(texts, truncation=False, padding=False)['input_ids']
        lengths = [len(ids) for ids in tokenized]
        # Let the tokenizer truncate before applying its post-processor: slicing
        # the completed IDs would drop Qwen's trailing endoftext pooling token.
        batch = self.tokenizer(texts, truncation=True, max_length=self.config['max_length'],
                               padding=True, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch, use_cache=False, return_dict=True).last_hidden_state
            vectors = torch.nn.functional.normalize(hidden[:, -1].float(), p=2, dim=1)
        values = vectors.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite Qwen embeddings')
        return values, lengths

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        self._load()
        self.vectors = np.lib.format.open_memmap(directory / 'vectors.npy', mode='w+',
                                               dtype=np.float32, shape=(count, self.model.config.hidden_size))
        self.document_rows = {}
        batch_ids, texts = [], []
        truncated = 0
        tokens = 0
        maximum = 0
        for position, (doc_id, text) in enumerate(documents, 1):
            batch_ids.append(doc_id)
            texts.append(text)
            if len(texts) < self.config['batch_size'] and position != count:
                continue
            values, lengths = self._encode(texts)
            start = len(self.document_rows)
            self.vectors[start:start + len(values)] = values
            self.document_rows.update((alias, start + offset) for offset, alias in enumerate(batch_ids))
            truncated += sum(length > self.config['max_length'] for length in lengths)
            tokens += sum(lengths)
            maximum = max(maximum, max(lengths))
            batch_ids.clear()
            texts.clear()
            if len(self.document_rows) % 1000 == 0 or position == count:
                print(f'[Qwen documents] {len(self.document_rows)}/{count}', flush=True)
        if len(self.document_rows) != count:
            raise ValueError('Document iterator count differs from Qwen index size')
        self.vectors.flush()
        return dict(documents=count, index_bytes=(directory / 'vectors.npy').stat().st_size,
                    original_document_tokens=tokens, max_original_document_tokens=maximum,
                    truncated_documents=truncated, max_length=self.config['max_length'], dimension=self.vectors.shape[1])

    def score(self, query: str, document_ids: list[str], instruction: str) -> np.ndarray:
        instruction = self.config['instruction_override'] or instruction or self.config['default_instruction']
        prompt = f"Instruct: {instruction}\nQuery:"
        vector, lengths = self._encode([prompt + query])
        rows = [self.document_rows[doc_id] for doc_id in document_ids]
        self.last_query_stats = dict(original_tokens=lengths[0],
                                     truncated=lengths[0] > self.config['max_length'], instruction=instruction)
        return self.vectors[rows] @ vector[0]

    def release_index(self) -> None:
        self.vectors = None
        self.document_rows.clear()
        torch.cuda.empty_cache()


class KaLMReranker:
    """Cache compressed encoder states; query scoring still runs the decoder."""

    def __init__(self, config: dict, *, device: str = 'cuda:0'):
        self.config = config
        self.device = device
        self.model = None
        self.states = None
        self.document_offsets = {}

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        # Reuse the exact prompt, pooling, and logit helpers shipped with these weights.
        spec = importlib.util.spec_from_file_location(
            'dci_kalm_weight_utils', Path(self.config['path']) / 'kalm_reranker_utils.py')
        self.utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.utils)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config['path'], local_files_only=True)
        self.tokenizer.padding_side = 'right'
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config['path'], local_files_only=True, dtype=torch.bfloat16,
            device_map=self.device, attn_implementation=self.config['attention']).eval()
        # Do not call model.bfloat16(): the checkpoint's floating buffers must retain
        # their original dtype (in particular RoPE inverse frequencies).
        self.utils.cast_floating_parameters(self.model, torch.bfloat16)
        self.model.config.use_cache = False
        self.yes_token_id = self.utils.answer_token_id(self.tokenizer, 'yes')
        self.no_token_id = self.utils.answer_token_id(self.tokenizer, 'no')

    def index_documents(self, documents: Iterable[tuple[str, str]], directory: Path, count: int) -> dict:
        self._load()
        index_path = directory / 'encoder-states.bf16'
        self.document_offsets = {}
        aliases, token_ids = [], []
        offset = 0
        truncated = 0
        total_tokens = 0
        maximum = 0
        with index_path.open('wb') as handle:
            for position, (doc_id, text) in enumerate(documents, 1):
                ids = self.tokenizer(f'<Document>: {text}', add_special_tokens=False,
                                     truncation=False)['input_ids']
                total_tokens += len(ids)
                maximum = max(maximum, len(ids))
                truncated += len(ids) > self.config['max_length']
                aliases.append(doc_id)
                token_ids.append(ids[:self.config['max_length']])
                if len(aliases) < self.config['batch_size'] and position != count:
                    continue
                batch = self.tokenizer.pad({'input_ids': token_ids}, padding=True, return_tensors='pt').to(self.device)
                with torch.inference_mode():
                    encoded = self.utils.get_encoder(self.model)(
                        input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], return_dict=True)
                    pooled, mask = self.utils.pool_encoder_chunks(
                        encoded.last_hidden_state, batch['attention_mask'], self.config['chunk_size'])
                    lengths = mask.sum(dim=1).cpu().tolist()
                    for i, alias in enumerate(aliases):
                        # Store exact BF16 bits; NumPy has no native bfloat16 dtype.
                        hidden = pooled[i, :int(lengths[i])].to(dtype=torch.bfloat16).contiguous().cpu()
                        bits = hidden.view(torch.uint16).numpy()
                        bits.tofile(handle)
                        self.document_offsets[alias] = (offset, hidden.shape[0], hidden.shape[1])
                        offset += hidden.numel()
                aliases.clear()
                token_ids.clear()
                if len(self.document_offsets) % 1000 == 0 or position == count:
                    print(f'[KaLM documents] {len(self.document_offsets)}/{count}', flush=True)
        if len(self.document_offsets) != count:
            raise ValueError('Document iterator count differs from KaLM index size')
        self.states = np.memmap(index_path, dtype=np.uint16, mode='r')
        return dict(documents=count, index_bytes=index_path.stat().st_size,
                    original_document_tokens=total_tokens, max_original_document_tokens=maximum,
                    truncated_documents=truncated, max_length=self.config['max_length'],
                    chunk_size=self.config['chunk_size'], cache_dtype='bfloat16')

    def score(self, query: str, document_ids: list[str], instruction: str) -> list[float]:
        from transformers.modeling_outputs import BaseModelOutput
        instruction = self.config['instruction_override'] or instruction or self.config['default_instruction']
        query_tokens = self.tokenizer(query, add_special_tokens=False, truncation=False)['input_ids']
        decoder_text = self.utils.build_decoder_text(
            self.tokenizer, query, instruction, self.utils.DEFAULT_SYSTEM_INSTRUCTION,
            self.config['query_max_length'])
        scores = []
        for start in range(0, len(document_ids), self.config['score_batch_size']):
            aliases = document_ids[start:start + self.config['score_batch_size']]
            locations = [self.document_offsets[alias] for alias in aliases]
            max_length = max(length for _, length, _ in locations)
            dimension = locations[0][2]
            hidden = torch.zeros((len(aliases), max_length, dimension), dtype=torch.bfloat16, device=self.device)
            mask = torch.zeros((len(aliases), max_length), dtype=torch.long, device=self.device)
            for i, (offset, length, dim) in enumerate(locations):
                # copy() owns the small CPU batch; the memory-mapped index stays on disk.
                bits = np.array(self.states[offset:offset + length * dim], copy=True).reshape(length, dim)
                hidden[i, :length] = torch.from_numpy(bits).view(torch.bfloat16).to(self.device)
                mask[i, :length] = 1
            decoder = self.tokenizer([decoder_text] * len(aliases), padding=True,
                                     pad_to_multiple_of=8, add_special_tokens=False,
                                     return_tensors='pt').to(self.device)
            with torch.inference_mode():
                # Every row has the same query prompt. Project only its final
                # real token into the large vocabulary, avoiding unused logits.
                final_position = decoder['attention_mask'].sum(dim=1)[:1] - 1
                output = self.model(
                    encoder_outputs=BaseModelOutput(last_hidden_state=hidden), attention_mask=mask,
                    decoder_input_ids=decoder['input_ids'], decoder_attention_mask=decoder['attention_mask'],
                    logits_to_keep=final_position, use_cache=False, return_dict=True)
                logits = self.utils.extract_yes_no_logits(
                    output.logits, torch.ones_like(decoder['attention_mask'][:, :1]),
                    self.yes_token_id, self.no_token_id)
                scores.extend(torch.softmax(logits, dim=-1)[:, 0].cpu().tolist())
        self.last_query_stats = dict(original_tokens=len(query_tokens),
                                     truncated=len(query_tokens) > self.config['query_max_length'], instruction=instruction)
        return scores

    def release_index(self) -> None:
        self.states = None
        self.document_offsets.clear()
        torch.cuda.empty_cache()
