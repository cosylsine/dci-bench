"""CPU checks of the actual cache/scoring code using tiny random models.

Local tokenizers/helpers are used; pretrained weight files are never loaded.
The normal data-only test environment can skip these optional model checks.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers', minversion='5.3.0')

from dci_bench.baseline_models import KaLMReranker, QwenEmbedding

QWEN = Path('/mnt/afs/share/embedding_models/Qwen3-Embedding-8B')
KALM = Path('/mnt/afs2/202611/embedding_models/lychee_reranker/hf/KaLM-Reranker-V1-Large-R2')


def test_qwen_cached_cosine_matches_direct_encoding_with_left_padding(tmp_path):
    if not (QWEN / 'tokenizer.json').exists():
        pytest.skip('Local Qwen tokenizer is unavailable')
    torch.set_num_threads(2)
    tokenizer = transformers.AutoTokenizer.from_pretrained(QWEN, local_files_only=True, padding_side='left')
    config = transformers.Qwen3Config(
        vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, max_position_embeddings=128)
    config._attn_implementation = 'sdpa'
    torch.manual_seed(42)
    model = transformers.Qwen3Model(config).eval()
    settings = dict(path=str(QWEN), max_length=32, batch_size=2,
                    instruction_override=None, default_instruction='Retrieve relevant documents.')
    backend = QwenEmbedding(settings, device='cpu')
    backend.model, backend.tokenizer = model, tokenizer
    documents = [('d3', 'A short document.'), ('d1', 'A much longer document ' * 30),
                 ('d2', 'A document about search engines.')]
    stats = backend.index_documents(iter(documents), tmp_path, len(documents))
    assert stats['truncated_documents'] == 1
    query = 'search engines'
    instruction = 'Find relevant text.'
    actual = backend.score(query, ['d1', 'd2', 'd3'], instruction)
    texts = [f'Instruct: {instruction}\nQuery:{query}', *[text for _, text in documents]]
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=32, return_tensors='pt')
    with torch.inference_mode():
        hidden = model(**tokens, use_cache=False).last_hidden_state
        vectors = torch.nn.functional.normalize(hidden[:, -1].float(), p=2, dim=1)
    expected = (vectors[[2, 3, 1]] @ vectors[0]).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    assert backend.last_query_stats['instruction'] == instruction
    backend.release_index()
    assert backend.vectors is None


def test_kalm_bf16_cache_matches_direct_decoder_for_variable_length_docs(tmp_path):
    if not (KALM / 'kalm_reranker_utils.py').exists():
        pytest.skip('Local KaLM tokenizer/helpers are unavailable')
    torch.set_num_threads(2)
    tokenizer = transformers.AutoTokenizer.from_pretrained(KALM, local_files_only=True)
    tokenizer.padding_side = 'right'
    spec = importlib.util.spec_from_file_location('test_kalm_weight_utils', KALM / 'kalm_reranker_utils.py')
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    text = dict(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                head_dim=8, layer_types=['full_attention'], max_position_embeddings=256,
                sliding_window=32, query_pre_attn_scalar=8, pad_token_id=0, eos_token_id=1, bos_token_id=2)
    vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                  num_attention_heads=2, image_size=8, patch_size=4)
    config = transformers.T5Gemma2Config(
        encoder=dict(text_config=text, vision_config=vision, mm_tokens_per_image=4), decoder=text)
    config._attn_implementation = 'sdpa'
    torch.manual_seed(42)
    model = transformers.T5Gemma2ForConditionalGeneration(config).eval()
    utils.cast_floating_parameters(model, torch.bfloat16)
    settings = dict(path=str(KALM), batch_size=2, max_length=32, chunk_size=4,
                    score_batch_size=2, query_max_length=8, instruction_override=None,
                    default_instruction=utils.DEFAULT_INSTRUCTION)
    backend = KaLMReranker(settings, device='cpu')
    backend.model, backend.tokenizer, backend.utils = model, tokenizer, utils
    backend.yes_token_id = utils.answer_token_id(tokenizer, 'yes')
    backend.no_token_id = utils.answer_token_id(tokenizer, 'no')
    documents = [('d1', 'Short.'), ('d2', 'A longer document about semantic search. ' * 20),
                 ('d3', 'Search engines index useful documents.')]
    stats = backend.index_documents(iter(documents), tmp_path, len(documents))
    assert stats['truncated_documents'] == 1
    query = 'Find the documents that describe search engines and how indexing works.'
    instruction = 'Retrieve relevant documents.'
    actual = backend.score(query, [doc for doc, _ in documents], instruction)
    encoder = tokenizer([f'<Document>: {text}' for _, text in documents], padding=True,
                        truncation=True, max_length=32, add_special_tokens=False, return_tensors='pt')
    decoder_text = utils.build_decoder_text(tokenizer, query, instruction, utils.DEFAULT_SYSTEM_INSTRUCTION, 8)
    decoder = tokenizer([decoder_text] * len(documents), padding=True, pad_to_multiple_of=8,
                        add_special_tokens=False, return_tensors='pt')
    with torch.inference_mode():
        direct = utils.forward_reranker_model(
            model, input_ids=encoder['input_ids'], attention_mask=encoder['attention_mask'],
            decoder_input_ids=decoder['input_ids'], decoder_attention_mask=decoder['attention_mask'],
            encoder_chunk_size=4)
        logits = utils.extract_yes_no_logits(direct.logits, decoder['attention_mask'],
                                             backend.yes_token_id, backend.no_token_id)
        expected = torch.softmax(logits, dim=-1)[:, 0].cpu().numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-3)
    assert backend.last_query_stats['truncated']
    assert backend.last_query_stats['instruction'] == instruction
    backend.release_index()
    assert backend.states is None
