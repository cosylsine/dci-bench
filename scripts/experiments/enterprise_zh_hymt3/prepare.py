#!/usr/bin/env python3
"""Freeze translation jobs from the existing enterprise_en candidate pools (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

DEFAULT_SUITE = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261130_enc_v1')
DEFAULT_MODEL = Path('/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Hy-MT3-30B-A3B')
DEFAULT_OUTPUT = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/enterprise_zh_hymt3_20261202')
PROMPT = '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n'
SAMPLING = dict(temperature=0.7, top_p=1.0, top_k=-1, repetition_penalty=1.0, max_tokens=4096)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def split_text(text: str, tokenizer, budget: int) -> list[str]:
    """Keep every source character; prefer paragraph/line/sentence boundaries."""
    if len(tokenizer.encode(text, add_special_tokens=False)) <= budget:
        return [text]
    parts = []
    remaining = text
    while remaining:
        if len(tokenizer.encode(remaining, add_special_tokens=False)) <= budget:
            parts.append(remaining)
            break
        # Find a character prefix within the token budget, then move back to a boundary.
        low, high = 1, len(remaining)
        while low < high:
            middle = (low + high + 1) // 2
            if len(tokenizer.encode(remaining[:middle], add_special_tokens=False)) <= budget:
                low = middle
            else:
                high = middle - 1
        end = low
        for pattern in (r'\n\s*\n', r'\n', r'(?<=[.!?])\s+', r'\s+'):
            boundaries = [m.end() for m in re.finditer(pattern, remaining[:end]) if m.end() >= end // 2]
            if boundaries:
                end = boundaries[-1]
                break
        parts.append(remaining[:end])
        remaining = remaining[end:]
    if ''.join(parts) != text or any(len(tokenizer.encode(p, add_special_tokens=False)) > budget for p in parts):
        raise ValueError('Chunk coverage/token budget validation failed')
    return parts


def prepare(args) -> None:
    from transformers import AutoTokenizer

    destination = args.output / 'prepared'
    if destination.exists():
        raise SystemExit(f'Already prepared: {destination}. Use the existing jobs, or choose a new --output.')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    source_hashes = {}

    def read(path):
        data = path.read_bytes()
        source_hashes[str(path)] = digest(data)
        return json.loads(data)

    benchmark = read(args.suite / 'benchmark-manifest.json')
    task = benchmark['tasks']['enterprise_en']
    if task['status'] != 'ready':
        raise ValueError('enterprise_en is not ready')
    full = args.suite / task['pools']['full']['suite']
    lite = args.suite / task['pools']['lite']['suite']
    full_metadata = full / 'metadata/enterprise_en'
    lite_metadata = lite / 'metadata/enterprise_en'
    queries_file = full_metadata / 'queries.jsonl'
    queries_bytes = queries_file.read_bytes()
    source_hashes[str(queries_file)] = digest(queries_bytes)
    queries = [json.loads(line) for line in queries_bytes.decode('utf-8').splitlines()]
    query_map = {q['_id']: q for q in queries}
    selected = set(task['splits']['dev']) | set(task['splits']['test'])
    if set(query_map) != selected or set(task['splits']['dev']) & set(task['splits']['test']):
        raise ValueError('Query/split mismatch')
    if not set(task['splits']['smoke']) <= set(task['splits']['dev']):
        raise ValueError('Smoke must be a subset of dev')
    qrels = read(full_metadata / 'qrels.json')
    original_qrels = read(full_metadata / 'original_qrels.json')
    if qrels != read(lite_metadata / 'qrels.json'):
        raise ValueError('Full/Lite qrels differ')
    pools = {}
    for tier, metadata, capacity in [('full', full_metadata, 1000), ('lite', lite_metadata, 200)]:
        source_pools = read(metadata / 'candidate_pools.json')['pools']
        pools[tier] = {qid: row['candidate_doc_ids'] for qid, row in source_pools.items()}
        if set(pools[tier]) != selected:
            raise ValueError(f'{tier} query mismatch')
        for qid, candidates in pools[tier].items():
            if len(candidates) != capacity or len(set(candidates)) != capacity:
                raise ValueError(f'{tier}/{qid} capacity mismatch')
            if not set(qrels[qid]) <= set(candidates):
                raise ValueError(f'{tier}/{qid} missing qrels')
    for qid in selected:
        if not set(pools['lite'][qid]) < set(pools['full'][qid]):
            raise ValueError(f'{qid}: Lite is not nested in Full')
    doc_ids = sorted(set().union(*map(set, pools['full'].values())))
    doc_files = read(full_metadata / 'doc_id_files.json')
    source_doc_ids = read(full_metadata / 'source_doc_ids.json')
    inventory = read(full_metadata / 'file_inventory.json')
    corpus = Path(read(full / 'shared_corpus.json')['corpus'])
    source_manifest = read(full_metadata / 'manifest.json')
    items, jobs = [], []
    source_tokens = []
    for kind, identifiers in [('query', sorted(selected)), ('document', doc_ids)]:
        for identifier in identifiers:
            if kind == 'query':
                source_text = query_map[identifier]['text']
            else:
                path = corpus / doc_files[identifier]
                content = path.read_bytes()
                expected = inventory[f'workspaces/enterprise_en/corpus/{doc_files[identifier]}']['sha256']
                if digest(content) != expected:
                    raise ValueError(f'Source content changed: {path}')
                source_hashes[str(path)] = digest(content)
                source_text = content.decode('utf-8')
            if not source_text.strip():
                raise ValueError(f'Empty source: {kind}/{identifier}')
            token_count = len(tokenizer.encode(source_text, add_special_tokens=False))
            source_tokens.append(token_count)
            chunks = split_text(source_text, tokenizer, args.chunk_tokens)
            item = dict(kind=kind, id=identifier, source_sha256=digest(source_text.encode()),
                        source_tokens=token_count, job_ids=[])
            if kind == 'document':
                item.update(original_id=source_doc_ids[identifier], filename=doc_files[identifier])
            else:
                item.update(parallel_group_id=task['query_groups'][identifier],
                            splits=[s for s, ids in task['splits'].items() if identifier in ids])
            for index, chunk in enumerate(chunks):
                job_id = digest(f'{kind}/{identifier}/{index}'.encode())
                messages = [{'role': 'user', 'content': PROMPT + chunk}]
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompt_tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
                if prompt_tokens + SAMPLING['max_tokens'] > 8192:
                    raise ValueError(f'Context overflow: {kind}/{identifier}/{index}')
                jobs.append(dict(job_id=job_id, kind=kind, item_id=identifier, part=index,
                                 source_text=chunk, source_sha256=digest(chunk.encode()),
                                 prompt_tokens=prompt_tokens, seed=42 + int(job_id[:7], 16)))
                item['job_ids'].append(job_id)
            items.append(item)
    args.output.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.prepared-', dir=args.output))
    jobs_bytes = ''.join(json.dumps(j, ensure_ascii=False) + '\n' for j in jobs).encode()
    (staging / 'jobs.jsonl').write_bytes(jobs_bytes)
    write_json(staging / 'items.json', items)
    write_json(staging / 'metadata.json', dict(
        source_task='enterprise_en', target_task='enterprise_zh', provenance='translated',
        source_id='wixqa_expertwritten', dataset=source_manifest['dataset'],
        dataset_revision=source_manifest['resolved_revision'], splits=task['splits'],
        query_groups=task['query_groups'], qrels=qrels, original_qrels=original_qrels,
        candidate_pools=pools, source_doc_ids={key: source_doc_ids[key] for key in doc_ids},
        qrels_status='inherited_from_english_pending_translation_review',
        pool_policy='frozen_english_candidates_no_chinese_reranking', ready_for_formal=False))
    write_json(staging / 'source_hashes.json', source_hashes)
    model_files = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                   'model.safetensors.index.json', 'modelscope_download_receipt.json']
    model_hashes = {name: digest((args.model / name).read_bytes()) for name in model_files}
    receipt = json.loads((args.model / 'modelscope_download_receipt.json').read_text())
    missing = [r['path'] for r in receipt['files'] if not (args.model / r['path']).is_file()
               or (args.model / r['path']).stat().st_size != r['bytes']]
    if missing:
        raise ValueError(f'Missing/size-mismatched model files: {missing}')
    manifest = dict(schema_version='enterprise-hymt3-translation-v1', source_suite=str(args.suite),
                    model_path=str(args.model), model_id='tencent/Hy-MT3-30B-A3B',
                    model_revision=receipt['revision'], model_hashes=model_hashes,
                    weight_verification='existing_download_receipt_plus_current_file_sizes; weights_not_rehashed',
                    prompt_prefix=PROMPT, sampling=SAMPLING, context_length=8192,
                    chunk_tokens=args.chunk_tokens, chunk_policy='lossless_source_partition_no_overlap',
                    seed_policy='42 + first_7_hex_digits_of_job_sha256',
                    official_model_card='https://huggingface.co/tencent/Hy-MT3-30B-A3B',
                    official_prompt='Default Translation, Chinese prompt, target_lang=中文',
                    documents=len(doc_ids), queries=len(queries), jobs=len(jobs),
                    split_documents=sum(x['kind'] == 'document' and len(x['job_ids']) > 1 for x in items),
                    source_tokens=sum(source_tokens), max_source_tokens=max(source_tokens),
                    max_prompt_tokens=max(j['prompt_tokens'] for j in jobs),
                    prepared_files={p.name: digest(p.read_bytes()) for p in staging.iterdir()},
                    prepare_script_sha256=digest(Path(__file__).read_bytes()), ready_for_formal=False)
    write_json(staging / 'manifest.json', manifest)
    staging.rename(destination)
    print(json.dumps({k: manifest[k] for k in ('documents','queries','jobs','source_tokens',
                                              'max_source_tokens','split_documents','max_prompt_tokens')}, indent=2))
    print(f'Prepared: {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--chunk-tokens', type=int, default=1536)
    args = parser.parse_args()
    if not 128 <= args.chunk_tokens <= 3500:
        parser.error('--chunk-tokens must be between 128 and 3500')
    prepare(args)
