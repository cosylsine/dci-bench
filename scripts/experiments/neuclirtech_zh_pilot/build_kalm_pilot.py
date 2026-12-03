"""Build the isolated translated NeuCLIRTech pilot with cached KaLM dense retrieval."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import importlib.metadata
import json
import argparse
import os
import uuid
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from dci_bench.data.benchmark_v2 import (
    TASK_IDS, _manifest_sha256, _prepare_query_eligibility, audit_benchmark_v2,
    prepare_benchmark_v2, sample_global_query_splits, sha256_file, stable_json_sha256,
)
from dci_bench.data.document_ids import build_document_id_map
from dci_bench.data.document_pools import (
    build_source_identity, select_candidate_ids, verify_document_pool_suite,
)
from dci_bench.data.pipeline.retrieval import EmbeddingConfig, SentenceTransformerEncoder, dense_search
from dci_bench.data.workspace_builder import render_doc_markdown

RAW = Path('/mnt/afs2/202611/embedding_models/dci-bench/raw_data/neuclirtech_zh_20261119')
SUITE = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/neuclirtech_zh_pilot_20261201')
RESULTS = ROOT / 'results/neuclirtech_zh_pilot_20261201'
SCRIPTS = Path(__file__).resolve().parent
TASK = 'scientific_zh'
SOURCE_ID = 'neuclirtech_zho_translated_allpositives_kalm_pilot'
SOURCE_FAMILY = 'neuclir/tech'


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text() != serialized:
            raise ValueError(f'Refusing to replace changed artifact: {path}')
        return
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temporary.open('x', encoding='utf-8') as handle:
        handle.write(serialized)
    os.replace(temporary, path)


def distribution(values: list[int]) -> dict:
    return dict(count=len(values), min=min(values), p25=float(np.percentile(values, 25)),
                median=float(np.median(values)), mean=float(np.mean(values)),
                p75=float(np.percentile(values, 75)), max=max(values),
                le10=sum(v <= 10 for v in values), gt10=sum(v > 10 for v in values),
                zero=sum(v == 0 for v in values), gt200=sum(v > 200 for v in values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Encode with the GPU already checked by launch_kalm_pool.sh')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--cache-shard-size', type=int, default=4096)
    parser.add_argument('--max-length', type=int, default=512)
    args = parser.parse_args()
    if min(args.batch_size, args.cache_shard_size, args.max_length) < 1:
        parser.error('batch size, shard size, and maximum length must be positive')
    started = time.perf_counter()
    embedding_config = EmbeddingConfig.from_local_model(
        device='cuda', batch_size=args.batch_size, max_length=args.max_length)
    if not args.execute:
        print(json.dumps(dict(status='plan_only_no_model_calls', suite=str(SUITE),
                              embedding_config=embedding_config.to_dict(),
                              cache_shard_size=args.cache_shard_size,
                              corpus_documents=395927, dev=10, test=50, smoke=1,
                              seed=42, positive_policy='all score > 0; no truncation',
                              preserved_bm25_partial=str(SUITE / 'source_inputs/full')),
                         ensure_ascii=False, indent=2))
        return
    if (SUITE / 'benchmark-manifest.json').exists():
        existing = json.loads((SUITE / 'benchmark-manifest.json').read_text())
        if existing['tasks'][TASK]['source_id'] != SOURCE_ID:
            raise ValueError('An unrelated frozen suite already exists')
    raw_manifest = json.loads((RAW / 'source_manifest.json').read_text())
    source_receipts = []
    for item in raw_manifest['files']:
        path = RAW / item['path']
        digest = sha256_file(path)
        if digest != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ValueError(f'Pinned raw data hash mismatch: {path}')
        source_receipts.append(dict(path=str(path), bytes=path.stat().st_size, sha256=digest))
    rows = []
    for line in (RAW / 'tech/data/zho.tsv').read_text().splitlines():
        qid, text = line.split('\t', 1)
        rows.append(dict(_id=qid, text=text, original_query_id=qid, translation_group=f'neuclir-tech-{qid}'))
    raw_qrels = {row['_id']: {} for row in rows}
    gains = Counter()
    for line in (RAW / 'tech/data/qrels.gains.txt').read_text().splitlines():
        qid, _, doc_id, grade = line.split()
        gain = int(grade)
        if doc_id in raw_qrels[qid]:
            raise ValueError(f'Duplicate raw judgment: {qid}/{doc_id}')
        raw_qrels[qid][doc_id] = gain
        gains[gain] += 1
    positives = {qid: {doc: gain for doc, gain in gold.items() if gain > 0}
                 for qid, gold in raw_qrels.items()}
    eligible, exclusions, overflow = _prepare_query_eligibility(rows, positives, max_positive_count=200)
    if len(eligible) < 60:
        raise ValueError('Fewer than 60 eligible queries')
    splits = sample_global_query_splits(
        {TASK: eligible}, source_context_by_task={TASK: dict(source_id=SOURCE_ID, source_family=SOURCE_FAMILY)}, seed=42,
    )[TASK]
    selected = sorted(set(splits['dev']) | set(splits['test']))
    queries = {row['_id']: row['text'] for row in eligible if row['_id'] in selected}
    documents = {}
    with gzip.open(RAW / 'csl/data/csl.jsonl.gz', 'rt', encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            doc_id = str(row['doc_id'])
            if doc_id in documents or not row['title'].strip() or not row['abstract'].strip():
                raise ValueError(f'Duplicate or empty corpus document: {doc_id}')
            documents[doc_id] = render_doc_markdown(row['title'], row['abstract'])
    missing = {doc for gold in positives.values() for doc in gold} - documents.keys()
    if missing:
        raise ValueError(f'Positive documents missing corpus text: {sorted(missing)[:10]}')
    mapping = build_document_id_map(documents)
    reverse = {alias: doc for doc, alias in mapping.items()}
    doc_ids = list(mapping)
    texts = [documents[doc] for doc in doc_ids]
    print(f'[source] documents={len(doc_ids)}, queries={len(rows)}, eligible={len(eligible)}, selected={len(selected)}', flush=True)
    SUITE.mkdir(parents=True, exist_ok=True)
    full = SUITE / 'source_inputs/kalm-full'
    lite = SUITE / 'source_inputs/kalm-lite'
    metadata = full / 'metadata' / TASK
    corpus = full / 'workspaces' / TASK / 'corpus'
    corpus.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformerEncoder(embedding_config)
    weights, tokenizer, model_config = encoder._identities()
    retrieval_identity = dict(
        model_weights_sha256=weights, tokenizer_sha256=tokenizer, model_config_sha256=model_config,
        versions={name: importlib.metadata.version(name) for name in
                  ('torch', 'transformers', 'sentence-transformers', 'tokenizers', 'numpy')},
        embedding_config=embedding_config.to_dict(), cache_shard_size=args.cache_shard_size,
        raw_manifest_sha256=sha256_file(RAW / 'source_manifest.json'),
        queries_sha256=stable_json_sha256(queries), document_ids_sha256=stable_json_sha256(doc_ids),
        code_sha256={str(path.relative_to(ROOT)): sha256_file(path) for path in
                     (Path(__file__), ROOT / 'dci_bench/data/pipeline/retrieval.py',
                      ROOT / 'dci_bench/data/benchmark_v2.py', ROOT / 'dci_bench/data/document_pools.py',
                      ROOT / 'dci_bench/data/document_ids.py', ROOT / 'dci_bench/data/workspace_builder.py')})
    write_json(metadata / 'retrieval_identity.json', retrieval_identity)
    ranking_path = metadata / 'kalm_full_corpus_rankings.json'
    if ranking_path.exists():
        saved = json.loads(ranking_path.read_text())
        if saved['identity'] != retrieval_identity or saved['rankings_sha256'] != stable_json_sha256(saved['queries']):
            raise ValueError('Saved KaLM ranking identity/hash mismatch')
        dense_rankings = saved['queries']
    else:
        print('[encode] KaLM documents; completed 4096-document shards survive interruption', flush=True)
        document_vectors = encoder.encode_with_cache(
            texts, kind='document', cache_dir=SUITE / 'kalm_embedding_cache',
            cache_shard_size=args.cache_shard_size)
        document_audit = dict(encoder.last_metadata)
        print('[encode] documents complete; encoding selected queries', flush=True)
        query_vectors = encoder.encode_with_cache(
            list(queries.values()), kind='query', cache_dir=SUITE / 'kalm_embedding_cache',
            cache_shard_size=args.cache_shard_size)
        query_audit = dict(encoder.last_metadata)
        dense_rankings = dense_search(
            query_vectors, document_vectors, doc_ids, query_ids=list(queries), top_k=1000,
            qrels={qid: positives[qid] for qid in queries}, chunk_size=4096, normalize=False,
            search_device='cpu')
        write_json(ranking_path, dict(identity=retrieval_identity, queries=dense_rankings,
                                      rankings_sha256=stable_json_sha256(dense_rankings),
                                      document_encoding=document_audit, query_encoding=query_audit,
                                      algorithm='KaLM normalized dot product; full CSL corpus; top1000 plus all positive scores'))
        del document_vectors, query_vectors
    del encoder
    records = {}
    union = set()
    for qid, ranking_row in dense_rankings.items():
        ranking = ranking_row['ranked_doc_ids']
        score_map = ranking_row['scores']
        chosen, audit = select_candidate_ids(doc_ids, ranking, positives[qid], scores=score_map,
                                            capacity=1000, seed=42, task=TASK, query_id=qid)
        union.update(chosen)
        records[qid] = dict(query_id=qid, candidate_doc_ids=[mapping[doc] for doc in chosen],
                            candidate_original_doc_ids=chosen, candidate_scores=[score_map[doc] for doc in chosen],
                            ordering='scored', num_docs=1000, audit=audit)
        print(f'[retrieved] {qid}: positives={len(positives[qid])}, injected={audit["injection_count"]}', flush=True)
    inventory = {}
    for index, doc in enumerate(sorted(union), 1):
        alias = mapping[doc]
        body = documents[doc].encode('utf-8')
        destination = corpus / f'{alias}.md'
        if destination.exists():
            if destination.read_bytes() != body:
                raise ValueError(f'Existing corpus body differs: {destination}')
        else:
            temporary = destination.with_name(destination.name + '.tmp-' + uuid.uuid4().hex)
            temporary.write_bytes(body)
            os.replace(temporary, destination)
        inventory[f'workspaces/{TASK}/corpus/{alias}.md'] = dict(
            alias=alias, original_id=doc, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        if index % 10000 == 0:
            print(f'[materialized] {index}/{len(union)}', flush=True)
    identity = build_source_identity(task=TASK, corpus_ids=doc_ids, query_ids=[r['_id'] for r in eligible],
                                    source_doc_ids=reverse, qrels=positives, query_records=eligible,
                                    corpus_file_hashes={row['alias']: row['sha256'] for row in inventory.values()})
    eligible_ids = {row['_id'] for row in eligible}
    original_qrels = {qid: gold for qid, gold in positives.items() if qid in eligible_ids}
    canonical = {qid: {mapping[doc]: gain for doc, gain in gold.items()} for qid, gold in original_qrels.items()}
    manifest = dict(task=TASK, dataset='neuclir/tech with neuclir/csl', provenance='translated',
                    revision=raw_manifest['revisions']['tech'], resolved_revision=raw_manifest['revisions']['tech'],
                    task_instruction='根据中文科学检索问题，检索能够回答该问题的相关学术文献。',
                    document_id_policy='short-document-id-v1',
                    source_manifest_sha256=sha256_file(RAW / 'source_manifest.json'),
                    source_inventory_sha256=stable_json_sha256(inventory),
                    negative_source='KaLM-embedding-multilingual-mini-instruct-v2_5 complete CSL corpus', capacity=1000)
    for name, value in {'manifest': manifest, 'qrels': canonical, 'original_qrels': original_qrels,
                        'raw_all_grade_qrels': raw_qrels, 'source_doc_ids': reverse,
                        'doc_id_files': {alias: f'{alias}.md' for alias in reverse},
                        'file_inventory': inventory, 'source_identity': identity,
                        'candidate_pools': dict(pools=records, retriever='KaLM-embedding-multilingual-mini-instruct-v2_5', materialized_query_ids=selected)}.items():
        write_json(metadata / f'{name}.json', value)
    query_text = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in eligible)
    query_path = metadata / 'queries.jsonl'
    if query_path.exists():
        if query_path.read_text() != query_text:
            raise ValueError('Existing query artifact differs')
    else:
        temporary = query_path.with_name(query_path.name + '.tmp-' + uuid.uuid4().hex)
        temporary.write_text(query_text)
        os.replace(temporary, query_path)
    write_json(lite / 'metadata' / TASK / 'manifest.json', {**manifest, 'capacity': 200})
    write_json(lite / 'metadata' / TASK / 'source_identity.json', identity)
    config = json.loads((ROOT / 'configs/benchmark_v2.json').read_text())
    config.pop('query_eligibility', None)
    config['provenance'] = 'translated'
    config['pilot'] = dict(source='neuclir/tech zho.tsv', query_rule='verbatim published combined title + description; no narrative',
                           positives='all score > 0, original graded gains, whole-query exclusion only if >200',
                           negative_source='KaLM-embedding-multilingual-mini-instruct-v2_5 full CSL corpus', formal_replacement=False)
    for task in TASK_IDS:
        config['sources'][task] = dict(status='blocked', blocked_reason='out_of_scope_isolated_pilot',
                                      candidates=[dict(source_id=f'pilot_blocked_{task}', provenance='missing')])
    config['sources'][TASK] = dict(status='eligible', candidates=[dict(
        source_id=SOURCE_ID, source_family=SOURCE_FAMILY, provenance='translated',
        evidence=str(RAW / 'tech/README.md') + ' and pinned zho.tsv; see pilot data audit')])
    catalog = dict(sources=[dict(source=SOURCE_ID, task=TASK, documents=len(doc_ids), queries=len(eligible),
                                 pools=[dict(capacity=1000, path=str(full)), dict(capacity=200, path=str(lite))])])
    write_json(SCRIPTS / 'config_kalm.json', config)
    write_json(SCRIPTS / 'catalog_kalm.json', catalog)
    frozen = SUITE / 'frozen_kalm'
    if (SUITE / 'manifest.json').exists():
        result = json.loads((SUITE / 'manifest.json').read_text())
    elif frozen.exists():
        result = json.loads((frozen / 'manifest.json').read_text())
    else:
        result = prepare_benchmark_v2(output_dir=frozen, config_path=SCRIPTS / 'config_kalm.json',
                                      catalog_path=SCRIPTS / 'catalog_kalm.json', seed=42)
    if result['tasks'][TASK]['status'] != 'ready':
        raise ValueError(result['tasks'][TASK])
    if result['tasks'][TASK]['query_ids'] != splits:
        raise ValueError('Preview and frozen sampling differ')
    result['provenance'] = 'translated'
    result['pilot'] = config['pilot']
    result['tasks'][TASK]['provenance'] = 'translated'
    result['overall_sha256'] = _manifest_sha256(result)
    # The new, unpublished manifests receive provenance before the final audit.
    for name in ('manifest.json', 'benchmark-manifest.json'):
        destination = SUITE / name if (SUITE / name).exists() else frozen / name
        if destination.exists() and json.loads(destination.read_text()) == result:
            continue
        if destination.parent == SUITE:
            raise ValueError(f'Published manifest differs: {destination}')
        temporary = destination.with_name(destination.name + '.tmp-' + uuid.uuid4().hex)
        temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
        os.replace(temporary, destination)
    for name in ('tasks', 'config.json', 'assessment.json', 'manifest.json', 'benchmark-manifest.json'):
        path, destination = frozen / name, SUITE / name
        if path.exists():
            if destination.exists():
                raise FileExistsError(destination)
            path.rename(destination)
        elif not destination.exists():
            raise FileNotFoundError(path)
    if frozen.exists() and not any(frozen.iterdir()):
        frozen.rmdir()
    audit = audit_benchmark_v2(SUITE, task_ids=[TASK])
    verification = {}
    for tier in ('lite', 'full'):
        pool = SUITE / 'tasks' / TASK / tier
        verification[tier] = verify_document_pool_suite(pool, task=TASK, verify_content_hashes=True)
        gold = json.loads((pool / 'metadata' / TASK / 'original_qrels.json').read_text())
        assert gold == {qid: positives[qid] for qid in selected}
    write_json(RESULTS / 'suite_audit.json', audit)
    write_json(RESULTS / 'content_verification.json', verification)
    profile = dict(raw_query_count=len(rows), eligible_query_count=len(eligible), corpus_count=len(doc_ids),
                   materialized_documents=len(union), graded_judgment_counts=dict(gains), raw_judgment_count=sum(gains.values()),
                   positive_distribution=distribution([len(gold) for gold in positives.values()]),
                   eligible_distribution=distribution([len(positives[row['_id']]) for row in eligible]),
                   splits=splits, split_distributions={split: distribution([len(positives[qid]) for qid in ids])
                                                      for split, ids in splits.items()},
                   positive_counts={qid: len(gold) for qid, gold in positives.items()}, exclusions=exclusions,
                   overflow_exclusions=overflow, positive_coverage=dict(lite=1.0, full=1.0),
                   query_examples=rows[:3], query_rule=config['pilot']['query_rule'],
                   provenance='translated', source_revisions=raw_manifest['revisions'], raw_file_hashes=source_receipts,
                   negative_source=config['pilot']['negative_source'],
                   retrieval_identity=retrieval_identity,
                   build_command=[sys.executable, *sys.argv], builder_sha256=sha256_file(Path(__file__)))
    write_json(RESULTS / 'data_audit_kalm.json', profile)
    print(json.dumps(dict(suite=str(SUITE), audit=audit, profile=profile), ensure_ascii=False, indent=2), flush=True)
    print(f'Completed and verified in {time.perf_counter() - started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
