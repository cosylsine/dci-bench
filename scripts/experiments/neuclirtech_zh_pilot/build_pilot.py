"""Build the isolated translated NeuCLIRTech pilot, using CPU BM25 negatives."""
from __future__ import annotations

from array import array
from collections import Counter
import gzip
import hashlib
import json
import math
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
from dci_bench.data.pipeline.retrieval import BM25Index, unicode_tokens
from dci_bench.data.workspace_builder import render_doc_markdown

RAW = Path('/mnt/afs2/202611/embedding_models/dci-bench/raw_data/neuclirtech_zh_20261119')
SUITE = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/neuclirtech_zh_pilot_20261201')
RESULTS = ROOT / 'results/neuclirtech_zh_pilot_20261201'
SCRIPTS = Path(__file__).resolve().parent
TASK = 'scientific_zh'
SOURCE_ID = 'neuclirtech_zho_translated_allpositives_bm25_pilot'
SOURCE_FAMILY = 'neuclir/tech'


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def distribution(values: list[int]) -> dict:
    return dict(count=len(values), min=min(values), p25=float(np.percentile(values, 25)),
                median=float(np.median(values)), mean=float(np.mean(values)),
                p75=float(np.percentile(values, 75)), max=max(values),
                le10=sum(v <= 10 for v in values), gt10=sum(v > 10 for v in values),
                zero=sum(v == 0 for v in values), gt200=sum(v > 200 for v in values))


def lexical_scores(texts: list[str], queries: dict[str, str]):
    """Exact repository BM25 formula, vectorized over query-token postings.

    Corpus statistics include every document and every token. Only postings for
    requested query tokens are retained; this avoids constructing 60 full indexes.
    """
    query_tokens = {qid: list(dict.fromkeys(unicode_tokens(text))) for qid, text in queries.items()}
    vocabulary = {token for tokens in query_tokens.values() for token in tokens}
    postings = {token: (array('I'), array('I')) for token in vocabulary}
    lengths = np.empty(len(texts), dtype=np.float64)
    for index, text in enumerate(texts):
        tokens = unicode_tokens(text)
        lengths[index] = len(tokens)
        frequencies = Counter(tokens)
        for token in frequencies.keys() & vocabulary:
            postings[token][0].append(index)
            postings[token][1].append(frequencies[token])
        if (index + 1) % 20000 == 0:
            print(f'[tokenized] {index + 1}/{len(texts)}', flush=True)
    normalizer = 1.2 * (1 - 0.75 + 0.75 * lengths / lengths.mean())
    weights = {}
    for token, (positions, frequencies) in postings.items():
        indices = np.asarray(positions, dtype=np.int64)
        tf = np.asarray(frequencies, dtype=np.float64)
        idf = math.log(1.0 + (len(texts) - len(indices) + 0.5) / (len(indices) + 0.5))
        weights[token] = (indices, idf * (tf * 2.2 / (tf + normalizer[indices])))
    for qid, tokens in query_tokens.items():
        scores = np.zeros(len(texts), dtype=np.float64)
        for token in tokens:
            indices, values = weights[token]
            scores[indices] += values
        yield qid, scores


def main() -> None:
    started = time.perf_counter()
    if SUITE.exists():
        raise FileExistsError(f'Refusing to overwrite {SUITE}')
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
    positions = {doc: index for index, doc in enumerate(doc_ids)}
    print(f'[source] documents={len(doc_ids)}, queries={len(rows)}, eligible={len(eligible)}, selected={len(selected)}', flush=True)
    # A bounded numerical equivalence check covers the optimized full-corpus retriever.
    small_queries = dict(list(queries.items())[:5])
    reference = BM25Index(dict(zip(doc_ids[:257], texts[:257])))
    max_error = 0.0
    for qid, scores in lexical_scores(texts[:257], small_queries):
        expected = np.array([reference.score(small_queries[qid], i) for i in range(257)])
        max_error = max(max_error, float(np.max(np.abs(scores - expected))))
        np.testing.assert_allclose(scores, expected, rtol=1e-13, atol=1e-13)
    SUITE.mkdir()
    full = SUITE / 'source_inputs/full'
    lite = SUITE / 'source_inputs/lite'
    metadata = full / 'metadata' / TASK
    corpus = full / 'workspaces' / TASK / 'corpus'
    corpus.mkdir(parents=True)
    records, retrieval = {}, {}
    union = set()
    for qid, scores in lexical_scores(texts, queries):
        # Stable sort preserves canonical original-ID order for exact ties.
        order = np.argsort(-scores, kind='stable')[:1000]
        ranking = [doc_ids[i] for i in order]
        score_map = {doc: float(scores[positions[doc]]) for doc in set(ranking) | positives[qid].keys()}
        chosen, audit = select_candidate_ids(doc_ids, ranking, positives[qid], scores=score_map,
                                            capacity=1000, seed=42, task=TASK, query_id=qid)
        union.update(chosen)
        records[qid] = dict(query_id=qid, candidate_doc_ids=[mapping[doc] for doc in chosen],
                            candidate_original_doc_ids=chosen, candidate_scores=[score_map[doc] for doc in chosen],
                            ordering='scored', num_docs=1000, audit=audit)
        retrieval[qid] = dict(ranked_doc_ids=ranking, scores=score_map)
        print(f'[retrieved] {qid}: positives={len(positives[qid])}, injected={audit["injection_count"]}', flush=True)
    write_json(metadata / 'bm25_full_corpus_rankings.json', dict(
        algorithm='bm25-unicode-char-bigram-v1', k1=1.2, b=0.75, statistics_scope='complete CSL corpus',
        document_text='repository render_doc_markdown(title, abstract)', tie_break='canonical original-ID order',
        scoring_equivalence_max_absolute_error=max_error, corpus_count=len(doc_ids), queries=retrieval))
    inventory = {}
    for index, doc in enumerate(sorted(union), 1):
        alias = mapping[doc]
        body = documents[doc].encode('utf-8')
        with (corpus / f'{alias}.md').open('xb') as handle:
            handle.write(body)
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
                    negative_source='BM25 complete CSL corpus; not KaLM/dense', capacity=1000)
    for name, value in {'manifest': manifest, 'qrels': canonical, 'original_qrels': original_qrels,
                        'raw_all_grade_qrels': raw_qrels, 'source_doc_ids': reverse,
                        'doc_id_files': {alias: f'{alias}.md' for alias in reverse},
                        'file_inventory': inventory, 'source_identity': identity,
                        'candidate_pools': dict(pools=records, retriever='BM25', materialized_query_ids=selected)}.items():
        write_json(metadata / f'{name}.json', value)
    with (metadata / 'queries.jsonl').open('x', encoding='utf-8') as handle:
        for row in eligible:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    write_json(lite / 'metadata' / TASK / 'manifest.json', {**manifest, 'capacity': 200})
    write_json(lite / 'metadata' / TASK / 'source_identity.json', identity)
    config = json.loads((ROOT / 'configs/benchmark_v2.json').read_text())
    config.pop('query_eligibility', None)
    config['provenance'] = 'translated'
    config['pilot'] = dict(source='neuclir/tech zho.tsv', query_rule='verbatim published combined title + description; no narrative',
                           positives='all score > 0, original graded gains, whole-query exclusion only if >200',
                           negative_source='BM25 full CSL corpus, no dense encoding', formal_replacement=False)
    for task in TASK_IDS:
        config['sources'][task] = dict(status='blocked', blocked_reason='out_of_scope_isolated_pilot',
                                      candidates=[dict(source_id=f'pilot_blocked_{task}', provenance='missing')])
    config['sources'][TASK] = dict(status='eligible', candidates=[dict(
        source_id=SOURCE_ID, source_family=SOURCE_FAMILY, provenance='translated',
        evidence=str(RAW / 'tech/README.md') + ' and pinned zho.tsv; see pilot data audit')])
    catalog = dict(sources=[dict(source=SOURCE_ID, task=TASK, documents=len(doc_ids), queries=len(eligible),
                                 pools=[dict(capacity=1000, path=str(full)), dict(capacity=200, path=str(lite))])])
    write_json(SCRIPTS / 'config.json', config)
    write_json(SCRIPTS / 'catalog.json', catalog)
    frozen = SUITE / 'frozen'
    result = prepare_benchmark_v2(output_dir=frozen, config_path=SCRIPTS / 'config.json',
                                  catalog_path=SCRIPTS / 'catalog.json', seed=42)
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
        (frozen / name).write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    for path in frozen.iterdir():
        destination = SUITE / path.name
        if destination.exists():
            raise FileExistsError(destination)
        path.rename(destination)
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
                   retrieval_equivalence_max_absolute_error=max_error,
                   build_command=[sys.executable, *sys.argv], builder_sha256=sha256_file(Path(__file__)),
                   elapsed_seconds=time.perf_counter() - started)
    write_json(RESULTS / 'data_audit.json', profile)
    print(json.dumps(dict(suite=str(SUITE), audit=audit, profile=profile), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
