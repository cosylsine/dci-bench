#!/usr/bin/env python3
"""CPU BM25 baseline on the frozen benchmark dev candidate pools."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import audit_benchmark_v2, sha256_file, stable_json_sha256
from dci_bench.data.document_pools import shared_pool_corpus
from dci_bench.data.pipeline.retrieval import BM25Index
from dci_bench.scoring.retrieval import score_query

DEFAULT_SUITE = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1')
METRICS = ('recall_at_10', 'f1_at_10', 'ndcg_at_10')


def evaluate_pool(job: dict) -> dict:
    """Read only verified candidate bodies; build a separate index per query."""
    started = time.perf_counter()
    pool = Path(job['pool'])
    task = job['task_id']
    metadata = pool / 'metadata' / task
    candidates = json.loads((metadata / 'candidate_pools.json').read_text())['pools']
    queries = {row['_id']: row['text'] for row in
               (json.loads(line) for line in (metadata / 'queries.jsonl').read_text().splitlines())}
    inventory = {row['alias']: row for row in json.loads((metadata / 'file_inventory.json').read_text()).values()}
    files = json.loads((metadata / 'doc_id_files.json').read_text())
    corpus = shared_pool_corpus(pool, task) or pool / 'workspaces' / task / 'corpus'
    texts = {}
    hashes = {}
    results = []
    for qid in job['query_ids']:
        query_started = time.perf_counter()
        # Alias order is independent of the saved dense ranking and gold insertion.
        ids = sorted(candidates[qid]['candidate_doc_ids'])
        if len(ids) != job['capacity'] or len(set(ids)) != len(ids):
            raise ValueError(f'{task}/{qid}: candidate capacity mismatch')
        for doc_id in ids:
            if doc_id in texts:
                continue
            path = corpus / files[doc_id]
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'Non-regular candidate: {path}')
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if len(raw) != inventory[doc_id]['bytes'] or digest != inventory[doc_id]['sha256']:
                raise ValueError(f'Candidate content mismatch: {path}')
            texts[doc_id] = raw.decode('utf-8')
            hashes[doc_id] = digest
        ranking_started = time.perf_counter()
        index = BM25Index({doc_id: texts[doc_id] for doc_id in ids})
        ranking = index.search(queries[qid], top_k=10)
        ranking_seconds = time.perf_counter() - ranking_started
        results.append({
            'task_id': task, 'tier': job['tier'], 'query_id': qid,
            'candidate_count': len(ids), 'candidate_ids_sha256': stable_json_sha256(ids),
            'query_sha256': hashlib.sha256(queries[qid].encode()).hexdigest(),
            'ranked_doc_ids': ranking['ranked_doc_ids'], 'scores': ranking['scores'],
            'index_and_search_seconds': ranking_seconds,
            'elapsed_seconds': time.perf_counter() - query_started,
        })
    # Gold labels are opened only after every ranking in this pool is fixed.
    qrels = json.loads((metadata / 'qrels.json').read_text())
    for row in results:
        gold = qrels[row['query_id']]
        positives = {doc_id for doc_id, score in gold.items() if float(score) > 0}
        if not 1 <= len(positives) <= 10 or not positives.issubset(candidates[row['query_id']]['candidate_doc_ids']):
            raise ValueError(f'{task}: invalid or incomplete gold')
        row['positive_count'] = len(positives)
        row['qrels_sha256'] = stable_json_sha256(gold)
        row['metrics'] = score_query(row['ranked_doc_ids'], gold, k=10)
        if not row['metrics']['valid_output']:
            raise ValueError(f'{task}: invalid BM25 ranking')
    return {
        **job, 'results': results, 'verified_document_count': len(hashes),
        'verified_document_hashes': hashes,
        'elapsed_seconds': time.perf_counter() - started,
    }


def aggregate(rows: list[dict]) -> dict:
    return {'count': len(rows),
            **{metric: sum(row['metrics'][metric] for row in rows) / len(rows) for metric in METRICS}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing paths are refused')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    print('Auditing frozen suite metadata...', flush=True)
    audit = audit_benchmark_v2(args.suite)
    if not audit['ready_for_formal']:
        raise ValueError('All twenty frozen tasks must be ready')
    selection = json.loads((args.suite / 'benchmark-manifest.json').read_text())
    jobs = []
    for task, row in sorted(selection['tasks'].items()):
        for tier, capacity in (('lite', 200), ('full', 1000)):
            pool = args.suite / row['pools'][tier]['suite']
            jobs.append({'task_id': task, 'tier': tier, 'capacity': capacity,
                         'pool': str(pool.resolve()), 'query_ids': row['query_ids']['dev'],
                         'pool_completion_sha256': row['pools'][tier]['pool_sha256']})
    source_paths = [Path(__file__), ROOT / 'dci_bench/data/pipeline/retrieval.py',
                    ROOT / 'dci_bench/data/benchmark_v2.py', ROOT / 'dci_bench/data/document_pools.py',
                    ROOT / 'dci_bench/scoring/retrieval.py', ROOT / 'dci_bench/protocol/contracts.py',
                    ROOT / 'dci_bench/protocol/contract.json']
    launch = {
        'schema_version': 'dci-bm25-dev-v1', 'created_at': datetime.now(timezone.utc).isoformat(),
        'suite': str(args.suite.resolve()), 'split': 'dev', 'workers': args.workers,
        'selection_sha256': sha256_file(args.suite / 'benchmark-manifest.json'),
        'suite_audit': audit, 'jobs': jobs,
        'algorithm': {'name': 'bm25-unicode-char-bigram-v1', 'k1': 1.2, 'b': 0.75,
                      'char_bigrams': True, 'top_k': 10, 'statistics_scope': 'per-query candidate pool',
                      'tie_break': 'ascending document alias',
                      'document_text': 'complete UTF-8 candidate Markdown as visible to DCI, including title',
                      'query_text': 'frozen queries.jsonl text; no prompt',
                      'tuning': 'none; repository defaults'},
        'metric_contract': {'implementation': 'dci_bench.scoring.retrieval.score_query',
                            'cutoff': 10, 'ndcg_gain': 'linear qrel score',
                            'precision_denominator': 'actual returned prefix length',
                            'aggregation': 'query macro; equal to task macro with 10 queries per task'},
        'execution_kind': 'CPU lexical baseline; no LLM tool/receipt or token-budget gate',
        'hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count(),
                     'affinity_count': len(os.sched_getaffinity(0)),
                     'cpu_quota': Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
                     'python': sys.version, 'executable': sys.executable},
        'command': [sys.executable, *sys.argv],
        'source_sha256': {str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths},
    }
    (args.output / 'launch.json').write_text(json.dumps(launch, indent=2, ensure_ascii=False) + '\n')
    (args.output / 'pools').mkdir()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_pool, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            name = result['task_id'] + '-' + result['tier']
            (args.output / 'pools' / (name + '.json')).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
            rows.extend(result['results'])
            print(f"[{index}/40] {name}: {aggregate(result['results'])}", flush=True)
    rows.sort(key=lambda row: (row['task_id'], row['tier'], row['query_id']))
    expected = {(job['task_id'], job['tier'], qid) for job in jobs for qid in job['query_ids']}
    actual = {(row['task_id'], row['tier'], row['query_id']) for row in rows}
    if actual != expected or len(rows) != 400:
        raise ValueError('Incomplete dev execution scope')
    summary = {
        'schema_version': 'dci-bm25-dev-v1', 'split': 'dev', 'execution_count': len(rows),
        'unique_queries': 200, 'valid_rankings': sum(row['metrics']['valid_output'] for row in rows),
        'selection_sha256': launch['selection_sha256'], 'elapsed_seconds': time.perf_counter() - started,
        'tiers': {tier: aggregate([row for row in rows if row['tier'] == tier]) for tier in ('lite', 'full')},
        'tasks': {task: {tier: aggregate([row for row in rows if row['tier'] == tier and row['task_id'] == task])
                         for tier in ('lite', 'full')} for task in sorted(selection['tasks'])},
        'languages': {lang: {tier: aggregate([row for row in rows if row['tier'] == tier and row['task_id'].endswith('_' + lang)])
                            for tier in ('lite', 'full')} for lang in ('en', 'zh')},
    }
    (args.output / 'predictions.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    report = ['# BM25 development baseline', '',
              f"Suite: `{args.suite.name}`; frozen selection `{launch['selection_sha256']}`.", '',
              '20 tasks × 10 dev queries × Lite/Full = 400 CPU rankings. No parameter tuning.',
              'BM25 k1=1.2, b=0.75; Unicode words plus CJK characters/bigrams; complete candidate Markdown.',
              'Each query is indexed within its own frozen pool. Ties use ascending document alias.',
              'Recall/F1/nDCG@10 use the repository scorer (linear qrel gain); values below are percentages.',
              'This is a lexical baseline on prepared pools, not full-source-corpus retrieval or an LLM protocol run.', '',
              '| Task | Lite Recall | Lite F1 | Lite nDCG | Full Recall | Full F1 | Full nDCG |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, tiers in [('ALL', summary['tiers']), *summary['tasks'].items()]:
        values = [f'{100 * tiers[tier][metric]:.2f}' for tier in ('lite', 'full') for metric in METRICS]
        report.append('| ' + name + ' | ' + ' | '.join(values) + ' |')
    report.extend(['', f"Wall time including audit: {summary['elapsed_seconds']:.1f} seconds; {args.workers} CPU workers.",
                   'All selected document bytes were checked against the frozen inventory before indexing.',
                   'Reproduction command and source hashes: `launch.json`; per-query rankings and scores: `predictions.jsonl`.', ''])
    (args.output / 'report.md').write_text('\n'.join(report))
    artifacts = {str(path.relative_to(args.output)): sha256_file(path)
                 for path in sorted(args.output.rglob('*')) if path.is_file()}
    (args.output / '_COMPLETE').write_text(json.dumps({'schema_version': 'dci-bm25-dev-complete-v1',
                                                    'execution_count': 400, 'artifacts_sha256': artifacts}, indent=2) + '\n')
    print(json.dumps(summary['tiers'], indent=2), flush=True)
    print(f'Completed: {args.output}', flush=True)


if __name__ == '__main__':
    main()
