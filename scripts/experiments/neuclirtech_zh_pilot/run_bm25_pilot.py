#!/usr/bin/env python3
"""CPU BM25 baseline on frozen benchmark candidate pools (dev or test split)."""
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import audit_benchmark_v2, sha256_file, stable_json_sha256
from dci_bench.data.document_pools import shared_pool_corpus
from dci_bench.data.pipeline.retrieval import BM25Index
from dci_bench.scoring.retrieval import score_query

DEFAULT_SUITE = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/neuclirtech_zh_pilot_20261201')
METRICS = ('recall_at_10', 'f1_at_10', 'ndcg_at_10')


def evaluate_pool(job: dict) -> dict:
    """Read only verified candidate bodies; build a separate index per query."""
    started = time.perf_counter()
    pool = Path(job['pool'])
    task = job['task_id']
    metadata = pool / 'metadata' / task
    candidates = json.loads((metadata / 'candidate_pools.json').read_text())['pools']
    queries = {
        row['_id']: row['text']
        for row in (json.loads(line) for line in (metadata / 'queries.jsonl').read_text().splitlines())
    }
    inventory = {row['alias']: row for row in json.loads((metadata / 'file_inventory.json').read_text()).values()}
    files = json.loads((metadata / 'doc_id_files.json').read_text())
    corpus = shared_pool_corpus(pool, task) or pool / 'workspaces' / task / 'corpus'
    texts = {}
    hashes = {}
    results = []
    for qid in job['query_ids']:
        query_started = time.perf_counter()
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
            'task_id': task,
            'tier': job['tier'],
            'query_id': qid,
            'candidate_count': len(ids),
            'candidate_ids_sha256': stable_json_sha256(ids),
            'query_sha256': hashlib.sha256(queries[qid].encode()).hexdigest(),
            'ranked_doc_ids': ranking['ranked_doc_ids'],
            'scores': ranking['scores'],
            'index_and_search_seconds': ranking_seconds,
            'elapsed_seconds': time.perf_counter() - query_started,
        })
    # Gold labels are opened only after every ranking in this pool is fixed.
    qrels = json.loads((metadata / 'qrels.json').read_text())
    for row in results:
        gold = qrels[row['query_id']]
        positives = {doc_id for doc_id, score in gold.items() if float(score) > 0}
        if not 1 <= len(positives) <= job['capacity'] or not positives.issubset(candidates[row['query_id']]['candidate_doc_ids']):
            raise ValueError(f'{task}: invalid or incomplete gold')
        row['positive_count'] = len(positives)
        row['qrels_sha256'] = stable_json_sha256(gold)
        row['metrics'] = score_query(row['ranked_doc_ids'], gold, k=10)
        if not row['metrics']['valid_output']:
            raise ValueError(f'{task}: invalid BM25 ranking')
    return {
        **job,
        'results': results,
        'verified_document_count': len(hashes),
        'verified_document_hashes': hashes,
        'elapsed_seconds': time.perf_counter() - started,
    }


def aggregate(rows: list[dict]) -> dict:
    return {
        'count': len(rows),
        **{metric: sum(row['metrics'][metric] for row in rows) / len(rows) for metric in METRICS},
    }


def parse_tasks(raw_tasks: list[str] | None, available: list[str]) -> list[str]:
    if not raw_tasks:
        return list(available)
    selected: list[str] = []
    seen: set[str] = set()
    for item in raw_tasks:
        for token in item.split(','):
            name = token.strip()
            if not name:
                continue
            if name not in available:
                raise ValueError(f'Unknown task: {name}')
            if name not in seen:
                seen.add(name)
                selected.append(name)
    if not selected:
        raise ValueError('No tasks selected')
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--split', choices=('dev', 'test'), default='test')
    parser.add_argument('--tasks', nargs='+', help='Task IDs (space or comma separated); defaults to all tasks')
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing paths are refused')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    print('Auditing frozen suite metadata...', flush=True)
    audit = audit_benchmark_v2(args.suite, task_ids=['scientific_zh'])
    selection = json.loads((args.suite / 'benchmark-manifest.json').read_text())
    available_tasks = sorted(selection['tasks'])
    selected_tasks = parse_tasks(args.tasks or ['scientific_zh'], available_tasks)
    if selected_tasks != ['scientific_zh']:
        parser.error('This isolated pilot only supports scientific_zh')
    jobs = []
    for task in selected_tasks:
        row = selection['tasks'][task]
        for tier, capacity in (('lite', 200), ('full', 1000)):
            pool = args.suite / row['pools'][tier]['suite']
            jobs.append({
                'task_id': task,
                'tier': tier,
                'capacity': capacity,
                'pool': str(pool.resolve()),
                'query_ids': row['query_ids'][args.split],
                'pool_completion_sha256': row['pools'][tier]['pool_sha256'],
            })
    source_paths = [
        Path(__file__),
        ROOT / 'scripts/run_bm25_eval.py',
        ROOT / 'dci_bench/data/pipeline/retrieval.py',
        ROOT / 'dci_bench/data/benchmark_v2.py',
        ROOT / 'dci_bench/data/document_pools.py',
        ROOT / 'dci_bench/scoring/retrieval.py',
        ROOT / 'dci_bench/protocol/contracts.py',
        ROOT / 'dci_bench/protocol/contract.json',
    ]
    cpu_quota_path = Path('/sys/fs/cgroup/cpu.max')
    cpu_quota = cpu_quota_path.read_text().strip() if cpu_quota_path.is_file() else None
    launch = {
        'schema_version': 'dci-bm25-eval-v1',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'suite': str(args.suite.resolve()),
        'split': args.split,
        'selected_tasks': selected_tasks,
        'workers': args.workers,
        'selection_sha256': sha256_file(args.suite / 'benchmark-manifest.json'),
        'suite_audit': audit,
        'jobs': jobs,
        'algorithm': {
            'name': 'bm25-unicode-char-bigram-v1',
            'k1': 1.2,
            'b': 0.75,
            'char_bigrams': True,
            'top_k': 10,
            'statistics_scope': 'per-query candidate pool',
            'tie_break': 'ascending document alias',
            'document_text': 'complete UTF-8 candidate Markdown as visible to DCI, including title',
            'query_text': 'frozen queries.jsonl text; no prompt',
            'tuning': 'none; repository defaults',
        },
        'metric_contract': {
            'implementation': 'dci_bench.scoring.retrieval.score_query',
            'cutoff': 10,
            'ndcg_gain': 'linear qrel score',
            'precision_denominator': 'actual returned prefix length',
            'aggregation': 'task-equal macro across selected tasks',
        },
        'execution_kind': 'CPU lexical baseline; no LLM tool/receipt or token-budget gate',
        'hardware': {
            'platform': platform.platform(),
            'cpu_count': os.cpu_count(),
            'affinity_count': len(os.sched_getaffinity(0)),
            'cpu_quota': cpu_quota,
            'python': sys.version,
            'executable': sys.executable,
        },
        'command': [sys.executable, *sys.argv],
        'source_sha256': {str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths},
    }
    (args.output / 'launch.json').write_text(json.dumps(launch, indent=2, ensure_ascii=False) + '\n')
    (args.output / 'pools').mkdir()
    rows = []
    total_jobs = len(jobs)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_pool, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            name = result['task_id'] + '-' + result['tier']
            (args.output / 'pools' / (name + '.json')).write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + '\n'
            )
            rows.extend(result['results'])
            print(f"[{index}/{total_jobs}] {name}: {aggregate(result['results'])}", flush=True)
    rows.sort(key=lambda row: (row['task_id'], row['tier'], row['query_id']))
    expected = {(job['task_id'], job['tier'], qid) for job in jobs for qid in job['query_ids']}
    actual = {(row['task_id'], row['tier'], row['query_id']) for row in rows}
    if actual != expected:
        raise ValueError('Incomplete execution scope')
    summary = {
        'schema_version': 'dci-bm25-eval-v1',
        'split': args.split,
        'selected_tasks': selected_tasks,
        'execution_count': len(rows),
        'unique_queries': len({(r['task_id'], r['query_id']) for r in rows}),
        'valid_rankings': sum(row['metrics']['valid_output'] for row in rows),
        'selection_sha256': launch['selection_sha256'],
        'elapsed_seconds': time.perf_counter() - started,
        'tiers': {tier: aggregate([row for row in rows if row['tier'] == tier]) for tier in ('lite', 'full')},
        'tasks': {
            task: {
                tier: aggregate([row for row in rows if row['tier'] == tier and row['task_id'] == task])
                for tier in ('lite', 'full')
            }
            for task in selected_tasks
        },
        'languages': {
            lang: {
                tier: aggregate([row for row in rows if row['tier'] == tier and row['task_id'].endswith('_' + lang)])
                for tier in ('lite', 'full')
            }
            for lang in sorted({task.rsplit('_', 1)[1] for task in selected_tasks})
        },
    }
    (args.output / 'predictions.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    report = [
        f'# BM25 {args.split} baseline',
        '',
        f"Suite: `{args.suite.name}`; frozen selection `{launch['selection_sha256']}`.",
        '',
        f"{len(selected_tasks)} tasks × {len(jobs[0]['query_ids'])} {args.split} queries × Lite/Full = {len(rows)} CPU rankings. No parameter tuning.",
        'BM25 k1=1.2, b=0.75; Unicode words plus CJK characters/bigrams; complete candidate Markdown.',
        'Each query is indexed within its own frozen pool. Ties use ascending document alias.',
        'Recall/F1/nDCG@10 use the repository scorer (linear qrel gain); values below are percentages.',
        'This is a lexical baseline on prepared pools, not full-source-corpus retrieval or an LLM protocol run.',
        '',
        '| Task | Lite F1@10 | Lite nDCG@10 | Lite Recall@10 | Full F1@10 | Full nDCG@10 | Full Recall@10 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    report_metrics = ('f1_at_10', 'ndcg_at_10', 'recall_at_10')
    for name, tiers in [('ALL', summary['tiers']), *summary['tasks'].items()]:
        values = [f'{100 * tiers[tier][metric]:.2f}' for tier in ('lite', 'full') for metric in report_metrics]
        report.append('| ' + name + ' | ' + ' | '.join(values) + ' |')
    report.extend([
        '',
        f"Wall time including audit: {summary['elapsed_seconds']:.1f} seconds; {args.workers} CPU workers.",
        'All selected document bytes were checked against the frozen inventory before indexing.',
        'Reproduction command and source hashes: `launch.json`; per-query rankings and scores: `predictions.jsonl`.',
        '',
    ])
    (args.output / 'report.md').write_text('\n'.join(report))
    artifacts = {
        str(path.relative_to(args.output)): sha256_file(path)
        for path in sorted(args.output.rglob('*'))
        if path.is_file()
    }
    (args.output / '_COMPLETE').write_text(
        json.dumps(
            {
                'schema_version': 'dci-bm25-eval-complete-v1',
                'execution_count': len(rows),
                'artifacts_sha256': artifacts,
            },
            indent=2,
        )
        + '\n'
    )
    print(json.dumps(summary['tiers'], indent=2), flush=True)
    print(f'Completed: {args.output}', flush=True)


if __name__ == '__main__':
    main()
