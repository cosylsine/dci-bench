#!/usr/bin/env python3
"""Qwen embedding and independent KaLM ranking on frozen candidate pools.

Without --execute this audits metadata and prints a plan, without loading weights.
Each GPU owns separate task/tier jobs. Models run sequentially, using all GPUs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
from statistics import mean
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import audit_benchmark_v2, sha256_file, stable_json_sha256
from dci_bench.data.document_pools import shared_pool_corpus
from dci_bench.evaluation import get_tasks
from dci_bench.results.protocol import write_json_atomic
from dci_bench.scoring.retrieval import score_query

DEFAULT_SUITE = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/neuclirtech_zh_pilot_20261201')
MODELS = ('Qwen3-Embedding-8B', 'KaLM-Reranker-V1-Large-R2')
TASKS18 = tuple(sorted(set(get_tasks()) - {'enterprise_zh', 'scientific_zh'}))
METRICS = ('recall_at_10', 'f1_at_10', 'ndcg_at_10')
SCHEMA = 'dci-neural-pool-baseline-v1'


def pool_inputs(job: dict) -> dict:
    metadata = Path(job['pool']) / 'metadata' / job['task_id']
    candidates = json.loads((metadata / 'candidate_pools.json').read_text())['pools']
    queries = {row['_id']: row['text'] for row in
               map(json.loads, (metadata / 'queries.jsonl').read_text().splitlines())}
    inventory = {row['alias']: row for row in
                 json.loads((metadata / 'file_inventory.json').read_text()).values()}
    files = json.loads((metadata / 'doc_id_files.json').read_text())
    selected = {}
    for query_id in job['query_ids']:
        ids = sorted(candidates[query_id]['candidate_doc_ids'])
        if len(ids) != job['capacity'] or len(set(ids)) != len(ids):
            raise ValueError(f"{job['task_id']}/{query_id}: wrong candidate capacity")
        if not queries[query_id].strip() or any(doc not in inventory or doc not in files for doc in ids):
            raise ValueError(f"{job['task_id']}/{query_id}: missing query/document")
        selected[query_id] = ids
    corpus = shared_pool_corpus(Path(job['pool']), job['task_id'])
    if corpus is None:
        corpus = Path(job['pool']) / 'workspaces' / job['task_id'] / 'corpus'
    return dict(metadata=metadata, candidates=selected, queries=queries,
                inventory=inventory, files=files, corpus=corpus)


def verified_documents(inputs: dict, document_ids: list[str]):
    """Stream the exact candidate Markdown, including its title, into the model."""
    for doc_id in document_ids:
        path = inputs['corpus'] / inputs['files'][doc_id]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Non-regular candidate: {path}')
        raw = path.read_bytes()
        expected = inputs['inventory'][doc_id]
        if len(raw) != expected['bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
            raise ValueError(f'Candidate content mismatch: {path}')
        yield doc_id, raw.decode('utf-8')


def rank_top10(document_ids: list[str], scores) -> tuple[list[str], list[float]]:
    values = [float(value) for value in scores]
    if len(values) != len(document_ids) or any(not math.isfinite(value) for value in values):
        raise ValueError('Model must return one finite score for every candidate')
    order = sorted(range(len(values)), key=lambda i: (-values[i], document_ids[i]))[:10]
    return [document_ids[i] for i in order], [values[i] for i in order]


def evaluate_job(job: dict, *, backend, output: Path, identity: str, cache_root: Path) -> dict:
    """Preencode a pool union once; score each query against only its own pool."""
    started = time.perf_counter()
    inputs = pool_inputs(job)
    samples_dir = output / 'samples' / f"{job['task_id']}-{job['tier']}"
    samples_dir.mkdir(parents=True, exist_ok=True)
    qrels = json.loads((inputs['metadata'] / 'qrels.json').read_text())
    results = {}
    pending = []
    for query_id, ids in inputs['candidates'].items():
        sample_path = samples_dir / (hashlib.sha256(query_id.encode()).hexdigest() + '.json')
        if not sample_path.exists():
            pending.append(query_id)
            continue
        saved = json.loads(sample_path.read_text())
        row = saved['result']
        if saved['identity_sha256'] != identity or saved['result_sha256'] != stable_json_sha256(row):
            raise ValueError(f'Saved sample identity/hash mismatch: {sample_path}')
        expected_query_hash = hashlib.sha256(inputs['queries'][query_id].encode()).hexdigest()
        expected_metrics = score_query(row['ranked_doc_ids'], qrels[query_id], k=10)
        if (row['task_id'], row['tier'], row['query_id']) != (job['task_id'], job['tier'], query_id):
            raise ValueError(f'Saved sample scope mismatch: {sample_path}')
        if (row['query_sha256'] != expected_query_hash or
                row['candidate_ids_sha256'] != stable_json_sha256(ids) or
                row['candidate_count'] != len(ids) or row['scored_candidate_count'] != len(ids) or
                len(row['ranked_doc_ids']) != 10 or not set(row['ranked_doc_ids']).issubset(ids) or
                row['qrels_sha256'] != stable_json_sha256(qrels[query_id]) or
                row['metrics'] != expected_metrics or not expected_metrics['valid_output']):
            raise ValueError(f'Saved sample no longer matches frozen inputs: {sample_path}')
        results[query_id] = row
    index_stats = None
    if pending:
        document_ids = sorted({doc for qid in pending for doc in inputs['candidates'][qid]})
        cache_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{job['task_id']}-{job['tier']}-", dir=cache_root) as cache:
            try:
                index_started = time.perf_counter()
                index_stats = backend.index_documents(
                    verified_documents(inputs, document_ids), Path(cache), len(document_ids))
                index_stats['elapsed_seconds'] = time.perf_counter() - index_started
                index_stats['verified_documents_sha256'] = stable_json_sha256(
                    {doc: inputs['inventory'][doc]['sha256'] for doc in document_ids})
                audit_path = output / 'index-audits' / f"{job['task_id']}-{job['tier']}-{time.time_ns()}.json"
                write_json_atomic(audit_path, index_stats)
                print(f"[indexed] {job['task_id']}/{job['tier']}: {index_stats}", flush=True)
                for query_id in pending:
                    query_started = time.perf_counter()
                    ids = inputs['candidates'][query_id]
                    scores = backend.score(inputs['queries'][query_id], ids, job['task_instruction'])
                    ranked, top_scores = rank_top10(ids, scores)
                    gold = qrels[query_id]
                    positives = {doc for doc, value in gold.items() if float(value) > 0}
                    if not 1 <= len(positives) <= job['capacity'] or not positives.issubset(ids):
                        raise ValueError(f"{job['task_id']}/{query_id}: incomplete/invalid gold")
                    row = {
                        'task_id': job['task_id'], 'tier': job['tier'], 'query_id': query_id,
                        'candidate_count': len(ids), 'scored_candidate_count': len(scores),
                        'candidate_ids_sha256': stable_json_sha256(ids),
                        'query_sha256': hashlib.sha256(inputs['queries'][query_id].encode()).hexdigest(),
                        'ranked_doc_ids': ranked, 'scores': top_scores,
                        'positive_count': len(positives), 'qrels_sha256': stable_json_sha256(gold),
                        'metrics': score_query(ranked, gold, k=10),
                        'query_encoding': backend.last_query_stats,
                        'index_audit': str(audit_path.relative_to(output)),
                        'query_seconds': time.perf_counter() - query_started,
                    }
                    sample_path = samples_dir / (hashlib.sha256(query_id.encode()).hexdigest() + '.json')
                    write_json_atomic(sample_path, dict(identity_sha256=identity, result=row,
                                                        result_sha256=stable_json_sha256(row)))
                    results[query_id] = row
                    print(f"[query {len(results)}/{len(job['query_ids'])}] "
                          f"{job['task_id']}/{job['tier']}/{query_id}: "
                          f"F1@10={row['metrics']['f1_at_10']:.4f}", flush=True)
            finally:
                backend.release_index()
    destination = output / 'pools' / f"{job['task_id']}-{job['tier']}.json"
    if not pending and destination.exists():
        previous = json.loads(destination.read_text())
        if previous['results'] != [results[qid] for qid in job['query_ids']]:
            raise ValueError(f'Pool results differ from sealed samples: {destination}')
        return previous
    result = {**job, 'results': [results[qid] for qid in job['query_ids']],
              'index': index_stats, 'temporary_index_removed': True,
              'elapsed_seconds': time.perf_counter() - started}
    write_json_atomic(destination, result)
    return result


def model_identity(path: Path) -> dict:
    if not (path / 'config.json').is_file():
        raise ValueError(f'Missing local model config: {path}')
    weights = sorted(path.glob('*.safetensors'))
    if not weights:
        raise ValueError(f'Missing local safetensors weights: {path}')
    metadata = sorted({*path.rglob('*.json'), *path.rglob('*.py')})
    return {
        'path': str(path.resolve()),
        'metadata_sha256': {str(p.relative_to(path)): sha256_file(p) for p in metadata if '.cache' not in p.parts},
        'weight_files': {p.name: {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in weights},
        'weight_identity_method': 'local shard names/sizes/mtimes plus config/code/index hashes; no full weight hash',
    }


def build_plan(args: argparse.Namespace) -> dict:
    from transformers import AutoConfig, AutoTokenizer
    # Catch unsupported model types/tokenizers before the suite audit or GPU load.
    model_paths = {MODELS[0]: args.embedding_path, MODELS[1]: args.reranker_path}
    for name in args.models:
        config = AutoConfig.from_pretrained(model_paths[name], local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_paths[name], local_files_only=True)
        print(f'[model preflight] {name}: {config.model_type}, {type(tokenizer).__name__}', flush=True)
    tasks = get_tasks(args.tasks) if args.tasks else list(TASKS18)
    print(f'Auditing frozen metadata for {len(tasks)} tasks...', flush=True)
    audit = audit_benchmark_v2(args.suite, task_ids=tasks)
    selection = json.loads((args.suite / 'benchmark-manifest.json').read_text())
    jobs = []
    for task in tasks:
        row = selection['tasks'][task]
        if row['status'] != 'ready':
            raise ValueError(f'Selected task is not ready: {task}')
        for tier in args.tiers:
            pool = (args.suite / row['pools'][tier]['suite']).resolve()
            job = dict(task_id=task, tier=tier, capacity={'lite': 200, 'full': 1000}[tier],
                       pool=str(pool), query_ids=row['query_ids'][args.split],
                       pool_completion_sha256=row['pools'][tier]['pool_sha256'])
            inputs = pool_inputs(job)
            pool_manifest = json.loads((inputs['metadata'] / 'manifest.json').read_text())
            job['task_instruction'] = pool_manifest['task_instruction']
            union = {doc for ids in inputs['candidates'].values() for doc in ids}
            job['union_documents'] = len(union)
            job['union_utf8_bytes'] = sum(inputs['inventory'][doc]['bytes'] for doc in union)
            bytes_per_token = 4 if task.endswith('_en') else 3
            job['estimated_work'] = {}
            for name in args.models:
                limit = args.embedding_max_length if name == MODELS[0] else args.reranker_max_length
                encoding = sum(min(inputs['inventory'][doc]['bytes'] / bytes_per_token, limit) for doc in union)
                scoring = 0
                if name == MODELS[1]:
                    scoring = job['capacity'] * sum(
                        min(len(inputs['queries'][qid].encode()) / bytes_per_token, args.query_max_length) + 80
                        for qid in job['query_ids'])
                job['estimated_work'][name] = math.ceil(encoding + scoring)
            job['metadata_sha256'] = {p.name: sha256_file(p) for p in sorted(inputs['metadata'].iterdir()) if p.is_file()}
            jobs.append(job)
    gpu_ids = [value.strip() for value in args.gpus.split(',')]
    if not all(gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError('--gpus must contain distinct visible GPU IDs')
    assignments = {}
    for name in args.models:
        assignments[name] = [[] for _ in gpu_ids]
        loads = [0] * len(gpu_ids)
        for job in sorted(jobs, key=lambda item: -item['estimated_work'][name]):
            worker = min(range(len(gpu_ids)), key=lambda index: (loads[index], index))
            assignments[name][worker].append(f"{job['task_id']}-{job['tier']}")
            loads[worker] += job['estimated_work'][name]
    sources = [Path(__file__).resolve(), ROOT / 'scripts/run_neural_baselines.py', ROOT / 'dci_bench/baseline_models.py',
               ROOT / 'dci_bench/scoring/retrieval.py', ROOT / 'dci_bench/data/document_pools.py',
               ROOT / 'dci_bench/data/benchmark_v2.py', ROOT / 'dci_bench/evaluation.py',
               ROOT / 'dci_bench/results/protocol.py', ROOT / 'dci_bench/protocol/contracts.py',
               ROOT / 'dci_bench/protocol/contract.json']
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'tokenizers', 'safetensors', 'accelerate', 'numpy', 'pyarrow', 'jsonschema')}
    models = {}
    for name in args.models:
        config = dict(dtype='bfloat16', attention='sdpa', top_k=10,
                      document_text='complete frozen UTF-8 candidate Markdown including title',
                      query_text='frozen queries.jsonl text',
                      ranking_scope='each query own full candidate pool; no first-stage retrieval',
                      tie_break='ascending document alias')
        if name == MODELS[0]:
            config.update(path=str(args.embedding_path), batch_size=args.embedding_batch_size,
                          max_length=args.embedding_max_length,
                          instruction_override=args.embedding_instruction,
                          default_instruction='Given a web search query, retrieve relevant passages that answer the query',
                          pooling='last token', normalize=True, similarity='cosine',
                          document_prompt='')
        else:
            config.update(path=str(args.reranker_path), batch_size=args.reranker_batch_size,
                          max_length=args.reranker_max_length, query_max_length=args.query_max_length,
                          chunk_size=args.chunk_size, score_batch_size=args.score_batch_size,
                          instruction_override=args.reranker_instruction,
                          default_instruction='Given a query, retrieve documents that answer the query.', score='P(yes)',
                          document_prefix='<Document>: ', preserve_floating_buffer_dtypes=True,
                          logits='final non-padding decoder position only')
        models[name] = dict(config=config, weights=model_identity(Path(config['path'])))
    return dict(schema_version=SCHEMA, suite=str(args.suite.resolve()), split=args.split,
                selected_tasks=tasks, tiers=args.tiers, models=models, suite_audit=audit,
                selection_sha256=sha256_file(args.suite / 'benchmark-manifest.json'), jobs=jobs,
                execution_count_per_model=sum(len(job['query_ids']) for job in jobs),
                source_sha256={str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
                versions=versions, gpu_ids=gpu_ids, assignments=assignments,
                metric_contract=dict(implementation='dci_bench.scoring.retrieval.score_query(k=10)',
                                     precision_denominator='actual returned prefix length',
                                     ndcg_gain='linear qrel score', aggregation='task-equal macro'),
                cache_policy='temporary per-worker task/tier index; released after task or Python error')


def gpu_worker(plan: dict, model_name: str, worker_id: int, output: Path, identity: str) -> None:
    os.environ['CUDA_VISIBLE_DEVICES'] = plan['gpu_ids'][worker_id]
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    # Turning SIGTERM into SystemExit allows the temporary-index context to clean up.
    def terminate(_signum, _frame):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    with (output / 'logs' / f'worker-{worker_id}.log').open('a', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            from dci_bench.baseline_models import QwenEmbedding, KaLMReranker
            factory = QwenEmbedding if model_name == MODELS[0] else KaLMReranker
            backend = factory(plan['models'][model_name]['config'])
            jobs = {f"{job['task_id']}-{job['tier']}": job for job in plan['jobs']}
            for job_name in plan['assignments'][model_name][worker_id]:
                evaluate_job(jobs[job_name], backend=backend, output=output, identity=identity,
                             cache_root=output / 'cache' / f'worker-{worker_id}')


def aggregate(rows: list[dict]) -> dict:
    # Equal weight per task/tier even for diagnostic groups with unequal counts.
    cells = defaultdict(list)
    for row in rows:
        cells[row['task_id'], row['tier']].append(row)
    return dict(count=len(rows), **{
        metric: mean(mean(row['metrics'][metric] for row in cell) for cell in cells.values())
        for metric in METRICS})


def finish_model(plan: dict, name: str, output: Path, elapsed: float) -> dict:
    rows = []
    pool_paths = []
    for job in plan['jobs']:
        path = output / 'pools' / f"{job['task_id']}-{job['tier']}.json"
        pool_paths.append(path)
        pool = json.loads(path.read_text())
        rows.extend(pool['results'])
    expected = {(job['task_id'], job['tier'], qid) for job in plan['jobs'] for qid in job['query_ids']}
    actual = {(r['task_id'], r['tier'], r['query_id']) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError('Incomplete or duplicate execution scope')
    rows.sort(key=lambda row: (row['task_id'], row['tier'], row['query_id']))
    summary = dict(schema_version=SCHEMA, model=name, split=plan['split'],
                   selected_tasks=plan['selected_tasks'], execution_count=len(rows),
                   valid_rankings=sum(r['metrics']['valid_output'] for r in rows),
                   selection_sha256=plan['selection_sha256'], elapsed_seconds_this_invocation=elapsed,
                   overall=aggregate(rows),
                   tiers={tier: aggregate([r for r in rows if r['tier'] == tier]) for tier in plan['tiers']},
                   tasks={task: {tier: aggregate([r for r in rows if r['task_id'] == task and r['tier'] == tier])
                                 for tier in plan['tiers']} for task in plan['selected_tasks']},
                   languages={lang: aggregate([r for r in rows if r['task_id'].endswith('_' + lang)])
                              for lang in sorted({task.rsplit('_', 1)[1] for task in plan['selected_tasks']})})
    write_json_atomic(output / 'summary.json', summary)
    predictions = output / 'predictions.jsonl'
    predictions.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))
    report = [f'# {name}: {plan["split"]} frozen-pool baseline', '',
              f'{len(rows)} rankings; each query scores its entire own candidate pool and returns top10.',
              'Document union encoding is shared only within each task/tier. Temporary indexes are removed.', '',
              '| Task | Tier | Recall@10 | F1@10 | nDCG@10 |', '| --- | --- | ---: | ---: | ---: |']
    for task, tiers in [('ALL', summary['tiers']), *summary['tasks'].items()]:
        for tier, metrics in tiers.items():
            report.append(f'| {task} | {tier} | ' + ' | '.join(f'{100 * metrics[m]:.2f}' for m in METRICS) + ' |')
    report_path = output / 'report.md'
    report_path.write_text('\n'.join(report) + '\n')
    paths = [output / 'launch.json', output / 'summary.json', predictions, report_path, *pool_paths,
             *sorted((output / 'samples').rglob('*.json')), *sorted((output / 'index-audits').glob('*.json'))]
    write_json_atomic(output / '_COMPLETE', dict(schema_version=SCHEMA, execution_count=len(rows),
                                               artifacts_sha256={str(p.relative_to(output)): sha256_file(p) for p in paths}))
    return summary


def execute_model(plan: dict, name: str, output_root: Path, resume: bool) -> dict:
    output = output_root / name
    identity_payload = {key: value for key, value in plan.items()
                        if key not in ('gpu_ids', 'assignments', 'models', 'suite_audit')}
    identity_payload['jobs'] = [{key: value for key, value in job.items() if key != 'estimated_work'}
                                for job in plan['jobs']]
    identity_payload['model'] = plan['models'][name]
    identity = stable_json_sha256(identity_payload)
    launch = output / 'launch.json'
    if output.exists():
        if not resume or not launch.exists():
            raise ValueError(f'Existing output requires --resume and a matching launch.json: {output}')
        previous = json.loads(launch.read_text())
        if previous['identity_sha256'] != identity:
            raise ValueError(f'Resume model/settings/data/code identity differs: {output}')
        if (output / '_COMPLETE').exists():
            seal = json.loads((output / '_COMPLETE').read_text())
            required = {'launch.json', 'summary.json', 'predictions.jsonl', 'report.md'}
            for job in plan['jobs']:
                prefix = f"{job['task_id']}-{job['tier']}"
                required.add(f'pools/{prefix}.json')
                required.update(f'samples/{prefix}/{hashlib.sha256(qid.encode()).hexdigest()}.json'
                                for qid in job['query_ids'])
            required.update(str(path.relative_to(output)) for path in (output / 'index-audits').glob('*.json'))
            if (seal.get('schema_version') != SCHEMA or
                    seal.get('execution_count') != plan['execution_count_per_model'] or
                    not required.issubset(seal['artifacts_sha256'])):
                raise ValueError(f'Incomplete completion seal: {output}')
            for relative, digest in seal['artifacts_sha256'].items():
                if sha256_file(output / relative) != digest:
                    raise ValueError(f'Completed artifact hash mismatch: {relative}')
            print(f'[skip complete] {name}: {output}', flush=True)
            return json.loads((output / 'summary.json').read_text())
    else:
        output.mkdir(parents=True)
        write_json_atomic(launch, dict(identity_sha256=identity, identity=identity_payload,
                                      created_at=datetime.now(timezone.utc).isoformat(),
                                      command=[sys.executable, *sys.argv], plan=plan))
    (output / 'logs').mkdir(exist_ok=True)
    (output / 'pools').mkdir(exist_ok=True)
    started = time.perf_counter()
    context = multiprocessing.get_context('spawn')
    children = [context.Process(target=gpu_worker, args=(plan, name, i, output, identity))
                for i, assignment in enumerate(plan['assignments'][name]) if assignment]
    try:
        for child in children:
            child.start()
        while any(child.is_alive() for child in children):
            for child in children:
                if child.exitcode not in (None, 0):
                    raise RuntimeError(f'{name} GPU worker failed (exit {child.exitcode}); see {output / "logs"}')
            completed = len(list((output / 'samples').rglob('*.json')))
            print(f'[{name}] saved queries={completed}/{plan["execution_count_per_model"]}; '
                  f'elapsed={time.perf_counter() - started:.0f}s; logs={output / "logs"}', flush=True)
            for child in children:
                child.join(timeout=15 / len(children))
        if any(child.exitcode != 0 for child in children):
            raise RuntimeError(f'{name} GPU worker failed; see {output / "logs"}')
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
        for child in children:
            if child.pid is not None:
                child.join()
    summary = finish_model(plan, name, output, time.perf_counter() - started)
    print(json.dumps(dict(model=name, overall=summary['overall'], output=str(output)), indent=2), flush=True)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/neuclirtech_zh_pilot_20261201/neural-test')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--tasks', nargs='+', default=['scientific_zh'], help='Pilot: scientific_zh only')
    parser.add_argument('--tiers', nargs='+', choices=('lite', 'full'), default=['lite', 'full'])
    parser.add_argument('--split', choices=('smoke', 'dev', 'test'), default='test')
    parser.add_argument('--gpus', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3'))
    parser.add_argument('--embedding-path', type=Path, default=Path('/mnt/afs/share/embedding_models/Qwen3-Embedding-8B'))
    parser.add_argument('--reranker-path', type=Path,
                        default=Path('/mnt/afs2/202611/embedding_models/lychee_reranker/hf/KaLM-Reranker-V1-Large-R2'))
    parser.add_argument('--embedding-max-length', type=int, default=8192)
    parser.add_argument('--embedding-batch-size', type=int, default=1)
    parser.add_argument('--embedding-instruction', help='Override frozen task instructions for Qwen')
    parser.add_argument('--reranker-max-length', type=int, default=1024)
    parser.add_argument('--reranker-instruction', help='Override frozen task instructions for KaLM')
    parser.add_argument('--query-max-length', type=int, default=512)
    parser.add_argument('--reranker-batch-size', type=int, default=8)
    parser.add_argument('--chunk-size', type=int, default=4)
    parser.add_argument('--score-batch-size', type=int, default=8)
    parser.add_argument('--execute', action='store_true', help='Load weights and run GPU inference')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    for field in ('embedding_max_length', 'embedding_batch_size', 'reranker_max_length',
                  'query_max_length', 'reranker_batch_size', 'chunk_size', 'score_batch_size'):
        if getattr(args, field) <= 0:
            parser.error(f'--{field.replace("_", "-")} must be positive')
    if len(set(args.models)) != len(args.models) or len(set(args.tiers)) != len(args.tiers):
        parser.error('models and tiers must not contain duplicates')
    if args.tasks != ['scientific_zh']:
        parser.error('This isolated pilot only supports scientific_zh')
    plan = build_plan(args)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        print('Metadata preflight passed; 0 model calls. Add --execute for GPU inference.', flush=True)
        return 0
    for name in args.models:
        execute_model(plan, name, args.output.resolve(), args.resume)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
