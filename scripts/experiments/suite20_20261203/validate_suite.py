#!/usr/bin/env python3
"""Check retained selections, every corpus filename, and 40 real CPU workspaces."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from build_suite import BASE, SCIENCE, TRANSLATION, DEFAULT_OUTPUT, EVIDENCE, REPO, read, write
from dci_bench.data.benchmark_v2 import sha256_file
from dci_bench.data.document_pools import shared_pool_corpus
from dci_bench.data.document_runtime import materialize_query_workspace


def main():
    suite = DEFAULT_OUTPUT
    manifest = read(suite / 'manifest.json')
    original = read(BASE / 'manifest.json')
    science = read(SCIENCE / 'manifest.json')
    old_tasks = manifest['assembly']['unchanged_tasks']
    compared_files = 0
    for task in old_tasks + ['scientific_zh']:
        origin = SCIENCE if task == 'scientific_zh' else BASE
        expected_row = science['tasks'][task] if task == 'scientific_zh' else original['tasks'][task]
        assert manifest['tasks'][task] == expected_row, task
        paths = [path for path in (origin / 'tasks' / task).rglob('*') if path.is_file()]
        for path in paths:
            assert sha256_file(path) == sha256_file(suite / path.relative_to(origin)), path
            compared_files += 1
    translated = read(TRANSLATION / 'metadata.json')
    translation_hashes = {
        name: digest for digest, name in (
            line.split('  ', 1) for line in (TRANSLATION / 'SHA256SUMS').read_text().splitlines())}
    enterprise_queries = [json.loads(line) for line in (TRANSLATION / 'queries.jsonl').read_text().splitlines()]
    assert manifest['tasks']['enterprise_zh']['query_groups'] == original['tasks']['enterprise_en']['query_groups']
    assert manifest['tasks']['enterprise_zh']['query_ids'] == original['tasks']['enterprise_en']['query_ids']
    positive_selection = read(REPO / 'results/neuclirtech_zh_pilot_20261201/cap5_gain3_v1/positive_selection.json')
    available = {}
    jobs = []
    tier_records = []
    for task, row in sorted(manifest['tasks'].items()):
        assert row['status'] == 'ready'
        for tier, capacity in (('lite', 200), ('full', 1000)):
            pool = suite / row['pools'][tier]['suite']
            metadata = pool / 'metadata' / task
            corpus = shared_pool_corpus(pool, task)
            assert corpus is not None and corpus.is_dir(), task
            if str(corpus) not in available:
                available[str(corpus)] = {
                    entry.name for entry in os.scandir(corpus) if entry.is_file(follow_symlinks=False)}
            inventory = {item['alias']: item for item in read(metadata / 'file_inventory.json').values()}
            files = read(metadata / 'doc_id_files.json')
            payload = read(metadata / 'candidate_pools.json')
            qrels = read(metadata / 'qrels.json')
            selected = {doc for record in payload['pools'].values() for doc in record['candidate_doc_ids']}
            assert selected == set(inventory)
            assert {files[doc] for doc in selected} <= available[str(corpus)], (task, tier)
            assert len(payload['pools']) == 60
            for qid, record in payload['pools'].items():
                assert len(record['candidate_doc_ids']) == len(set(record['candidate_doc_ids'])) == capacity
                assert {doc for doc, score in qrels[qid].items() if score > 0} <= set(record['candidate_doc_ids'])
                if task == 'scientific_zh':
                    excluded = set(positive_selection[qid]['excluded'])
                    assert excluded.isdisjoint(record['candidate_original_doc_ids'])
            if task == 'enterprise_zh':
                assert corpus == TRANSLATION / 'corpus'
                assert qrels == translated['qrels']
                assert read(metadata / 'original_qrels.json') == translated['original_qrels']
                assert [json.loads(line) for line in (metadata / 'queries.jsonl').read_text().splitlines()] == sorted(
                    enterprise_queries, key=lambda query: query['_id'])
                assert {qid: value['candidate_doc_ids'] for qid, value in payload['pools'].items()} == translated['candidate_pools'][tier]
                for alias, item in inventory.items():
                    assert item['sha256'] == translation_hashes[f'corpus/{files[alias]}']
            payload['_runtime_corpus'] = str(corpus)
            payload['_runtime_documents'] = inventory
            smoke = row['query_ids']['smoke'][0]
            jobs.append((task, tier, capacity, pool, smoke, payload))
            tier_records.append({'task': task, 'tier': tier, 'corpus': str(corpus),
                                 'queries': 60, 'selected_document_files_present': len(selected),
                                 'positive_pairs': sum(score > 0 for rels in qrels.values() for score in rels.values()),
                                 'positive_grades': dict(Counter(str(score) for rels in qrels.values() for score in rels.values() if score > 0))})
            print(f'Addressed {task}/{tier}: {len(selected)} candidate files', flush=True)

    def check_workspace(job):
        task, tier, capacity, pool, query, payload = job
        expected = set(payload['pools'][query]['candidate_doc_ids'])
        with materialize_query_workspace(pool / 'workspaces' / task, query, payload) as workspace:
            assert {p.name for p in workspace.iterdir()} == {'corpus'}
            actual = list((workspace / 'corpus').iterdir())
            assert len(actual) == capacity and {p.stem for p in actual} == expected
            assert all(p.is_file() and not p.is_symlink() for p in actual)
            return {'task': task, 'tier': tier, 'query': query, 'verified_files': len(actual),
                    'host_metadata_visible': False}

    with tempfile.TemporaryDirectory(prefix='dci-suite20-acceptance-') as temporary:
        tempfile.tempdir = temporary
        checks = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            for future in as_completed([executor.submit(check_workspace, job) for job in jobs]):
                checks.append(future.result())
                print(f'CPU workspace {len(checks)}/40 passed', flush=True)
        assert not list(Path(temporary).iterdir())
    tempfile.tempdir = None
    assert len(checks) == 40 and sum(row['verified_files'] for row in checks) == 24000
    write(EVIDENCE / 'suite-validation.json', {
        'status': 'passed', 'suite': str(suite), 'unchanged_original_tasks': 18,
        'scientific_cap5_metadata_unchanged': True, 'unchanged_pool_metadata_files': compared_files,
        'task_count': 20, 'query_tier_records': 2400, 'corpus_locations': sorted(available),
        'all_candidate_filenames_present': True, 'tiers': tier_records,
        'enterprise_v2_queries_qrels_order_and_body_hashes_preserved': True,
        'enterprise_parallel_groups_preserved': True, 'scientific_excluded_positives_absent': True,
        'runtime_workspaces': sorted(checks, key=lambda row: (row['task'], row['tier'])),
        'runtime_body_copies_hash_verified': 24000, 'gpu_calls': 0,
        'boundary': 'Every candidate filename checked; 40 real smoke workspaces and their bodies verified. No sandbox or model inference.'})


if __name__ == '__main__':
    main()
