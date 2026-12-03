#!/usr/bin/env python3
"""Assemble the accepted 18-task selection and two translated Chinese tasks."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from dci_bench.data.benchmark_v2 import (
    _manifest_sha256, _tier_suite, audit_benchmark_v2,
    load_benchmark_config, sha256_file, stable_json_sha256,
)

DATA = Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data')
BASE = DATA / 'benchmark_v2_20261130_enc_v1'
SCIENCE = DATA / 'neuclirtech_zh_pilot_20261201/cap5_gain3_v1/suite'
TRANSLATION = DATA / 'enterprise_zh_hymt3_20261202/translated_revised_v2_20261203'
DEFAULT_OUTPUT = DATA / 'benchmark_v2_20261203_20tasks_v1'
EVIDENCE = REPO / 'results/implementation/20261203-benchmark20-v1'
REVIEW = REPO / 'results/analysis/enterprise-zh-full-alert-review-20261203'
SOURCE_ID = 'wixqa_expertwritten_hymt3_zh_revised_v2'


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f'Refusing to overwrite existing suite: {output}')
    for source in (BASE, SCIENCE, TRANSLATION):
        if output.is_relative_to(source.resolve()):
            raise SystemExit(f'Output must be outside its source: {source}')

    parent = read(BASE / 'manifest.json')
    science = read(SCIENCE / 'manifest.json')
    old_tasks = sorted(set(parent['tasks']) - {'enterprise_zh', 'scientific_zh'})
    assert len(old_tasks) == 18
    audit_benchmark_v2(BASE, task_ids=old_tasks)
    audit_benchmark_v2(SCIENCE, task_ids=['scientific_zh'])
    assert read(REVIEW / 'independent_validation.json')['status'] == 'pass'
    review = read(REVIEW / 'review_report.json')
    assert review['unresolved_review_items'] == 0 and review['positive_documents_reviewed_total'] == 75
    assert read(REPO / 'results/neuclirtech_zh_pilot_20261201/cap5_gain3_v1/acceptance.json')['status'] == 'passed'

    expected_files = {}
    for line in (TRANSLATION / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        expected_files[name] = digest
    assert set(expected_files) | {'SHA256SUMS'} == {
        p.relative_to(TRANSLATION).as_posix() for p in TRANSLATION.rglob('*') if p.is_file()}
    for name, digest in expected_files.items():
        assert sha256_file(TRANSLATION / name) == digest, name
    translated = read(TRANSLATION / 'metadata.json')
    english = parent['tasks']['enterprise_en']
    assert translated['splits'] == english['query_ids']
    assert translated['query_groups'] == english['query_groups']
    queries = [json.loads(line) for line in (TRANSLATION / 'queries.jsonl').read_text().splitlines()]
    query_map = {row['_id']: row for row in queries}
    assert len(queries) == len(query_map) == 60
    selected_ids = sorted(query_map)
    assert set(selected_ids) == set(english['query_ids']['dev'] + english['query_ids']['test'])
    for qid, row in query_map.items():
        assert row['parallel_group_id'] == english['query_groups'][qid]
        assert row['provenance'] == 'translated' and row['source_query_id'] == qid

    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    print(f'Building metadata in {stage}', flush=True)
    for task in old_tasks:
        shutil.copytree(BASE / 'tasks' / task, stage / 'tasks' / task)
    shutil.copytree(SCIENCE / 'tasks/scientific_zh', stage / 'tasks/scientific_zh')
    config = deepcopy(load_benchmark_config(BASE / 'config.json'))
    config['sources']['scientific_zh'] = deepcopy(
        load_benchmark_config(SCIENCE / 'config.json')['sources']['scientific_zh'])
    config['sources']['enterprise_zh'] = {
        'status': 'eligible', 'candidates': [{
            'source_id': SOURCE_ID, 'source_family': 'WixQA', 'provenance': 'translated',
            'role': 'explicitly_accepted_translation',
            'evidence': str(REVIEW / 'review_report.json'),
            'translation_revision': translated['translation_revision']['id'],
        }],
    }
    config['provenance_policy']['translated_is_supplementary'] = False
    config['provenance_policy']['accepted_translated_tasks'] = ['enterprise_zh', 'scientific_zh']
    config['provenance_policy']['translation_acceptance_evidence'] = str(EVIDENCE / 'integration-complete.json')
    write(stage / 'config.json', config)

    source_pool = stage / 'source_inputs/enterprise_zh'
    source_metadata = source_pool / 'metadata/enterprise_zh'
    inventory = {}
    for path in sorted((TRANSLATION / 'corpus').glob('*.md')):
        alias = path.stem
        inventory[f'workspaces/enterprise_zh/corpus/{path.name}'] = {
            'alias': alias, 'original_id': translated['source_doc_ids'][alias],
            'bytes': path.stat().st_size, 'sha256': expected_files[f'corpus/{path.name}'],
        }
    assert len(inventory) == 6083
    # Short IDs were assigned over the complete English source. Keep that
    # canonical map even though only the selected 6,083 bodies were translated.
    mapping = read(BASE / 'tasks/enterprise_en/full/metadata/enterprise_en/source_doc_ids.json')
    assert len(mapping) == 6221
    assert all(mapping[alias] == original for alias, original in translated['source_doc_ids'].items())
    write(source_metadata / 'file_inventory.json', inventory)
    source_manifest_hash = sha256_file(TRANSLATION / 'revision_manifest.json')
    source_inventory_hash = sha256_file(source_metadata / 'file_inventory.json')
    source_identity = {
        'queries_hash': stable_json_sha256(sorted(queries, key=lambda row: row['_id'])),
        'corpus_files_sha256': stable_json_sha256({row['alias']: row['sha256'] for row in inventory.values()}),
        'source_doc_ids_hash': stable_json_sha256(mapping),
        'source_manifest_sha256': source_manifest_hash,
        'source_inventory_sha256': source_inventory_hash,
    }
    write(source_metadata / 'source_identity.json', source_identity)
    write(source_metadata / 'acceptance.json', {
        'source_export': str(TRANSLATION), 'source_revision_manifest_sha256': source_manifest_hash,
        'review_report_sha256': sha256_file(REVIEW / 'review_report.json'),
        'acceptance': 'user_requested_evaluation_adoption_20261203',
        'provenance': 'translated', 'translation_model': translated['translation_model'],
        'translation_model_revision': translated['translation_model_revision'],
        'original_dataset_revision': translated['dataset_revision'],
        'qrels_policy': 'inherit_english_grades_after_query_and_all_positive_document_review',
        'pool_policy': translated['pool_policy'],
        'translation_export_left_immutable': True,
        'full_corpus_sentence_review': False,
    })
    source_manifest = {
        'dataset': translated['dataset'], 'revision': translated['translation_revision']['id'],
        'resolved_revision': translated['translation_revision']['id'],
        'source_manifest_sha256': source_manifest_hash,
        'source_inventory_sha256': source_inventory_hash,
        'task_instruction': '', 'document_id_policy': 'short-document-id-v1',
    }
    task_row = deepcopy(english)
    task_row.update(task='enterprise_zh', language='zh', source_id=SOURCE_ID,
                    source_task='enterprise_zh', source_english_task='enterprise_en',
                    source_manifest_sha256=source_manifest_hash,
                    source_identity=source_identity, provenance='translated',
                    eligible_query_count=60, excluded_query_count=0, dedup_excluded_count=0,
                    overflow_excluded_count=0, exclusions=[],
                    sampling_input_digest=source_identity['queries_hash'], pools={})
    full_metadata = BASE / 'tasks/enterprise_en/full/metadata/enterprise_en'
    full_records = read(full_metadata / 'candidate_pools.json')['pools']
    assert translated['qrels'] == read(full_metadata / 'qrels.json')
    assert translated['original_qrels'] == read(full_metadata / 'original_qrels.json')
    for tier, capacity in (('lite', 200), ('full', 1000)):
        old_metadata = BASE / f'tasks/enterprise_en/{tier}/metadata/enterprise_en'
        records = read(old_metadata / 'candidate_pools.json')['pools']
        assert {qid: row['candidate_doc_ids'] for qid, row in records.items()} == translated['candidate_pools'][tier]
        selection = deepcopy(read(old_metadata / 'manifest.json')['sampling'])
        selection['english_source_manifest_sha256'] = selection.pop('full_source_manifest_sha256')
        selection['english_pool_manifest_sha256'] = selection.pop('full_pool_manifest_sha256')
        selection.update(source_id=SOURCE_ID, provenance='translated', source_family='WixQA',
                         translation_revision=translated['translation_revision']['id'],
                         source_english_task='enterprise_en',
                         split_policy='reuse_english_split_and_parallel_groups')
        pool = _tier_suite(
            stage, task='enterprise_zh', tier=tier, capacity=capacity, query_ids=selected_ids,
            query_map=query_map, qrels=translated['qrels'], original_qrels=translated['original_qrels'],
            source_doc_ids=mapping, full_records=full_records, selected_records=records,
            source_manifest=source_manifest, source_identity=source_identity,
            source_corpus=TRANSLATION / 'corpus', source_pool_root=source_pool,
            task_selection=selection,
        )
        marker_path = pool / 'shared_corpus.json'
        marker = read(marker_path)
        marker['source_pool'] = str(output / source_pool.relative_to(stage))
        write(marker_path, marker)
        completion_path = pool / 'metadata/enterprise_zh/_COMPLETE.json'
        completion = read(completion_path)
        completion['shared_corpus_sha256'] = sha256_file(marker_path)
        write(completion_path, completion)
        task_row['pools'][tier] = {
            'suite': pool.relative_to(stage).as_posix(), 'capacity': capacity,
            'profile': f'document-pool-v2-{tier}', 'query_ids': selected_ids,
            'pool_sha256': sha256_file(completion_path),
        }

    manifest = deepcopy(parent)
    manifest['tasks']['enterprise_zh'] = task_row
    manifest['tasks']['scientific_zh'] = deepcopy(science['tasks']['scientific_zh'])
    manifest['status'] = 'ready'
    manifest['ready_for_formal'] = True
    inputs = {
        'base18': {'path': str(BASE), 'manifest_sha256': sha256_file(BASE / 'manifest.json')},
        'scientific_zh': {'path': str(SCIENCE), 'manifest_sha256': sha256_file(SCIENCE / 'manifest.json')},
        'enterprise_zh': {'path': str(TRANSLATION), 'revision_manifest_sha256': source_manifest_hash,
                          'sha256sums_sha256': sha256_file(TRANSLATION / 'SHA256SUMS')},
    }
    manifest['config_identity'] = {
        'config_sha256': stable_json_sha256(config),
        'assembly_inputs_sha256': stable_json_sha256(inputs),
    }
    manifest['assembly'] = {
        'version': 'accepted-20-tasks-20261203-v1', 'inputs': inputs,
        'unchanged_tasks': old_tasks, 'translated_tasks': ['enterprise_zh', 'scientific_zh'],
        'selection_policy': 'reuse_frozen_base18_and_scientific_splits; enterprise_zh_reuses_enterprise_en',
        'data_adoption_authorization': 'user_request_20261203',
        'model_evaluation_executed': False,
    }
    manifest['sampling']['input_digest'] = stable_json_sha256({
        task: row['sampling_input_digest'] for task, row in manifest['tasks'].items()})
    manifest['overall_sha256'] = _manifest_sha256(manifest)
    write(stage / 'manifest.json', manifest)
    write(stage / 'benchmark-manifest.json', manifest)
    write(stage / 'assembly_inputs.json', inputs)
    audit = audit_benchmark_v2(stage)
    assert len(audit['ready_tasks']) == 20 and not audit['blocked_tasks']
    write(stage / 'assessment.json', {
        'status': 'accepted', 'ready_for_formal': True, 'task_count': 20,
        'audit': audit, 'boundary': 'data acceptance; no GPU, sandbox or model evaluation claim',
    })
    stage.rename(output)
    audit_benchmark_v2(output)
    write(EVIDENCE / 'build.json', {'suite': str(output), 'audit': audit,
        'builder_sha256': sha256_file(Path(__file__)), 'unchanged_tasks': old_tasks,
        'translation_manifest_sha256': source_manifest_hash, 'model_calls': 0})
    print(json.dumps({'suite': str(output), 'ready_tasks': len(audit['ready_tasks'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
