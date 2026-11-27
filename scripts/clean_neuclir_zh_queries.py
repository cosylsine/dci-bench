#!/usr/bin/env python3
"""Apply an auditable content review to cached NeuCLIR Chinese drafts, offline.

The output is a candidate/annotation handoff, never benchmark gold. This stage
accepts complete, parseable v2 drafts, skips and schema/length rejections; raw
transport/JSON/truncation failures need a separate review. Source runs, corpora
and existing outputs are read-only. A new output directory is required.
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import difflib
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import sample_query_splits
from scripts.generate_neuclir_zh_queries import parse_response, validate_draft


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).casefold()).strip()


def normalize_document(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text).casefold())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def clean(args):
    source = args.run_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise ValueError(f'Output already exists; preserve it and choose a new version: {output}')
    if source == output or source in output.parents:
        raise ValueError('Output must be outside the immutable generation run')
    manifest = json.loads((source / 'manifest.json').read_text())
    review = json.loads(args.review.read_text())
    if Path(review['source_run']).resolve() != source:
        raise ValueError('Content review belongs to another source run')
    if review['source_manifest_sha256'] != sha256(source / 'manifest.json'):
        raise ValueError('Source manifest changed since content review')
    if sha256(source / 'requests.jsonl') != manifest['requests_sha256']:
        raise ValueError('Requests no longer match the source manifest')
    requests = read_jsonl(source / 'requests.jsonl')
    decisions = review['items']
    if len(requests) != manifest['count'] or sorted(x['number'] for x in decisions) != list(range(1, len(requests) + 1)):
        raise ValueError('Review must account for every request exactly once')
    allowed = {'keep', 'edit', 'hold', 'skip'}
    for item in decisions:
        if item['decision'] not in allowed or not item['reason'].strip():
            raise ValueError(f'Invalid review decision: {item}')
        if (item['decision'] == 'edit') != ('replacement_draft' in item):
            raise ValueError('Only edit decisions must contain a replacement_draft')
    by_number = {row['number']: row for row in decisions}
    prior_drafts = {row['response_file']: row for row in read_jsonl(source / 'drafts.jsonl')}
    rejection_path = source / 'rejected.jsonl'
    prior_rejected = {row['request_index']: row for row in read_jsonl(rejection_path)} if rejection_path.is_file() else {}
    if len(prior_drafts) + len(prior_rejected) != len(requests):
        raise ValueError('Original drafts/rejections do not cover all requests')
    expected_responses = {f'{index:04d}.json' for index in range(len(requests))}
    if {p.name for p in (source / 'responses').glob('*.json')} != expected_responses:
        raise ValueError('Unexpected or missing response files')
    input_paths = [source / name for name in ('manifest.json', 'requests.jsonl', 'drafts.jsonl')]
    if rejection_path.is_file():
        input_paths.append(rejection_path)
    input_paths += sorted((source / 'responses').glob('*.json'))
    input_hashes = {str(path): sha256(path) for path in input_paths}
    reviewed_hashes = {str(source / path): digest for path, digest in review['source_input_sha256'].items()}
    if input_hashes != reviewed_hashes:
        raise ValueError('Generation artifacts changed since the frozen content review')
    candidates, excluded, edits, audit_rows, documents = [], [], [], [], []
    original_counts, usage = Counter(), Counter()
    for index, request in enumerate(requests):
        doc = json.loads(request['messages'][1]['content'])['reference_document']
        response_path = source / 'responses' / f'{index:04d}.json'
        response = parse_response(response_path.read_bytes())
        if response['choices'][0]['finish_reason'] != 'stop':
            raise ValueError(f'Incomplete response: {response_path}')
        original = json.loads(response['choices'][0]['message']['content'])
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            usage[key] += response['usage'][key]
        raw_error = None
        try:
            validate_draft(original, doc)
        except ValueError as error:
            raw_error = str(error)
        if index in prior_rejected:
            if raw_error != prior_rejected[index]['error']:
                raise ValueError(f'Rejection no longer matches response {index}')
            raw_status = 'rejected'
            saved = prior_rejected[index]
        else:
            if raw_error:
                raise ValueError(f'Unexpected invalid original draft {index}: {raw_error}')
            saved = prior_drafts[f'responses/{index:04d}.json']
            if saved['draft'] != original:
                raise ValueError(f'Saved draft differs from response {index}')
            raw_status = original['status']
        if saved['seed_doc_ids'] != [doc['doc_id']] or saved['usage'] != response['usage'] or saved['returned_model'] != response['model']:
            raise ValueError(f'Original output metadata differs from response {index}')
        original_counts[raw_status] += 1
        decision = by_number[index + 1]
        if original['status'] == 'skip' and decision['decision'] != 'skip':
            raise ValueError('Model skips need new authoring, not an automatic promotion')
        if original['status'] != 'skip' and decision['decision'] == 'skip':
            raise ValueError('Use hold for content exclusions; skip records model skips')
        query_id = f"nctzh-{manifest['requests_sha256'][:12]}-{index:04d}"
        row = {
            'id': query_id, 'number': index + 1, 'request_index': index,
            'seed_doc_ids': [doc['doc_id']], 'discipline': doc['discipline'],
            'category': doc['category'], 'query_origin': manifest['query_origin'],
            'review_status': 'assistant_content_reviewed_pending_independent_human_review',
            'qrels_status': 'not_created', 'positive_count': None,
            'response_file': str(response_path), 'response_sha256': input_hashes[str(response_path)],
            'returned_model': response['model'], 'usage': response['usage'],
            'raw_validation_status': raw_status, 'decision': decision['decision'],
            'review_reason': decision['reason'], 'original_draft': original,
        }
        cleaned = decision.get('replacement_draft', original)
        if decision['decision'] in ('keep', 'edit'):
            if cleaned['status'] != 'ok':
                raise ValueError('Only successful drafts can become candidates')
            validate_draft(cleaned, doc)
            if any(len(cleaned[field]) > 2 for field in ('inclusion_criteria', 'exclusion_criteria')):
                raise ValueError(f'At most two criteria per field: number={index + 1}')
            conditions = [item['condition'] for item in cleaned['requirements']]
            if any(a in b or b in a for i, a in enumerate(conditions) for b in conditions[i + 1:]):
                raise ValueError(f'Nested condition text needs review: number={index + 1}')
            if decision['decision'] == 'edit':
                changed = {key: {'before': original.get(key), 'after': value} for key, value in cleaned.items() if original.get(key) != value}
                if not changed:
                    raise ValueError(f'Edit has no changes: number={index + 1}')
                edits.append({'id': query_id, 'number': index + 1, 'reason': decision['reason'], 'changed_fields': changed})
            row['draft'] = deepcopy(cleaned)
            candidates.append(row)
        else:
            excluded.append(row)
        audit_rows.append(deepcopy(row))
        documents.append(doc)

    # Verify seed identity against the pinned distribution and count unique units.
    corpus = args.raw_dir / 'csl/data/csl.jsonl.gz'
    if sha256(corpus) != manifest['corpus_sha256']:
        raise ValueError('Pinned corpus hash mismatch')
    receipt_path = args.raw_dir / 'source_manifest.json'
    source_receipt = json.loads(receipt_path.read_text())
    provenance_hashes = {str(receipt_path): sha256(receipt_path)}
    for entry in source_receipt['files']:
        path = args.raw_dir / entry['path']
        provenance_hashes[str(path)] = sha256(path)
        if provenance_hashes[str(path)] != entry['sha256']:
            raise ValueError(f"Pinned source file changed: {entry['path']}")
    seed_by_id = {doc['doc_id']: doc for doc in documents}
    seen_ids, content_counts, normalized_counts = set(), Counter(), Counter()
    seed_aliases = defaultdict(list)
    seed_digests = {doc['doc_id']: hashlib.sha256(normalize_document(doc['title'] + '\n' + doc['abstract']).encode()).hexdigest() for doc in documents}
    seed_digest_set = set(seed_digests.values())
    seen_seeds, blank_rows, source_rows = set(), 0, 0
    for line in gzip.open(corpus, 'rt', encoding='utf-8'):
        doc = json.loads(line)
        source_rows += 1
        if doc['doc_id'] in seen_ids:
            raise ValueError('Corpus contains duplicate document IDs')
        seen_ids.add(doc['doc_id'])
        blank_rows += not doc['title'].strip() or not doc['abstract'].strip()
        text = doc['title'] + '\n' + doc['abstract']
        content_counts[hashlib.sha256(text.encode()).hexdigest()] += 1
        digest = hashlib.sha256(normalize_document(text).encode()).hexdigest()
        normalized_counts[digest] += 1
        if digest in seed_digest_set:
            seed_aliases[digest].append(doc['doc_id'])
        if doc['doc_id'] in seed_by_id:
            if any(doc[key] != value for key, value in seed_by_id[doc['doc_id']].items()):
                raise ValueError(f"Seed document differs from pinned corpus: {doc['doc_id']}")
            seen_seeds.add(doc['doc_id'])
    if seen_seeds != set(seed_by_id):
        raise ValueError('One or more seed documents are missing from the source corpus')

    # Duplicate queries are represented once; equivalent/source-alias groups stay
    # on one side of the provisional split. These are candidate groups, not qrels.
    query_texts, unique_candidates, duplicate_rows = {}, [], []
    for row in candidates:
        key = normalize(row['draft']['query'])
        if key in query_texts:
            duplicate_rows.append({**deepcopy(row), 'dedup_status': 'removed_duplicate', 'duplicate_of': query_texts[key], 'exclusion_reason': 'Normalized duplicate query'})
        else:
            query_texts[key] = row['id']
            unique_candidates.append(row)
    candidates = unique_candidates
    excluded += duplicate_rows
    retained_ids = {row['id'] for row in candidates}
    for edit in edits:
        edit['retained_after_dedup'] = edit['id'] in retained_ids
    groups = [{row['id']} for row in candidates]
    by_seed_digest = defaultdict(set)
    by_number_id = {row['number']: row['id'] for row in candidates}
    for row in candidates:
        by_seed_digest[seed_digests[row['seed_doc_ids'][0]]].add(row['id'])
    relationships = list(by_seed_digest.values())
    for numbers in review.get('equivalent_groups', []):
        if len(numbers) < 2 or len(set(numbers)) != len(numbers) or any(type(number) is not int or number not in by_number_id for number in numbers):
            raise ValueError(f'Equivalent groups require distinct retained candidate numbers: {numbers}')
        relationships.append({by_number_id[number] for number in numbers})
    for relationship in relationships:
        matches = [group for group in groups if group & relationship]
        if matches:
            merged = set().union(*matches)
            groups = [group for group in groups if not group & relationship] + [merged]
    group_map = {query_id: 'nctzh-group-' + hashlib.sha256('\n'.join(sorted(group)).encode()).hexdigest()[:20] for group in groups for query_id in group}
    for row in candidates:
        row['equivalence_group'] = group_map[row['id']]
    splits = sample_query_splits(candidates, seed=42, task_id='scientific_zh', group_key='equivalence_group') if len(candidates) >= 60 else None
    if splits:
        selected = set(splits['dev']) | set(splits['test'])
        splits['reserve'] = sorted(row['id'] for row in candidates if row['id'] not in selected)

    # Local overlap checks include every task in the current frozen suite, the
    # prompt-development pilot, and official translated topics (reference only).
    references = []
    for path in sorted((args.reference_suite / 'tasks').glob('*/full/metadata/*/queries.jsonl')):
        references += [{'origin': str(path), 'id': row['_id'], 'text': row['text']} for row in read_jsonl(path)]
    pilot = source.parent / 'pilot20_api_v1_11191825_promptv2'
    pilot_requests = read_jsonl(pilot / 'requests.jsonl')
    pilot_doc_ids = {json.loads(req['messages'][1]['content'])['reference_document']['doc_id'] for req in pilot_requests}
    references += [{'origin': str(pilot / 'drafts.jsonl'), 'id': row['id'], 'text': row['draft']['query']} for row in read_jsonl(pilot / 'drafts.jsonl') if row['draft']['status'] == 'ok']
    for line in (args.raw_dir / 'tech/data/zho.tsv').read_text().splitlines():
        query_id, text = line.split('\t', 1)
        references.append({'origin': 'official_translated_topic_reference_only', 'id': query_id, 'text': text})
    if not references or not (args.reference_suite / 'manifest.json').is_file():
        raise ValueError('Required local overlap references are unavailable')
    reference_inputs = sorted(set(Path(row['origin']) for row in references if row['origin'] != 'official_translated_topic_reference_only'))
    reference_inputs += [args.reference_suite / 'manifest.json', pilot / 'requests.jsonl']
    reference_hashes = {str(path): sha256(path) for path in reference_inputs}
    ref_by_text = defaultdict(list)
    for row in references:
        ref_by_text[normalize(row['text'])].append({'origin': row['origin'], 'id': row['id']})
    overlaps = [{'number': row['number'], 'matches': ref_by_text[normalize(row['draft']['query'])]} for row in candidates if normalize(row['draft']['query']) in ref_by_text]
    title_overlaps = [{'number': row['number'], 'matches': ref_by_text[normalize(seed_by_id[row['seed_doc_ids'][0]]['title'])]} for row in candidates if normalize(seed_by_id[row['seed_doc_ids'][0]]['title']) in ref_by_text]
    similarities = []
    for i, row in enumerate(candidates):
        for other in candidates[i + 1:]:
            score = difflib.SequenceMatcher(None, normalize(row['draft']['query']), normalize(other['draft']['query']), autojunk=False).ratio()
            similarities.append({'numbers': [row['number'], other['number']], 'query_character_similarity': round(score, 4)})
    blockers = [
        'New queries have no independently human-verified qrels; seed documents are authoring evidence only.',
        'The 1–10 canonical positive-document condition is unverified for every query; no positives may be dropped to meet it.',
        'Lite200/Full1000 pools, hard-candidate relevance coverage and positive containment are not yet constructed or audited.',
        'Queries remain LLM-authored supplementary candidates under the existing native-human-main-set policy.',
        'The distributed corpus lacks paper authors/institutions, years and DOIs; missing provenance fields remain unresolved.',
    ]
    readiness = {
        'status': 'cleaned_candidates_pending_relevance_annotation',
        'raw_responses': len(requests), 'raw_validation_counts': dict(original_counts),
        'review_counts': dict(Counter(item['decision'] for item in decisions)),
        'duplicates_removed': len(duplicate_rows), 'cleaned_candidates': len(candidates),
        'equivalence_groups': len(groups), 'edited_candidates': sum(row['decision'] == 'edit' for row in candidates),
        'rescued_original_rejections': [row['number'] for row in candidates if row['raw_validation_status'] == 'rejected'],
        'query_count_sufficient_for_60': len(candidates) >= 60,
        'provisional_split_feasible': splits is not None,
        'provisional_split_scope': 'This candidate batch only; final global group assignment follows source acceptance and qrels filtering.',
        'split_counts': {key: len(ids) for key, ids in (splits or {}).items()},
        'smoke_is_subset_of_dev': bool(splits and set(splits['smoke']).issubset(splits['dev'])),
        'independently_label_verified_queries': 0, 'formally_eligible_queries': 0,
        'positive_count_distribution': None, 'ready_for_formal': False,
        'query_origin': manifest['query_origin'], 'reviewer': 'assistant_content_review_not_expert_gold',
        'blockers': blockers,
        'query_lengths': {'min': min(len(row['draft']['query']) for row in candidates), 'max': max(len(row['draft']['query']) for row in candidates)},
        'disciplines': dict(Counter(row['discipline'] for row in candidates)),
        'need_types': dict(Counter(row['draft']['need_type'] for row in candidates)),
        'original_generation_usage': dict(usage), 'new_api_calls': 0,
    }
    corpus_audit = {
        'path': str(corpus), 'sha256': manifest['corpus_sha256'], 'source_manifest_sha256': provenance_hashes[str(receipt_path)],
        'parent_documents': source_rows, 'retrieval_unit_definition': 'one distributed CSL title+abstract record',
        'unique_document_ids': len(seen_ids), 'blank_title_or_abstract_rows': blank_rows,
        'unique_exact_title_abstract': len(content_counts),
        'unique_normalized_title_abstract': len(normalized_counts),
        'normalization': 'NFKC + casefold + remove whitespace; preserve punctuation/operators and original scientific text',
        'normalized_duplicate_groups': sum(count > 1 for count in normalized_counts.values()),
        'seed_documents_verified': len(seen_seeds),
        'seed_aliases': {doc_id: seed_aliases[digest] for doc_id, digest in seed_digests.items()},
        'scientific_domain_qualified_corpus_count': None,
        'note': 'Raw-unit counts establish corpus scale only; domain filtering and qrels/pool eligibility remain pending.',
    }
    overlap_audit = {
        'reference_query_count': len(references), 'reference_input_sha256': reference_hashes,
        'query_normalization': 'NFKC + casefold + collapse whitespace; preserve punctuation and mathematical operators',
        'normalized_exact_query_matches': overlaps, 'seed_title_matches_historical_queries': title_overlaps,
        'pilot20_seed_doc_overlap': sorted(set(seed_by_id) & pilot_doc_ids),
        'top_20_candidate_similarity_pairs': sorted(similarities, key=lambda pair: pair['query_character_similarity'], reverse=True)[:20],
        'manual_equivalent_groups': review.get('equivalent_groups', []),
        'scope': 'All frozen-suite query texts + pilot20 v2 + official zho topics; normalized lexical checks plus assistant candidate review, not exhaustive cross-corpus semantic decontamination.',
    }
    for path, expected in input_hashes.items():
        if sha256(Path(path)) != expected:
            raise ValueError(f'Source changed during cleaning: {path}')

    output.mkdir(parents=True)
    write_jsonl(output / 'candidates.jsonl', candidates)
    write_jsonl(output / 'queries.jsonl', [{'_id': row['id'], 'text': row['draft']['query']} for row in candidates])
    write_jsonl(output / 'excluded.jsonl', excluded)
    write_jsonl(output / 'reviews.jsonl', audit_rows)
    write_jsonl(output / 'edits.jsonl', edits)
    write_jsonl(output / 'seed_documents.jsonl', documents)
    write_json(output / 'content_review.json', review)
    write_json(output / 'readiness.json', readiness)
    write_json(output / 'corpus_audit.json', corpus_audit)
    write_json(output / 'overlap_audit.json', overlap_audit)
    write_json(output / 'source_manifest.json', source_receipt)
    write_json(output / 'provisional_splits.json', {'status': 'provisional_pending_qrels_and_source_acceptance', 'seed': 42, 'smoke_is_subset_of': 'dev', 'query_ids': splits})
    if splits:
        (output / 'provisional_splits').mkdir()
        by_id = {row['id']: row for row in candidates}
        for split, ids in splits.items():
            write_jsonl(output / 'provisional_splits' / f'{split}.jsonl', [{'_id': query_id, 'text': by_id[query_id]['draft']['query']} for query_id in ids])
    readme = f"""# NeuCLIR 中文生成需求清洗

清洗候选 {len(candidates)} 条；编辑 {len(edits)} 条；排除/暂缓 {len(excluded)} 条。
smoke 是 dev 子集；60 道独立题足以做数量划分。
当前划分：{readiness['split_counts']}，seed=42，仅为标注准备/划分可行性示例。

`queries.jsonl` 只含问题；`candidates.jsonl` 含私有编写证据与审核信息。
`seed_documents.jsonl` 是原始种子摘要，不是候选池或已确认正例。
`edits.jsonl` 保存逐字段修改；`excluded.jsonl` 和 `reviews.jsonl` 保留全部去向。
`readiness.json`、`corpus_audit.json`、`overlap_audit.json` 记录验收边界。

还没有新问题的人工复核 qrels，不能判定每题1–10正例或正式冻结。
先完成独立相关性标注和裁决，再整体剔除正例超限题、按同一seed重做划分、构造并验收Lite200/Full1000。
LLM编写来源不变；现有原生人工主集政策和论文元数据缺口仍需处理。
原始响应、原始语料、旧题集和历史结果均未改写。没有调用生成API或运行GPU评测。
"""
    with (output / 'README.md').open('x', encoding='utf-8') as stream:
        stream.write(readme)
    output_hashes = {str(path.relative_to(output)): sha256(path) for path in sorted(output.rglob('*')) if path.is_file()}
    write_json(output / 'manifest.json', {
        'schema_version': 'neuclir-zh-cleaned-candidates-v1', 'source_run': str(source),
        'script_sha256': sha256(Path(__file__)), 'authoring_validator_sha256': sha256(ROOT / 'scripts/generate_neuclir_zh_queries.py'),
        'split_implementation_sha256': sha256(ROOT / 'dci_bench/data/benchmark_v2.py'),
        'review_file': str(args.review.resolve()), 'review_sha256': sha256(args.review),
        'input_sha256': input_hashes, 'provenance_input_sha256': provenance_hashes, 'output_sha256': output_hashes,
        'source_files_unchanged': True, 'ready_for_formal': False,
    })
    write_json(output / '_COMPLETE.json', {'status': readiness['status'], 'manifest_sha256': sha256(output / 'manifest.json'), 'ready_for_formal': False})
    return readiness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, default=Path('/mnt/afs2/202611/embedding_models/dci-bench/raw_data/neuclirtech_zh_20261119'))
    parser.add_argument('--reference-suite', type=Path, default=Path('/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261116_pos10_v1'))
    args = parser.parse_args()
    print(json.dumps(clean(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
