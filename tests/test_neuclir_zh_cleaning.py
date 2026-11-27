"""Offline integrity checks for the candidate-cleaning handoff."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from scripts import clean_neuclir_zh_queries as cleaner


class CleaningTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / 'working/run'
        (source / 'responses').mkdir(parents=True)
        raw = root / 'raw'
        (raw / 'csl/data').mkdir(parents=True)
        (raw / 'tech/data').mkdir(parents=True)
        (raw / 'tech/data/zho.tsv').write_text('old-topic\t旧翻译题目\n')
        requests, drafts, docs, items = [], [], [], []
        usage = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}
        for index in range(65):
            doc = {'doc_id': f'seed-{index:03d}', 'title': f'种子文献标题{index:03d}',
                   'abstract': f'研究对象为材料{index:03d}。比较不同温度条件下材料结构变化，并分析实验测量误差。',
                   'keywords': ['材料'], 'category': '工学', 'discipline': '材料科学'}
            draft = {'status': 'ok', 'need_type': 'condition_effect',
                     'query': f'希望查找材料{index:03d}在不同温度条件下结构变化的实验研究，并考察实验测量误差，以便理解材料结构变化的实验依据。',
                     'requirements': [{'condition': '不同温度条件下结构变化', 'evidence_quote': '比较不同温度条件下材料结构变化'},
                                      {'condition': '实验测量误差', 'evidence_quote': '并分析实验测量误差'}],
                     'inclusion_criteria': ['报告结构变化及实验测量误差'],
                     'exclusion_criteria': ['仅共享主题词而未研究相关关系']}
            if index == 64:
                draft = {'status': 'skip', 'reason': '模拟材料不足'}
            response = {'model': 'fixture-model', 'choices': [{'message': {'content': json.dumps(draft, ensure_ascii=False)}, 'finish_reason': 'stop'}], 'usage': usage}
            cleaner.write_json(source / 'responses' / f'{index:04d}.json', response)
            requests.append({'messages': [{'role': 'system', 'content': 'fixture'}, {'role': 'user', 'content': json.dumps({'reference_document': doc}, ensure_ascii=False)}]})
            drafts.append({'id': f'original-{index}', 'response_file': f'responses/{index:04d}.json', 'draft': draft, 'seed_doc_ids': [doc['doc_id']], 'usage': usage, 'returned_model': 'fixture-model'})
            docs.append(doc)
            item = {'number': index + 1, 'decision': 'keep', 'reason': '模拟内容审核通过'}
            if index == 0:
                item.update(decision='edit', reason='删除多余语气词', replacement_draft=deepcopy(draft))
                item['replacement_draft']['query'] = draft['query'].replace('希望查找', '查找', 1)
            elif index == 63:
                item.update(decision='hold', reason='模拟证据不足')
            elif index == 64:
                item.update(decision='skip', reason='保留模型主动skip')
            items.append(item)
        cleaner.write_jsonl(source / 'requests.jsonl', requests)
        cleaner.write_jsonl(source / 'drafts.jsonl', drafts)
        cleaner.write_jsonl(source / 'rejected.jsonl', [])
        corpus = raw / 'csl/data/csl.jsonl.gz'
        with gzip.open(corpus, 'wt', encoding='utf-8') as stream:
            for doc in docs:
                stream.write(json.dumps(doc, ensure_ascii=False) + '\n')
        cleaner.write_json(source / 'manifest.json', {'count': 65, 'requests_sha256': cleaner.sha256(source / 'requests.jsonl'), 'corpus_sha256': cleaner.sha256(corpus), 'query_origin': 'llm_authored_zh_from_native_zh_corpus'})
        cleaner.write_json(raw / 'source_manifest.json', {'files': [{'path': 'csl/data/csl.jsonl.gz', 'sha256': cleaner.sha256(corpus)}, {'path': 'tech/data/zho.tsv', 'sha256': cleaner.sha256(raw / 'tech/data/zho.tsv')}]})
        suite = root / 'reference-suite'
        reference = suite / 'tasks/scientific_zh/full/metadata/scientific_zh'
        reference.mkdir(parents=True)
        cleaner.write_jsonl(reference / 'queries.jsonl', [{'_id': 'old', 'text': '历史问题'}])
        cleaner.write_json(suite / 'manifest.json', {'fixture': True})
        pilot = source.parent / 'pilot20_api_v1_11191825_promptv2'
        pilot.mkdir()
        pilot_doc = dict(docs[0], doc_id='pilot-seed')
        cleaner.write_jsonl(pilot / 'requests.jsonl', [{'messages': [{}, {'content': json.dumps({'reference_document': pilot_doc})}]}])
        cleaner.write_jsonl(pilot / 'drafts.jsonl', [])
        inputs = [source / name for name in ('manifest.json', 'requests.jsonl', 'drafts.jsonl', 'rejected.jsonl')]
        inputs += sorted((source / 'responses').glob('*.json'))
        review = root / 'review.json'
        self.review = {'source_run': str(source), 'source_manifest_sha256': cleaner.sha256(source / 'manifest.json'), 'source_input_sha256': {str(path.relative_to(source)): cleaner.sha256(path) for path in inputs}, 'items': items, 'equivalent_groups': []}
        cleaner.write_json(review, self.review)
        self.args = SimpleNamespace(run_dir=source, output_dir=root / 'cleaned', review=review, raw_dir=raw, reference_suite=suite)

    def test_handoff_preserves_sources_and_keeps_gold_unverified(self):
        result = cleaner.clean(self.args)
        self.assertEqual(result['cleaned_candidates'], 63)
        self.assertEqual(result['review_counts'], {'edit': 1, 'keep': 62, 'hold': 1, 'skip': 1})
        self.assertEqual(result['split_counts'], {'dev': 10, 'test': 50, 'smoke': 1, 'reserve': 3})
        self.assertFalse(result['ready_for_formal'])
        self.assertEqual(result['independently_label_verified_queries'], 0)
        split = json.loads((self.args.output_dir / 'provisional_splits.json').read_text())['query_ids']
        self.assertTrue(set(split['smoke']) <= set(split['dev']))
        self.assertFalse(set(split['dev']) & set(split['test']))
        for relative, digest in self.review['source_input_sha256'].items():
            self.assertEqual(cleaner.sha256(self.args.run_dir / relative), digest)
        manifest = json.loads((self.args.output_dir / 'manifest.json').read_text())
        for relative, digest in manifest['output_sha256'].items():
            self.assertEqual(cleaner.sha256(self.args.output_dir / relative), digest)
        self.assertFalse(list(self.args.output_dir.rglob('*qrels*')))
        self.assertTrue(all(set(row) == {'_id', 'text'} for row in cleaner.read_jsonl(self.args.output_dir / 'queries.jsonl')))
        with self.assertRaisesRegex(ValueError, 'already exists'):
            cleaner.clean(self.args)

    def test_reviewed_response_tampering_is_rejected_before_writing(self):
        response = self.args.run_dir / 'responses/0000.json'
        response.write_text(response.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'changed since the frozen content review'):
            cleaner.clean(self.args)
        self.assertFalse(self.args.output_dir.exists())

    def test_unsupported_edit_is_rejected_before_writing(self):
        self.review['items'][0]['replacement_draft']['requirements'][0]['evidence_quote'] = '不存在的研究证据'
        self.args.review.write_text(json.dumps(self.review, ensure_ascii=False))
        with self.assertRaisesRegex(ValueError, 'verbatim'):
            cleaner.clean(self.args)
        self.assertFalse(self.args.output_dir.exists())

    def test_equivalent_group_does_not_leak_between_dev_and_test(self):
        self.review['equivalent_groups'] = [[1, 2, 3]]
        self.args.review.write_text(json.dumps(self.review, ensure_ascii=False))
        cleaner.clean(self.args)
        split = json.loads((self.args.output_dir / 'provisional_splits.json').read_text())['query_ids']
        rows = cleaner.read_jsonl(self.args.output_dir / 'candidates.jsonl')
        group = {row['id'] for row in rows if row['number'] in (1, 2, 3)}
        self.assertFalse(group & set(split['dev']) and group & set(split['test']))

    def test_dedup_preserves_review_decision_and_edit_history(self):
        self.review['items'][1].update(decision='edit', reason='模拟等价改写', replacement_draft=deepcopy(self.review['items'][0]['replacement_draft']))
        self.args.review.write_text(json.dumps(self.review, ensure_ascii=False))
        result = cleaner.clean(self.args)
        self.assertEqual(result['duplicates_removed'], 1)
        self.assertEqual(result['edited_candidates'], 1)
        reviews = cleaner.read_jsonl(self.args.output_dir / 'reviews.jsonl')
        self.assertEqual(reviews[1]['decision'], 'edit')
        duplicate = next(row for row in cleaner.read_jsonl(self.args.output_dir / 'excluded.jsonl') if row['number'] == 2)
        self.assertEqual(duplicate['decision'], 'edit')
        self.assertEqual(duplicate['dedup_status'], 'removed_duplicate')
        edits = cleaner.read_jsonl(self.args.output_dir / 'edits.jsonl')
        self.assertEqual([edit['retained_after_dedup'] for edit in edits], [True, False])

    def test_equivalent_group_cannot_silently_reference_a_held_query(self):
        self.review['equivalent_groups'] = [[1, 64]]
        self.args.review.write_text(json.dumps(self.review, ensure_ascii=False))
        with self.assertRaisesRegex(ValueError, 'distinct retained candidate numbers'):
            cleaner.clean(self.args)
        self.assertFalse(self.args.output_dir.exists())


if __name__ == '__main__':
    unittest.main()
