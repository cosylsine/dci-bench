"""Offline pipeline contracts; no external API or corpus download."""
import contextlib
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from scripts import generate_neuclir_zh_queries as author


class AuthoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.corpus = self.root / 'csl/data/csl.jsonl.gz'
        self.corpus.parent.mkdir(parents=True)
        self.docs = []
        for i, subject in enumerate(['土壤', '水体', '岩石', '金属']):
            self.docs.append({'doc_id': f'source-document-{i}', 'title': f'{subject}的特定研究文献标题',
                             'abstract': f'研究针对{subject}，分析了不同温度条件下材料结构变化以及实验测量误差。' * 6,
                             'keywords': [subject], 'discipline': ['环境科学', '材料科学'][i % 2],
                             'category': '工学', 'discipline_eng': 'NOT_FOR_PROMPT'})
        with gzip.open(self.corpus, 'wt', encoding='utf-8') as out:
            for doc in self.docs:
                out.write(json.dumps(doc, ensure_ascii=False) + '\n')
        self.digest = hashlib.sha256(self.corpus.read_bytes()).hexdigest()

    def draft(self, doc):
        subject = doc['keywords'][0]
        return {'status': 'ok', 'need_type': 'condition_effect', 'query': f'希望查找关于{subject}在不同温度条件下结构变化的实验研究，需要说明如何测量这种变化，并提供对实验测量误差的分析，以便选择适合的研究方法。',
                'requirements': [{'condition': '温度条件下结构变化', 'evidence_quote': '不同温度条件下材料结构变化'},
                                 {'condition': '实验测量误差', 'evidence_quote': '以及实验测量误差'}],
                'inclusion_criteria': ['报告相关结构变化与测量误差'], 'exclusion_criteria': ['只有结构变化而没有测量误差分析']}

    def invoke(self, *extra):
        args = ['generate', '--raw-dir', str(self.root), '--run-dir', str(self.root / 'run'), '--count', '2', '--model', 'mock-model', *extra]
        with patch('sys.argv', args), patch.object(author, 'CORPUS_SHA', self.digest), contextlib.redirect_stdout(io.StringIO()):
            author.main()

    def test_sampling_deterministic_balanced_and_chinese_only(self):
        docs, stats = author.sample_documents(self.corpus, 2, 42)
        self.assertEqual(docs, author.sample_documents(self.corpus, 2, 42)[0])
        self.assertEqual(len({x['discipline'] for x in docs}), 2)
        self.assertEqual(stats['source_rows'], 4)
        self.assertTrue(all('discipline_eng' not in x for x in docs))

    def test_invalid_evidence_and_schema_rejected(self):
        doc = self.docs[0]
        author.validate_draft(self.draft(doc), doc)
        bad = self.draft(doc)
        bad['requirements'][0]['evidence_quote'] = '一段文献里不存在的引用'
        with self.assertRaisesRegex(ValueError, 'verbatim'):
            author.validate_draft(bad, doc)
        bad = self.draft(doc)
        bad['requirements'][0]['condition'] = '没有出现在问题中的额外条件'
        with self.assertRaises(ValueError):
            author.validate_draft(bad, doc)
        bad = self.draft(doc)
        bad['qrels'] = {doc['doc_id']: 1}
        with self.assertRaisesRegex(ValueError, 'schema'):
            author.validate_draft(bad, doc)
        author.validate_draft({'status': 'skip', 'reason': '材料不足'}, doc)

    def test_v2_requires_selected_type_and_compact_conditions(self):
        doc = self.docs[0]
        bad = self.draft(doc)
        bad['need_type'] = 'auto'
        with self.assertRaisesRegex(ValueError, 'need_type'):
            author.validate_draft(bad, doc)
        bad = self.draft(doc)
        bad['requirements'] *= 2
        with self.assertRaisesRegex(ValueError, 'Two or three'):
            author.validate_draft(bad, doc)

    def test_dry_run_resume_http_and_config_identity(self):
        calls = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, self.headers['Authorization'], body, self.headers.get('User-Agent')))
                doc = json.loads(body['messages'][1]['content'])['reference_document']
                payload = {'model': 'mock-model-version', 'usage': {'total_tokens': 123}, 'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(outer.draft(doc), ensure_ascii=False)}}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
        self.invoke('--api-url', f'http://127.0.0.1:{server.server_port}/v1')
        self.assertEqual(calls, [])
        with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret', 'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1'}):
            self.invoke('--api-url', url, '--execute')
            self.invoke('--api-url', url, '--execute')
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0:2], ('/v1/chat/completions', 'Bearer mock-secret'))
        self.assertEqual(calls[0][3], 'dci-bench-neuclir-authoring/1.0')
        self.assertTrue(all(json.loads(call[2]['messages'][1]['content'])['need_type'] == 'auto' for call in calls))
        rows = [json.loads(line) for line in (self.root / 'run/drafts.jsonl').read_text().splitlines()]
        self.assertTrue(all(x['review_status'] == 'pending' and x['qrels_status'] == 'not_created' for x in rows))
        self.assertTrue(all('qrels' not in x and x['usage']['total_tokens'] == 123 for x in rows))
        self.assertTrue(all(x['need_type'] == x['draft']['need_type'] == 'condition_effect' for x in rows))
        for path in (self.root / 'run').rglob('*'):
            if path.is_file():
                self.assertNotIn('mock-secret', path.read_text())
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.invoke('--api-url', url, '--seed', '43')

    def test_http_error_saved_redacted_and_retryable(self):
        url = 'https://example.invalid/v1/chat/completions'
        self.invoke('--api-url', url)
        for status in (403, 401):
            error = urllib.error.HTTPError(url, status, 'Forbidden',
                                          {'server': 'cloudflare', 'cf-ray': 'mock-ray'},
                                          io.BytesIO(b'error code: 1010 mock-secret'))
            with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret'}), patch.object(author.urllib.request, 'urlopen', side_effect=error) as call:
                with self.assertRaisesRegex(SystemExit, f'HTTP {status}'):
                    self.invoke('--api-url', url, '--execute')
                self.assertEqual(call.call_count, 1)
        errors = list((self.root / 'run/errors').glob('*.json'))
        self.assertEqual(len(errors), 2)
        for path in errors:
            self.assertNotIn('mock-secret', path.read_text())
            self.assertIn('1010', path.read_text())
        self.assertEqual(list((self.root / 'run/responses').glob('*')), [])
        self.assertFalse((self.root / 'run/drafts.jsonl').exists())

    def test_empty_non_json_and_wrong_schema_never_cached(self):
        url = 'https://example.invalid/v1/chat/completions'
        self.invoke('--api-url', url)
        cases = [(204, b'', 'Empty HTTP body'),
                 (200, b'<html>gateway error mock-secret</html>', 'not JSON'),
                 (200, b'{"status":"ok"}', 'missing nonempty choices')]
        for status, body, message in cases:
            with self.subTest(status=status, body=body):
                response = MagicMock()
                response.__enter__.return_value = response
                response.status = status
                response.headers = {'content-type': 'text/plain'}
                response.read.return_value = body
                with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret'}), patch.object(author.urllib.request, 'urlopen', return_value=response) as call:
                    with self.assertRaisesRegex(SystemExit, message):
                        self.invoke('--api-url', url, '--execute')
                    self.assertEqual(call.call_count, 1)
                self.assertEqual(list((self.root / 'run/responses').glob('*')), [])
        errors = [json.loads(p.read_text()) for p in (self.root / 'run/errors').glob('*.json')]
        self.assertEqual(len(errors), 3)
        self.assertIn(204, [e['status'] for e in errors])
        self.assertNotIn('mock-secret', json.dumps(errors))

    def test_cached_empty_response_preserved_without_network_retry(self):
        url = 'https://example.invalid/v1/chat/completions'
        self.invoke('--api-url', url)
        path = self.root / 'run/responses/0000.json'
        path.parent.mkdir()
        path.write_bytes(b'')
        with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret'}), patch.object(author.urllib.request, 'urlopen') as call:
            with self.assertRaisesRegex(SystemExit, 'Empty HTTP body'):
                self.invoke('--api-url', url, '--execute')
            call.assert_not_called()
        self.assertEqual(path.read_bytes(), b'')
        self.assertFalse((self.root / 'run/drafts.jsonl').exists())

    def test_incomplete_response_preserved_and_rejected(self):
        self.invoke()
        responses = self.root / 'run/responses'
        responses.mkdir()
        path = responses / '0000.json'
        payload = json.dumps({'choices': [{'finish_reason': 'length', 'message': {'content': '{}'}}]})
        path.write_text(payload)
        # Use same manifest URL/model as dry run, with a non-placeholder endpoint.
        manifest = self.root / 'run/manifest.json'
        data = json.loads(manifest.read_text())
        data['api_url'] = 'http://127.0.0.1:1/v1/chat/completions'
        manifest.write_text(author.encode(data) + '\n')
        with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret'}):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                self.invoke('--api-url', data['api_url'], '--execute')
        self.assertEqual(path.read_text(), payload)
        self.assertFalse((self.root / 'run/drafts.jsonl').exists())

    def test_reuse_reject_and_resume_without_repaying(self):
        url = 'https://example.invalid/v1/chat/completions'
        self.invoke('--api-url', url)
        source = self.root / 'run'
        requests = [json.loads(line) for line in (source / 'requests.jsonl').read_text().splitlines()]
        doc = json.loads(requests[0]['messages'][1]['content'])['reference_document']
        bad = self.draft(doc)
        bad['query'] = '中' * 39
        payload = json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(bad)}}],
                              'usage': {'total_tokens': 100}}).encode()
        (source / 'responses').mkdir()
        (source / 'responses/0000.json').write_bytes(payload)
        old_manifest = json.loads((source / 'manifest.json').read_text())
        old_manifest['script_sha256'] = 'historical-script-hash'
        old_manifest.pop('invalid_output_policy')  # Original v2 manifests lacked this field.
        (source / 'manifest.json').write_text(author.encode(old_manifest) + '\n')
        before = {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()}
        target = self.root / 'continued'
        flags = ('--api-url', url, '--run-dir', str(target), '--reuse-responses-from', str(source), '--continue-on-invalid')
        with patch.object(author.urllib.request, 'urlopen') as call:
            self.invoke(*flags)  # Preparation copies evidence without API calls.
            call.assert_not_called()
        self.assertEqual((target / 'responses/0000.json').read_bytes(), payload)
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.headers = {}
        doc = json.loads(requests[1]['messages'][1]['content'])['reference_document']
        response.read.return_value = json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(self.draft(doc))}}]}).encode()
        with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret'}), patch.object(author.urllib.request, 'urlopen', return_value=response) as call:
            self.invoke(*flags, '--execute')
            self.invoke(*flags, '--execute')
            self.assertEqual(call.call_count, 1)  # Only the missing response is paid for.
        rejected = [json.loads(line) for line in (target / 'rejected.jsonl').read_text().splitlines()]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]['request_index'], 0)
        self.assertIn('length=39', rejected[0]['error'])
        self.assertEqual(rejected[0]['usage']['total_tokens'], 100)
        self.assertEqual(len((target / 'drafts.jsonl').read_text().splitlines()), 1)
        self.assertEqual(before, {p.relative_to(source): p.read_bytes() for p in source.rglob('*') if p.is_file()})
        with self.assertRaisesRegex(ValueError, 'Reuse source .* differs'):
            self.invoke(*flags, '--seed', '43')
        (source / 'requests.jsonl').write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'requests.jsonl differs'):
            self.invoke(*flags)

    def test_invalid_model_content_continues_but_default_stops(self):
        url = 'https://example.invalid/v1/chat/completions'
        cases = [('stop', '{not json'), ('length', '{}')]
        for index, (finish, content) in enumerate(cases):
            with self.subTest(finish=finish):
                target = self.root / f'invalid-{index}'
                self.invoke('--api-url', url, '--run-dir', str(target), '--continue-on-invalid')
                (target / 'responses').mkdir()
                for i in range(2):
                    (target / 'responses' / f'{i:04d}.json').write_text(json.dumps({'choices': [{'finish_reason': finish, 'message': {'content': content}}]}))
                with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret'}), patch.object(author.urllib.request, 'urlopen') as call:
                    self.invoke('--api-url', url, '--run-dir', str(target), '--continue-on-invalid', '--execute')
                    call.assert_not_called()
                self.assertEqual((target / 'drafts.jsonl').read_text(), '')
                self.assertEqual(len((target / 'rejected.jsonl').read_text().splitlines()), 2)
        target = self.root / 'strict'
        self.invoke('--api-url', url, '--run-dir', str(target))
        (target / 'responses').mkdir()
        (target / 'responses/0000.json').write_text(json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': '{not json'}}]}))
        with patch.dict('os.environ', {'LLM_API_KEY': 'mock-secret'}), patch.object(author.urllib.request, 'urlopen') as call:
            with self.assertRaisesRegex(ValueError, 'Cached response retained'):
                self.invoke('--api-url', url, '--run-dir', str(target), '--execute')
            call.assert_not_called()


if __name__ == '__main__':
    unittest.main()
