"""Adapter extension tests; all providers and HTTP responses are synthetic."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request

from dci_bench.backends.adapters import ADAPTERS, get_backend_adapter, inspect_model_kwargs
from dci_bench.backends.adapters.openai_chat import OpenAIChatAdapter
from dci_bench.backends.manifest import build_api_manifest, inspect_generation_kwargs, validate_backend_manifest


class FixtureAdapter(OpenAIChatAdapter):
    def validate(self, backend):
        if backend['version'] != 'fixture-native-v1':
            raise ValueError('fixture transport version mismatch')

    def inspect_kwargs(self, backend, model, *, api_key, disable_retries):
        return {'model': 'fixture-native/' + model['served_model_name'],
                'model_base_url': backend['base_url'],
                'model_args': {'api_key': api_key, 'native_retries': 0 if disable_retries else 2}}

    def warmup_request(self, base_url, body, api_key):
        return Request(base_url + '/generate', data=json.dumps({'request': body}).encode(),
                       headers={'Content-Type': 'application/json', 'X-Fixture-Key': api_key}, method='POST')

    def normalize_warmup_response(self, payload):
        return payload['response']


class BackendAdapterTest(unittest.TestCase):
    def fixture_manifest(self, base_url='http://127.0.0.1:1'):
        return build_api_manifest(
            model_key='MiniCPM5-2B', served_model_name='fixture-model', provider='fixture', revision='v1',
            base_url=base_url, thinking_policy={'mode': 'not_supported', 'evidence': 'synthetic fixture'},
            context_length=32768, adapter='fixture-native', transport_version='fixture-native-v1',
        )

    def test_default_route_and_retry_policy_preserve_existing_wire(self):
        kwargs = inspect_model_kwargs({'openai_service': 'vllm', 'base_url': 'http://localhost/v1'},
                                      {'served_model_name': 'fixture'}, api_key='secret', disable_retries=True)
        self.assertEqual(kwargs, {'model': 'openai-api/vllm/fixture', 'model_base_url': 'http://localhost/v1',
                                 'model_args': {'api_key': 'secret', 'responses_api': False, 'max_retries': 0}})

    def test_unknown_adapter_fails_without_importing_manifest_code(self):
        for name in ('missing', 'os:system', [], None):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'unsupported backend adapter'):
                get_backend_adapter({'adapter': name})

    def test_registered_adapter_owns_route_but_cannot_change_contract_via_manifest(self):
        with patch.dict(ADAPTERS, {'fixture-native': FixtureAdapter()}):
            manifest = self.fixture_manifest()
            kwargs = inspect_model_kwargs(manifest['backend'], manifest['model'], api_key='secret', disable_retries=True)
            self.assertEqual(kwargs['model'], 'fixture-native/fixture-model')
            self.assertEqual(kwargs['model_args'], {'api_key': 'secret', 'native_retries': 0})
            self.assertEqual(inspect_generation_kwargs(manifest['backend'])['seed'], 0)
            manifest['backend']['generation_config']['temperature'] = 1
            with self.assertRaisesRegex(ValueError, 'shared protocol contract'):
                validate_backend_manifest(manifest)

    def test_local_nonreasoning_mapping_does_not_need_a_runner_change(self):
        generation = inspect_generation_kwargs({'kind': 'vllm', 'thinking_policy': {
            'mode': 'not_supported', 'evidence': 'synthetic nonreasoning model'}})
        self.assertNotIn('extra_body', generation)
        self.assertEqual(generation['max_tokens'], 1024)

    def test_document_runner_and_legacy_batch_use_registered_provider_without_overrides(self):
        import argparse
        import importlib.util
        from types import SimpleNamespace
        from dci_bench.backends.manifest import write_json_atomic
        from dci_bench.protocol.contracts import BENCHMARK_CONTRACT_VERSION
        from dci_bench.results.document_runner import execute_document_run
        from dci_bench.results.protocol import sample_directory_name

        script = Path(__file__).resolve().parents[2] / 'scripts' / 'eval' / 'run_task.py'
        spec = importlib.util.spec_from_file_location('run_task', script)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        metrics_payload = {
            f'{family}_at_{cutoff}': 1.0
            for family in ('recall', 'f1', 'ndcg')
            for cutoff in (1, 3, 5, 10, 20)
        }

        with tempfile.TemporaryDirectory() as tmp, patch.dict(ADAPTERS, {'fixture-native': FixtureAdapter()}):
            root = Path(tmp)
            metadata = root / 'metadata' / 'LLMPublicHealthQA'
            metadata.mkdir(parents=True)
            (metadata / 'queries.jsonl').write_text(json.dumps({'_id': 'Q1', 'text': 'query one'}) + '\n',
                                                     encoding='utf-8')
            (metadata / 'qrels.json').write_text(json.dumps({'Q1': {'D1': 1}}) + '\n', encoding='utf-8')
            (metadata / 'manifest.json').write_text(
                json.dumps({
                    'task': 'LLMPublicHealthQA',
                    'dataset': 'mteb/llm-eval-public-health-qa',
                    'revision': 'b05938525381',
                    'resolved_revision': 'b05938525381-resolved',
                    'corpus_hash': 'a' * 64,
                    'source_parquet_hash': 'b' * 64,
                }) + '\n',
                encoding='utf-8',
            )
            manifest = self.fixture_manifest()
            backend_path = root / 'backend.json'
            write_json_atomic(backend_path, manifest)
            args = argparse.Namespace(
                model_key='MiniCPM5-2B',
                task='LLMPublicHealthQA',
                backend_manifest=backend_path,
                metadata_root=root / 'metadata',
                workspace_root=root / 'workspaces',
                results_root=root / 'results',
                metric_ks=[1, 3, 5, 10, 20],
                bridge_port=13131,
                max_concurrency=1,
                api_key='SECRET_TEST_KEY',
                run_id='test-run',
                resume_run=None,
                backend_artifact=[],
            )

            def evaluate(task, **kwargs):
                self.assertEqual(kwargs['model'], 'fixture-native/fixture-model')
                self.assertEqual(kwargs['model_args'], {'api_key': args.api_key, 'native_retries': 2})
                sample_dir = Path(task['output_dir']) / sample_directory_name('Q1')
                sample_dir.mkdir(parents=True, exist_ok=True)
                usage_summary = {'available': True, 'input_tokens': 10, 'output_tokens': 5,
                                 'total_tokens': 15, 'turns': 1}
                (sample_dir / 'final.json').write_text(
                    json.dumps({
                        'contract_version': BENCHMARK_CONTRACT_VERSION,
                        'valid_output': True,
                        'failure_reason': None,
                        'failure': None,
                        'ranked_doc_ids': ['D1'],
                        'agent_steps': 1,
                        'tool_calls': 0,
                        'repair_attempts': 0,
                        'repair_reasons': [],
                        'usage_summary': usage_summary,
                        'inspect_sandbox': 'local',
                        'tool_sandbox': 'bubblewrap',
                    }),
                    encoding='utf-8',
                )
                (sample_dir / 'trace.json').write_text(
                    json.dumps({'events': [], 'messages': [], 'usage_summary': usage_summary, 'usage_by_turn': []}),
                    encoding='utf-8',
                )
                log_path = Path(kwargs['log_dir']) / 'batch.eval'
                log_path.write_text('inspect-log', encoding='utf-8')
                raw_usage = SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15,
                                            input_tokens_cache_read=None, input_tokens_cache_write=None)
                sample = SimpleNamespace(
                    id='Q1',
                    model_usage={'fixture-native/fixture-model': raw_usage},
                    scores={'dci_retrieval_scorer': SimpleNamespace(value=metrics_payload)},
                    started_at='2026-09-15T00:00:00Z',
                    completed_at='2026-09-15T00:00:02Z',
                    total_time=2.0,
                    working_time=1.5,
                    error=None,
                )
                return [SimpleNamespace(location=str(log_path), samples=[sample])]

            execution = execute_document_run(args, selected_query_ids=['Q1'], inspect_eval_fn=evaluate,
                                       task_factory=lambda **kw: kw)
            self.assertEqual(execution.exit_code, 0)
            cli = module.parse_args(['--task', args.task, '--model-key', args.model_key, '--query-ids', 'Q1'])
            kwargs = module._inspect_eval_kwargs(cli, inspect_eval_fn=evaluate, manifest=manifest,
                                                  log_dir=root / 'logs', sample_count=1)
            self.assertEqual(kwargs['model'], 'fixture-native/fixture-model')
            self.assertNotIn('responses_api', kwargs['model_args'])

    def test_warmup_uses_adapter_url_auth_body_and_response(self):
        from scripts.serving.warmup_serving import run_warmup

        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))['request']
                requests.append((self.path, self.headers.get('X-Fixture-Key'), self.headers.get('Authorization')))
                message = {'content': 'synthetic final'}
                finish = 'stop'
                if body.get('tools'):
                    named = isinstance(body['tool_choice'], dict)
                    name = 'read' if named else 'bash'
                    arguments = {'path': '/workspace/corpus/__warmup__.md'} if named else {'command': 'printf warmup'}
                    message = {'tool_calls': [{'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
                    finish = 'tool_calls'
                response = {'response': {'choices': [{'message': message, 'finish_reason': finish}],
                                         'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12}}}
                raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(ADAPTERS, {'fixture-native': FixtureAdapter()}):
                manifest = self.fixture_manifest(f'http://127.0.0.1:{server.server_port}')
                result = run_warmup(base_url=manifest['backend']['base_url'], model='fixture-model',
                                    concurrency=1, rounds=1, deadline_seconds=10, http_timeout_seconds=5,
                                    api_key='fixture-key', backend=manifest['backend'])
            self.assertEqual(result['completed_requests'], 3)
            self.assertEqual(result['usage']['total_tokens'], 36)
            self.assertEqual(requests, [('/generate', 'fixture-key', None)] * 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_openai_adapter_accepts_enabled_thinking_policy_and_sampling_fields(self):
        from dci_bench.backends.adapters.openai_chat import OpenAIChatAdapter

        adapter = OpenAIChatAdapter()
        thinking = adapter.thinking_body(
            {
                'kind': 'vllm',
                'thinking_policy': {
                    'mode': 'enabled',
                    'evidence': 'Qwen vendor recommendation',
                    'extra_body': {'chat_template_kwargs': {'enable_thinking': True}},
                },
            },
            {'enable_thinking': True},
        )
        kwargs = adapter.generation_kwargs(
            {
                'temperature': 1.0,
                'top_p': 0.95,
                'top_k': 64,
                'presence_penalty': 0.1,
                'repetition_penalty': 1.05,
                'seed': 0,
                'max_tokens': None,
                'parallel_tool_calls': True,
            },
            thinking,
        )
        self.assertEqual(kwargs['temperature'], 1.0)
        self.assertEqual(kwargs['top_p'], 0.95)
        self.assertEqual(kwargs['presence_penalty'], 0.1)
        self.assertTrue(kwargs['parallel_tool_calls'])
        self.assertEqual(kwargs['extra_body'], {
            'chat_template_kwargs': {'enable_thinking': True},
            'top_k': 64,
            'repetition_penalty': 1.05,
        })

    def test_qwen4_thinking_controls_are_sent_to_chat_template(self):
        from dci_bench.backends.adapters.openai_chat import OpenAIChatAdapter

        generation = {
            'temperature': 1.0, 'seed': 0, 'max_tokens': None,
            'enable_thinking': True, 'reasoning_effort': 'high',
            'preserve_thinking': True,
        }
        adapter = OpenAIChatAdapter()
        thinking = adapter.thinking_body({'kind': 'vllm'}, generation)
        kwargs = adapter.generation_kwargs(generation, thinking)
        self.assertEqual(kwargs['extra_body'], {
            'chat_template_kwargs': {
                'enable_thinking': True,
                'reasoning_effort': 'high',
                'preserve_thinking': True,
            },
        })
