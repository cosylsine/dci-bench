"""The unbudgeted document protocol must not send a hidden 1024-token cap."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from dci_bench.backends.adapters.openai_chat import OpenAIChatAdapter
from dci_bench.models.registry import get_model as get_model_spec


class UnbudgetedGenerationTest(unittest.TestCase):
    def test_resolved_document_generation_has_no_output_cap(self):
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, DCI_PROTOCOL_PROFILE='document-pool-v2-lite')
        env.pop('DCI_DOCUMENT_TOKEN_BUDGET', None)
        output = subprocess.check_output([
            sys.executable, '-c',
            'import json; from dci_bench.backends.manifest import inspect_generation_kwargs; '
            'from dci_bench.protocol.contracts import MAX_MODEL_OUTPUT_TOKENS; '
            'print(json.dumps([MAX_MODEL_OUTPUT_TOKENS, inspect_generation_kwargs()]))',
        ], cwd=root, env=env, text=True)
        cap, kwargs = json.loads(output)
        self.assertIsNone(cap)
        self.assertNotIn('max_tokens', kwargs)
        self.assertEqual(kwargs['temperature'], 0)
        self.assertEqual(kwargs['seed'], 0)

    def test_inspect_http_does_not_reintroduce_a_default_cap(self):
        from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model

        requests = []

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                response = json.dumps({
                    'id': 'cpu-native-output', 'object': 'chat.completion', 'created': 0,
                    'model': 'synthetic', 'choices': [{'index': 0, 'finish_reason': 'stop',
                                                     'message': {'role': 'assistant', 'content': 'ok',
                                                                 'reasoning_content': 'synthetic reasoning'}}],
                    'usage': {'prompt_tokens': 100, 'completion_tokens': 2048, 'total_tokens': 2148},
                }).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            adapter = OpenAIChatAdapter()
            profiles = [
                {'temperature': 0, 'max_tokens': None, 'seed': 0, 'enable_thinking': False},
                {'temperature': 1.0, 'top_p': .95, 'min_p': 0.0, 'max_tokens': None,
                 'seed': 0, 'enable_thinking': True},
                {'temperature': 1.0, 'top_p': .95, 'top_k': 64, 'max_tokens': None,
                 'seed': 0, 'enable_thinking': True},
            ]
            for name in ('Qwen4-35B-A3B', 'MiniCPM5-15B-A2.5B'):
                defaults = get_model_spec(name).defaults
                profiles.append({
                    'seed': 0, 'max_tokens': None,
                    **{key: defaults[key] for key in (
                        'temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty',
                        'repetition_penalty', 'enable_thinking', 'reasoning_effort',
                        'preserve_thinking',
                    ) if key in defaults},
                })
            with patch.dict(os.environ, {'NO_PROXY': 'localhost,127.0.0.1', 'no_proxy': 'localhost,127.0.0.1'}):
                model = get_model('openai-api/local/synthetic',
                                  base_url=f'http://127.0.0.1:{server.server_port}/v1',
                                  api_key='synthetic', responses_api=False, max_retries=0)
                for generation in profiles:
                    with self.subTest(generation=generation):
                        thinking = adapter.thinking_body({'kind': 'vllm'}, generation)
                        kwargs = adapter.generation_kwargs(generation, thinking)
                        result = asyncio.run(model.generate('Synthetic protocol probe', config=GenerateConfig(**kwargs)))
                        request = requests[-1]
                        self.assertNotIn('max_tokens', request)
                        self.assertNotIn('max_completion_tokens', request)
                        self.assertEqual(request['temperature'], generation['temperature'])
                        self.assertEqual(request.get('top_p'), generation.get('top_p'))
                        self.assertEqual(request.get('top_k'), generation.get('top_k'))
                        self.assertEqual(request.get('min_p'), generation.get('min_p'))
                        self.assertEqual(request.get('presence_penalty'), generation.get('presence_penalty'))
                        self.assertEqual(request.get('repetition_penalty'), generation.get('repetition_penalty'))
                        expected_thinking = {key: generation[key] for key in (
                            'enable_thinking', 'reasoning_effort', 'preserve_thinking',
                        ) if key in generation}
                        self.assertEqual(request['chat_template_kwargs'], expected_thinking)
                        self.assertEqual(request['seed'], 0)
                        self.assertNotIn('reasoning_effort', request)
                        self.assertEqual(result.usage.output_tokens, 2048)
                        # Exercise the response-to-next-request path used in agent turns.
                        asyncio.run(model.generate([
                            ChatMessageUser(content='Synthetic protocol probe'),
                            result.message,
                            ChatMessageUser(content='Continue the synthetic probe'),
                        ], config=GenerateConfig(**kwargs)))
                        history = requests[-1]['messages']
                        self.assertEqual(history[1]['reasoning_content'], 'synthetic reasoning')
            self.assertEqual(len(requests), 2 * len(profiles))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_unbudgeted_vendor_sampling_and_thinking_kwargs(self):
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, DCI_PROTOCOL_PROFILE='document-pool-v2-lite')
        env.pop('DCI_DOCUMENT_TOKEN_BUDGET', None)
        code = (
            'import json; '
            'from dci_bench.backends.manifest import resolve_generation_config, inspect_generation_kwargs; '
            'backend = {"kind": "vllm", "generation_config": {"temperature": 1.0, "top_p": 0.95, '
            '"top_k": 20, "presence_penalty": 0.0, "seed": 0, "max_tokens": None, '
            '"enable_thinking": True, "reasoning_effort": "high", "parallel_tool_calls": True}}; '
            'print(json.dumps({"resolved": resolve_generation_config(backend), '
            '"kwargs": inspect_generation_kwargs(backend)}))'
        )
        output = subprocess.check_output([sys.executable, '-c', code], cwd=root, env=env, text=True)
        payload = json.loads(output)
        kwargs = payload['kwargs']
        self.assertEqual(kwargs['temperature'], 1.0)
        self.assertEqual(kwargs['top_p'], 0.95)
        self.assertEqual(kwargs['presence_penalty'], 0.0)
        self.assertTrue(kwargs['parallel_tool_calls'])
        self.assertNotIn('max_tokens', kwargs)
        self.assertEqual(kwargs['extra_body'], {
            'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'high'},
            'top_k': 20,
        })


if __name__ == '__main__':
    unittest.main()
