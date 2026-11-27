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


class UnbudgetedGenerationTest(unittest.TestCase):
    def test_resolved_document_generation_has_no_output_cap(self):
        root = Path(__file__).resolve().parents[1]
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
        from inspect_ai.model import GenerateConfig, get_model

        requests = []

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                response = json.dumps({
                    'id': 'cpu-native-output', 'object': 'chat.completion', 'created': 0,
                    'model': 'synthetic', 'choices': [{'index': 0, 'finish_reason': 'stop',
                                                     'message': {'role': 'assistant', 'content': 'ok'}}],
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
            kwargs = OpenAIChatAdapter().generation_kwargs(
                {'temperature': 0, 'max_tokens': None, 'seed': 0}, {})
            with patch.dict(os.environ, {'NO_PROXY': 'localhost,127.0.0.1', 'no_proxy': 'localhost,127.0.0.1'}):
                model = get_model('openai-api/local/synthetic',
                                  base_url=f'http://127.0.0.1:{server.server_port}/v1',
                                  api_key='synthetic', responses_api=False, max_retries=0)
                result = asyncio.run(model.generate('Synthetic protocol probe', config=GenerateConfig(**kwargs)))
            self.assertEqual(len(requests), 1)
            self.assertNotIn('max_tokens', requests[0])
            self.assertNotIn('max_completion_tokens', requests[0])
            self.assertEqual(result.usage.output_tokens, 2048)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
