"""CPU acceptance for the same pre-benchmark gate used with served models."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from scripts.check_inspect_parallel import free_blocks

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(Path('/usr/bin/bwrap').is_file() and Path('/usr/bin/rg').is_file()
                     and shutil.which('node'), 'Node, Bubblewrap, and ripgrep required')
class ModelHarnessProbeTest(unittest.TestCase):
    def test_unbudgeted_http_roundtrip_accepts_fenced_json_after_search_and_read(self):
        self.run_probe(valid=True)

    def test_invalid_final_answer_blocks_the_benchmark_gate(self):
        self.run_probe(valid=False)

    def test_truncated_tool_prefix_fails_without_repairing_or_losing_length(self):
        self.run_probe(valid=False, truncated=True)

    def test_missing_usage_keeps_valid_answer_and_marks_measurement_unknown(self):
        self.run_probe(valid=True, missing_usage=True)

    @unittest.skipUnless(os.environ.get('DCI_TEST_RUNTIME_CONFIG'), 'prepared Frozen runtime required')
    def test_frozen_http_roundtrip_uses_the_configured_runtime(self):
        self.run_probe(valid=True, runtime_config=os.environ['DCI_TEST_RUNTIME_CONFIG'])

    def run_probe(self, *, valid, truncated=False, runtime_config=None, missing_usage=False):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(body)
                results = [message for message in body['messages'] if message['role'] == 'tool']
                if truncated:
                    message = {'role': 'assistant', 'content': '<|tool_call>call:bash{command:'}
                    reason = 'length'
                elif not body.get('tools') or len(results) >= 2:
                    content = '```json\n{"ranked_doc_ids":["d000001"]}\n```' if valid else 'No ranking supplied.'
                    message = {'role': 'assistant', 'content': content}
                    reason = 'stop'
                else:
                    name = 'bash' if not results else 'read'
                    arguments = ({'command': "rg -n 'harness-proof' /workspace/corpus/d000001.md"}
                                 if name == 'bash' else {'path': '/workspace/corpus/d000001.md'})
                    message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': f'probe-{name}', 'type': 'function',
                        'function': {'name': name, 'arguments': json.dumps(arguments)},
                    }]}
                    reason = 'tool_calls'
                payload = {
                    'id': 'synthetic-harness', 'object': 'chat.completion', 'created': 0,
                    'model': 'harness-fixture',
                    'choices': [{'index': 0, 'message': message, 'finish_reason': reason}],
                }
                if not missing_usage:
                    payload['usage'] = {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120}
                response = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix='dci-model-harness-test-') as temporary:
                root = Path(temporary)
                env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
                           DCI_PROTOCOL_PROFILE='document-pool-v2-lite', TSX_DISABLE_CACHE='1')
                env.pop('DCI_DOCUMENT_TOKEN_BUDGET', None)
                manifest = root / 'backend.json'
                setup = root / 'backend.py'
                setup.write_text(
                    'from pathlib import Path\n'
                    'from dci_bench.backends.manifest import build_api_manifest, write_json_atomic\n'
                    f'write_json_atomic(Path({str(manifest)!r}), build_api_manifest(\n'
                    'model_key="harness-fixture", served_model_name="harness-fixture",\n'
                    'provider="local", revision="synthetic-v1",\n'
                    f'base_url="http://127.0.0.1:{server.server_port}/v1",\n'
                    'thinking_policy={"mode":"disabled","evidence":"synthetic CPU provider",\n'
                    '"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}))\n'
                )
                subprocess.run([sys.executable, str(setup)], env=env, cwd=root,
                               check=True, capture_output=True, text=True, timeout=30)
                output = root / 'probe'
                bridge_port = free_blocks([2])[0]
                process = subprocess.run([
                    sys.executable, str(ROOT / 'scripts/check_model_harness.py'),
                    '--backend-manifest', str(manifest), '--output', str(output),
                    '--concurrency', '2', '--bridge-port', str(bridge_port), '--api-key', 'synthetic',
                    '--sample-timeout-seconds', '90',
                    *(['--runtime-config', str(runtime_config)] if runtime_config else []),
                ], env=env, cwd=root, capture_output=True, text=True, timeout=150)
                self.assertEqual(process.returncode, 0 if valid else 2, process.stdout + process.stderr)
                report = json.loads((output / 'result.json').read_text())
                self.assertEqual(report['success'], valid)
                self.assertTrue(report['synthetic'])
                self.assertFalse(report['retrieval_quality_measured'])
                if runtime_config:
                    self.assertEqual(report['agent_runtime']['mode'], 'frozen-rootfs')
                if valid:
                    self.assertEqual(len(report['samples']), 2)
                    self.assertEqual(report['model_requests'], 6)
                    for sample in report['samples']:
                        self.assertTrue(sample['bash_output_roundtrip_verified'])
                        self.assertTrue(sample['read_output_roundtrip_verified'])
                        self.assertEqual(sample['usage_available'], not missing_usage)
                        if missing_usage:
                            self.assertIsNone(sample['usage_cross_check'])
                        else:
                            self.assertTrue(sample['usage_cross_check'])
                        self.assertIsNotNone(sample['final_output_adapter'])
                elif truncated:
                    # One response per sample, no invalid-JSON repair request.
                    self.assertEqual(len(requests), 2)
                    finals = list((output / 'samples').rglob('final.json'))
                    self.assertEqual(len(finals), 2)
                    for path in finals:
                        final = json.loads(path.read_text())
                        self.assertEqual(final['failure']['kind'], 'agent_error')
                        self.assertIn('stop_reason=length', final['failure']['message'])
                        self.assertEqual(final['repair_attempts'], 0)
                        self.assertEqual(final['raw_final_text'], '<|tool_call>call:bash{command:')
                        trace = json.loads(path.with_name('trace.json').read_text())
                        assistants = [message for message in trace['messages'] if message['role'] == 'assistant']
                        self.assertEqual(assistants[-1]['stopReason'], 'length')
                else:
                    self.assertIn('final answer', report['error']['message'])
                    # Inspect omits the redundant tool_choice field when it
                    # forwards a request with no tool schemas to the provider.
                    disabled = [request for request in requests if not request.get('tools')]
                    self.assertEqual(len(disabled), 2)
                    self.assertTrue(all(request.get('tool_choice') in (None, 'none') for request in disabled))
                self.assertGreaterEqual(len(requests), 2 if truncated else 6)
                for request in requests:
                    self.assertNotIn('max_tokens', request)
                    self.assertNotIn('max_completion_tokens', request)
                    self.assertEqual(request['temperature'], 0)
                    self.assertEqual(request['seed'], 0)
                    self.assertEqual(request['chat_template_kwargs'], {'enable_thinking': False})
                    self.assertNotIn('qrels', json.dumps(request))
                if truncated:
                    return
                forwarded = [message['content'] for request in requests for message in request['messages']
                             if message['role'] == 'tool']
                self.assertTrue(any('harness-proof=' in content and 'exit_code=0' in content
                                    for content in forwarded))
                self.assertTrue(any('"doc_id":"d000001"' in content and 'harness-proof=' in content
                                    for content in forwarded))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


class ModelHarnessAttachmentResolutionTest(unittest.TestCase):
    def test_tool_output_roundtrip_resolves_inspect_attachments(self):
        from inspect_ai.event import ModelEvent
        from inspect_ai.log import EvalSample
        from inspect_ai.model import (
            ChatMessageTool,
            ChatMessageUser,
            GenerateConfig,
            ModelOutput,
        )
        from scripts.check_model_harness import tool_output_roundtrip

        proof = 'deadbeefcafebabe' * 2
        bash_text = f'2:harness-proof={proof}\nexit_code=0\nstatus=success\n[status: turn=1/120 | context=1668/65536 (3%)]'
        read_text = (
            '{"doc_id":"d000001"}\nSynthetic harness document.\n'
            f'harness-proof={proof}\n\n[status: turn=2/120 | context=1986/65536 (3%)]'
        )
        sample = EvalSample(
            id='probe-0',
            epoch=1,
            input='probe',
            target='',
            attachments={'bash_att': bash_text, 'read_att': read_text},
            events=[
                ModelEvent(
                    model='fixture',
                    input=[
                        ChatMessageUser(content='go'),
                        ChatMessageTool(content='attachment://bash_att', function='bash', tool_call_id='c1'),
                        ChatMessageTool(content='attachment://read_att', function='read', tool_call_id='c2'),
                    ],
                    tools=[],
                    tool_choice='auto',
                    config=GenerateConfig(),
                    output=ModelOutput.from_content('fixture', '{"ranked_doc_ids":["d000001"]}'),
                )
            ],
        )
        forwarded, model_requests = tool_output_roundtrip(sample, proof)
        self.assertEqual(model_requests, 1)
        self.assertEqual(forwarded, {'bash': True, 'read': True})

        missed, _ = tool_output_roundtrip(sample, 'wrong-proof')
        self.assertEqual(missed, {'bash': False, 'read': False})
