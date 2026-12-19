"""Regression guards for private tools and the reviewed Inspect bridge adapter."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from scripts.eval import inspect_local_runtime as R


class InspectRuntimeTests(unittest.TestCase):
    def archive(self, root, unsafe=None):
        path = root / 'bundle.tgz'
        with tarfile.open(path, 'w:gz') as handle:
            for name, data in [('inspect-sandbox-tools', b'launcher'), ('_internal/PYZ.pyz', b'archive')]:
                member = tarfile.TarInfo(name)
                member.size = len(data)
                member.mode = 0o755
                handle.addfile(member, io.BytesIO(data))
            if unsafe:
                member = tarfile.TarInfo(unsafe)
                if unsafe == 'link':
                    member.type = tarfile.SYMTYPE
                    member.linkname = '/etc/passwd'
                handle.addfile(member)
        return path

    def test_bundle_identity_new_directory_and_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = self.archive(root)
            directory = root / 'private'
            record = R.extract_bundle(archive, directory)
            self.assertEqual(record['archive_sha256'], R.sha(archive))
            self.assertEqual(set(record['files']), {'inspect-sandbox-tools', '_internal/PYZ.pyz'})
            with self.assertRaises(FileExistsError):
                R.extract_bundle(archive, directory)
            payload = directory / '_internal/PYZ.pyz'
            payload.chmod(0o644)
            payload.write_bytes(b'truncated')
            with self.assertRaisesRegex(ValueError, 'tools changed'):
                R.activate(directory)

    def test_partial_and_unsafe_bundle_are_not_accepted(self):
        for unsafe in ['../escape', '/absolute', 'link']:
            with self.subTest(unsafe=unsafe), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    R.extract_bundle(self.archive(root, unsafe), root / 'partial')
                self.assertFalse((root / 'partial/_READY.json').exists())
                with self.assertRaises(FileNotFoundError):
                    R.activate(root / 'partial')

    def test_eager_and_late_imports_all_use_private_cli_without_changing_server_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'private'
            R.extract_bundle(self.archive(root), directory)
            # Run in an independent interpreter, like the production bootstrap.
            code = '''
import importlib, json, pathlib, sys
import inspect_ai.agent
from scripts.eval.inspect_local_runtime import activate
from inspect_ai.util._sandbox.local import LocalSandboxEnvironment
activate(pathlib.Path(sys.argv[1]))
for name in [
    'inspect_ai.util._sandbox._cli', 'inspect_ai.util._sandbox.local',
    'inspect_ai.util._sandbox.exec_remote', 'inspect_ai.util._sandbox._json_rpc_transport',
    'inspect_ai.agent._bridge.sandbox.bridge', 'inspect_ai.tool._sandbox_tools_utils.sandbox',
    'inspect_ai.tool._tools._text_editor']:
    module = importlib.import_module(name)
    assert module.SANDBOX_CLI == sys.argv[1] + '/inspect-sandbox-tools', name
assert LocalSandboxEnvironment._SANDBOX_TOOLS_DIR_ENV == 'INSPECT_SANDBOX_TOOLS_DIR'
from inspect_ai.util._sandbox._cli import SANDBOX_CLI
assert SANDBOX_CLI == sys.argv[1] + '/inspect-sandbox-tools'
print('all aliases use private tools; per-sample server-state selection preserved')
'''
            result = subprocess.run([sys.executable, '-B', '-c', code, str(directory)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_bridge_serialization_preserves_truncation_and_normal_stop_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'private'
            R.extract_bundle(self.archive(root), directory)
            code = '''
import pathlib, sys
from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant
from inspect_ai.model._openai import openai_chat_choices
from scripts.eval.inspect_local_runtime import activate
activate(pathlib.Path(sys.argv[1]))
for internal, expected in [
    ('max_tokens', 'length'), ('model_length', 'length'),
    ('stop', 'stop'), ('tool_calls', 'tool_calls'), ('content_filter', 'content_filter')]:
    choice = ChatCompletionChoice(
        message=ChatMessageAssistant(content='<|tool_call>call:bash{command:'),
        stop_reason=internal)
    wire = openai_chat_choices([choice])[0].model_dump()
    assert wire['finish_reason'] == expected, (internal, wire)
    assert wire['message']['content'] == '<|tool_call>call:bash{command:'
print('bridge preserves max_tokens as length and retains raw output')
'''
            result = subprocess.run([sys.executable, '-B', '-c', code, str(directory)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_bridge_serialization_preserves_reasoning_content_and_omits_when_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'private'
            R.extract_bundle(self.archive(root), directory)
            code = '''
import pathlib, sys
from inspect_ai._util.content import ContentReasoning, ContentText
from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant
from inspect_ai.model import _openai as openai_mod
from inspect_ai.agent._bridge import completions as comp_mod
from scripts.eval.inspect_local_runtime import activate
activate(pathlib.Path(sys.argv[1]))
assert openai_mod.openai_chat_choices is comp_mod.openai_chat_choices
choice_with_reasoning = ChatCompletionChoice(
    message=ChatMessageAssistant(
        content=[
            ContentReasoning(reasoning='step 1: check corpus', internal='reasoning_content'),
            ContentText(text='partial answer'),
        ]
    ),
    stop_reason='stop',
)
choice_without_reasoning = ChatCompletionChoice(
    message=ChatMessageAssistant(content='plain answer'),
    stop_reason='stop',
)
wires = [c.model_dump(exclude_none=True) for c in openai_mod.openai_chat_choices([choice_with_reasoning, choice_without_reasoning])]
assert wires[0]['message']['reasoning_content'] == 'step 1: check corpus', wires[0]
assert 'partial answer' in wires[0]['message']['content']
assert 'reasoning_content' not in wires[1]['message'], wires[1]
comp_wires = [c.model_dump(exclude_none=True) for c in comp_mod.openai_chat_choices([choice_with_reasoning])]
assert comp_wires[0]['message']['reasoning_content'] == 'step 1: check corpus', comp_wires[0]
print('bridge preserves reasoning_content across openai and bridge completions')
'''
            result = subprocess.run([sys.executable, '-B', '-c', code, str(directory)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_vllm_generate_completion_mirrors_reasoning_content_to_reasoning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'private'
            R.extract_bundle(self.archive(root), directory)
            code = '''
import asyncio, pathlib, sys
from types import SimpleNamespace
from inspect_ai.model._providers import openai_compatible as compat_mod
from scripts.eval.inspect_local_runtime import activate

captured = []

async def fake_generate_completion(self, request, config):
    captured.append(request)
    return {'ok': True}

compat_mod.OpenAICompatibleAPI._generate_completion = fake_generate_completion
activate(pathlib.Path(sys.argv[1]))

vllm_api = SimpleNamespace(service='vllm', stream=False, should_stream=lambda _cfg: False)
deepseek_api = SimpleNamespace(service='deepseek', stream=False, should_stream=lambda _cfg: False)
cfg = SimpleNamespace()

original_msg_copy_check = {'role': 'assistant', 'content': 'ok', 'reasoning_content': 'prior thought'}
vllm_req = {'messages': [{'role': 'user', 'content': 'hi'}, original_msg_copy_check]}
asyncio.run(compat_mod.OpenAICompatibleAPI._generate_completion(vllm_api, vllm_req, cfg))
assert 'reasoning' not in original_msg_copy_check, 'input dict must not be mutated in place'
assert captured[-1]['messages'][1]['reasoning'] == 'prior thought'
assert captured[-1]['messages'][1]['reasoning_content'] == 'prior thought'

existing_reasoning_req = {
    'messages': [{'role': 'assistant', 'content': 'ok', 'reasoning_content': 'new', 'reasoning': 'kept'}]
}
asyncio.run(compat_mod.OpenAICompatibleAPI._generate_completion(vllm_api, existing_reasoning_req, cfg))
assert captured[-1]['messages'][0]['reasoning'] == 'kept'

remote_req = {'messages': [{'role': 'assistant', 'content': 'ok', 'reasoning_content': 'remote thought'}]}
asyncio.run(compat_mod.OpenAICompatibleAPI._generate_completion(deepseek_api, remote_req, cfg))
assert 'reasoning' not in captured[-1]['messages'][0]
print('vllm reasoning replay mirrored without mutating remote providers')
'''
            result = subprocess.run([sys.executable, '-B', '-c', code, str(directory)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
