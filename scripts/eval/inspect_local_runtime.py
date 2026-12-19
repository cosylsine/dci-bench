#!/usr/bin/env python3
"""Provision a private, complete Inspect tools bundle before parallel runners.

Inspect 0.3.260 injects into a fixed host path even for separate local sandboxes.
Its installation paths and a reviewed truncation-serialization defect are
adapted in memory. No installed package or server-state directory is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import re
import runpy
import sys
import tarfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(destination):
    import inspect_ai
    from inspect_ai.tool._sandbox_tools_utils.sandbox import _get_executable_name

    if inspect_ai.__version__ != '0.3.260':
        raise ValueError('Inspect installation-path adapter requires reviewed version 0.3.260')
    archive = Path(inspect_ai.__file__).parent / 'binaries' / _get_executable_name('amd64', False, False)
    return extract_bundle(archive, Path(destination))


def extract_bundle(archive, destination):
    """Publish only a complete verified bundle; never reuse any old installation."""
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts or not (member.isdir() or member.isfile()):
                raise ValueError(f'Unsafe tools archive member: {member.name}')
            if str(name) in files:
                raise ValueError(f'Duplicate tools archive member: {name}')
            target = destination / str(name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError(f'Archive file unavailable: {name}')
            data = stream.read()
            with target.open('xb') as handle:
                handle.write(data)
            target.chmod(0o555 if member.mode & 0o111 else 0o444)
            digest = hashlib.sha256(data).hexdigest()
            if sha(target) != digest:
                raise ValueError(f'Extracted tools bytes differ: {name}')
            files[str(name)] = digest
    if 'inspect-sandbox-tools' not in files:
        raise ValueError('Missing sandbox tools launcher')
    record = dict(schema_version='dci-inspect-local-tools-v1', inspect_version='0.3.260',
                  source_archive=str(archive), archive_sha256=sha(archive),
                  directory=str(destination.resolve()), files=files)
    with (destination / '_READY.json').open('x') as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write('\n')
    for path in destination.rglob('*'):
        if path.is_dir():
            path.chmod(0o555)
    destination.chmod(0o555)
    return record


def activate(directory):
    """Activate the private tools and the pinned-version bridge corrections."""
    directory = Path(directory).resolve()
    record = json.loads((directory / '_READY.json').read_text())
    if record['directory'] != str(directory) or record['inspect_version'] != '0.3.260':
        raise ValueError('Inspect tools manifest identity mismatch')
    for name, digest in record['files'].items():
        path = directory / name
        if not path.resolve().is_relative_to(directory) or path.is_symlink() or sha(path) != digest:
            raise ValueError(f'Inspect tools changed: {name}')
    import inspect_ai
    if inspect_ai.__version__ != record['inspect_version']:
        raise ValueError('Inspect package differs from prepared tools')
    openai = importlib.import_module('inspect_ai.model._openai')
    openai_provider = importlib.import_module('inspect_ai.model._providers.openai')
    bridge_completions = importlib.import_module('inspect_ai.agent._bridge.completions')
    if not getattr(openai.is_gpt_5_model, '_dci_gpt6_patched', False):
        orig_is_gpt_5_model = openai.is_gpt_5_model

        def _dci_is_gpt_5_model(model_name: str) -> bool:
            return orig_is_gpt_5_model(model_name) or bool(
                re.search(r'gpt-(?:[5-9]|\d{2,})(?:\b|[-.])', model_name.lower())
            )

        _dci_is_gpt_5_model._dci_gpt6_patched = True
        openai.is_gpt_5_model = _dci_is_gpt_5_model
        openai_provider.is_gpt_5_model = _dci_is_gpt_5_model

    if not getattr(openai_provider.OpenAIAPI.is_gpt_5_plus, '_dci_gpt6_patched', False):
        orig_is_gpt_5_plus = openai_provider.OpenAIAPI.is_gpt_5_plus

        def _dci_is_gpt_5_plus(self) -> bool:
            return orig_is_gpt_5_plus(self) or bool(
                re.search(r'gpt-(?:[6-9]|\d{2,})(?:\b|[-.])', self.model_family().lower())
            )

        _dci_is_gpt_5_plus._dci_gpt6_patched = True
        openai_provider.OpenAIAPI.is_gpt_5_plus = _dci_is_gpt_5_plus
    original_finish_reason = openai.openai_finish_reason
    original_chat_choices = openai.openai_chat_choices

    def bridge_finish_reason(stop_reason):
        # 0.3.260's serializer otherwise falls through to "stop" for this
        # internal reason. Pi would then try to parse/repair truncated text.
        if stop_reason == 'max_tokens':
            return 'length'
        return original_finish_reason(stop_reason)

    def bridge_chat_choices(choices):
        oai_choices = original_chat_choices(choices)
        for oai_choice, choice in zip(oai_choices, choices):
            _, extra_body = openai.openai_assistant_content(choice.message)
            reasoning_fields = {
                key: extra_body[key]
                for key in ('reasoning_content', 'reasoning', 'reasoning_details')
                if key in extra_body and extra_body[key] is not None
            }
            if reasoning_fields:
                oai_choice.message = openai.ChatCompletionMessage(
                    role='assistant',
                    content=oai_choice.message.content,
                    tool_calls=oai_choice.message.tool_calls,
                    **reasoning_fields,
                )
        return oai_choices

    openai.openai_finish_reason = bridge_finish_reason
    openai.openai_chat_choices = bridge_chat_choices
    bridge_completions.openai_chat_choices = bridge_chat_choices
    openai_compat = importlib.import_module('inspect_ai.model._providers.openai_compatible')
    if not getattr(openai_compat.OpenAICompatibleAPI._generate_completion, '_dci_stream_patched', False):
        original_generate_completion = openai_compat.OpenAICompatibleAPI._generate_completion

        def _mirror_vllm_reasoning(messages):
            updated = []
            changed = False
            for message in messages:
                if (
                    isinstance(message, dict)
                    and message.get('role') == 'assistant'
                    and isinstance(message.get('reasoning_content'), str)
                    and message['reasoning_content']
                    and message.get('reasoning') is None
                ):
                    message = {**message, 'reasoning': message['reasoning_content']}
                    changed = True
                updated.append(message)
            return updated if changed else messages

        async def _dci_generate_completion(self, request, config):
            if self.stream or self.should_stream(config):
                request = dict(request)
                request.setdefault('stream_options', {'include_usage': True})
            if getattr(self, 'service', None) == 'vllm' and isinstance(request.get('messages'), list):
                mirrored = _mirror_vllm_reasoning(request['messages'])
                if mirrored is not request['messages']:
                    request = {**request, 'messages': mirrored}
            return await original_generate_completion(self, request, config)

        _dci_generate_completion._dci_stream_patched = True
        openai_compat.OpenAICompatibleAPI._generate_completion = _dci_generate_completion

    if not getattr(openai.model_output_from_openai, '_dci_usage_patched', False):
        original_model_output_from_openai = openai.model_output_from_openai

        def _dci_model_output_from_openai(completion, choices):
            output = original_model_output_from_openai(completion, choices)
            usage = getattr(completion, 'usage', None)
            if usage is not None and output.usage is not None and output.usage.input_tokens_cache_read is None:
                cached = getattr(usage, 'prompt_cache_hit_tokens', None)
                if cached is None:
                    extra = getattr(usage, 'model_extra', None)
                    if isinstance(extra, dict):
                        cached = extra.get('prompt_cache_hit_tokens')
                if isinstance(cached, int) and not isinstance(cached, bool) and 0 <= cached <= usage.prompt_tokens:
                    output.usage.input_tokens_cache_read = cached
                    output.usage.input_tokens = usage.prompt_tokens - cached
            return output

        _dci_model_output_from_openai._dci_usage_patched = True
        openai.model_output_from_openai = _dci_model_output_from_openai
        openai_compat.model_output_from_openai = _dci_model_output_from_openai
    cli = importlib.import_module('inspect_ai.util._sandbox._cli')
    old_cli, old_dir = cli.SANDBOX_CLI, cli.SANDBOX_TOOLS_DIR
    new_cli = str(directory / 'inspect-sandbox-tools')
    redirected = []
    # Inspect's eager imports can already have copied these constants. Updating
    # the defining module alone would leave bridge/transport/cleanup inconsistent.
    for name, module in list(sys.modules.items()):
        if not name.startswith('inspect_ai.') or module is None:
            continue
        changed = False
        for key, before, after in [('SANDBOX_CLI', old_cli, new_cli),
                                   ('SANDBOX_TOOLS_DIR', old_dir, str(directory))]:
            if getattr(module, key, None) == before:
                setattr(module, key, after)
                changed = True
        if changed:
            redirected.append(name)
    if cli.SANDBOX_CLI != new_cli:
        raise RuntimeError('Inspect path relocation was not applied')
    return redirected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tools-directory', required=True, type=Path)
    parser.add_argument('--runner', required=True, type=Path)
    parser.add_argument('runner_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    modules = activate(args.tools_directory)
    print(json.dumps({'inspect_tools_directory': str(args.tools_directory),
                      'redirected_modules': modules}), flush=True)
    runner = args.runner.resolve()
    remaining = args.runner_args[1:] if args.runner_args[:1] == ['--'] else args.runner_args
    sys.path.insert(0, str(runner.parent))
    sys.argv = [str(runner), *remaining]
    runpy.run_path(str(runner), run_name='__main__')


if __name__ == '__main__':
    main()
