#!/usr/bin/env python3
"""Check an unbudgeted restart without rewriting its canonical artifacts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dci_bench.models.registry import get_model, list_models
from scripts.eval import run_benchmark_v2 as runner


def load_backend_manifest(path: Path) -> dict:
    """Load a backend manifest under the document-pool profile.

    The manifest contract is selected while importing the loader.  Keep this
    boundary lazy so a direct resume invocation cannot import the default
    profile before the launcher has selected the null-output-cap contract.
    """

    previous_profile = os.environ.get('DCI_PROTOCOL_PROFILE')
    os.environ.setdefault('DCI_PROTOCOL_PROFILE', 'document-pool-v2-lite')
    try:
        from dci_bench.backends.manifest import load_backend_manifest as _load_backend_manifest

        return _load_backend_manifest(path)
    finally:
        if previous_profile is None:
            os.environ.pop('DCI_PROTOCOL_PROFILE', None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--token-budget', dest='legacy_token_budget')
    parser.add_argument('--concurrency', type=int, required=True)
    parser.add_argument('--runtime-config', type=Path)
    parser.add_argument('--serving-version')
    parser.add_argument('--split', choices=['smoke', 'test', 'dev'], default='test')
    parser.add_argument('--tasks', '--task', dest='tasks', action='append', nargs='+',
                        help='selected task names; repeat the option or pass comma-delimited values')
    parser.add_argument('--model-key', choices=[spec.name for spec in list_models(kind='local_llm')]
                        + ['MiniCPM5-2B'],
                        default='Qwen3.8-27B')
    args = parser.parse_args(argv)
    if args.legacy_token_budget is not None:
        raise ValueError('--token-budget was removed for unbudgeted document evaluation')
    backend_path = args.run.resolve() / 'backend.json'
    launch_path = args.run.resolve() / args.split / 'launch.json'
    if (args.run / args.split).exists() and not launch_path.is_file():
        raise ValueError(f'{args.split} directory has no launch.json; preserve it for inspection')
    if launch_path.is_file() and not backend_path.is_file():
        raise ValueError('resume requires the original backend.json')
    if launch_path.is_file():
        original_launch = json.loads(launch_path.read_text())
        if 'token_budget' in original_launch or 'budget_policy' in original_launch:
            raise ValueError('legacy budgeted run cannot be resumed by an unbudgeted launch')

    if backend_path.is_file():
        manifest = load_backend_manifest(backend_path)
        minicpm = args.model_key == 'MiniCPM5-2B'
        defaults = {} if minicpm else get_model(args.model_key).defaults
        expected = {
            'kind': 'sglang' if minicpm else 'vllm',
            'context_length': int(os.environ.get('MAX_MODEL_LEN', '65536')),
            'tensor_parallel_size': int(os.environ.get('TENSOR_PARALLEL_SIZE', '4')),
            'dtype': os.environ.get('DTYPE', 'bfloat16'),
            'tool_call_parser': 'minicpm5' if minicpm else defaults['tool_call_parser'],
            'base_url': f"http://127.0.0.1:{os.environ['SGLANG_PORT' if minicpm else 'VLLM_PORT']}/v1",
        }
        if minicpm:
            expected.update(
                max_running_requests=args.concurrency, sampling_backend='pytorch',
                mem_fraction_static=float(os.environ['SGLANG_MEM_FRACTION_STATIC']),
                reasoning_parser=os.environ.get('REASONING_PARSER') or None,
            )
        else:
            expected.update(
                reasoning_parser=defaults.get('reasoning_parser'),
                language_model_only=defaults.get('language_model_only', False),
                max_num_seqs=args.concurrency,
                gpu_memory_utilization=float(os.environ['VLLM_GPU_MEMORY_UTILIZATION']),
            )
            if defaults.get('serving_family') == 'qwen3':
                expected.update(enable_prefix_caching=True, mamba_cache_mode='align')
        if args.serving_version:
            expected['version'] = args.serving_version
        for key, value in expected.items():
            if manifest['backend'].get(key) != value:
                raise ValueError('resume serving configuration differs: ' + key)
        recorded_environment = manifest['backend'].get('runtime', {}).get('launch_environment', {})
        for variable in (
            'TRUST_REMOTE_CODE', 'VLLM_USE_RUST_FRONTEND', 'CUDA_HOME', 'CUDA_PATH',
            'CC', 'CXX', 'CUDAHOSTCXX', 'DG_JIT_NVCC_COMPILER',
        ):
            if variable in recorded_environment and recorded_environment[variable] != os.environ.get(variable):
                raise ValueError('resume serving environment differs: ' + variable
                                 + '; start a new run directory for the new settings')
        requested_generation = {}
        for key, variable, convert in (
            ('temperature', 'DCI_TEMPERATURE', float),
            ('top_p', 'DCI_TOP_P', float),
            ('top_k', 'DCI_TOP_K', int),
            ('min_p', 'DCI_MIN_P', float),
            ('presence_penalty', 'DCI_PRESENCE_PENALTY', float),
            ('repetition_penalty', 'DCI_REPETITION_PENALTY', float),
            ('reasoning_effort', 'DCI_REASONING_EFFORT', str),
        ):
            value = os.environ.get(variable)
            if value:
                requested_generation[key] = convert(value)
        for key, variable in (('enable_thinking', 'DCI_ENABLE_THINKING'),
                              ('preserve_thinking', 'DCI_PRESERVE_THINKING'),
                              ('parallel_tool_calls', 'DCI_PARALLEL_TOOL_CALLS')):
            value = os.environ.get(variable)
            if value:
                if value not in ('0', '1', 'false', 'true'):
                    raise ValueError(variable + ' must be 0, 1, false or true')
                requested_generation[key] = value in ('1', 'true')
        for key, value in requested_generation.items():
            if manifest['backend']['generation_config'].get(key) != value:
                raise ValueError('resume generation configuration differs: ' + key
                                 + '; start a new run directory for the new settings')
        model_path = Path(os.environ['MODEL_PATH']).resolve()
        for key, value in {
            'model_key': args.model_key, 'served_model_name': args.model_key,
            'source_path': str(model_path),
            'config_sha256': runner.sha256_file(model_path / 'config.json'),
        }.items():
            if manifest['model'].get(key) != value:
                raise ValueError('resume model configuration differs: ' + key)

    # The second check validates the installed serving version just before load.
    if args.serving_version:
        return 0
    if not launch_path.is_file():
        print(f'No {args.split} launch yet; restart preparation in the same run directory.')
        return 0
    runtime = runner.verify_runtime_config(args.runtime_config)
    kwargs = dict(split=args.split, concurrency=args.concurrency, backend_path=backend_path)
    if args.tasks:
        kwargs['tasks'] = [task for group in args.tasks for task in group]
    if runtime is not None:
        kwargs['agent_runtime'] = runtime
    plan = runner.build_plan(args.suite.resolve(), **kwargs)
    plan.update(wall_time_limit_hours=None, price_quote=None, preflight_only=False)
    plan['fingerprint'] = runner.fingerprint(plan)
    previous_launch = json.loads(launch_path.read_text())
    if not runner.resume_plan_matches(previous_launch, plan):
        raise ValueError('resume launch fingerprint/configuration differs; preserve original data and settings')
    if previous_launch.get('source_fingerprint') != plan.get('source_fingerprint'):
        print(
            '[check_benchmark20_resume] warning: repository source changed since initial launch; continuing resume '
            '(set DCI_STRICT_SOURCE_CHECK=1 to enforce exact source hash).',
            file=sys.stderr,
        )
    print('Resume launch identity matches; original backend.json retained.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
