"""Run selected document tasks using a model preset or an existing service."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from dci_bench.evaluation import get_tasks


ROOT = Path(__file__).resolve().parents[1]
MODEL_LAUNCHERS = {
    'Qwen3.6-35B-A3B': 'launch_benchmark20_qwen36_5090.sh',
    'Qwen3.8-27B': 'launch_benchmark20_qwen38_5090.sh',
    'MiniCPM5-2B': 'launch_benchmark20_minicpm5_5090.sh',
    'gemma-4-31B-it': 'launch_benchmark20_gemma4_5090.sh',
    'gemma-4-E4B-it': 'launch_benchmark20_gemma4_e4b_5090.sh',
}
DEFAULT_SUITE = '/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', '--model-key', dest='model',
                        help='preset model key, or any model key with --backend-manifest')
    parser.add_argument('--tasks', '--task', nargs='+', action='extend',
                        help='space- or comma-separated task IDs; repeatable; default: all 20 tasks')
    parser.add_argument('--list-tasks', action='store_true')
    parser.add_argument('--list-models', action='store_true', help='list built-in local serving presets')
    parser.add_argument('--suite', type=Path,
                        default=Path(os.environ.get('BENCHMARK_SUITE', DEFAULT_SUITE)))
    split = parser.add_mutually_exclusive_group()
    split.add_argument('--split', choices=['smoke', 'dev', 'test'], default='smoke')
    split.add_argument('--full', dest='split', action='store_const', const='test',
                       help='alias for --split test; compatible with --tasks')
    parser.add_argument('--backend-manifest', type=Path, help='use an already running model service')
    parser.add_argument('--prices', type=Path, help='pinned price quote required for a remote API')
    parser.add_argument('--runtime-config', type=Path,
                        default=os.environ.get('DCI_RUNTIME_CONFIG'))
    parser.add_argument('--concurrency', type=int, choices=[4, 8, 16],
                        default=int(os.environ.get('CONCURRENCY', '4')))
    parser.add_argument('--preflight-concurrency', type=int, choices=[1, 2, 4, 8, 16],
                        default=int(os.environ.get('PREFLIGHT_CONCURRENCY', '4')))
    parser.add_argument('--bridge-port', type=int)
    parser.add_argument('--output', '--run-dir', dest='output', type=Path)
    parser.add_argument('--resume', action='store_true', help='resume the identical --output directory')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true', help='start evaluation; default: print plan only')
    action.add_argument('--preflight-only', action='store_true', help='CPU checks without model calls')
    action.add_argument('--serving-smoke-only', action='store_true', help='check a preset service without evaluation')
    args = parser.parse_args(argv)
    if args.list_tasks or args.list_models:
        values = {}
        if args.list_tasks:
            values['tasks'] = get_tasks()
        if args.list_models:
            values['models'] = sorted(MODEL_LAUNCHERS)
        print(json.dumps(values, ensure_ascii=False, indent=2))
        return 0
    if not args.model:
        parser.error('--model is required unless listing tasks or models')
    if args.backend_manifest is None and args.model not in MODEL_LAUNCHERS:
        parser.error('unknown model preset; supply --backend-manifest for an existing service, '
                     'or use --list-models')
    if args.resume and args.output is None:
        parser.error('--resume requires --output')
    if args.prices and args.backend_manifest is None:
        parser.error('--prices requires --backend-manifest')
    if args.serving_smoke_only and args.backend_manifest is not None:
        parser.error('--serving-smoke-only requires a built-in model preset without --backend-manifest')

    # A plan needs only frozen metadata, even for a local model preset. Service
    # startup remains explicit and uses the established per-model launcher.
    local_launch = args.backend_manifest is None and (
        args.execute or args.preflight_only or args.serving_smoke_only)
    if local_launch:
        command = ['bash', str(ROOT / 'scripts' / MODEL_LAUNCHERS[args.model]), '--split', args.split]
        if args.tasks is not None:
            command.extend(['--tasks', *args.tasks])
        if args.output is not None:
            command.extend(['--resume-run' if args.resume else '--run-dir', str(args.output.resolve())])
        if args.preflight_only:
            command.append('--preflight-only')
        if args.serving_smoke_only:
            command.append('--serving-smoke-only')
        env = dict(os.environ, DRY_RUN='0', BENCHMARK_SUITE=str(args.suite.resolve()),
                   CONCURRENCY=str(args.concurrency), PREFLIGHT_CONCURRENCY=str(args.preflight_concurrency))
        if args.runtime_config:
            env['DCI_RUNTIME_CONFIG'] = str(args.runtime_config.resolve())
        if args.bridge_port is not None:
            env['BRIDGE_PORT'] = str(args.bridge_port)
    else:
        command = [sys.executable, str(ROOT / 'scripts/run_benchmark_v2.py'),
                   '--suite', str(args.suite.resolve()), '--model', args.model,
                   '--split', args.split, '--concurrency', str(args.concurrency),
                   '--preflight-concurrency', str(args.preflight_concurrency)]
        if args.tasks is not None:
            command.extend(['--tasks', *args.tasks])
        for option, value in (('--backend-manifest', args.backend_manifest),
                              ('--prices', args.prices), ('--runtime-config', args.runtime_config),
                              ('--output', args.output)):
            if value is not None:
                command.extend([option, str(value.resolve())])
        if args.bridge_port is not None:
            command.extend(['--bridge-port', str(args.bridge_port)])
        if args.execute:
            command.append('--execute')
        if args.preflight_only:
            command.append('--preflight-only')
        if args.resume:
            command.append('--resume')
        env = dict(os.environ)
    return subprocess.run(command, cwd=ROOT, env=env).returncode
