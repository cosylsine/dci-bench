"""Run the real shell control flow with synthetic processes, without GPUs."""
import json
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Benchmark20LauncherTests(unittest.TestCase):
    def launch(self, *, mode=None, fail_stage="", memory="0.80", frozen=False,
               prepare_fail=False, ensure_fail=False, dry_run=False, warm=False, preflight_concurrency="4",
               full=False, concurrency="4", selected_budget=64000, inspect_timeout="600", fixed_budget=None,
               resume=False, named_run=False, minicpm=False, gemma=False, qwen36=False, split=None,
               task_args=None, vllm_version="0.19.1", extra_env=None, gemma_e4b=False, benchmark18=False):
        gemma = gemma or gemma_e4b
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts"
            scripts.mkdir()
            bindir = root / "env/bin"
            bindir.mkdir(parents=True)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            launcher_name = ('launch_benchmark20_gemma4_5090.sh' if gemma else
                             'launch_benchmark20_minicpm5_5090.sh' if minicpm else
                             'launch_benchmark20_qwen38_5090.sh')
            text = (ROOT / 'scripts' / launcher_name).read_text()
            text = text.replace("BENCH_ENV=/mnt/afs/250010100/miniconda/envs/dci-bench", f"BENCH_ENV={root}/env")
            text = text.replace("SERVING_ENV=/mnt/afs/250010100/miniconda/envs/dci-vllm-qwen38", f"SERVING_ENV={root}/env")
            text = text.replace("SERVING_ENV=/mnt/afs/250010100/miniconda/envs/dci-vllm-minicpm5", f"SERVING_ENV={root}/env")
            text = text.replace(
                'SERVING_ENV="${SERVING_ENV:-/mnt/afs/250010100/miniconda/envs/dci-vllm-minicpm5}"',
                f'SERVING_ENV="${{SERVING_ENV:-{root}/env}}"',
            )
            text = text.replace("MODEL_PATH=/mnt/afs2/202610/Qwen3.8-27B", f"MODEL_PATH={model}")
            text = text.replace("MODEL_PATH=/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Qwen3.6-35B-A3B", f"MODEL_PATH={model}")
            text = text.replace("MODEL_PATH=/mnt/afs/share/gemma-4-31B-it", f"MODEL_PATH={model}")
            text = text.replace("MODEL_PATH=/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/gemma-4-E4B-it",
                                f"MODEL_PATH={model}")
            launcher = scripts / "launch_benchmark20_qwen38_5090.sh"
            launcher.write_text(text)
            if qwen36:
                launcher = scripts / "launch_benchmark20_qwen36_5090.sh"
                shutil.copyfile(ROOT / "scripts" / launcher.name, launcher)
            if gemma or benchmark18:
                launcher = scripts / launcher_name
                launcher.write_text(text)
            if gemma_e4b:
                launcher = scripts / 'launch_benchmark20_gemma4_e4b_5090.sh'
                shutil.copyfile(ROOT / 'scripts' / launcher.name, launcher)
            if benchmark18:
                shutil.copyfile(ROOT / 'scripts/launch_benchmark18_5090.sh',
                                scripts / 'launch_benchmark18_5090.sh')
                launcher = scripts / ('launch_benchmark18_minicpm5_5090.sh' if minicpm else
                                      'launch_benchmark18_gemma4_e4b_5090.sh')
                shutil.copyfile(ROOT / 'scripts' / launcher.name, launcher)
            shutil.copyfile(ROOT / "scripts/serve_vllm_qwen38.sh", scripts / "serve_vllm_qwen38.sh")
            shutil.copyfile(
                ROOT / "scripts/node_bridge_fetch_timeout.mjs",
                scripts / "node_bridge_fetch_timeout.mjs",
            )
            if minicpm:
                (scripts / 'serve_sglang_minicpm5.sh').write_text('''#!/bin/bash
set -euo pipefail
[[ "$REUSE_BACKEND_MANIFEST" == 1 && -f "$BACKEND_MANIFEST_PATH" ]]
[[ "$DCI_PROTOCOL_PROFILE" == document-pool-v2-lite && "$SAMPLING_BACKEND" == pytorch ]]
read -r -a extra <<< "$SGLANG_EXTRA_ARGS"
reasoning=()
if [[ -n "${REASONING_PARSER:-}" ]]; then reasoning=(--reasoning-parser "$REASONING_PARSER"); fi
exec python -m sglang.launch_server --model-path "$MODEL_PATH" --tp-size "$TP_SIZE" \\
  --context-length "$CONTEXT_LENGTH" --dtype "$DTYPE" --tool-call-parser "$TOOL_CALL_PARSER" "${reasoning[@]}" "${extra[@]}"
''')
            (scripts / "ensure_pool_smoke_tools.sh").write_text(
                '#!/bin/sh\nexit "${TEST_DEP_FAIL:-0}"\n')
            prepare = scripts / "prepare_frozen_runtime.sh"
            prepare.write_text("""#!/bin/sh
printf '{\"stage\":\"frozen_prepare\",\"config\":\"%s\",\"bundle\":\"%s\"}\\n' \\
  \"$DCI_RUNTIME_CONFIG\" \"${DCI_RUNTIME_BUNDLE:-}\" >> \"$TEST_TRACE\"
exit \"${TEST_PREPARE_FAIL:-0}\"
""")
            prepare.chmod(0o755)
            fake = bindir / "python"
            fake.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys, time
args = sys.argv[1:]
if args[0] == '-':
    source = sys.stdin.read()
    if 'scripts.inspect_local_runtime' not in source:
        sys.argv = ['-', *args[1:]]
        exec(compile(source, '<launcher-inline>', 'exec'))
    sys.exit(0)
if args[0] == '-c':
    print(os.environ.get('TEST_VLLM_VERSION', '0.19.1'))
    sys.exit(0)
stage = pathlib.Path(args[0]).name
if stage == 'run_benchmark_v2.py':
    stage = 'execute' if '--execute' in args else 'data'
elif args[:2] == ['-m', 'vllm.entrypoints.openai.api_server']:
    stage = 'serve'
elif args[:2] == ['-m', 'sglang.launch_server']:
    stage = 'serve'
elif args[:2] == ['-m', 'dci_bench.backends.manifest']:
    stage = 'manifest'
with open(os.environ['TEST_TRACE'], 'a') as f:
    f.write(json.dumps({'stage': stage, 'args': args,
                        'worker': os.environ.get('VLLM_WORKER_CLS'),
                        'memory': os.environ.get('VLLM_GPU_MEMORY_UTILIZATION'),
                        'node_options': os.environ.get('NODE_OPTIONS')}) + '\\n')
if stage == 'execute':
    output = pathlib.Path(args[args.index('--output')+1])
    output.mkdir(parents=True, exist_ok=True)
    launch = output / 'launch.json'
    if not launch.exists():
        launch.write_text('{"fixture":"original launch"}')
    if os.environ.get('TEST_FAIL_STAGE') == 'kill-execute':
        import signal
        (output / 'sealed-sample').write_text('preserve completed result')
        os.kill(os.getpid(), signal.SIGKILL)
if os.environ.get('TEST_FAIL_STAGE') == stage:
    sys.exit(23)
if stage == 'analyze_benchmark_v2.py':
    pathlib.Path(args[args.index('--output')+1]).write_text(json.dumps(
        {'selected_budget': json.loads(os.environ['TEST_SELECTED_BUDGET'])}))
if stage == 'harness_pilot_runtime.py':
    pathlib.Path(args[args.index('--output')+1]).write_text(json.dumps(
        {'cuda': {'gpus': [{'name': 'RTX 5090', 'capability': [12, 0]}] * 4}}))
if stage == 'manifest':
    pathlib.Path(args[args.index('--output')+1]).write_text('{"fixture":"original backend"}')
if stage == 'serve':
    while True:
        time.sleep(1)
''')
            fake.chmod(0o755)
            curl = bindir / "curl"
            curl.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys, time
for _ in range(100):
    if any(json.loads(line)['stage'] == 'serve' for line in pathlib.Path(os.environ['TEST_TRACE']).read_text().splitlines()):
        break
    time.sleep(.01)
pathlib.Path(sys.argv[sys.argv.index('-o')+1]).write_text(json.dumps({'data':[{'id':os.environ['TEST_MODEL']}]}))
''')
            curl.chmod(0o755)
            trace = root / "trace.jsonl"
            env = {**os.environ, "DRY_RUN": "1" if dry_run else "0", "TEST_TRACE": str(trace),
                   "TEST_FAIL_STAGE": fail_stage, "TEST_PREPARE_FAIL": "23" if prepare_fail else "0",
                   "TEST_DEP_FAIL": "19" if ensure_fail else "0",
                   "VLLM_GPU_MEMORY_UTILIZATION": memory, "PREFLIGHT_CONCURRENCY": preflight_concurrency,
                   "INSPECT_PREFLIGHT_TIMEOUT_SECONDS": inspect_timeout,
                   "CONCURRENCY": concurrency, "TEST_SELECTED_BUDGET": json.dumps(selected_budget),
                   "TEST_VLLM_VERSION": vllm_version,
                   "TEST_MODEL": ('Qwen3.6-35B-A3B' if qwen36 else 'gemma-4-E4B-it' if gemma_e4b else
                                  'gemma-4-31B-it' if gemma else
                                  'MiniCPM5-2B' if minicpm else 'Qwen3.8-27B')}
            if extra_env:
                env.update(extra_env)
            env.pop('DCI_RUNTIME_CONFIG', None)
            env.pop('DCI_RUNTIME_BUNDLE', None)
            if gemma:
                env.update(BENCH_ENV=str(root/'env'), SERVING_ENV=str(root/'env'), MODEL_PATH=str(model))
            if minicpm:
                suite = root / 'suite'
                suite.mkdir()
                (suite / 'config.json').write_text(json.dumps({'query_eligibility': {
                    'version': 'positive-count-1-to-10-v1', 'min_positive_count': 1,
                    'max_positive_count': 10, 'positive_definition': 'canonical_qrel_score_gt_zero',
                    'overflow_policy': 'exclude_query_before_sampling',
                }}))
                env.update(BENCH_ENV=str(root/'env'), SERVING_ENV=str(root/'env'),
                           MODEL_PATH=str(model), BENCHMARK_SUITE=str(suite))
            if frozen or minicpm or benchmark18:
                config = root/'runtime.json'
                config.write_text('{}')
                env['DCI_RUNTIME_CONFIG'] = str(config)
                if not warm:
                    bundle = root/'rootfs.tar'
                    bundle.write_bytes(b'fixture bundle')
                    env['DCI_RUNTIME_BUNDLE'] = str(bundle)
            command = ["bash", str(launcher), *(['--full'] if full else [])]
            if split is not None:
                command += ['--split', split]
            command += list(task_args or [])
            command += [mode] if mode else []
            if fixed_budget is not None:
                command += ['--token-budget', str(fixed_budget)]
            if named_run:
                command += ['--run-dir', str(root/'named-run')]
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            if resume:
                self.assertNotEqual(result.returncode, 0)
                run_root = 'MiniCPM5-2B/benchmark-v2-dev-runs' if minicpm else 'Qwen3.8-27B/benchmark-v2-full-runs'
                run = root/'named-run' if named_run else next((root/'results'/run_root).iterdir())
                original = {p: p.read_bytes() for p in run.rglob('*') if p.is_file()}
                trace.write_text('')
                env['TEST_FAIL_STAGE'] = ''
                resume_mode = ['--full'] if full else []
                resume_command = ["bash", str(launcher), *resume_mode,
                                  *([] if split is None else ['--split', split]),
                                  *(list(task_args or [])),
                                  '--resume-run', str(run)]
                result = subprocess.run(resume_command, env=env, capture_output=True, text=True, timeout=30)
                for path, content in original.items():
                    self.assertEqual(path.read_bytes(), content, str(path))
            rows = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
            return result, rows

    def test_minicpm_dev_only_uses_sglang_and_unbudgeted_policy(self):
        result, rows = self.launch(minicpm=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r['stage'] for r in rows], [
            'frozen_prepare', 'data', 'check_inspect_parallel.py', 'harness_pilot_runtime.py',
            'manifest', 'serve', 'harness_pilot_warmup.py', 'check_model_harness.py', 'execute'])
        serve = next(r for r in rows if r['stage'] == 'serve')
        for option, value in {'--tool-call-parser': 'minicpm5', '--tp-size': '4',
                              '--context-length': '65536', '--dtype': 'bfloat16',
                              '--max-running-requests': '4', '--mem-fraction-static': '0.80'}.items():
            self.assertEqual(serve['args'][serve['args'].index(option) + 1], value)
        self.assertEqual(serve['args'][:2], ['-m', 'sglang.launch_server'])
        manifest = next(r['args'] for r in rows if r['stage'] == 'manifest')
        self.assertIn('--sglang-version', manifest)
        self.assertNotIn('--vllm-version', manifest)
        self.assertIsNone(serve['worker'])
        self.assertNotIn('--reasoning-parser', serve['args'])
        for row in rows:
            if row['stage'] in ('data', 'execute'):
                self.assertEqual(row['args'][row['args'].index('--split') + 1], 'dev')
                self.assertNotIn('--token-budget', row['args'])

    def test_minicpm_failures_stop_before_evaluation(self):
        for stage in ('harness_pilot_warmup.py',):
            with self.subTest(stage=stage):
                result, rows = self.launch(minicpm=True, fail_stage=stage)
                self.assertEqual(result.returncode, 23)
                self.assertNotIn('execute', [r['stage'] for r in rows])

    def test_published18_launch_and_resume_keep_scope_and_model_identity(self):
        from scripts.analyze_test18_round3 import TASKS_18

        for minicpm in (True, False):
            for resume in (False, True):
                with self.subTest(minicpm=minicpm, resume=resume):
                    model = 'MiniCPM5-2B' if minicpm else 'gemma-4-E4B-it'
                    result, rows = self.launch(
                        minicpm=minicpm, gemma_e4b=not minicpm, benchmark18=True,
                        fail_stage='kill-execute' if resume else '',
                        resume=resume, named_run=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn('frozen_prepare', [row['stage'] for row in rows])
                    for row in rows:
                        if row['stage'] not in ('data', 'execute', 'check_benchmark20_resume.py'):
                            continue
                        args = row['args']
                        self.assertEqual(args[args.index('--split') + 1], 'test')
                        task_start = args.index('--tasks') + 1
                        self.assertEqual(args[task_start:task_start + len(TASKS_18)], TASKS_18)
                        model_flag = '--model-key' if row['stage'] == 'check_benchmark20_resume.py' else '--model'
                        self.assertEqual(args[args.index(model_flag) + 1], model)
                    serve = next(row['args'] for row in rows if row['stage'] == 'serve')
                    tp_flag = '--tp-size' if minicpm else '--tensor-parallel-size'
                    self.assertEqual(serve[serve.index(tp_flag) + 1], '4')
                    execute = next(row for row in rows if row['stage'] == 'execute')
                    self.assertIn('node_bridge_fetch_timeout.mjs', execute['node_options'])
                    if resume:
                        self.assertNotIn('manifest', [row['stage'] for row in rows])
                        self.assertIn('--resume', execute['args'])
                    else:
                        manifest = next(row['args'] for row in rows if row['stage'] == 'manifest')
                        self.assertEqual(manifest[manifest.index('--model-key') + 1], model)
                        self.assertEqual(manifest[manifest.index('--temperature') + 1], '1.0')
                        self.assertEqual(manifest[manifest.index('--top-p') + 1], '0.95')
                        self.assertIn('--enable-thinking', manifest)
                        self.assertNotIn('--reasoning-effort', manifest)
                        if minicpm:
                            self.assertEqual(manifest[manifest.index('--min-p') + 1], '0.0')
                            self.assertNotIn('--top-k', manifest)
                            self.assertEqual(manifest[manifest.index('--reasoning-parser') + 1], 'qwen3')
                            self.assertEqual(serve[serve.index('--reasoning-parser') + 1], 'qwen3')
                        else:
                            self.assertEqual(manifest[manifest.index('--top-k') + 1], '64')
                            self.assertEqual(serve[serve.index('--served-model-name') + 1], model)
                            self.assertEqual(serve[serve.index('--reasoning-parser') + 1], 'gemma4')

    def test_published18_entry_rejects_scope_changes_before_starting_processes(self):
        for minicpm in (True, False):
            for task_args in (['--tasks', 'scientific_zh'], ['--split', 'dev']):
                with self.subTest(minicpm=minicpm, args=task_args):
                    result, rows = self.launch(
                        minicpm=minicpm, gemma_e4b=not minicpm, benchmark18=True,
                        task_args=task_args,
                    )
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertEqual(rows, [])

    def test_published18_dry_plan_does_not_require_a_prepared_runtime(self):
        for minicpm in (True, False):
            with self.subTest(minicpm=minicpm):
                result, rows = self.launch(
                    minicpm=minicpm, gemma_e4b=not minicpm, benchmark18=True, dry_run=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual([row['stage'] for row in rows], ['data'])
                self.assertNotIn('--runtime-config', rows[0]['args'])

    def test_published18_rejects_unsupported_reasoning_effort(self):
        for minicpm in (True, False):
            with self.subTest(minicpm=minicpm):
                result, rows = self.launch(
                    minicpm=minicpm, gemma_e4b=not minicpm, benchmark18=True,
                    extra_env={'DCI_REASONING_EFFORT': 'high'},
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn('do not support DCI_REASONING_EFFORT', result.stderr)
                self.assertEqual(rows, [])

    def test_minicpm_plan_and_cpu_preflight_do_not_start_serving(self):
        result, rows = self.launch(minicpm=True, dry_run=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r['stage'] for r in rows], ['data'])
        result, rows = self.launch(minicpm=True, mode='--preflight-only')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r['stage'] for r in rows], ['frozen_prepare', 'data', 'check_inspect_parallel.py'])

    def test_minicpm_resume_preserves_artifacts_after_interrupted_execution(self):
        result, rows = self.launch(minicpm=True, fail_stage='kill-execute', resume=True, named_run=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('manifest', [r['stage'] for r in rows])
        self.assertIn('--resume', next(r['args'] for r in rows if r['stage'] == 'execute'))
        for row in rows:
            if row['stage'] == 'check_benchmark20_resume.py':
                self.assertIn('dev', row['args'])
                self.assertIn('MiniCPM5-2B', row['args'])

    def test_gemma4_uses_its_model_and_parsers_after_cpu_preflight(self):
        result, rows = self.launch(gemma=True, full=True, frozen=True,
                                   task_args=['--tasks', 'medical_en', 'web_zh'])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r['stage'] for r in rows], [
            'frozen_prepare', 'data', 'check_inspect_parallel.py', 'harness_pilot_runtime.py',
            'manifest', 'serve', 'harness_pilot_warmup.py', 'check_model_harness.py', 'execute'])
        serve = next(r for r in rows if r['stage'] == 'serve')
        self.assertIsNone(serve['worker'])
        for flag, value in {'--served-model-name': 'gemma-4-31B-it',
                            '--tool-call-parser': 'gemma4', '--reasoning-parser': 'gemma4',
                            '--tensor-parallel-size': '4', '--max-model-len': '65536',
                            '--max-num-seqs': '4', '--dtype': 'bfloat16'}.items():
            self.assertEqual(serve['args'][serve['args'].index(flag) + 1], value)
        self.assertIn('--language-model-only', serve['args'])
        for row in rows:
            if row['stage'] in ('data', 'execute'):
                args = row['args']
                self.assertEqual(args[args.index('--model') + 1], 'gemma-4-31B-it')
                start = args.index('--tasks') + 1
                self.assertEqual(args[start:start + 2], ['medical_en', 'web_zh'])
                self.assertEqual(args[args.index('--split') + 1], 'test')
        manifest = next(r['args'] for r in rows if r['stage'] == 'manifest')
        self.assertEqual(manifest[manifest.index('--model-key') + 1], 'gemma-4-31B-it')
        self.assertEqual(manifest[manifest.index('--tool-call-parser') + 1], 'gemma4')
        self.assertEqual(manifest[manifest.index('--reasoning-parser') + 1], 'gemma4')

    def test_qwen36_uses_its_model_in_service_manifest_evaluation_and_resume(self):
        tasks = ['medical_en', 'web_zh']
        for resume in (False, True):
            with self.subTest(resume=resume):
                result, rows = self.launch(qwen36=True, full=True, frozen=True,
                                           fail_stage='kill-execute' if resume else '',
                                           resume=resume, named_run=True,
                                           task_args=['--tasks', *tasks])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                serve = next(row['args'] for row in rows if row['stage'] == 'serve')
                self.assertEqual(serve[serve.index('--served-model-name') + 1], 'Qwen3.6-35B-A3B')
                self.assertEqual(serve[serve.index('--tensor-parallel-size') + 1], '4')
                self.assertIn('--enable-prefix-caching', serve)
                self.assertIn('--enable-chunked-prefill', serve)
                self.assertEqual(serve[serve.index('--mamba-cache-mode') + 1], 'align')
                for row in rows:
                    if row['stage'] not in ('data', 'manifest', 'check_benchmark20_resume.py', 'execute'):
                        continue
                    args = row['args']
                    flag = '--model' if row['stage'] in ('data', 'execute') else '--model-key'
                    self.assertEqual(args[args.index(flag) + 1], 'Qwen3.6-35B-A3B')
                    if row['stage'] == 'manifest':
                        self.assertIn('--enable-prefix-caching', args)
                        self.assertEqual(args[args.index('--mamba-cache-mode') + 1], 'align')
                    if row['stage'] != 'manifest':
                        start = args.index('--tasks') + 1
                        self.assertEqual(args[start:start + len(tasks)], tasks)
                        self.assertEqual(args[args.index('--split') + 1], 'test')
                if resume:
                    self.assertNotIn('manifest', [row['stage'] for row in rows])
                    self.assertEqual(sum(row['stage'] == 'check_benchmark20_resume.py' for row in rows), 2)
                    self.assertIn('--resume', next(row['args'] for row in rows if row['stage'] == 'execute'))

    def test_gemma4_and_qwen36_plan_and_preflight_do_not_start_gpu_or_model(self):
        for model in ({'gemma': True}, {'qwen36': True}):
            for options in ({'dry_run': True}, {'mode': '--preflight-only'}):
                with self.subTest(model=model, options=options):
                    result, rows = self.launch(**model, **options)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn('data', [r['stage'] for r in rows])
                    self.assertNotIn('harness_pilot_runtime.py', [r['stage'] for r in rows])
                    self.assertNotIn('serve', [r['stage'] for r in rows])
                    self.assertNotIn('execute', [r['stage'] for r in rows])

    def test_gemma4_failed_warmup_stops_before_evaluation(self):
        result, rows = self.launch(gemma=True, fail_stage='harness_pilot_warmup.py')
        self.assertEqual(result.returncode, 23)
        self.assertNotIn('execute', [r['stage'] for r in rows])

    def test_gemma4_resume_keeps_original_backend_and_selected_tasks(self):
        tasks = ['medical_en', 'web_zh']
        result, rows = self.launch(gemma=True, full=True, fail_stage='kill-execute',
                                   resume=True, named_run=True, task_args=['--tasks', *tasks])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('manifest', [r['stage'] for r in rows])
        self.assertEqual(sum(r['stage'] == 'check_benchmark20_resume.py' for r in rows), 2)
        for row in rows:
            if row['stage'] == 'check_benchmark20_resume.py':
                self.assertEqual(row['args'][row['args'].index('--model-key') + 1], 'gemma-4-31B-it')
                start = row['args'].index('--tasks') + 1
                self.assertEqual(row['args'][start:start + len(tasks)], tasks)
        execute = next(r['args'] for r in rows if r['stage'] == 'execute')
        self.assertIn('--resume', execute)

    def test_task_subset_reaches_plan_preflight_execute_and_resume_for_each_launcher(self):
        task_args = ['--tasks', 'TaskB', 'TaskA,TaskC', 'TaskB', '--task', 'TaskD,TaskE']
        def raw_task_tokens(args):
            observed = []
            for index, token in enumerate(args):
                if token in ('--tasks', '--task'):
                    observed.append(token)
                    value_index = index + 1
                    while value_index < len(args) and not args[value_index].startswith('--'):
                        observed.append(args[value_index])
                        value_index += 1
            return observed

        for minicpm, split in ((False, 'smoke'), (True, 'dev')):
            with self.subTest(minicpm=minicpm, split=split):
                result, rows = self.launch(minicpm=minicpm, split=split, task_args=task_args,
                                           fail_stage='kill-execute', resume=True, named_run=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                stages = [row['stage'] for row in rows]
                self.assertIn('data', stages)
                self.assertIn('execute', stages)
                self.assertIn('check_benchmark20_resume.py', stages)
                for row in rows:
                    if row['stage'] in ('data', 'execute', 'check_benchmark20_resume.py'):
                        args = row['args']
                        self.assertEqual(raw_task_tokens(args), task_args, row)
                        self.assertIn('--split', args)
                        self.assertEqual(args[args.index('--split') + 1], split)

    def test_explicit_split_reaches_data_and_keeps_default_model_flow(self):
        task_args = ['--tasks', 'TaskB', 'TaskA,TaskC', 'TaskB', '--task', 'TaskD,TaskE']

        def raw_task_tokens(args):
            observed = []
            for index, token in enumerate(args):
                if token in ('--tasks', '--task'):
                    observed.append(token)
                    value_index = index + 1
                    while value_index < len(args) and not args[value_index].startswith('--'):
                        observed.append(args[value_index])
                        value_index += 1
            return observed

        for minicpm, split in ((False, 'dev'), (True, 'smoke')):
            with self.subTest(minicpm=minicpm, split=split):
                result, rows = self.launch(minicpm=minicpm, split=split, task_args=task_args, dry_run=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                data = [row['args'] for row in rows if row['stage'] == 'data']
                self.assertEqual(len(data), 1)
                self.assertEqual(data[0][data[0].index('--split') + 1], split)
                self.assertEqual(raw_task_tokens(data[0]), task_args)
                self.assertNotIn('serve', [row['stage'] for row in rows])

    def test_full_and_split_are_rejected_before_any_gpu_stage(self):
        for minicpm in (False, True):
            with self.subTest(minicpm=minicpm):
                result, rows = self.launch(minicpm=minicpm, full=True, split='dev')
                self.assertEqual(result.returncode, 2)
                self.assertEqual(rows, [])

    def test_empty_task_option_is_rejected_before_any_gpu_stage(self):
        for minicpm in (False, True):
            with self.subTest(minicpm=minicpm):
                result, rows = self.launch(minicpm=minicpm, task_args=['--tasks'])
                self.assertEqual(result.returncode, 2)
                self.assertEqual(rows, [])

    def test_complete_launch_orders_kernel_probe_profile_worker_and_evaluation(self):
        result, rows = self.launch(memory="0.75")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r["stage"] for r in rows], [
            "data", "check_inspect_parallel.py", "harness_pilot_runtime.py", "check_gdn_kernels.py",
            "manifest", "serve", "harness_pilot_warmup.py", "check_model_harness.py", "execute"])
        serve = next(r for r in rows if r["stage"] == "serve")
        args = serve["args"]
        for name, value in {"--max-num-batched-tokens": "4096", "--max-model-len": "65536",
                            "--gpu-memory-utilization": "0.75", "--tensor-parallel-size": "4",
                            "--dtype": "bfloat16", "--mamba-cache-mode": "align",
                            "--max-cudagraph-capture-size": "32"}.items():
            self.assertEqual(args[args.index(name) + 1], value)
        self.assertIn('--enable-prefix-caching', args)
        self.assertIn('--enable-chunked-prefill', args)
        self.assertNotIn('--enforce-eager', args)
        self.assertNotIn('--worker-cls', args)
        self.assertIsNone(serve["worker"])
        execute = next(r for r in rows if r["stage"] == "execute")
        self.assertIn("node_bridge_fetch_timeout.mjs", execute["node_options"] or "")
        manifest = next(r["args"] for r in rows if r["stage"] == "manifest")
        self.assertEqual(manifest[manifest.index("--gpu-memory-utilization") + 1], "0.75")
        self.assertIn('--enable-prefix-caching', manifest)
        self.assertEqual(manifest[manifest.index('--mamba-cache-mode') + 1], 'align')
        warmup = next(r["args"] for r in rows if r["stage"] == "harness_pilot_warmup.py")
        self.assertEqual(warmup[warmup.index("--backend-manifest") + 1],
                         next(r["args"] for r in rows if r["stage"] == "manifest")[
                             manifest.index("--output") + 1])

    def test_legacy_vllm_017_enables_gdn_worker_and_eager_fallback(self):
        result, rows = self.launch(
            vllm_version="0.17.0",
            extra_env={"VLLM_ENFORCE_EAGER": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        serve = next(r for r in rows if r["stage"] == "serve")
        args = serve["args"]
        self.assertEqual(
            args[args.index("--worker-cls") + 1],
            "dci_bench.backends.vllm_gdn_worker.GDNWarmupWorker",
        )
        self.assertIn("--enforce-eager", args)
        self.assertNotIn("--max-cudagraph-capture-size", args)
        self.assertEqual(
            serve["worker"],
            "dci_bench.backends.vllm_gdn_worker.GDNWarmupWorker",
        )

    def test_serving_diagnostic_skips_data_and_benchmark_but_requires_warmup(self):
        result, rows = self.launch(mode="--serving-smoke-only")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r["stage"] for r in rows], ["harness_pilot_runtime.py", "check_gdn_kernels.py",
            "manifest", "serve", "harness_pilot_warmup.py"])
        self.assertIn("benchmark not executed", result.stdout)

    def test_preflight_concurrency_is_forwarded_independently_of_model_concurrency(self):
        for workers in ('1', '4', '8'):
            with self.subTest(workers=workers):
                result, rows = self.launch(mode="--preflight-only", preflight_concurrency=workers)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                args = next(row['args'] for row in rows if row['stage'] == 'data')
                self.assertEqual(args[args.index('--preflight-concurrency') + 1], workers)
                self.assertEqual(args[args.index('--concurrency') + 1], '4')
                self.assertNotIn('serve', [row['stage'] for row in rows])

    def test_frozen_serving_diagnostic_skips_runtime_and_data_preparation(self):
        result, rows = self.launch(mode="--serving-smoke-only", frozen=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r["stage"] for r in rows], ["harness_pilot_runtime.py", "check_gdn_kernels.py",
            "manifest", "serve", "harness_pilot_warmup.py"])

    def test_failed_kernel_probe_stops_before_manifest_or_model_load(self):
        result, rows = self.launch(mode="--serving-smoke-only", fail_stage="check_gdn_kernels.py")
        self.assertEqual(result.returncode, 23)
        self.assertEqual([r["stage"] for r in rows], ["harness_pilot_runtime.py", "check_gdn_kernels.py"])

    def test_failed_service_warmup_never_starts_benchmark(self):
        result, rows = self.launch(fail_stage="harness_pilot_warmup.py")
        self.assertEqual(result.returncode, 23)
        self.assertNotIn("execute", [r["stage"] for r in rows])

    def test_failed_model_harness_gate_stops_every_launcher_before_benchmark(self):
        for model in ({}, {'minicpm': True}, {'gemma': True}, {'qwen36': True}):
            with self.subTest(model=model):
                result, rows = self.launch(fail_stage='check_model_harness.py', **model)
                self.assertEqual(result.returncode, 23)
                self.assertEqual(rows[-1]['stage'], 'check_model_harness.py')
                self.assertNotIn('execute', [row['stage'] for row in rows])

    def test_legacy_token_budget_is_rejected_before_preflight(self):
        result, rows = self.launch(fixed_budget=64000)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(rows, [])

    def test_cpu_only_mode_never_probes_or_loads_gpu(self):
        result, rows = self.launch(mode="--preflight-only")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r["stage"] for r in rows], ["data", "check_inspect_parallel.py"])

    def test_inspect_timeout_reaches_probe_and_is_logged(self):
        for seconds in ('600', '900'):
            with self.subTest(seconds=seconds):
                result, rows = self.launch(mode='--preflight-only', inspect_timeout=seconds)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                args = next(row['args'] for row in rows if row['stage'] == 'check_inspect_parallel.py')
                self.assertEqual(args[args.index('--sample-timeout-seconds') + 1], seconds)
                self.assertIn(f'inspect_preflight_timeout_seconds={seconds}', result.stdout)

    def test_invalid_inspect_timeout_stops_before_preflight(self):
        for seconds in ('0', '-1', 'abc'):
            with self.subTest(seconds=seconds):
                result, rows = self.launch(mode='--preflight-only', inspect_timeout=seconds)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(rows, [])

    def test_frozen_configuration_reaches_data_bridge_and_evaluation(self):
        result, rows = self.launch(frozen=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r["stage"] for r in rows][:2], ["frozen_prepare", "data"])
        prepare = rows[0]
        self.assertTrue(prepare["config"].endswith("runtime.json"))
        self.assertTrue(prepare["bundle"].endswith("rootfs.tar"))
        paths = []
        for row in rows:
            if row['stage'] in ('data', 'check_inspect_parallel.py', 'check_model_harness.py', 'execute'):
                paths.append(row['args'][row['args'].index('--runtime-config') + 1])
        self.assertEqual(len(paths), 4)
        self.assertEqual(len(set(paths)), 1)

    def test_frozen_prepare_failure_stops_before_data_or_gpu(self):
        result, rows = self.launch(frozen=True, prepare_fail=True)
        self.assertEqual(result.returncode, 23)
        self.assertEqual([r["stage"] for r in rows], ["frozen_prepare"])

    def test_frozen_warm_cache_reuses_without_bundle(self):
        result, rows = self.launch(frozen=True, warm=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(rows[0]["stage"], "frozen_prepare")
        self.assertEqual(rows[0]["bundle"], "")

    def test_dependency_failure_stops_before_frozen_prepare_or_gpu(self):
        result, rows = self.launch(frozen=True, ensure_fail=True)
        self.assertEqual(result.returncode, 19)
        self.assertEqual(rows, [])

    def test_dry_run_does_not_prepare_frozen_runtime_or_start_gpu(self):
        result, rows = self.launch(frozen=True, dry_run=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([r["stage"] for r in rows], ["data"])
        self.assertNotIn("frozen_prepare", result.stdout + result.stderr)

    def test_full_run_goes_directly_to_formal_test_without_budget_flags(self):
        result, rows = self.launch(full=True, frozen=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = [r['args'] for r in rows if r['stage'] == 'data']
        self.assertEqual([a[a.index('--split')+1] for a in data], ['test'])
        executions = [r['args'] for r in rows if r['stage'] == 'execute']
        self.assertEqual(len(executions), 1)
        self.assertEqual(executions[0][executions[0].index('--split')+1], 'test')
        self.assertNotIn('--token-budget', executions[0])
        self.assertNotIn('--calibration', executions[0])
        self.assertNotIn('--budget-selection', executions[0])
        self.assertEqual(len({a[a.index('--backend-manifest')+1] for a in executions}), 1)
        self.assertEqual(len({a[a.index('--runtime-config')+1] for a in executions}), 1)
        outputs = [Path(a[a.index('--output')+1]) for a in executions]
        self.assertEqual([p.name for p in outputs], ['test'])
        self.assertTrue(all('benchmark-v2-full-runs' in str(p) for p in outputs))
        self.assertNotIn('analyze_benchmark_v2.py', [r['stage'] for r in rows])
        self.assertEqual(sum(r['stage'] == 'serve' for r in rows), 1)

    def test_model_concurrency_reaches_service_manifest_bridge_warmup_and_all_runs(self):
        result, rows = self.launch(full=True, concurrency='8', preflight_concurrency='4')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        flags = {'serve': '--max-num-seqs', 'manifest': '--max-num-seqs',
                 'check_inspect_parallel.py': '--max-concurrency', 'harness_pilot_warmup.py': '--concurrency',
                 'check_model_harness.py': '--concurrency',
                 'data': '--concurrency', 'execute': '--concurrency'}
        for row in rows:
            if row['stage'] in flags:
                args = row['args']
                self.assertEqual(args[args.index(flags[row['stage']])+1], '8', row)
                if row['stage'] == 'data':
                    self.assertEqual(args[args.index('--preflight-concurrency')+1], '4')

    def test_full_preflight_and_dry_run_never_start_model(self):
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run):
                result, rows = self.launch(full=True, dry_run=dry_run,
                                         mode=None if dry_run else '--preflight-only')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn('serve', [r['stage'] for r in rows])
                self.assertNotIn('execute', [r['stage'] for r in rows])
                data = [r['args'] for r in rows if r['stage'] == 'data']
                self.assertEqual([a[a.index('--split')+1] for a in data], ['test'])

    def test_legacy_token_budget_is_rejected_before_any_work(self):
        for options in ({'fixed_budget': 64000}, {'full': True, 'fixed_budget': 128000}):
            result, rows = self.launch(**options)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(rows, [])

    def test_resume_after_killed_execution_preserves_original_artifacts(self):
        result, rows = self.launch(full=True, fail_stage='kill-execute',
                                   resume=True, named_run=True, frozen=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('manifest', [r['stage'] for r in rows])
        self.assertEqual(sum(r['stage'] == 'check_benchmark20_resume.py' for r in rows), 2)
        execute = next(r['args'] for r in rows if r['stage'] == 'execute')
        self.assertIn('--resume', execute)
        output = Path(execute[execute.index('--output')+1])
        self.assertEqual(output.parts[-2:], ('named-run', 'test'))
        preflight = next(r['args'] for r in rows if r['stage'] == 'data')
        self.assertIn('resume-attempts', preflight[preflight.index('--output')+1])

    def test_resume_before_backend_creation_restarts_preparation(self):
        result, rows = self.launch(full=True, fail_stage='check_gdn_kernels.py', resume=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('manifest', [r['stage'] for r in rows])
        execute = next(r['args'] for r in rows if r['stage'] == 'execute')
        self.assertNotIn('--resume', execute)

    def test_invalid_concurrency_stops_before_preflight_or_gpu(self):
        for options in ({'concurrency': '3'}, {'preflight_concurrency': '0'}):
            with self.subTest(options=options):
                result, rows = self.launch(full=True, **options)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(rows, [])

    def test_inspect_probe_parser_accepts_all_launcher_concurrency_values(self):
        spec = importlib.util.spec_from_file_location('inspect_parallel_probe', ROOT/'scripts/check_inspect_parallel.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for concurrency in ('4', '8', '16'):
            with self.subTest(concurrency=concurrency):
                argv = ['check_inspect_parallel.py', '--runtime', str(ROOT), '--tools-directory', '/tmp/tools',
                        '--output', '/tmp/probe-unused', '--max-concurrency', concurrency, '--child']
                with patch.object(sys, 'argv', argv), patch.object(module, 'child') as child:
                    module.main()
                child.assert_called_once()
                self.assertEqual(child.call_args.args[0].max_concurrency, int(concurrency))

    def test_optional_vendor_generation_env_vars_forward_only_when_set(self):
        default_result, default_rows = self.launch(qwen36=True)
        self.assertEqual(default_result.returncode, 0, default_result.stdout + default_result.stderr)
        default_manifest = next(r['args'] for r in default_rows if r['stage'] == 'manifest')
        for flag in ('--temperature', '--top-p', '--top-k', '--presence-penalty',
                     '--enable-thinking', '--reasoning-effort', '--parallel-tool-calls'):
            self.assertNotIn(flag, default_manifest)

        with patch.dict(os.environ, {
            'DCI_TEMPERATURE': '1.0',
            'DCI_TOP_P': '0.95',
            'DCI_TOP_K': '20',
            'DCI_PRESENCE_PENALTY': '0.0',
            'DCI_ENABLE_THINKING': '1',
            'DCI_REASONING_EFFORT': 'high',
            'DCI_PARALLEL_TOOL_CALLS': '1',
        }):
            result, rows = self.launch(qwen36=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        manifest = next(r['args'] for r in rows if r['stage'] == 'manifest')
        self.assertEqual(manifest[manifest.index('--temperature') + 1], '1.0')
        self.assertEqual(manifest[manifest.index('--top-p') + 1], '0.95')
        self.assertEqual(manifest[manifest.index('--top-k') + 1], '20')
        self.assertEqual(manifest[manifest.index('--presence-penalty') + 1], '0.0')
        self.assertEqual(manifest[manifest.index('--reasoning-effort') + 1], 'high')
        self.assertIn('--enable-thinking', manifest)
        self.assertIn('--parallel-tool-calls', manifest)


if __name__ == "__main__":
    unittest.main()
