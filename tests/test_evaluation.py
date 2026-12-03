"""Public model/task selection, dispatch, and frozen-scope contracts."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from dci_bench import DCIBench, get_tasks
from dci_bench import cli
from dci_bench.data.benchmark_v2 import TASK_IDS, _manifest_sha256, audit_benchmark_v2, prepare_benchmark_v2
from scripts import run_benchmark_v2 as runner


class EvaluationInterfaceTests(unittest.TestCase):
    def test_task_names_accept_single_list_commas_and_repetition(self):
        self.assertEqual(len(get_tasks()), 20)
        self.assertEqual(get_tasks('scientific_zh'), ['scientific_zh'])
        self.assertEqual(get_tasks(['scientific_zh, enterprise_zh', 'scientific_zh']),
                         ['enterprise_zh', 'scientific_zh'])
        for invalid in ([], '', ['medical_en,'], ['unknown'], [None]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                get_tasks(invalid)

    def test_listing_needs_no_data_endpoint_or_model_environment(self):
        with patch.object(cli.subprocess, 'run') as spawn, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['--list-tasks', '--list-models']), 0)
        spawn.assert_not_called()
        listing = json.loads(output.getvalue())
        self.assertEqual(listing['tasks'], sorted(TASK_IDS))
        self.assertEqual(listing['models'], ['MiniCPM5-2B', 'Qwen3.6-35B-A3B', 'Qwen3.8-27B',
                                           'gemma-4-31B-it', 'gemma-4-E4B-it'])

    def test_default_is_a_metadata_plan_even_if_dry_run_environment_is_disabled(self):
        with patch.dict('os.environ', {'DRY_RUN': '0'}, clear=True), \
                patch.object(cli.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as spawn:
            self.assertEqual(cli.main(['--model', 'Qwen3.8-27B', '--tasks', 'scientific_zh',
                                       '--tasks', 'enterprise_zh', '--full']), 0)
        command = spawn.call_args.args[0]
        self.assertEqual(Path(command[1]).name, 'run_benchmark_v2.py')
        self.assertNotIn('--execute', command)
        self.assertEqual(command[command.index('--split') + 1], 'test')
        self.assertEqual(command[command.index('--model') + 1], 'Qwen3.8-27B')
        self.assertEqual(command[command.index('--suite') + 1],
                        '/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1')
        self.assertEqual(command[command.index('--tasks') + 1:], ['scientific_zh', 'enterprise_zh'])

    def test_published18_wrapper_preserves_legacy_suite_and_honors_override(self):
        legacy_suite = '/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261130_enc_v1'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scripts = root / 'scripts'
            scripts.mkdir()
            wrapper = scripts / 'launch_benchmark18_5090.sh'
            wrapper.write_text((Path(__file__).resolve().parents[1] / 'scripts' /
                                'launch_benchmark18_5090.sh').read_text())
            wrapper.chmod(0o755)
            for model, delegated in (
                    ('MiniCPM5-2B', 'launch_benchmark20_minicpm5_5090.sh'),
                    ('neural-baselines', 'launch_benchmark18_baselines_5090.sh')):
                delegated_script = scripts / delegated
                delegated_script.write_text(
                    '#!/usr/bin/env bash\n'
                    'set -euo pipefail\n'
                    'printf \'%s\\n\' "$BENCHMARK_SUITE" > "$TRACE"\n')
                delegated_script.chmod(0o755)
                trace = root / f'{model}.suite'
                for override in (None, str(root / 'override-suite')):
                    environment = os.environ.copy()
                    environment.pop('BENCHMARK_SUITE', None)
                    environment['TRACE'] = str(trace)
                    if override is not None:
                        environment['BENCHMARK_SUITE'] = override
                    result = subprocess.run(
                        ['bash', str(wrapper), model],
                        env=environment, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(trace.read_text().strip(), legacy_suite if override is None else override)

    def test_local_presets_select_their_established_serving_launchers(self):
        for model, name in cli.MODEL_LAUNCHERS.items():
            with self.subTest(model=model), patch.object(
                    cli.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as spawn:
                self.assertEqual(cli.main(['--model', model, '--tasks', 'medical_en', '--split', 'dev',
                                           '--execute', '--output', '/tmp/dci-test-output', '--resume']), 0)
                command = spawn.call_args.args[0]
                self.assertEqual(command[:2], ['bash', str(cli.ROOT / 'scripts' / name)])
                self.assertIn('--resume-run', command)
                self.assertEqual(command[command.index('--split') + 1], 'dev')
                self.assertEqual(spawn.call_args.kwargs['env']['DRY_RUN'], '0')

    def test_existing_backend_accepts_any_model_key_and_preserves_audit_arguments(self):
        with patch.object(cli.subprocess, 'run', return_value=subprocess.CompletedProcess([], 7)) as spawn:
            result = cli.main(['--model', 'OtherModel', '--tasks', 'medical_en,scientific_zh',
                               '--backend-manifest', '/tmp/backend.json', '--prices', '/tmp/prices.json',
                               '--execute', '--output', '/tmp/custom-output', '--resume'])
        self.assertEqual(result, 7)
        command = spawn.call_args.args[0]
        self.assertEqual(Path(command[1]).name, 'run_benchmark_v2.py')
        for flag in ('--backend-manifest', '--prices', '--execute', '--resume'):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index('--model') + 1], 'OtherModel')

    def test_invalid_dispatch_stops_before_launching_a_process(self):
        for argv in ([], ['--model', 'Unknown'], ['--model', 'Qwen3.8-27B', '--resume'],
                     ['--model', 'MiniCPM5-2B', '--full', '--split', 'dev']):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), \
                    patch.object(cli.subprocess, 'run') as spawn, self.assertRaises(SystemExit) as error:
                cli.main(argv)
            self.assertEqual(error.exception.code, 2)
            spawn.assert_not_called()

    def test_python_api_returns_summary_and_binds_tasks_to_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bench = DCIBench(tasks=['scientific_zh', 'enterprise_zh'], suite=root / 'suite')
            for backend in (None, root / 'backend.json'):
                with self.subTest(backend=backend):
                    output = root / ('preset' if backend is None else 'endpoint')
                    summary = output / 'test/summary.json' if backend is None else output / 'summary.json'
                    summary.parent.mkdir(parents=True)
                    summary.write_text('{"completed": 200, "complete_scope": false}')
                    with patch('dci_bench.evaluation.subprocess.run') as spawn:
                        result = bench.run('Qwen3.8-27B', output_folder=output, backend_manifest=backend,
                                           resume=True)
                    self.assertEqual(result['completed'], 200)
                    self.assertFalse(result['complete_scope'])
                    command = spawn.call_args.args[0]
                    self.assertEqual(command[command.index('--tasks') + 1:command.index('--split')],
                                     ['enterprise_zh', 'scientific_zh'])
                    self.assertIn('--resume', command)
                    self.assertTrue(spawn.call_args.kwargs['check'])


class TaskSelectionPlanTests(unittest.TestCase):
    def make_suite(self, root, ready=('enterprise_zh', 'scientific_zh')):
        tasks = {task: {'status': 'blocked'} for task in TASK_IDS}
        for task in ready:
            ids = {'smoke': ['q0'], 'dev': [f'q{i}' for i in range(10)],
                   'test': [f'q{i}' for i in range(10, 60)]}
            pools = {}
            for tier in ('lite', 'full'):
                relative = Path('tasks') / task / tier
                metadata = root / relative / 'metadata' / task
                metadata.mkdir(parents=True, exist_ok=True)
                (metadata / 'manifest.json').write_text(json.dumps({'source_manifest_sha256': 'a' * 64}))
                pools[tier] = {'suite': str(relative), 'profile': 'document-pool-v2-' + tier}
            tasks[task] = {'status': 'ready', 'query_ids': ids, 'pools': pools,
                           'query_groups': {f'q{i}': f'{task}:q{i}' for i in range(60)}}
        (root / 'benchmark-manifest.json').write_text(json.dumps({
            'tasks': tasks, 'ready_for_formal': len(ready) == 20}))

    def test_only_selected_tasks_and_frozen_query_counts_are_scheduled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_suite(root)
            for split, count in (('smoke', 1), ('dev', 10), ('test', 50)):
                with self.subTest(split=split), \
                        patch('dci_bench.data.benchmark_v2.audit_benchmark_v2') as audit:
                    plan = runner.build_plan(root, split=split, concurrency=4, backend_path=None,
                                             model_key='fixture', tasks=['scientific_zh,enterprise_zh'])
                audit.assert_called_once_with(root, task_ids=['enterprise_zh', 'scientific_zh'])
                self.assertEqual(plan['execution_count'], 4 * count)
                self.assertEqual({job['task_id'] for job in plan['jobs']}, {'scientific_zh', 'enterprise_zh'})
                self.assertTrue(all(len(job['query_ids']) == count for job in plan['jobs']))
                self.assertEqual(plan['expected_tasks'], ['enterprise_zh', 'scientific_zh'])
                self.assertEqual(len(plan['excluded_tasks']), 18)
                self.assertFalse(plan['complete_scope'])
                self.assertTrue(all(job['expected_model_key'] == 'fixture' for job in plan['jobs']))

    def test_default_full_scope_is_preserved_and_blocked_selected_test_cannot_be_skipped(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch('dci_bench.data.benchmark_v2.audit_benchmark_v2'):
            root = Path(temporary)
            self.make_suite(root)
            with self.assertRaisesRegex(ValueError, 'all 20 tasks'):
                runner.build_plan(root, split='test', concurrency=4, backend_path=None)
            with self.assertRaisesRegex(ValueError, 'every selected task ready'):
                runner.build_plan(root, split='test', concurrency=4, backend_path=None,
                                  tasks=['medical_en', 'scientific_zh'], allow_partial=True)
            self.make_suite(root, ready=TASK_IDS)
            plan = runner.build_plan(root, split='test', concurrency=4, backend_path=None)
            self.assertEqual(plan['execution_count'], 2000)
            self.assertTrue(plan['complete_scope'])
            self.assertEqual(plan['excluded_tasks'], [])

    def test_explicit_model_must_match_the_existing_backend(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch('dci_bench.data.benchmark_v2.audit_benchmark_v2'):
            root = Path(temporary)
            self.make_suite(root)
            backend = root / 'backend.json'
            backend.write_text(json.dumps({'model': {'model_key': 'Correct'}, 'backend': {'kind': 'remote_api'}}))
            with self.assertRaisesRegex(ValueError, '--model differs'):
                runner.build_plan(root, split='smoke', concurrency=4, backend_path=backend,
                                  model_key='Wrong', tasks='scientific_zh')
            plan = runner.build_plan(root, split='smoke', concurrency=4, backend_path=backend,
                                     model_key='Correct', tasks='scientific_zh')
            self.assertEqual(plan['mode'], 'api')
            self.assertEqual(plan['model_key'], 'Correct')

    def test_resuming_with_changed_tasks_preserves_and_rejects_the_original_plan(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch('dci_bench.data.benchmark_v2.audit_benchmark_v2'), \
                patch.object(runner, 'verify_runtime_config', return_value=None), \
                patch.object(runner, 'runtime_identity_payload', return_value=None), \
                patch.object(runner, 'run_data_preflight') as preflight:
            root = Path(temporary)
            self.make_suite(root)
            output = root / 'output'
            argv = ['--suite', str(root), '--model', 'fixture', '--split', 'dev',
                    '--preflight-only', '--output', str(output)]
            self.assertEqual(runner.main([*argv, '--tasks', 'scientific_zh', 'enterprise_zh']), 0)
            original = (output / 'launch.json').read_bytes()
            preflight.reset_mock()
            with self.assertRaisesRegex(ValueError, 'configuration differs'):
                runner.main([*argv, '--resume', '--tasks', 'scientific_zh'])
            preflight.assert_not_called()
            self.assertEqual((output / 'launch.json').read_bytes(), original)

    def test_resume_with_missing_output_fails_without_creating_a_new_run(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(runner, 'build_plan', return_value={'mode': 'local'}), \
                patch.object(runner, 'verify_runtime_config', return_value=None), \
                patch.object(runner, 'runtime_identity_payload', return_value=None), \
                patch.object(runner, 'run_data_preflight') as preflight, \
                patch.object(runner, 'run_child') as dispatch:
            output = Path(temporary) / 'missing-output'
            with self.assertRaisesRegex(FileNotFoundError, 'existing output directory'):
                runner.main(['--suite', temporary, '--output', str(output), '--resume', '--preflight-only'])
            preflight.assert_not_called()
            dispatch.assert_not_called()
            self.assertFalse(output.exists())

    def test_subset_execution_reports_selected_macro_and_sealed_resume_makes_no_new_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_suite(root)
            output = root / 'output'
            backend = {'model': {'model_key': 'fixture'},
                       'backend': {'kind': 'vllm', 'context_length': 65536}}
            backend_path = root / 'backend.json'
            backend_path.write_text(json.dumps(backend))

            def execute(command, **_kwargs):
                task = command[command.index('--task') + 1]
                run_id = command[command.index('--run-id') + 1]
                run = output / 'evaluation/fixture' / task / 'runs' / run_id
                run.mkdir(parents=True)
                (run / '_COMPLETE').write_text('{}')
                return 0

            def samples(_run, job):
                valid = job['task_id'] == 'scientific_zh'
                return [{'task_id': job['task_id'], 'tier': job['tier'], 'query_id': qid,
                         'group_id': job['groups'][qid], 'valid': valid,
                         'failure': None if valid else {'kind': 'invalid_json', 'message': 'fixture'},
                         'metrics': {'f1_at_10': .8, 'recall_at_10': 1., 'ndcg_at_10': 1.},
                         'usage': {'available': False}, 'wall_seconds': 1.}
                        for qid in job['query_ids']]

            runner._phase4_runner_module()
            with patch('dci_bench.data.benchmark_v2.audit_benchmark_v2'), \
                    patch.object(runner, 'verify_runtime_config', return_value=None), \
                    patch.object(runner, 'runtime_identity_payload', return_value=None), \
                    patch.object(runner, 'source_fingerprint', return_value='fixture-source'), \
                    patch('dci_bench.backends.manifest.load_backend_manifest', return_value=backend), \
                    patch('scripts.inspect_local_runtime.prepare'), patch('shutil.which', return_value=None), \
                    patch.object(runner, 'execution_hardware', return_value={}), \
                    patch.object(runner, 'run_child', side_effect=execute) as dispatch, \
                    patch.object(runner, 'completed_samples', side_effect=samples), redirect_stdout(io.StringIO()):
                argv = ['--suite', str(root), '--model', 'fixture', '--backend-manifest', str(backend_path),
                        '--execute', '--output', str(output)]
                self.assertEqual(runner.main([*argv, '--tasks', 'scientific_zh,enterprise_zh']), 0)
                self.assertEqual(dispatch.call_count, 4)
                summary = json.loads((output / 'summary.json').read_text())
                self.assertEqual(summary['completed'], 4)
                self.assertEqual(summary['valid'], 2)
                self.assertEqual(summary['selected_tasks'], ['enterprise_zh', 'scientific_zh'])
                self.assertFalse(summary['complete_scope'])
                for tier in ('lite', 'full'):
                    self.assertTrue(summary['tiers'][tier]['coverage_complete'])
                    self.assertAlmostEqual(summary['tiers'][tier]['macro']['f1_at_10']['estimate'], .4)
                dispatch.reset_mock()
                original = (output / 'summary.json').read_bytes()
                self.assertEqual(runner.main([*argv, '--resume', '--task', 'enterprise_zh',
                                              'scientific_zh', 'scientific_zh']), 0)
                dispatch.assert_not_called()
                self.assertEqual((output / 'summary.json').read_bytes(), original)


class SelectedPoolAuditTests(unittest.TestCase):
    def test_subset_audit_checks_global_manifest_but_requires_only_selected_pool_files(self):
        from tests.test_benchmark_v2_data import BenchmarkV2PrepareAuditTests

        fixture = BenchmarkV2PrepareAuditTests()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            catalog, config = fixture._build_source_fixture(root)
            suite = root / 'suite'
            manifest = prepare_benchmark_v2(output_dir=suite, config_path=config, catalog_path=catalog)
            unselected = deepcopy(manifest['tasks']['encyclopedia_en'])
            for tier in ('lite', 'full'):
                unselected['pools'][tier]['suite'] = f'tasks/scientific_en/{tier}'
            manifest['tasks']['scientific_en'] = unselected
            manifest['overall_sha256'] = _manifest_sha256(manifest)
            for name in ('manifest.json', 'benchmark-manifest.json'):
                (suite / name).write_text(json.dumps(manifest))
            report = audit_benchmark_v2(suite, task_ids=['encyclopedia_en'])
            self.assertEqual(report['audited_tasks'], ['encyclopedia_en'])
            with self.assertRaises(FileNotFoundError):
                audit_benchmark_v2(suite)
            # Selecting fewer pool files must still reject a changed global seal.
            manifest['seed'] = -1
            for name in ('manifest.json', 'benchmark-manifest.json'):
                (suite / name).write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'overall_sha256'):
                audit_benchmark_v2(suite, task_ids=['encyclopedia_en'])
