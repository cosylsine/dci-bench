import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('benchmark_runner', ROOT / 'scripts/run_benchmark_v2.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class BenchmarkV2RunnerTest(unittest.TestCase):
    def test_legacy_budget_and_calibration_options_are_rejected(self):
        for extra in (
            ['--token-budget', '64000'],
            ['--fixed-budget-reason', 'User request'],
            ['--split', 'test', '--calibration', '/unused'],
            ['--split', 'test', '--budget-selection', '/unused'],
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'removed'):
                runner.main(['--suite', '/unused', *extra])

    def test_preflight_runs_all_40_jobs_with_bounded_overlap_and_isolated_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'logs').mkdir()
            args = argparse.Namespace(output=root, preflight_concurrency=4)
            jobs = [{'task_id': f'task{i}', 'tier': tier}
                    for i in range(20) for tier in ('lite', 'full')]
            script = '''
import json, os, pathlib, sys, time
root = pathlib.Path(sys.argv[1])
name = sys.argv[2]
started = time.monotonic()
(root / (name + '.ready')).touch()
deadline = started + 5
while len(list(root.glob('*.ready'))) < 4:
    assert time.monotonic() < deadline, 'first four jobs must overlap'
    time.sleep(.01)
time.sleep(.03)
print(json.dumps({'start': started, 'end': time.monotonic(),
                  'profile': os.environ['DCI_PROTOCOL_PROFILE'],
                  'has_budget_env': 'DCI_DOCUMENT_TOKEN_BUDGET' in os.environ}))
'''
            env = dict(os.environ)
            with patch.object(runner, 'command_for', side_effect=lambda job, *_args, **_kw: [
                    runner.sys.executable, '-c', script, tmp, job['task_id'] + '-' + job['tier']]):
                runner.run_data_preflight(jobs, args, env=env)
            self.assertNotIn('DCI_PROTOCOL_PROFILE', env)
            events = []
            for job in jobs:
                row = json.loads((root / 'logs' / (job['task_id'] + '-' + job['tier'] + '.log')).read_text())
                self.assertEqual(row['profile'], 'document-pool-v2-' + job['tier'])
                self.assertFalse(row['has_budget_env'])
                events.extend([(row['start'], 1), (row['end'], -1)])
            active = peak = 0
            for _, change in sorted(events):
                active += change
                peak = max(peak, active)
            self.assertEqual(peak, 4)
            self.assertEqual(active, 0)

    def test_preflight_failure_timeout_and_interrupt_reap_inflight_children(self):
        for failure in ('exit', 'timeout', 'interrupt', 'spawn'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'logs').mkdir()
                args = argparse.Namespace(output=root, preflight_concurrency=2)
                jobs = [{'task_id': str(i), 'tier': 'lite'} for i in range(5)]
                children = []
                popen = runner.subprocess.Popen

                def spawn(*a, **kw):
                    if failure == 'spawn' and children:
                        raise OSError('spawn fixture failed')
                    child = popen(*a, **kw)
                    children.append(child)
                    return child

                def command(job, *_args, **_kw):
                    code = "import time; time.sleep(60)"
                    if failure == 'exit' and job['task_id'] == '0':
                        code = "import sys; print('bad data', flush=True); sys.exit(7)"
                    return [runner.sys.executable, '-c', code]

                with patch.object(runner, 'command_for', side_effect=command), \
                        patch.object(runner.subprocess, 'Popen', side_effect=spawn):
                    if failure == 'interrupt':
                        with patch.object(runner, 'time', wraps=time) as clock, \
                                self.assertRaises(KeyboardInterrupt):
                            clock.sleep.side_effect = KeyboardInterrupt
                            runner.run_data_preflight(jobs, args, env=dict(os.environ))
                    else:
                        error = OSError if failure == 'spawn' else RuntimeError
                        pattern = {'exit': r'0-lite \(exit 7\).*log:',
                                   'timeout': 'timed out.*log:', 'spawn': 'spawn fixture failed'}[failure]
                        with self.assertRaisesRegex(error, pattern):
                            runner.run_data_preflight(jobs, args, env=dict(os.environ),
                                                      timeout=.15 if failure == 'timeout' else 10)
                self.assertEqual(len(children), 1 if failure == 'spawn' else 2)
                self.assertTrue(all(child.poll() is not None for child in children))
                if failure == 'exit':
                    self.assertIn('bad data', (root / 'logs/0-lite.log').read_text())

    def test_preflight_publishes_success_only_after_all_checks_and_records_concurrency(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'run'
                with patch.object(runner, 'build_plan', return_value={'mode': 'local', 'jobs': []}), \
                        patch.object(runner, 'run_data_preflight',
                                     side_effect=RuntimeError('bad data') if fail else None):
                    argv = ['--suite', tmp, '--preflight-only', '--preflight-concurrency', '2',
                            '--output', str(output)]
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'bad data'):
                            runner.main(argv)
                        self.assertFalse((output / 'preflight.json').exists())
                    else:
                        self.assertEqual(runner.main(argv), 0)
                        report = json.loads((output / 'preflight.json').read_text())
                        self.assertEqual(report['preflight_concurrency'], 2)
                        self.assertEqual(report['model_calls'], 0)
                        self.assertGreaterEqual(report['elapsed_seconds'], 0)
                    self.assertEqual(json.loads((output / 'launch.json').read_text())['preflight_concurrency'], 2)
                    self.assertNotIn('active_session_started_at', json.loads((output / 'ledger.json').read_text()))

    def test_one_batch_contains_all_selected_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(concurrency=8, split='test', output=Path(tmp),
                                      backend_manifest=Path(tmp) / 'backend.json', bridge_port=28100)
            job = {'task_id': 'medical_en', 'tier': 'lite', 'suite': tmp,
                   'query_ids': [str(i) for i in range(50)]}
            command = runner.command_for(job, args, 'fixture')
            begin = command.index('--query-ids') + 1
            end = command.index('--max-concurrency')
            self.assertEqual(command[begin:end], job['query_ids'])
            self.assertIn('--run-id', command)
            (Path(tmp) / 'evaluation/fixture/medical_en/runs/test-lite').mkdir(parents=True)
            self.assertIn('--resume-run', runner.command_for(job, args, 'fixture'))

    def test_command_for_passes_runtime_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(
                concurrency=8, split='test', output=Path(tmp),
                backend_manifest=Path(tmp) / 'backend.json', bridge_port=28100,
                runtime_config=Path(tmp) / 'runtime.json',
            )
            job = {'task_id': 'medical_en', 'tier': 'lite', 'suite': tmp,
                   'query_ids': ['q1']}
            command = runner.command_for(job, args, 'fixture')
            self.assertEqual(command[command.index('--runtime-config') + 1], str(args.runtime_config))

    def test_plan_does_not_spawn_or_require_endpoint(self):
        with patch.object(runner, 'build_plan', return_value={'mode': 'local', 'execution_count': 2000}), \
                patch.object(runner.subprocess, 'Popen') as spawn:
            self.assertEqual(runner.main(['--suite', '/tmp/fixture']), 0)
            spawn.assert_not_called()

    def test_execute_requires_backend_before_spawning(self):
        with patch.object(runner, 'build_plan', return_value={'mode': 'local'}), \
                patch.object(runner.subprocess, 'Popen') as spawn:
            with self.assertRaisesRegex(ValueError, 'backend-manifest'):
                runner.main(['--suite', '/tmp/fixture', '--execute', '--output', '/tmp/fixture-output'])
            spawn.assert_not_called()

    def test_legacy_spending_limit_rejected(self):
        with self.assertRaisesRegex(ValueError, 'removed'):
            runner.main(['--suite', '/tmp/fixture', '--budget-cny', '100'])

    def test_source_fingerprint_resolves_runner_path(self):
        original = runner.__file__
        try:
            runner.__file__ = 'scripts/run_benchmark_v2.py'
            self.assertRegex(runner.source_fingerprint(), r'^[0-9a-f]{64}$')
        finally:
            runner.__file__ = original

    def test_cost_report_keeps_missing_usage_unknown(self):
        price = runner.PriceQuote(
            model_key='fixture', as_of='today', source='test',
            input_per_million=1, output_per_million=1,
            cache_read_per_million=1, cache_write_per_million=1,
        )
        report = runner._cost_report(price, [{'usage': {'available': False}}])
        self.assertEqual(report['availability'], 'incomplete')
        self.assertIsNone(report['cost_cny'])
        self.assertEqual(report['available_samples'], 0)

    def test_api_execution_keeps_missing_usage_as_incomplete_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'output'
            backend_path = root / 'backend.json'
            backend_path.write_text('{}')
            prices = root / 'prices.json'
            prices.write_text(json.dumps({
                'currency': 'CNY', 'model_key': 'fixture', 'as_of': 'today', 'source': 'test',
                'input_per_million': 1, 'output_per_million': 1,
                'cache_read_per_million': 1, 'cache_write_per_million': 1,
            }))
            policy = runner.canonical_execution_policy()
            plan = {
                'mode': 'api', 'model_key': 'fixture', 'jobs': [
                    {'task_id': 'scientific_en', 'tier': 'lite', 'query_ids': ['q1']}
                ],
                'execution_count': 1, 'expected_tasks': ['scientific_en'],
                'selected_tasks': ['scientific_en'], 'excluded_tasks': ['scientific_zh'], 'blocked_tasks': [],
                'source_fingerprint': 'fixture-source', 'split': 'smoke',
                'selection_sha256': 'selection', 'backend_sha256': 'backend',
                'concurrency': 4, 'execution_policy': policy,
                'benchmark_contract_version': runner.UNBUDGETED_CONTRACT_VERSION,
                'complete_scope': False,
            }
            sample = {
                'task_id': 'scientific_en', 'query_id': 'q1', 'tier': 'lite',
                'group_id': 'scientific_en:q1', 'valid': True,
                'metrics': {'recall_at_10': 1, 'ndcg_at_10': 1},
                'wall_seconds': 1, 'usage': {'available': False},
            }
            run = output / 'evaluation/fixture/scientific_en/runs/smoke-lite'

            def execute(*_args, **_kwargs):
                run.mkdir(parents=True)
                (run / '_COMPLETE').write_text('{}')
                return 0

            backend = {'backend': {'context_length': 32768, 'kind': 'remote_api'},
                       'model': {'model_key': 'fixture'}}
            # Load the runner before patching its dependency so module imports
            # cannot retain this test's mocked manifest loader.
            runner._phase4_runner_module()
            with patch.object(runner, 'build_plan', return_value=deepcopy(plan)), \
                    patch('dci_bench.backends.manifest.load_backend_manifest', return_value=backend), \
                    patch.object(runner, 'source_fingerprint', return_value='fixture-source'), \
                    patch('scripts.inspect_local_runtime.prepare'), \
                    patch('shutil.which', return_value=None), \
                    patch.object(runner, 'command_for', return_value=['fixture']), \
                    patch.object(runner, 'run_child', side_effect=execute), \
                    patch.object(runner, 'completed_samples', return_value=[sample]), \
                    patch.object(runner, 'execution_hardware', return_value={}):
                self.assertEqual(runner.main([
                    '--suite', str(root), '--split', 'smoke', '--execute',
                    '--backend-manifest', str(backend_path), '--prices', str(prices),
                    '--output', str(output),
                ]), 0)
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['cost_reporting']['availability'], 'incomplete')
            self.assertIsNone(summary['cost_reporting']['accounted_cost_cny'])
            self.assertIsNone(summary['cost_cny'])

    def test_completed_batch_rejects_forged_task_identity(self):
        from tests.test_phase4_runner import Phase4RunnerTest
        from dci_bench.results.phase4_runner import execute_phase4
        from dci_bench.results.protocol import sha256_json

        fixture = Phase4RunnerTest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = fixture._fixture(root)
            execution = execute_phase4(
                args,
                selected_query_ids=['Q1'],
                inspect_eval_fn=fixture._fake_eval(),
                task_factory=fixture._task_factory,
            )
            task_result_path = execution.run_dir / 'task-result.json'
            task_result = json.loads(task_result_path.read_text())
            task_result['task'] = 'OtherTask'
            task_result_path.write_text(json.dumps(task_result), encoding='utf-8')
            marker_path = execution.run_dir / '_COMPLETE'
            marker = json.loads(marker_path.read_text())
            marker['task_result_sha256'] = sha256_json(task_result)
            marker_path.write_text(json.dumps(marker), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'task identity'):
                runner.completed_samples(execution.run_dir, {
                    'query_ids': ['Q1'], 'task_id': args.task, 'tier': 'lite', 'groups': {'Q1': 'g1'}
                })

    def test_completed_batch_requires_matching_hash_and_selection(self):
        from dci_bench.results.protocol import sha256_json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'task-result.json').write_text(json.dumps({'query_ids': ['q1'], 'samples': []}))
            (root / '_COMPLETE').write_text(json.dumps({'task_result_sha256': sha256_json(json.loads((root / 'task-result.json').read_text()))}))
            with self.assertRaisesRegex(ValueError, 'selection'):
                runner.completed_samples(root, {'query_ids': ['different']})
            (root / 'task-result.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                runner.completed_samples(root, {'query_ids': ['q1']})

    def test_resume_rejects_legacy_launch_without_rewriting_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            output.mkdir()
            (output / 'launch.json').write_text(json.dumps({'token_budget': 64000, 'budget_policy': {}}))
            with patch.object(runner, 'build_plan', return_value={'mode': 'local'}), \
                    patch.object(runner.subprocess, 'Popen') as spawn:
                with self.assertRaisesRegex(ValueError, 'legacy budgeted'):
                    runner.main(['--suite', '/tmp/fixture', '--preflight-only', '--resume', '--output', str(output)])
                spawn.assert_not_called()

    def test_unclean_session_elapsed_time_is_not_reset_on_resume(self):
        policy = runner.canonical_execution_policy()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                runner, 'build_plan', side_effect=lambda *args, **kwargs: {
                    'mode': 'local', 'jobs': [], 'execution_policy': policy,
                    'benchmark_contract_version': runner.UNBUDGETED_CONTRACT_VERSION,
                }):
            output = Path(tmp) / 'run'
            args = ['--suite', '/tmp/fixture', '--preflight-only', '--output', str(output)]
            self.assertEqual(runner.main(args), 0)
            ledger = json.loads((output / 'ledger.json').read_text())
            ledger.update(elapsed_seconds=100, active_session_started_at=time.time() - 30)
            (output / 'ledger.json').write_text(json.dumps(ledger))
            self.assertEqual(runner.main([*args, '--resume']), 0)
            ledger = json.loads((output / 'ledger.json').read_text())
            self.assertGreaterEqual(ledger['elapsed_seconds'], 130)
            self.assertNotIn('active_session_started_at', ledger)

    def test_reader_accepts_the_actual_phase4_canonical_publication(self):
        from tests.test_phase4_runner import Phase4RunnerTest
        from dci_bench.results.phase4_runner import execute_phase4
        from dci_bench.results.protocol import sha256_json
        fixture = Phase4RunnerTest()
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture._fixture(Path(tmp))
            execution = execute_phase4(args, selected_query_ids=['Q1'],
                inspect_eval_fn=fixture._fake_eval(), task_factory=fixture._task_factory)
            task_result_path = execution.run_dir / 'task-result.json'
            task_result = json.loads(task_result_path.read_text())
            sample_entry = task_result['samples'][0]
            sample_path = execution.run_dir / sample_entry['result']['path']
            sample = json.loads(sample_path.read_text())
            sample['trajectory_tokens'] = 1234
            sample['trajectory_token_method'] = 'final_request_input_plus_output'
            sample_path.write_text(json.dumps(sample))
            sample_entry['result']['sha256'] = sha256_json(sample)
            task_result_path.write_text(json.dumps(task_result))
            marker_path = execution.run_dir / '_COMPLETE'
            marker = json.loads(marker_path.read_text())
            marker['task_result_sha256'] = sha256_json(task_result)
            marker_path.write_text(json.dumps(marker))
            seal_path = sample_path.parent / '_COMPLETE'
            if seal_path.is_file():
                seal = json.loads(seal_path.read_text())
                seal['result_sha256'] = sha256_json(sample)
                seal_path.write_text(json.dumps(seal))
            with patch.object(runner, 'validate_sample_result'):
                samples = runner.completed_samples(execution.run_dir, {
                    'query_ids': ['Q1'], 'task_id': args.task, 'tier': 'lite', 'groups': {'Q1': 'g1'}})
            self.assertEqual(len(samples), 1)
            self.assertTrue(samples[0]['valid'])
            self.assertEqual(samples[0]['usage']['total_tokens'], 15)
            self.assertEqual(samples[0]['trajectory_tokens'], 1234)
            self.assertEqual(samples[0]['trajectory_token_method'], 'final_request_input_plus_output')
            with self.assertRaisesRegex(ValueError, 'agent_runtime'):
                runner.completed_samples(execution.run_dir, {
                    'query_ids': ['Q1'], 'task_id': args.task, 'tier': 'lite', 'groups': {'Q1': 'g1'},
                    'expected_agent_runtime': {
                        'schema_version': 'dci-agent-runtime-v1',
                        'mode': 'frozen-rootfs',
                        'rootfs_tree_sha256': 'a' * 64,
                    },
                })

    def test_host_reader_rejects_frozen_manifest_and_result(self):
        from tests.test_phase4_runner import Phase4RunnerTest
        from dci_bench.results.phase4_runner import execute_phase4
        from dci_bench.results.protocol import compute_run_fingerprint, sha256_json

        fixture = Phase4RunnerTest()
        runtime = {
            'schema_version': 'dci-agent-runtime-v1',
            'mode': 'frozen-rootfs',
            'rootfs_tree_sha256': 'a' * 64,
        }
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture._fixture(Path(tmp))
            execution = execute_phase4(
                args,
                selected_query_ids=['Q1'],
                inspect_eval_fn=fixture._fake_eval(),
                task_factory=fixture._task_factory,
            )
            manifest_path = execution.run_dir / 'run-manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest.setdefault('code', {})['agent_runtime'] = runtime
            manifest['run_fingerprint'] = compute_run_fingerprint(
                model=manifest['model'],
                backend=manifest['backend'],
                data=manifest['data'],
                benchmark_contract=manifest['benchmark_contract'],
                metric_ks=manifest['metric_ks'],
                query_ids=manifest['query_ids'],
                code=manifest['code'],
            )
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
            result_path = execution.run_dir / 'task-result.json'
            result = json.loads(result_path.read_text())
            result.setdefault('code', {})['agent_runtime'] = runtime
            result_path.write_text(json.dumps(result), encoding='utf-8')
            marker_path = execution.run_dir / '_COMPLETE'
            marker = json.loads(marker_path.read_text())
            marker['task_result_sha256'] = sha256_json(result)
            marker['run_fingerprint'] = manifest['run_fingerprint']
            marker_path.write_text(json.dumps(marker), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'host completed batch'):
                runner.completed_samples(
                    execution.run_dir,
                    {'query_ids': ['Q1'], 'task_id': args.task, 'tier': 'lite', 'groups': {'Q1': 'g1'}},
                )

    def test_frozen_reader_requires_final_and_trace_artifacts(self):
        from tests.test_phase4_runner import Phase4RunnerTest
        from dci_bench.results.phase4_runner import execute_phase4
        from dci_bench.results.protocol import compute_run_fingerprint, sha256_json

        fixture = Phase4RunnerTest()
        runtime = {
            'schema_version': 'dci-agent-runtime-v1',
            'mode': 'frozen-rootfs',
            'rootfs_tree_sha256': 'a' * 64,
        }
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture._fixture(Path(tmp))
            execution = execute_phase4(
                args,
                selected_query_ids=['Q1'],
                inspect_eval_fn=fixture._fake_eval(),
                task_factory=fixture._task_factory,
            )
            manifest_path = execution.run_dir / 'run-manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest.setdefault('code', {})['agent_runtime'] = runtime
            manifest['run_fingerprint'] = compute_run_fingerprint(
                model=manifest['model'],
                backend=manifest['backend'],
                data=manifest['data'],
                benchmark_contract=manifest['benchmark_contract'],
                metric_ks=manifest['metric_ks'],
                query_ids=manifest['query_ids'],
                code=manifest['code'],
            )
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
            sample_path = execution.run_dir / 'Q1' / 'result.json'
            sample = json.loads(sample_path.read_text())
            sample.setdefault('provenance', {})['agent_runtime'] = runtime
            sample['artifacts'].pop('trace')
            sample_path.write_text(json.dumps(sample), encoding='utf-8')
            result_path = execution.run_dir / 'task-result.json'
            result = json.loads(result_path.read_text())
            result.setdefault('code', {})['agent_runtime'] = runtime
            result['samples'][0]['result']['sha256'] = sha256_json(sample)
            result_path.write_text(json.dumps(result), encoding='utf-8')
            marker_path = execution.run_dir / '_COMPLETE'
            marker = json.loads(marker_path.read_text())
            marker['task_result_sha256'] = sha256_json(result)
            marker['run_fingerprint'] = manifest['run_fingerprint']
            marker_path.write_text(json.dumps(marker), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'final/trace artifact'):
                runner.completed_samples(
                    execution.run_dir,
                    {
                        'query_ids': ['Q1'],
                        'task_id': args.task,
                        'tier': 'lite',
                        'groups': {'Q1': 'g1'},
                        'expected_agent_runtime': runtime,
                    },
                )


if __name__ == '__main__':
    unittest.main()
