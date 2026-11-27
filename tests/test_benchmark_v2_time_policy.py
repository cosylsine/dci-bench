from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_benchmark_v2 as runner
from tests.test_benchmark_v2_results import row


class BenchmarkTimePolicyTest(unittest.TestCase):
    def test_execution_records_hardware_and_time_without_token_budget_or_count_endpoint(self):
        policy = runner.canonical_execution_policy()
        for split, hours in (('smoke', None), ('smoke', '48'), ('test', None), ('test', '48')):
            with self.subTest(split=split, hours=hours), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                output = root / 'output'
                backend = {
                    'backend': {
                        'context_length': 65536,
                        'kind': 'vllm',
                        'base_url': 'http://127.0.0.1:29099/v1',
                    },
                    'model': {'served_model_name': 'fixture'},
                }
                backend_path = root / 'backend.json'
                backend_path.write_text(json.dumps(backend))
                job = {'task_id': 'scientific_en', 'tier': 'lite', 'query_ids': ['1']}
                plan = {
                    'mode': 'local', 'model_key': 'fixture', 'jobs': [job], 'execution_count': 1,
                    'expected_tasks': ['scientific_en'], 'source_fingerprint': 'fixture-source',
                    'selected_tasks': ['scientific_en'], 'excluded_tasks': ['scientific_zh'], 'blocked_tasks': [],
                    'split': split, 'selection_sha256': 'selection', 'backend_sha256': 'backend',
                    'concurrency': 4, 'execution_policy': policy,
                    'benchmark_contract_version': runner.UNBUDGETED_CONTRACT_VERSION,
                    'complete_scope': False,
                }
                run = output / f'evaluation/fixture/scientific_en/runs/{split}-lite'
                hardware = {'runner_host': {'cpu_models': ['fixture CPU']}, 'model_server': {'gpus': None}}

                def execute(command, *, env, log, timeout, progress):
                    self.assertNotIn('DCI_DOCUMENT_TOKEN_BUDGET', env)
                    self.assertNotIn('DCI_TOKEN_COUNT_BASE_URL', env)
                    self.assertEqual(progress()['batch_planned'], 1)
                    if hours is None:
                        self.assertIsNone(timeout)
                    else:
                        self.assertGreater(timeout, 47 * 3600)
                        self.assertLessEqual(timeout, 48 * 3600)
                    run.mkdir(parents=True)
                    (run / '_COMPLETE').write_text('{}')
                    return 0

                with patch.object(runner, 'build_plan', side_effect=lambda *a, **kw: deepcopy(plan)), \
                     patch('dci_bench.backends.manifest.load_backend_manifest', return_value=backend), \
                     patch.object(runner, 'source_fingerprint', return_value='fixture-source'), \
                     patch('scripts.inspect_local_runtime.prepare'), \
                     patch('shutil.which', return_value=None), \
                     patch.object(runner, 'command_for', return_value=['fixture']), \
                     patch.object(runner, 'run_child', side_effect=execute), \
                     patch.object(runner, 'completed_samples', return_value=[row()]), \
                     patch.object(runner, 'execution_hardware', return_value=hardware):
                    args = [
                        '--suite', str(root), '--execute', '--backend-manifest', str(backend_path),
                        '--output', str(output), '--split', split,
                    ]
                    if hours is not None:
                        args += ['--wall-time-limit-hours', hours]
                    self.assertEqual(runner.main(args), 0)
                    if split == 'test':
                        self.assertEqual(runner.main([*args, '--resume']), 0)
                        if hours is not None:
                            changed_args = [a if a != '48' else '47' for a in args]
                            with self.assertRaisesRegex(ValueError, 'fingerprint/configuration differs'):
                                runner.main([*changed_args, '--resume'])
                summary = json.loads((output / 'summary.json').read_text())
                self.assertEqual(summary['hardware_sessions'], [hardware])
                self.assertEqual(summary['task_executions'][0]['hardware_session'], 0)
                self.assertGreaterEqual(summary['task_executions'][0]['elapsed_seconds'], 0)
                self.assertEqual(summary['samples'][0]['wall_seconds'], 120)
                self.assertEqual(summary['wall_time_limit_hours'], float(hours) if hours else None)
                self.assertEqual(summary['execution_policy'], policy)
                self.assertNotIn('token_budget', summary)
                self.assertNotIn('budget_policy', summary)

    def test_invalid_operational_limit_rejected(self):
        for value in ('0', '-1', 'nan', 'inf'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'finite and positive'):
                runner.main(['--suite', '/unused', '--wall-time-limit-hours', value])

    def test_legacy_token_budget_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'removed'):
            runner.main(['--suite', '/unused', '--token-budget', '64000'])


if __name__ == '__main__':
    unittest.main()
