import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_benchmark20_resume as checker


class Benchmark20ResumeTests(unittest.TestCase):
    def test_restart_before_launch_needs_no_prior_backend_or_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(checker.main([
                '--run', directory, '--suite', directory, '--concurrency', '16',
            ]), 0)

    def test_original_launch_and_backend_are_preserved_and_drift_rejected(self):
        for model_key, split in [('Qwen3.8-27B', 'test'), ('Qwen3.6-35B-A3B', 'test'), ('MiniCPM5-2B', 'dev'),
                                 ('MiniCPM5-2B', 'test'),
                                 ('gemma-4-31B-it', 'test'), ('gemma-4-E4B-it', 'test')]:
            with self.subTest(model=model_key, split=split):
                self.check_resume_identity(model_key, split)

    def test_smoke_split_and_task_options_reach_build_plan(self):
        self.check_resume_identity(
            'Qwen3.8-27B', 'smoke',
            ['--tasks', 'TaskB', 'TaskA,TaskC', 'TaskB', '--task', 'TaskD,TaskE'],
        )

    def check_resume_identity(self, model_key, split, task_args=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / split).mkdir()
            (root / 'config.json').write_text('{}')
            (root / 'backend.json').write_text('{"original":true}')
            backend = {
                'kind': 'vllm', 'context_length': 65536, 'tensor_parallel_size': 4,
                'dtype': 'bfloat16', 'tool_call_parser': 'qwen3_coder',
                'reasoning_parser': 'qwen3', 'language_model_only': True,
                'max_num_seqs': 16, 'gpu_memory_utilization': .8,
                'base_url': 'http://127.0.0.1:29099/v1', 'version': '0.17.0',
                'generation_config': {'temperature': 1.0, 'top_p': .95, 'top_k': 64, 'min_p': 0.0,
                                      'enable_thinking': True, 'parallel_tool_calls': False,
                                      'presence_penalty': 0.0, 'reasoning_effort': 'high'},
            }
            if model_key == 'MiniCPM5-2B':
                backend.update(kind='sglang', tool_call_parser='minicpm5', sampling_backend='pytorch',
                               max_running_requests=16, mem_fraction_static=.8)
                for key in ('reasoning_parser', 'language_model_only', 'max_num_seqs', 'gpu_memory_utilization'):
                    backend.pop(key)
            elif model_key in ('gemma-4-31B-it', 'gemma-4-E4B-it'):
                backend.update(tool_call_parser='gemma4', reasoning_parser='gemma4')
            else:
                backend.update(enable_prefix_caching=True, mamba_cache_mode='align')
            model = {
                'model_key': model_key, 'served_model_name': model_key,
                'source_path': str(root), 'config_sha256': checker.runner.sha256_file(root / 'config.json'),
            }
            base_plan = {
                'source_fingerprint': 'source', 'agent_runtime': {'mode': 'frozen-rootfs'},
                'backend_sha256': checker.runner.sha256_file(root / 'backend.json'),
                'selection_sha256': 'data', 'concurrency': 16,
                'execution_policy': checker.runner.canonical_execution_policy(),
                'benchmark_contract_version': checker.runner.UNBUDGETED_CONTRACT_VERSION,
            }
            launch = dict(base_plan, wall_time_limit_hours=None, price_quote=None, preflight_only=False)
            launch['fingerprint'] = checker.runner.fingerprint(launch)
            (root / split / 'launch.json').write_text(json.dumps(launch))
            original = {p: p.read_bytes() for p in (root / 'backend.json', root / split / 'launch.json')}
            args = ['--run', directory, '--suite', directory, '--concurrency', '16',
                    '--model-key', model_key, '--split', split, *(task_args or [])]
            with patch.dict(os.environ, MODEL_PATH=directory, VLLM_PORT='29099', VLLM_GPU_MEMORY_UTILIZATION='.8',
                            SGLANG_PORT='29099', SGLANG_MEM_FRACTION_STATIC='.8', REASONING_PARSER='',
                            DCI_TEMPERATURE='1.0', DCI_TOP_P='.95', DCI_TOP_K='64', DCI_MIN_P='0.0',
                            DCI_ENABLE_THINKING='true', DCI_PARALLEL_TOOL_CALLS='false',
                            DCI_PRESENCE_PENALTY='0.0', DCI_REASONING_EFFORT='high'), \
                 patch.object(checker, 'load_backend_manifest', return_value={'backend': backend, 'model': model}), \
                 patch.object(checker.runner, 'verify_runtime_config', return_value='verified-runtime'), \
                 patch.object(checker.runner, 'build_plan', side_effect=lambda *a, **kw: dict(base_plan)) as build:
                self.assertEqual(checker.main(args), 0)
                self.assertEqual(build.call_args.kwargs['split'], split)
                self.assertEqual(build.call_args.kwargs['agent_runtime'], 'verified-runtime')
                if task_args:
                    self.assertEqual(build.call_args.kwargs['tasks'],
                                     ['TaskB', 'TaskA,TaskC', 'TaskB', 'TaskD,TaskE'])
                else:
                    self.assertNotIn('tasks', build.call_args.kwargs)
                for field in ('source_fingerprint', 'agent_runtime', 'backend_sha256', 'selection_sha256'):
                    with self.subTest(field=field), patch.dict(base_plan, {field: 'changed'}):
                        with self.assertRaisesRegex(ValueError, 'fingerprint/configuration differs'):
                            checker.main(args)
                concurrency_field = 'max_running_requests' if model_key == 'MiniCPM5-2B' else 'max_num_seqs'
                with patch.dict(backend, {concurrency_field: 8}):
                    with self.assertRaisesRegex(ValueError, concurrency_field):
                        checker.main(args)
                with self.assertRaisesRegex(ValueError, 'version'):
                    checker.main([*args, '--serving-version', 'different'])
                self.assertEqual(checker.main([*args, '--serving-version', '0.17.0']), 0)
                for field, value in (('temperature', .7), ('top_p', .8), ('top_k', 20),
                                     ('min_p', .1),
                                     ('enable_thinking', False), ('parallel_tool_calls', True),
                                     ('presence_penalty', 1.0), ('reasoning_effort', 'low')):
                    with self.subTest(generation=field), patch.dict(backend['generation_config'], {field: value}):
                        with self.assertRaisesRegex(ValueError, 'resume generation configuration differs: ' + field):
                            checker.main(args)
                with patch.dict(backend['generation_config'], clear=True):
                    with self.assertRaisesRegex(ValueError, 'resume generation configuration differs'):
                        checker.main(args)
                if model_key == 'MiniCPM5-2B':
                    with patch.dict(os.environ, REASONING_PARSER='qwen3'):
                        with self.assertRaisesRegex(ValueError, 'reasoning_parser'):
                            checker.main(args)
                        with patch.dict(backend, reasoning_parser='qwen3'):
                            self.assertEqual(checker.main(args), 0)
                if model_key in ('Qwen3.8-27B', 'Qwen3.6-35B-A3B'):
                    for field, value in [('enable_prefix_caching', False), ('mamba_cache_mode', 'none'),
                                         ('enable_prefix_caching', None), ('mamba_cache_mode', None)]:
                        with self.subTest(field=field, value=value), patch.dict(backend, {field: value}):
                            with self.assertRaisesRegex(ValueError, field):
                                checker.main(args)
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)

    def test_legacy_budget_launch_is_rejected_without_repairing_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'test').mkdir()
            (root / 'backend.json').write_text('{}')
            (root / 'test/launch.json').write_text(json.dumps({
                'token_budget': 64000,
                'budget_policy': {'mode': 'user-fixed'},
            }))
            with self.assertRaisesRegex(ValueError, 'legacy budgeted'):
                checker.main(['--run', directory, '--suite', directory, '--concurrency', '16'])
            self.assertEqual(json.loads((root / 'test/launch.json').read_text())['token_budget'], 64000)

    def test_missing_launch_or_backend_fails_without_repairing_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'test').mkdir()
            args = ['--run', directory, '--suite', directory, '--concurrency', '16']
            with self.assertRaisesRegex(ValueError, 'no launch.json'):
                checker.main(args)
            (root / 'test/launch.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'original backend.json'):
                checker.main(args)
            self.assertFalse((root / 'backend.json').exists())


if __name__ == '__main__':
    unittest.main()
