"""Live progress distinguishes published failures from valid model results."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.run_benchmark_v2 import partial_batch_progress, run_child


class BenchmarkProgressTest(unittest.TestCase):
    def test_counts_only_sealed_queries_and_reports_failure_kinds(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            for query, valid, status, sealed in (
                ('q1', True, 'success', True),
                ('q2', False, 'timeout', True),
                ('q3', False, 'invalid_json', True),
                ('q4', True, 'success', False),
            ):
                directory = run / query
                directory.mkdir()
                (directory / 'result.json').write_text(json.dumps(
                    {'valid_output': valid, 'status': status}))
                if sealed:
                    (directory / '_COMPLETE').write_text('{}')

            report = partial_batch_progress(run, ['q1', 'q2', 'q3', 'q4', 'q5'])
            self.assertEqual(report['batch_completed'], 3)
            self.assertEqual(report['batch_planned'], 5)
            self.assertEqual(report['batch_valid'], 1)
            self.assertEqual(report['batch_invalid'], 2)
            self.assertEqual(report['failures'], {'timeout': 1, 'invalid_json': 1})
            self.assertIsNotNone(report['last_completed_at'])

    def test_running_child_emits_progress_before_the_batch_exits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = root / 'child.py'
            script.write_text(
                'from pathlib import Path\n'
                'import json, sys, time\n'
                'root = Path(sys.argv[1]) / "q1"\n'
                'time.sleep(0.05)\n'
                'root.mkdir()\n'
                '(root / "result.json").write_text(json.dumps({"valid_output": False, "status": "timeout"}))\n'
                '(root / "_COMPLETE").write_text("{}")\n'
                'time.sleep(0.6)\n'
                'print("batch finished")\n'
            )
            output = io.StringIO()
            with redirect_stdout(output):
                code = run_child(
                    [sys.executable, str(script), str(root)], env=dict(os.environ),
                    log=root / 'batch.log', timeout=3,
                    progress=lambda: partial_batch_progress(root, ['q1']), progress_interval=0.1)
            reports = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(code, 0)
            self.assertEqual(reports[0]['batch_completed'], 0)
            self.assertTrue(any(report['batch_invalid'] == 1 for report in reports))
            self.assertEqual((root / 'batch.log').read_text().strip(), 'batch finished')

    def test_heartbeat_does_not_disable_child_timeout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = root / 'child.py'
            pidfile = root / 'pid'
            script.write_text(
                'from pathlib import Path\n'
                'import os, sys, time\n'
                'Path(sys.argv[1]).write_text(str(os.getpid()))\n'
                'time.sleep(60)\n'
            )
            with redirect_stdout(io.StringIO()), self.assertRaises(subprocess.TimeoutExpired):
                run_child([sys.executable, str(script), str(pidfile)], env=dict(os.environ),
                          log=root / 'batch.log', timeout=0.1, progress=lambda: {'alive': True})
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pidfile.read_text()), 0)
