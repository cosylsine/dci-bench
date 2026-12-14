"""API preflight retries preserve sealed tools and prior probe evidence."""

import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from dci_bench.backends.api_preflight import run_api_online_preflight


class ApiPreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "backend.json"
        self.manifest.write_text("{}\n")
        self.preflight = self.root / "api-preflight"
        self.kwargs = {
            "python_exe": sys.executable,
            "manifest_path": self.manifest,
            "preflight_dir": self.preflight,
            "env": {},
            "runtime_config": None,
        }

    def complete_probe(self, command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        if command[1].endswith("warmup_serving.py"):
            output.write_text('{"success":true}\n')
        else:
            output.mkdir(exist_ok=False)
            (output / "result.json").write_text('{"success":true}\n')

    def test_retry_preserves_readonly_tools_and_caches_the_new_attempt(self):
        tools = self.preflight / "model-harness-smoke" / "inspect-tools"
        tools.mkdir(parents=True)
        ready = tools / "_READY.json"
        ready.write_text('{"directory":"original tools path"}\n')
        ready.chmod(0o444)
        tools.chmod(0o555)
        original = ready.read_bytes()

        with patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=self.complete_probe) as run:
            result = run_api_online_preflight(**self.kwargs)
            self.assertEqual(run.call_count, 2)
            warmup = Path(result["warmup"])
            harness = Path(result["harness_smoke"])
            self.assertNotEqual(warmup.parent, self.preflight)
            self.assertEqual(warmup.parent.parent, self.preflight)
            self.assertEqual(harness.parent, warmup.parent)
            self.assertTrue(warmup.is_file())
            self.assertTrue((harness / "result.json").is_file())
            self.assertEqual(ready.read_bytes(), original)
            self.assertEqual(stat.S_IMODE(tools.stat().st_mode), 0o555)
            self.assertEqual(stat.S_IMODE(ready.stat().st_mode), 0o444)
            marker = self.preflight / "_PASSED.json"
            self.assertEqual(json.loads(marker.read_text())["harness_smoke"], str(harness))

            cached = run_api_online_preflight(**self.kwargs)
            self.assertTrue(cached["skipped"])
            self.assertEqual(run.call_count, 2)

    def test_failed_forced_retry_retains_old_marker_without_reusing_it(self):
        with patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=self.complete_probe):
            first = run_api_online_preflight(**self.kwargs)
        self.assertEqual(Path(first["warmup"]).parent, self.preflight)
        marker = self.preflight / "_PASSED.json"
        original_marker = marker.read_bytes()
        original_warmup = Path(first["warmup"]).read_bytes()

        def fail_probe(command, **kwargs):
            output = Path(command[command.index("--output") + 1])
            output.write_text('{"success":false}\n')
            raise subprocess.CalledProcessError(2, command)

        with patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=fail_probe):
            with self.assertRaises(subprocess.CalledProcessError):
                run_api_online_preflight(**self.kwargs, force=True)

        self.assertFalse(marker.exists())
        archived = list(self.preflight.glob("attempt-*/_PREVIOUS_PASSED.json"))
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_bytes(), original_marker)
        self.assertEqual(Path(first["warmup"]).read_bytes(), original_warmup)
        failed_warmup = archived[0].parent / "warmup.json"
        self.assertFalse(json.loads(failed_warmup.read_text())["success"])

        with patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=self.complete_probe) as run:
            recovered = run_api_online_preflight(**self.kwargs)
            self.assertEqual(run.call_count, 2)
        self.assertNotEqual(Path(recovered["warmup"]).parent, archived[0].parent)
        self.assertEqual(archived[0].read_bytes(), original_marker)
        self.assertTrue(marker.is_file())
