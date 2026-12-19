"""Public model/task selection, CLI dispatch, and benchmark runner contracts."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dci_bench import DCIBench, cli, get_tasks
from dci_bench.data.suite import TASK_IDS, _manifest_sha256, audit_suite, prepare_suite
from dci_bench.models.api_config import load_api_model_specs
from dci_bench.models.registry import MODELS
from scripts.eval import run_benchmark as runner


class EvaluationInterfaceTests(unittest.TestCase):
    def test_task_names_accept_single_list_commas_and_repetition(self):
        self.assertEqual(len(get_tasks()), 20)
        self.assertEqual(get_tasks("scientific_zh"), ["scientific_zh"])
        self.assertEqual(
            get_tasks(["scientific_zh, enterprise_zh", "scientific_zh"]),
            ["enterprise_zh", "scientific_zh"],
        )
        for invalid in ([], "", ["medical_en,"], ["unknown"], [None]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                get_tasks(invalid)

    def test_listing_needs_no_data_endpoint_or_model_environment(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["--list-tasks", "--list-models"]), 0)
        listing = json.loads(output.getvalue())
        self.assertEqual([t["name"] for t in listing["tasks"]], sorted(TASK_IDS))
        # Execution still needs each relay key, even when the report groups them.
        self.assertCountEqual([row["name"] for row in listing["models"]], [*MODELS, *load_api_model_specs()])

    def test_default_is_a_plan_without_calling_execute(self):
        with patch.object(cli, "execute_plan") as exec_mock, redirect_stdout(io.StringIO()) as out:
            code = cli.main(["--model", "Qwen3.8-27B", "--tasks", "scientific_zh", "--tasks", "enterprise_zh", "--test-split"])
        self.assertEqual(code, 0)
        exec_mock.assert_not_called()
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["split"], "test")
        self.assertEqual(plan["models"], ["Qwen3.8-27B"])
        self.assertEqual(plan["tasks"], ["enterprise_zh", "scientific_zh"])

    def test_legacy_full_flag_is_rejected(self):
        with self.assertRaises(SystemExit) as ctx, redirect_stdout(io.StringIO()):
            cli.main(["--model", "Qwen3.8-27B", "--tasks", "scientific_zh", "--full"])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_python_api_returns_plan_or_executes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = DCIBench(tasks=["scientific_zh", "enterprise_zh"], data_root=root / "data")
            plan = bench.run("Qwen3.8-27B", output_folder=root / "runs", execute=False)
            self.assertEqual(plan["shape"], "1x2")
            self.assertEqual(plan["tasks"], ["enterprise_zh", "scientific_zh"])

    def test_python_api_validates_and_forwards_batch_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = DCIBench(tasks=["scientific_zh"], data_root=root / "data")
            with self.assertRaisesRegex(ValueError, "positive integer"):
                bench.run("Qwen3-Embedding-8B", output_folder=root / "runs", execute=False, query_batch_size=0)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                bench.run("Qwen3-Embedding-8B", output_folder=root / "runs", execute=False, doc_batch_size=True)
            with patch("dci_bench.evaluation.execute_plan") as exec_mock:
                bench.run(
                    "Qwen3-Embedding-8B",
                    output_folder=root / "runs",
                    split="smoke",
                    gpus="0,1",
                    query_batch_size=16,
                    doc_batch_size=4,
                    execute=True,
                )
            exec_mock.assert_called_once()
            self.assertEqual(exec_mock.call_args.kwargs["query_batch_size"], 16)
            self.assertEqual(exec_mock.call_args.kwargs["doc_batch_size"], 4)


class TaskSelectionPlanTests(unittest.TestCase):
    def make_suite(self, root, ready=("enterprise_zh", "scientific_zh")):
        tasks = {task: {"status": "blocked"} for task in TASK_IDS}
        for task in ready:
            ids = {"smoke": ["q0"], "dev": [f"q{i}" for i in range(10)], "test": [f"q{i}" for i in range(10, 60)]}
            pools = {}
            for tier in ("lite", "full"):
                relative = Path("tasks") / task / tier
                metadata = root / relative / "metadata" / task
                metadata.mkdir(parents=True, exist_ok=True)
                (metadata / "manifest.json").write_text(json.dumps({"source_manifest_sha256": "a" * 64}))
                pools[tier] = {"suite": str(relative), "profile": "document-pool-v2-" + tier}
            tasks[task] = {
                "status": "ready",
                "query_ids": ids,
                "pools": pools,
                "query_groups": {f"q{i}": f"{task}:q{i}" for i in range(60)},
            }
        (root / "benchmark-manifest.json").write_text(
            json.dumps({"tasks": tasks, "ready_for_formal": len(ready) == 20})
        )

    def test_only_selected_tasks_and_frozen_query_counts_are_scheduled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_suite(root)
            for split, count in (("smoke", 1), ("dev", 10), ("test", 50)):
                with self.subTest(split=split), patch("dci_bench.data.suite.audit_suite") as audit:
                    plan = runner.build_plan(
                        root,
                        split=split,
                        concurrency=4,
                        backend_path=None,
                        model_key="fixture",
                        tasks=["scientific_zh,enterprise_zh"],
                    )
                audit.assert_called_once_with(root, task_ids=["enterprise_zh", "scientific_zh"])
                self.assertEqual(plan["execution_count"], 4 * count)
                self.assertEqual({job["task_id"] for job in plan["jobs"]}, {"scientific_zh", "enterprise_zh"})
                self.assertTrue(all(len(job["query_ids"]) == count for job in plan["jobs"]))

    def test_resuming_with_changed_tasks_rejects_original_plan(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch("dci_bench.data.suite.audit_suite"), \
                patch.object(runner, "verify_runtime_config", return_value=None), \
                patch.object(runner, "runtime_identity_payload", return_value=None), \
                patch.object(runner, "run_data_preflight") as preflight:
            root = Path(temporary)
            self.make_suite(root)
            output = root / "output"
            argv = ["--suite", str(root), "--model", "fixture", "--split", "dev", "--preflight-only", "--output", str(output)]
            self.assertEqual(runner.main([*argv, "--tasks", "scientific_zh", "enterprise_zh"]), 0)
            original = (output / "launch.json").read_bytes()
            preflight.reset_mock()
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                runner.main([*argv, "--resume", "--tasks", "scientific_zh"])
            preflight.assert_not_called()
            self.assertEqual((output / "launch.json").read_bytes(), original)


class SelectedPoolAuditTests(unittest.TestCase):
    def test_subset_audit_checks_global_manifest_but_requires_only_selected_pool_files(self):
        from tests.tasks.test_suite_data import SuitePrepareAuditTests

        fixture = SuitePrepareAuditTests()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            catalog, config = fixture._build_source_fixture(root)
            suite = root / "suite"
            manifest = prepare_suite(output_dir=suite, config_path=config, catalog_path=catalog)
            unselected = deepcopy(manifest["tasks"]["encyclopedia_en"])
            for tier in ("lite", "full"):
                unselected["pools"][tier]["suite"] = f"tasks/scientific_en/{tier}"
            manifest["tasks"]["scientific_en"] = unselected
            manifest["overall_sha256"] = _manifest_sha256(manifest)
            for name in ("manifest.json", "benchmark-manifest.json"):
                (suite / name).write_text(json.dumps(manifest))
            report = audit_suite(suite, task_ids=["encyclopedia_en"])
            self.assertEqual(report["audited_tasks"], ["encyclopedia_en"])
            with self.assertRaises(FileNotFoundError):
                audit_suite(suite)
