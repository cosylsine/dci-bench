"""Tests for cell-by-cell execution plans, selection shapes, skip/force, status, and reports."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dci_bench import cli
from dci_bench.runner import (
    aggregate_reports,
    build_execution_plan,
    cell_dir,
    collect_status_matrix,
    execute_plan,
    resolve_model_specs,
    write_cell_results,
)
from dci_bench.tasks.document import get_task, resolve_tasks


class CellRunnerTest(unittest.TestCase):
    def _make_fake_data_root(self, root: Path, task_name: str = "scientific_zh") -> Path:
        tdir = root / "tasks" / task_name
        (tdir / "corpus").mkdir(parents=True)
        (tdir / "corpus" / "d000001.md").write_text("# Doc 1\nRelevant content\n", encoding="utf-8")
        (tdir / "corpus" / "d000002.md").write_text("# Doc 2\nNoise content\n", encoding="utf-8")
        (tdir / "splits.json").write_text(
            json.dumps(
                {
                    "task": task_name,
                    "query_ids": {"smoke": ["q1"], "dev": ["q1"], "test": ["q1"]},
                    "query_groups": {"q1": "g1"},
                }
            ),
            encoding="utf-8",
        )
        return root

    def test_selection_allows_1x1_1xN_Nx1_and_rejects_NxM(self):
        m1 = resolve_model_specs(["BM25"])
        m2 = resolve_model_specs(["BM25", "Qwen3-Embedding-8B"])
        t1 = resolve_tasks("scientific_zh")
        t2 = resolve_tasks(["scientific_zh", "enterprise_zh"])

        p11 = build_execution_plan(models=m1, tasks=t1, split="test")
        self.assertEqual(p11["shape"], "1x1")
        p1n = build_execution_plan(models=m1, tasks=t2, split="test")
        self.assertEqual(p1n["shape"], "1x2")
        pn1 = build_execution_plan(models=m2, tasks=t1, split="test")
        self.assertEqual(pn1["shape"], "2x1")

        with self.assertRaisesRegex(ValueError, "Multi-model x multi-task"):
            build_execution_plan(models=m2, tasks=t2, split="test")

    def test_cli_rejects_NxM_with_exit_code_2(self):
        with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
            code = cli.main(
                [
                    "--models",
                    "BM25",
                    "Qwen3-Embedding-8B",
                    "--tasks",
                    "scientific_zh",
                    "enterprise_zh",
                    "--split",
                    "test",
                ]
            )
        self.assertEqual(code, 2)

    def test_cell_skip_and_report_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = self._make_fake_data_root(tmp_path / "data", "scientific_zh")
            out_root = tmp_path / "runs"
            report_dir = tmp_path / "report"
            task = get_task("scientific_zh", data_root=data_root)

            for tier in ("lite", "full"):
                cdir = cell_dir(out_root, "BM25", "test", "scientific_zh", tier)
                write_cell_results(
                    cell_path=cdir,
                    model="BM25",
                    model_kind="bm25",
                    task=task,
                    tier=tier,
                    split="test",
                    qrels_by_query={"q1": {"d000001": 1.0}},
                    rows=[{"query_id": "q1", "ranked_doc_ids": ["d000001", "d000002"], "valid_output": True}],
                )

            plan = build_execution_plan(
                models=resolve_model_specs(["BM25"]),
                tasks=[task],
                split="test",
                output_root=out_root,
                data_root=data_root,
            )
            self.assertEqual(plan["skipped_cells"], 2)
            self.assertEqual(plan["pending_cells"], 0)

            force_plan = build_execution_plan(
                models=resolve_model_specs(["BM25"]),
                tasks=[task],
                split="test",
                output_root=out_root,
                data_root=data_root,
                force=True,
            )
            self.assertEqual(force_plan["pending_cells"], 2)

            status = collect_status_matrix(output_root=out_root, split="test", models=resolve_model_specs(["BM25"]), tasks=[task])
            self.assertTrue(status["matrix"]["BM25"]["scientific_zh"]["lite"])
            self.assertTrue(status["matrix"]["BM25"]["scientific_zh"]["full"])

            report = aggregate_reports(output_root=out_root, report_dir=report_dir, split="test", tasks=["scientific_zh"])
            self.assertEqual(report["models"]["BM25"]["completed_tasks"], 1)
            self.assertIn("overall", report["charts"])
            self.assertTrue((report_dir / "report.md").is_file())
            self.assertTrue((report_dir / "pr_curve_overall.svg").is_file())
            self.assertIn("DCI-Bench (test, Overall)", (report_dir / "pr_curve_overall.svg").read_text(encoding="utf-8"))
            self.assertIn("pr_curve_overall.svg", (report_dir / "report.md").read_text(encoding="utf-8"))
            self.assertTrue((report_dir / "pr_curve_lite.svg").is_file())
            self.assertTrue((report_dir / "pr_curve_full.svg").is_file())

    def test_cli_forwards_and_validates_neural_batch_sizes(self):
        with patch.object(cli, "execute_plan") as exec_mock, redirect_stdout(io.StringIO()):
            code = cli.main(
                [
                    "--models",
                    "Qwen3-Embedding-8B",
                    "--tasks",
                    "scientific_zh",
                    "--split",
                    "smoke",
                    "--gpus",
                    "0,2",
                    "--query-batch-size",
                    "16",
                    "--document-batch-size",
                    "4",
                    "--execute",
                ]
            )
        self.assertEqual(code, 0)
        exec_mock.assert_called_once()
        kwargs = exec_mock.call_args.kwargs
        self.assertEqual(kwargs["gpus"], "0,2")
        self.assertEqual(kwargs["query_batch_size"], 16)
        self.assertEqual(kwargs["doc_batch_size"], 4)

        for flag in ("--query-batch-size", "--doc-batch-size"):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(["--models", "Qwen3-Embedding-8B", "--tasks", "scientific_zh", flag, "0"])
                self.assertEqual(ctx.exception.code, 2)

    def test_execute_plan_passes_neural_batch_sizes_only_when_specified(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = self._make_fake_data_root(tmp_path / "data", "scientific_zh")
            out_root = tmp_path / "runs"
            models = resolve_model_specs(["Qwen3-Embedding-8B"])
            tasks = resolve_tasks("scientific_zh", data_root=data_root)
            plan = build_execution_plan(
                models=models,
                tasks=tasks,
                tiers=["lite"],
                split="smoke",
                output_root=out_root,
                data_root=data_root,
            )
            cdir = cell_dir(out_root, "Qwen3-Embedding-8B", "smoke", "scientific_zh", "lite")
            write_cell_results(
                cell_path=cdir,
                model="Qwen3-Embedding-8B",
                model_kind="embedding",
                task=tasks[0],
                tier="lite",
                split="smoke",
                qrels_by_query={"q1": {"d000001": 1.0}},
                rows=[{"query_id": "q1", "ranked_doc_ids": ["d000001", "d000002"], "valid_output": True}],
            )

            with patch("dci_bench.runner.subprocess.run") as run_mock:
                execute_plan(plan, models=models, tasks=tasks, gpus="1,3")
            cmd_default = run_mock.call_args.args[0]
            self.assertNotIn("--query-batch-size", cmd_default)
            self.assertNotIn("--doc-batch-size", cmd_default)

            with patch("dci_bench.runner.subprocess.run") as run_mock:
                execute_plan(plan, models=models, tasks=tasks, gpus="1,3", query_batch_size=12, doc_batch_size=4)
            cmd_override = run_mock.call_args.args[0]
            self.assertEqual(cmd_override[cmd_override.index("--query-batch-size") + 1], "12")
            self.assertEqual(cmd_override[cmd_override.index("--doc-batch-size") + 1], "4")

    def test_execute_plan_local_llm_uses_deterministic_staging_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = self._make_fake_data_root(tmp_path / "data", "scientific_zh")
            t_ent = tmp_path / "data" / "tasks" / "enterprise_zh"
            (t_ent / "corpus").mkdir(parents=True)
            (t_ent / "splits.json").write_text(
                json.dumps(
                    {
                        "task": "enterprise_zh",
                        "query_ids": {"smoke": ["q1"], "dev": ["q1"], "test": ["q1"]},
                        "query_groups": {"q1": "g1"},
                    }
                ),
                encoding="utf-8",
            )
            out_root = tmp_path / "runs"
            models = resolve_model_specs(["gemma-4-31B-it"])
            tasks = resolve_tasks(["enterprise_zh", "scientific_zh"], data_root=data_root)
            plan = build_execution_plan(
                models=models,
                tasks=tasks,
                tiers=["lite", "full"],
                split="test",
                output_root=out_root,
                data_root=data_root,
            )

            def fake_sync(*, staging_split_dir, model_name, model_kind, tasks, tiers, split, output_root, data_root):
                for task in tasks:
                    for tier in tiers:
                        cdir = cell_dir(output_root, model_name, split, task.name, tier)
                        cdir.mkdir(parents=True, exist_ok=True)
                        (cdir / "predictions.jsonl").write_text("", encoding="utf-8")
                        (cdir / "summary.json").write_text(
                            json.dumps({"model": model_name, "task_id": task.name, "tier": tier}),
                            encoding="utf-8",
                        )
                        (cdir / "_COMPLETE").write_text("{}", encoding="utf-8")

            expected_staging = out_root / "_staging" / "gemma-4-31B-it" / "test-enterprise_zh__scientific_zh"
            with (
                patch("dci_bench.runner.subprocess.run") as run_mock,
                patch("dci_bench.runner._sync_llm_run_into_cells", side_effect=fake_sync),
            ):
                execute_plan(plan, models=models, tasks=tasks, gpus="0,1,2,3", concurrency=8)
            cmd_fresh = run_mock.call_args.args[0]
            env_fresh = run_mock.call_args.kwargs["env"]
            self.assertIn("--run-dir", cmd_fresh)
            self.assertEqual(cmd_fresh[cmd_fresh.index("--run-dir") + 1], str(expected_staging))
            self.assertEqual(env_fresh["CUDA_VISIBLE_DEVICES"], "0,1,2,3")

            # Simulate an interrupted run with matching launch.json in staging.
            (expected_staging / "test").mkdir(parents=True)
            (expected_staging / "test" / "launch.json").write_text(
                json.dumps(
                    {
                        "split": "test",
                        "selected_tasks": ["enterprise_zh", "scientific_zh"],
                        "concurrency": 8,
                        "model_key": "gemma-4-31B-it",
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("dci_bench.runner.subprocess.run") as run_mock,
                patch("dci_bench.runner._sync_llm_run_into_cells", side_effect=fake_sync),
            ):
                execute_plan(plan, models=models, tasks=tasks, gpus="0,1,2,3", concurrency=8)
            cmd_resume = run_mock.call_args.args[0]
            self.assertIn("--resume-run", cmd_resume)
            self.assertEqual(cmd_resume[cmd_resume.index("--resume-run") + 1], str(expected_staging))

            # Changed concurrency or --force falls back to a fresh timestamped run dir.
            with (
                patch("dci_bench.runner.subprocess.run") as run_mock,
                patch("dci_bench.runner._sync_llm_run_into_cells", side_effect=fake_sync),
            ):
                execute_plan(plan, models=models, tasks=tasks, gpus="0,1,2,3", concurrency=4)
            cmd_changed = run_mock.call_args.args[0]
            self.assertIn("--run-dir", cmd_changed)
            self.assertNotEqual(cmd_changed[cmd_changed.index("--run-dir") + 1], str(expected_staging))

            force_plan = build_execution_plan(
                models=models,
                tasks=tasks,
                tiers=["lite", "full"],
                split="test",
                output_root=out_root,
                data_root=data_root,
                force=True,
            )
            with (
                patch("dci_bench.runner.subprocess.run") as run_mock,
                patch("dci_bench.runner._sync_llm_run_into_cells", side_effect=fake_sync),
            ):
                execute_plan(force_plan, models=models, tasks=tasks, gpus="0,1,2,3", concurrency=8)
            cmd_force = run_mock.call_args.args[0]
            self.assertIn("--run-dir", cmd_force)
            self.assertNotEqual(cmd_force[cmd_force.index("--run-dir") + 1], str(expected_staging))
