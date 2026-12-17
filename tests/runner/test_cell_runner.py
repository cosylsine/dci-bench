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

    def test_status_includes_merged_results_and_lists_missing_tiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model, tiers in [("merged-agent", ["lite", "full"]), ("partial", ["lite"]), ("_staging", ["full"])]:
                for tier in tiers:
                    cell = cell_dir(root, model, "test", "scientific_zh", tier)
                    cell.mkdir(parents=True)
                    (cell / "_COMPLETE").touch()
                    (cell / "summary.json").write_text('{"model_kind":"api_llm"}')
                    (cell / "predictions.jsonl").touch()
            (root / "not-started/test").mkdir(parents=True)
            args = ["--status", "--split", "test", "--output-root", tmp, "--tasks", "scientific_zh"]
            with redirect_stdout(io.StringIO()) as output:
                cli.main(args)
            text = output.getvalue()
            self.assertIn("merged-agent", text)
            self.assertIn("partial  1/2 cells", text)
            self.assertIn("Missing full  scientific_zh", text)
            self.assertNotIn("_staging", text)
            self.assertNotIn("not-started", text)
            with redirect_stdout(io.StringIO()) as output:
                cli.main([*args, "--model", "merged-agent", "BM25"])
            self.assertIn("BM25  0/2 cells", output.getvalue())
            self.assertNotIn("partial", output.getvalue())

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

    def test_report_groups_api_relays_without_counting_a_cell_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = get_task("scientific_zh", data_root=self._make_fake_data_root(root / "data"))
            runs = root / "runs"
            dest = root / "report"
            model = "deepseek-v4.1-flash-1017"
            sources = [
                ("deepseek-v4-1-flash-1017-wx", "lite", "d000001"),
                (model + "-tokenplus", "full", "d000002"),
                (model + "-tokenplus-low", "lite", "d000001"),
                (model + "-tokenplus-1-max", "lite", "d000002"),
                ("glm-5.3-flash-tokenplus-1-low", "lite", "d000001"),
                ("glm-5.3-flash", "lite", "d000002"),
                ("glm-5.3-flash-tokenplus", "lite", "d000001"),
                ("glm-5.3-flash-tokenplus-1-max", "lite", "d000002"),
                ("gemini-4-hydrogen", "lite", "d000001"),
                ("deepseek-v4.1-flash-1214-low-tokenplus", "lite", "d000001"),
                ("deepseek-v4.1-flash-1214-max-tokenplus", "lite", "d000002"),
            ]
            for key, tier, doc in sources:
                write_cell_results(
                    cell_path=cell_dir(runs, key, "test", task.name, tier),
                    model=key, model_kind="api_llm", task=task, tier=tier, split="test",
                    qrels_by_query={"q1": {"d000001": 1.0}},
                    rows=[{"query_id": "q1", "ranked_doc_ids": [doc]}],
                )
            result = aggregate_reports(output_root=runs, report_dir=dest, tasks=[task.name])
            self.assertEqual(set(result["models"]), {
                model + "-low", model + "-high", model + "-max",
                "glm-5.3-flash-low", "glm-5.3-flash-high", "glm-5.3-flash-max",
                "deepseek-v4.1-flash-1214-low", "deepseek-v4.1-flash-1214-max",
            })
            glm_high = result["models"]["glm-5.3-flash-high"]
            self.assertEqual(glm_high["tasks"]["scientific_zh-lite"]["model"], "glm-5.3-flash")
            status = collect_status_matrix(output_root=runs, tasks=[task])
            self.assertIn("gemini-4-hydrogen", status["models"])
            self.assertEqual(set(status["models"]), set(result["models"]) | {"gemini-4-hydrogen"})
            row = result["models"][model + "-high"]
            self.assertEqual(row["completed_tasks"], 1)
            self.assertEqual(row["overall"]["f1_at_10"], 0.5)
            self.assertEqual(row["tasks"]["scientific_zh-lite"]["model"], sources[0][0])
            for path in [dest / "report.md", *dest.glob("*.svg")]:
                text = path.read_text()
                self.assertIn(model + "-high", text)
                self.assertNotIn("gemini-4-hydrogen", text)
                if path.name != "pr_curve_full.svg":
                    self.assertIn(model + "-low", text)
                    self.assertIn(model + "-max", text)
                    for effort in ("low", "high", "max"):
                        self.assertIn(f"glm-5.3-flash-{effort}", text)
                self.assertNotIn("-tokenplus", text)
                self.assertNotIn("-wx", text)

            args = ["--status", "--split", "test", "--output-root", str(runs),
                    "--tasks", task.name, "--model", model]
            with redirect_stdout(io.StringIO()) as output:
                cli.main(args)
            self.assertIn("Completed systems  1", output.getvalue())
            self.assertIn(model, output.getvalue())

            # An already consolidated cell wins over the relay copy, even with a lower score.
            write_cell_results(
                cell_path=cell_dir(runs, model, "test", task.name, "lite"),
                model=model, model_kind="api_llm", task=task, tier="lite", split="test",
                qrels_by_query={"q1": {"d000001": 1.0}},
                rows=[{"query_id": "q1", "ranked_doc_ids": ["d000002"]}],
            )
            result = aggregate_reports(output_root=runs, report_dir=dest, tasks=[task.name])
            scores = result["models"][model + "-high"]["overall"]
            self.assertEqual(scores["cell_count"], 2)
            self.assertEqual(scores["total_queries"], 2)
            self.assertEqual(scores["f1_at_10"], 0.0)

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
