"""Tests for source-drift tolerance and resume compatibility checks."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dci_bench.backends.adapters import ADAPTERS
from dci_bench.backends.manifest import build_api_manifest, build_vllm_manifest, write_json_atomic
from dci_bench.data.benchmark_v2 import TASK_IDS
from dci_bench.protocol.contracts import BENCHMARK_CONTRACT_VERSION
from dci_bench.results import phase4_runner
from dci_bench.results.protocol import ResultIntegrityError, sample_directory_name
from scripts.eval import check_benchmark20_resume
from scripts.eval import run_benchmark_v2 as runner
from tests.models.test_backend_adapters import FixtureAdapter


def _make_suite(root: Path, ready=("enterprise_zh", "scientific_zh")) -> None:
    tasks = {task: {"status": "blocked"} for task in TASK_IDS}
    for task in ready:
        ids = {
            "smoke": ["q0"],
            "dev": [f"q{i}" for i in range(10)],
            "test": [f"q{i}" for i in range(10, 60)],
        }
        pools = {}
        for tier in ("lite", "full"):
            relative = Path("tasks") / task / tier
            metadata = root / relative / "metadata" / task
            metadata.mkdir(parents=True, exist_ok=True)
            (metadata / "manifest.json").write_text(
                json.dumps({"source_manifest_sha256": "a" * 64}),
                encoding="utf-8",
            )
            pools[tier] = {"suite": str(relative), "profile": "document-pool-v2-" + tier}
        tasks[task] = {
            "status": "ready",
            "query_ids": ids,
            "pools": pools,
            "query_groups": {f"q{i}": f"{task}:q{i}" for i in range(60)},
        }
    (root / "benchmark-manifest.json").write_text(
        json.dumps({"tasks": tasks, "ready_for_formal": len(ready) == 20}),
        encoding="utf-8",
    )


class ResumeSourceDriftTests(unittest.TestCase):
    def test_resume_plan_matches_ignores_source_fingerprint_unless_strict(self):
        prev = {
            "split": "test",
            "selected_tasks": ["scientific_zh"],
            "concurrency": 8,
            "source_fingerprint": "a" * 64,
            "fingerprint": "b" * 64,
        }
        curr = {
            "split": "test",
            "selected_tasks": ["scientific_zh"],
            "concurrency": 8,
            "source_fingerprint": "c" * 64,
            "fingerprint": "d" * 64,
        }
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DCI_STRICT_SOURCE_CHECK", None)
            self.assertTrue(runner.resume_plan_matches(prev, curr))
            self.assertFalse(
                runner.resume_plan_matches(prev, {**curr, "concurrency": 4})
            )
        with patch.dict(os.environ, {"DCI_STRICT_SOURCE_CHECK": "1"}):
            self.assertFalse(runner.resume_plan_matches(prev, curr))

    def test_run_benchmark_v2_resume_allows_source_drift_unless_strict(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("dci_bench.data.benchmark_v2.audit_benchmark_v2"),
            patch.object(runner, "verify_runtime_config", return_value=None),
            patch.object(runner, "runtime_identity_payload", return_value=None),
            patch.object(runner, "run_data_preflight"),
        ):
            root = Path(temporary)
            _make_suite(root)
            output = root / "output"
            argv = [
                "--suite",
                str(root),
                "--model",
                "fixture",
                "--split",
                "dev",
                "--preflight-only",
                "--output",
                str(output),
                "--tasks",
                "scientific_zh",
                "enterprise_zh",
            ]
            with patch.object(runner, "source_fingerprint", return_value="a" * 64):
                self.assertEqual(runner.main(argv), 0)

            with (
                patch.object(runner, "source_fingerprint", return_value="b" * 64),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("DCI_STRICT_SOURCE_CHECK", None)
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    self.assertEqual(runner.main([*argv, "--resume"]), 0)
                self.assertIn("warning: repository source changed", stderr.getvalue())

            with (
                patch.object(runner, "source_fingerprint", return_value="b" * 64),
                patch.dict(os.environ, {"DCI_STRICT_SOURCE_CHECK": "1"}),
            ):
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    runner.main([*argv, "--resume"])

    def test_run_benchmark_v2_midrun_source_drift_warns_or_aborts(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("dci_bench.data.benchmark_v2.audit_benchmark_v2"),
            patch.object(runner, "verify_runtime_config", return_value=None),
            patch.object(runner, "runtime_identity_payload", return_value=None),
            patch("scripts.eval.inspect_local_runtime.prepare"),
            patch.object(runner, "summarize", return_value={"tiers": {"lite": {}, "full": {}}, "samples": []}),
        ):
            root = Path(temporary)
            _make_suite(root, ready=("scientific_zh",))
            backend_path = root / "backend.json"
            manifest = build_api_manifest(
                model_key="fixture",
                served_model_name="fixture-v1",
                provider="fixture",
                revision="v1",
                base_url="https://example.test/v1",
                thinking_policy={
                    "mode": "disabled",
                    "evidence": "synthetic fixture",
                    "extra_body": {"thinking": {"type": "disabled"}},
                },
            )
            write_json_atomic(backend_path, manifest)
            prices_path = root / "prices.json"
            prices_path.write_text(
                json.dumps(
                    {
                        "currency": "CNY",
                        "model_key": "fixture",
                        "as_of": "2026-12-05",
                        "source": "synthetic",
                        "input_per_million": 1.0,
                        "output_per_million": 1.0,
                        "cache_read_per_million": 0.5,
                        "cache_write_per_million": 1.0,
                    }
                ),
                encoding="utf-8",
            )

            def fake_run_child(command, *, env, log, timeout, progress=None, progress_interval=30):
                run_idx = command.index("--run-id")
                run_id = command[run_idx + 1]
                results_root = Path(command[command.index("--results-root") + 1])
                run_dir = results_root / "fixture" / "scientific_zh" / "runs" / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "_COMPLETE").write_text("{}", encoding="utf-8")
                return 0

            def fake_completed(run, job):
                return [
                    {
                        "task_id": job["task_id"],
                        "query_id": qid,
                        "tier": job["tier"],
                        "valid": True,
                        "usage": {"available": False},
                    }
                    for qid in job["query_ids"]
                ]

            out_warn = root / "out_warn"
            argv = [
                "--suite",
                str(root),
                "--model",
                "fixture",
                "--split",
                "smoke",
                "--tasks",
                "scientific_zh",
                "--backend-manifest",
                str(backend_path),
                "--prices",
                str(prices_path),
                "--execute",
            ]
            fingerprints = iter(["a" * 64, "b" * 64, "b" * 64, "b" * 64, "b" * 64])
            with (
                patch.object(runner, "source_fingerprint", side_effect=lambda: next(fingerprints)),
                patch.object(runner, "run_child", side_effect=fake_run_child),
                patch.object(runner, "completed_samples", side_effect=fake_completed),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("DCI_STRICT_SOURCE_CHECK", None)
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    code = runner.main([*argv, "--output", str(out_warn)])
                self.assertEqual(code, 0)
                self.assertIn("warning: repository source changed", stderr.getvalue())
                self.assertTrue((out_warn / "_COMPLETE").is_file())

            out_strict = root / "out_strict"
            strict_fps = iter(["a" * 64, "b" * 64])
            with (
                patch.object(runner, "source_fingerprint", side_effect=lambda: next(strict_fps)),
                patch.dict(os.environ, {"DCI_STRICT_SOURCE_CHECK": "1"}),
            ):
                with self.assertRaisesRegex(ValueError, "source changed after launch"):
                    runner.main([*argv, "--output", str(out_strict)])

    def test_check_benchmark20_resume_allows_source_drift_unless_strict(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("dci_bench.data.benchmark_v2.audit_benchmark_v2"),
            patch.object(runner, "verify_runtime_config", return_value=None),
        ):
            root = Path(temporary)
            suite = root / "suite"
            _make_suite(suite, ready=("scientific_zh",))
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
            (model_dir / "weights.safetensors").write_bytes(b"weights")
            run_dir = root / "run"
            (run_dir / "test").mkdir(parents=True)
            backend = build_vllm_manifest(
                model_key="gemma-4-31B-it",
                model_path=model_dir,
                served_model_name="gemma-4-31B-it",
                base_url="http://127.0.0.1:29299/v1",
                vllm_version="0.19.1",
                tool_call_parser="gemma4",
                reasoning_parser="gemma4",
                language_model_only=True,
                tensor_parallel_size=4,
                context_length=65536,
                dtype="bfloat16",
                max_num_seqs=4,
                gpu_memory_utilization=0.85,
            )
            backend_path = run_dir / "backend.json"
            write_json_atomic(backend_path, backend)
            with patch.object(runner, "source_fingerprint", return_value="a" * 64):
                plan = runner.build_plan(
                    suite,
                    split="test",
                    concurrency=4,
                    backend_path=backend_path,
                    tasks=["scientific_zh"],
                    model_key="gemma-4-31B-it",
                )
            plan.update(wall_time_limit_hours=None, price_quote=None, preflight_only=False)
            plan["fingerprint"] = runner.fingerprint(plan)
            (run_dir / "test" / "launch.json").write_text(json.dumps(plan), encoding="utf-8")

            argv = [
                "--run",
                str(run_dir),
                "--suite",
                str(suite),
                "--concurrency",
                "4",
                "--split",
                "test",
                "--model-key",
                "gemma-4-31B-it",
                "--tasks",
                "scientific_zh",
            ]
            env_vars = {
                "VLLM_PORT": "29299",
                "VLLM_GPU_MEMORY_UTILIZATION": "0.85",
                "MODEL_PATH": str(model_dir),
            }
            with (
                patch.object(runner, "source_fingerprint", return_value="b" * 64),
                patch.dict(os.environ, env_vars, clear=False),
            ):
                os.environ.pop("DCI_STRICT_SOURCE_CHECK", None)
                stderr = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                    self.assertEqual(check_benchmark20_resume.main(argv), 0)
                self.assertIn("warning: repository source changed", stderr.getvalue())

            with (
                patch.object(runner, "source_fingerprint", return_value="b" * 64),
                patch.dict(os.environ, {**env_vars, "DCI_STRICT_SOURCE_CHECK": "1"}, clear=False),
            ):
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    check_benchmark20_resume.main(argv)

    def test_phase4_resume_allows_code_audit_drift_unless_strict(self):
        metrics_payload = {
            f"{family}_at_{cutoff}": 1.0
            for family in ("recall", "f1", "ndcg")
            for cutoff in (1, 3, 5, 10, 20)
        }
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(ADAPTERS, {"fixture-native": FixtureAdapter()}),
        ):
            root = Path(temporary)
            metadata = root / "metadata" / "LLMPublicHealthQA"
            metadata.mkdir(parents=True)
            (metadata / "queries.jsonl").write_text(
                json.dumps({"_id": "Q1", "text": "query one"}) + "\n",
                encoding="utf-8",
            )
            (metadata / "qrels.json").write_text(
                json.dumps({"Q1": {"D1": 1}}) + "\n",
                encoding="utf-8",
            )
            (metadata / "manifest.json").write_text(
                json.dumps(
                    {
                        "task": "LLMPublicHealthQA",
                        "dataset": "mteb/llm-eval-public-health-qa",
                        "revision": "b05938525381",
                        "resolved_revision": "b05938525381-resolved",
                        "corpus_hash": "a" * 64,
                        "source_parquet_hash": "b" * 64,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            backend = build_api_manifest(
                model_key="MiniCPM5-2B",
                served_model_name="fixture-model",
                provider="fixture",
                revision="v1",
                base_url="http://127.0.0.1:1",
                thinking_policy={"mode": "not_supported", "evidence": "synthetic fixture"},
                context_length=32768,
                adapter="fixture-native",
                transport_version="fixture-native-v1",
            )
            backend_path = root / "backend.json"
            write_json_atomic(backend_path, backend)

            initial_audit = {
                "dci_bench": {
                    "revision": "rev1",
                    "dirty": False,
                    "diff_fingerprint": "1" * 64,
                    "audit_unavailable": False,
                },
                "pi": {
                    "revision": "pi1",
                    "dirty": False,
                    "diff_fingerprint": "2" * 64,
                    "audit_unavailable": False,
                },
                "inspect_version": "0.3.260",
                "source_tree_fingerprint": "3" * 64,
                "environment": {},
            }
            drifted_audit = {
                "dci_bench": {
                    "revision": "rev2",
                    "dirty": True,
                    "diff_fingerprint": "9" * 64,
                    "audit_unavailable": False,
                },
                "pi": {
                    "revision": "pi1",
                    "dirty": True,
                    "diff_fingerprint": "8" * 64,
                    "audit_unavailable": False,
                },
                "inspect_version": "0.3.260",
                "source_tree_fingerprint": "7" * 64,
                "environment": {"extra": "changed"},
            }

            def interrupt_task(**_kw):
                raise KeyboardInterrupt("simulated mid-run interrupt")

            args_init = argparse.Namespace(
                model_key="MiniCPM5-2B",
                task="LLMPublicHealthQA",
                backend_manifest=backend_path,
                metadata_root=root / "metadata",
                workspace_root=root / "workspaces",
                results_root=root / "results",
                metric_ks=[1, 3, 5, 10, 20],
                bridge_port=13131,
                max_concurrency=1,
                api_key="SECRET_TEST_KEY",
                run_id="test-run",
                resume_run=None,
                backend_artifact=[],
            )
            with patch.object(phase4_runner, "code_audit", return_value=initial_audit):
                with self.assertRaises(KeyboardInterrupt):
                    phase4_runner.execute_phase4(
                        args_init,
                        selected_query_ids=["Q1"],
                        task_factory=interrupt_task,
                    )

            def evaluate(task, **kwargs):
                sample_dir = Path(task["output_dir"]) / sample_directory_name("Q1")
                sample_dir.mkdir(parents=True, exist_ok=True)
                usage_summary = {
                    "available": True,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "turns": 1,
                }
                (sample_dir / "final.json").write_text(
                    json.dumps(
                        {
                            "contract_version": BENCHMARK_CONTRACT_VERSION,
                            "valid_output": True,
                            "failure_reason": None,
                            "failure": None,
                            "ranked_doc_ids": ["D1"],
                            "agent_steps": 1,
                            "tool_calls": 0,
                            "repair_attempts": 0,
                            "repair_reasons": [],
                            "usage_summary": usage_summary,
                            "inspect_sandbox": "local",
                            "tool_sandbox": "bubblewrap",
                        }
                    ),
                    encoding="utf-8",
                )
                (sample_dir / "trace.json").write_text(
                    json.dumps(
                        {
                            "events": [],
                            "messages": [],
                            "usage_summary": usage_summary,
                            "usage_by_turn": [],
                        }
                    ),
                    encoding="utf-8",
                )
                log_path = Path(kwargs["log_dir"]) / "batch.eval"
                log_path.write_text("inspect-log", encoding="utf-8")
                raw_usage = SimpleNamespace(
                    input_tokens=10,
                    output_tokens=5,
                    total_tokens=15,
                    input_tokens_cache_read=None,
                    input_tokens_cache_write=None,
                )
                sample = SimpleNamespace(
                    id="Q1",
                    model_usage={"fixture-native/fixture-model": raw_usage},
                    scores={"dci_retrieval_scorer": SimpleNamespace(value=metrics_payload)},
                    started_at="2026-09-15T00:00:00Z",
                    completed_at="2026-09-15T00:00:02Z",
                    total_time=2.0,
                    working_time=1.5,
                    error=None,
                )
                return [SimpleNamespace(location=str(log_path), samples=[sample])]

            args_resume = argparse.Namespace(**{**vars(args_init), "run_id": None, "resume_run": "test-run"})

            # Strict mode rejects code_audit drift.
            with (
                patch.object(phase4_runner, "code_audit", return_value=drifted_audit),
                patch.dict(os.environ, {"DCI_STRICT_SOURCE_CHECK": "1"}),
            ):
                with self.assertRaises(ResultIntegrityError):
                    phase4_runner.execute_phase4(
                        args_resume,
                        selected_query_ids=["Q1"],
                        inspect_eval_fn=evaluate,
                        task_factory=lambda **kw: kw,
                    )

            # Non-strict mode still rejects changed max_concurrency.
            args_bad_conc = argparse.Namespace(**{**vars(args_resume), "max_concurrency": 2})
            with (
                patch.object(phase4_runner, "code_audit", return_value=drifted_audit),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("DCI_STRICT_SOURCE_CHECK", None)
                with self.assertRaises(ResultIntegrityError):
                    phase4_runner.execute_phase4(
                        args_bad_conc,
                        selected_query_ids=["Q1"],
                        inspect_eval_fn=evaluate,
                        task_factory=lambda **kw: kw,
                    )

            # Default mode warns and completes resume cleanly when only code_audit changed.
            with (
                patch.object(phase4_runner, "code_audit", return_value=drifted_audit),
                patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("DCI_STRICT_SOURCE_CHECK", None)
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    execution = phase4_runner.execute_phase4(
                        args_resume,
                        selected_query_ids=["Q1"],
                        inspect_eval_fn=evaluate,
                        task_factory=lambda **kw: kw,
                    )
                self.assertEqual(execution.exit_code, 0)
                self.assertIn("warning: repository code/environment audit changed", stderr.getvalue())
                self.assertTrue((execution.run_dir / "_COMPLETE").is_file())


if __name__ == "__main__":
    unittest.main()
