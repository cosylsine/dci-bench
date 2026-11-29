import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from dci_bench.results import phase4_runner
from dci_bench.results.benchmark_v2 import (
    PriceQuote,
    summarize,
)
from dci_bench.results.protocol import (
    ResultValidationError,
    TRAJECTORY_TOKEN_METHOD,
    UNBUDGETED_BENCHMARK_CONTRACT_VERSION,
    build_run_manifest,
    build_sample_result,
    build_task_result,
    sha256_json,
    validate_run_manifest,
    validate_sample_result,
    validate_task_result,
)


def _usage():
    return {
        "available": True,
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
    }


def _sample(
    query_id: str,
    trajectory_tokens: int | None,
    *,
    usage=None,
    provenance=None,
):
    value = {
        "recall_at_1": 1.0,
        "recall_at_3": 1.0,
        "recall_at_5": 1.0,
        "recall_at_10": 1.0,
        "recall_at_20": 1.0,
        "f1_at_1": 1.0,
        "f1_at_3": 1.0,
        "f1_at_5": 1.0,
        "f1_at_10": 1.0,
        "f1_at_20": 1.0,
        "ndcg_at_1": 1.0,
        "ndcg_at_3": 1.0,
        "ndcg_at_5": 1.0,
        "ndcg_at_10": 1.0,
        "ndcg_at_20": 1.0,
    }
    return build_sample_result(
        run_id="run",
        task="Task",
        query_id=query_id,
        query_sha256=sha256_json(query_id),
        valid_output=True,
        ranked_doc_ids=["D1"],
        metrics=value,
        usage=_usage() if usage is None else usage,
        timing={
            "started_at": "2026-11-18T00:00:00Z",
            "ended_at": "2026-11-18T00:00:01Z",
            "wall_time_seconds": 1.0,
            "working_time_seconds": 1.0,
        },
        execution={"agent_steps": 1, "tool_calls": 1, "model_calls": 1, "repair_attempts": 0},
        trajectory_tokens=trajectory_tokens,
        trajectory_token_method=TRAJECTORY_TOKEN_METHOD if trajectory_tokens is not None else None,
        provenance=provenance,
    )


class UnbudgetedReportingTest(unittest.TestCase):
    def test_unknown_provider_usage_stays_unknown(self):
        quote = PriceQuote.from_dict(
            {
                "currency": "CNY",
                "model_key": "fixture",
                "as_of": "2026-11-18",
                "source": "fixture",
                "input_per_million": 2,
                "output_per_million": 8,
                "cache_read_per_million": 1,
                "cache_write_per_million": 3,
            }
        )
        cost = quote.cost(_usage())
        self.assertIsNotNone(cost["cost_cny"])
        self.assertIsNone(quote.cost({"available": False})["cost_cny"])
        self.assertEqual(quote.reservation(2, 1_000), 0.016)

    def test_summary_reports_f1_and_nullable_trajectory_stats(self):
        rows = [
            {
                "task_id": "scientific_en",
                "query_id": "1",
                "tier": "lite",
                "group_id": "g1",
                "valid": True,
                "metrics": {"recall_at_10": 1.0, "f1_at_10": 0.8, "ndcg_at_10": 0.9},
                "wall_seconds": 1.0,
                "usage": _usage(),
                "trajectory_tokens": 123,
                "trajectory_token_method": TRAJECTORY_TOKEN_METHOD,
            },
            {
                "task_id": "scientific_en",
                "query_id": "2",
                "tier": "lite",
                "group_id": "g2",
                "valid": True,
                "metrics": {"recall_at_10": 0.0, "f1_at_10": 0.0, "ndcg_at_10": 0.0},
                "wall_seconds": 1.0,
                "usage": _usage(),
                "trajectory_tokens": None,
                "trajectory_token_method": None,
            },
        ]
        summary = summarize(rows, expected_tasks=["scientific_en"], elapsed_seconds=2.0)
        self.assertIn("f1_at_10", summary["tiers"]["lite"]["macro"])
        self.assertEqual(summary["trajectory_tokens"]["sum"], 123)
        self.assertEqual(summary["trajectory_tokens"]["missing_count"], 1)
        self.assertEqual(summary["tiers"]["lite"]["trajectory_tokens"]["missing_count"], 1)

    def test_unbudgeted_manifest_and_trajectory_fields_validate(self):
        policy = {
            "mode": "unbudgeted",
            "max_trajectory_tokens": 1_000_000,
            "sample_timeout_seconds": 3600,
        }
        contract = {
            "benchmark_contract_version": UNBUDGETED_BENCHMARK_CONTRACT_VERSION,
            "execution_policy": policy,
        }
        manifest = build_run_manifest(
            run_id="run",
            model_key="fixture",
            task="Task",
            query_ids=["1"],
            benchmark_contract=contract,
            max_total_model_tokens=None,
            execution_policy=policy,
        )
        self.assertIsNone(manifest["budgets"]["max_total_model_tokens"])
        self.assertEqual(manifest["execution_policy"], policy)
        self.assertTrue(validate_run_manifest(manifest))

        sample = _sample("1", 456)
        self.assertTrue(validate_sample_result(sample))
        task = build_task_result(run_id="run", task="Task", samples=[sample])
        self.assertEqual(task["trajectory_tokens"]["sum"], 456)
        self.assertTrue(validate_task_result(task))

    def test_unbudgeted_valid_output_keeps_f1_when_usage_is_unknown(self):
        sample = _sample(
            "1",
            456,
            usage={"available": False},
            provenance={"execution_policy": {"mode": "unbudgeted"}},
        )
        self.assertTrue(sample["valid_output"])
        self.assertIsNone(sample["usage"]["total_tokens"])
        self.assertTrue(validate_sample_result(sample))

    def test_trajectory_tokens_reject_float_and_bool(self):
        for value in (1.5, True):
            with self.subTest(value=value), self.assertRaises(ResultValidationError):
                _sample("1", value)

    def test_publication_keeps_f1_when_one_sample_has_partial_usage(self):
        policy = {
            "mode": "unbudgeted",
            "max_trajectory_tokens": 1_000_000,
            "sample_timeout_seconds": 3600,
        }
        score = SimpleNamespace(value={
            **{f"recall_at_{cutoff}": 0.8 for cutoff in (1, 3, 5, 10, 20)},
            **{f"f1_at_{cutoff}": 0.7 for cutoff in (1, 3, 5, 10, 20)},
            **{f"ndcg_at_{cutoff}": 0.6 for cutoff in (1, 3, 5, 10, 20)},
        })

        def sample(*, usage):
            return SimpleNamespace(
                model_usage=usage,
                scores={"retrieval": score},
                started_at="2026-11-18T00:00:00Z",
                completed_at="2026-11-18T00:00:01Z",
                total_time=1.0,
                working_time=1.0,
                error=None,
            )

        with TemporaryDirectory() as temp, patch.object(phase4_runner, "EXECUTION_POLICY", policy):
            root = Path(temp)
            run_dir = root / "run"
            run_dir.mkdir()
            cases = (("known", 15, True), ("missing", None, False),
                     ("partial", None, True), ("mismatch", 16, True))
            for query_id, total_tokens, inspect_usage_available in cases:
                staged = root / f"staging-{query_id}" / query_id
                staged.mkdir(parents=True)
                usage_summary = {"total_tokens": total_tokens}
                (staged / "final.json").write_text(
                    json.dumps({
                        "valid_output": True,
                        "ranked_doc_ids": ["D1"],
                        "failure": None,
                        "usage_summary": usage_summary,
                        "trajectory_tokens": 100,
                        "trajectory_token_method": TRAJECTORY_TOKEN_METHOD,
                        "inspect_sandbox": "local",
                        "tool_sandbox": "bubblewrap",
                    }),
                    encoding="utf-8",
                )
                (staged / "trace.json").write_text(
                    json.dumps({
                        "events": [],
                        "messages": [],
                        "usage_summary": usage_summary,
                        "trajectory_tokens": 100,
                        "trajectory_token_method": TRAJECTORY_TOKEN_METHOD,
                    }),
                    encoding="utf-8",
                )
                raw_usage = {} if not inspect_usage_available else {
                    "fixture": SimpleNamespace(
                        input_tokens=10,
                        output_tokens=5,
                        total_tokens=15,
                        input_tokens_cache_read=0,
                        input_tokens_cache_write=0,
                    )
                }
                result = phase4_runner.build_and_publish_sample(
                    run_dir=run_dir,
                    staging_root=root / f"staging-{query_id}",
                    run_id="run",
                    task="Task",
                    query_id=query_id,
                    query_text="query",
                    metric_ks=[1, 3, 5, 10, 20],
                    inspect_sample=sample(usage=raw_usage),
                    inspect_artifact=None,
                )
                self.assertEqual(result["valid_output"], query_id != "mismatch")
                self.assertEqual(result["metrics"]["f1_at_10"], 0.0 if query_id == "mismatch" else 0.7)
                if total_tokens is None:
                    self.assertFalse(result["usage"]["available"])
                    self.assertIsNone(result["usage"]["total_tokens"])

    def test_classify_message_recognizes_vllm_input_token_overflow(self):
        self.assertEqual(
            phase4_runner._classify_message(
                "You passed 65537 input tokens and requested 0 output tokens. "
                "However, the model's context length is 65536 tokens."
            ),
            "context_overflow",
        )

    def test_run_manifest_schema_accepts_canonical_guardrails_and_rejects_unknown_guardrail_keys(self):
        from copy import deepcopy
        from dci_bench.protocol.document_pools import get_tier
        from dci_bench.results.protocol import ResultValidationError

        policy = get_tier("lite")["execution_policy"]
        contract = {
            "benchmark_contract_version": "dci-document-pool-v3-unbudgeted",
            "execution_policy": policy,
            "generation_config": {"temperature": 0, "max_tokens": None, "seed": 0, "enable_thinking": False},
        }
        manifest = build_run_manifest(
            run_id="run-guardrails",
            model_key="fixture",
            task="Task",
            created_at="2026-11-27T00:00:00Z",
            status="completed",
            query_ids=["q1"],
            metric_ks=[1, 3, 5, 10, 20],
            benchmark_contract=contract,
            model={"model_key": "fixture"},
            backend={"kind": "local"},
            data={"query_ids": ["q1"]},
            code={"git_commit": "abc"},
            max_total_model_tokens=None,
            execution_policy=policy,
        )
        self.assertTrue(validate_run_manifest(manifest))
        bad = deepcopy(manifest)
        bad["execution_policy"]["guardrails"]["unexpected_flag"] = True
        with self.assertRaises(ResultValidationError):
            validate_run_manifest(bad)


if __name__ == "__main__":
    unittest.main()
