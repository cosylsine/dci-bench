from __future__ import annotations

from collections import Counter

from dci_bench.analysis.common import write_sealed_json
from dci_bench.analysis.semantics import (
    _nominal_counts,
    deterministic_behaviors,
    extend_intent_tables,
    reliability_tables,
)


def _write_record(root, folder, sample_id, record):
    write_sealed_json(root / folder / f"{sample_id}.json", record)


def test_nominal_reliability_values_and_degenerate_cases():
    perfect = _nominal_counts(Counter({("a", "a"): 1, ("b", "b"): 1}))
    assert perfect["denominator"] == 2
    assert perfect["raw_agreement"] == 1.0
    assert perfect["cohen_kappa"] == 1.0
    assert perfect["krippendorff_alpha"] == 1.0

    opposite = _nominal_counts(Counter({("a", "b"): 2}))
    assert opposite["raw_agreement"] == 0.0
    assert opposite["cohen_kappa"] == 0.0
    assert opposite["krippendorff_alpha"] == -0.5

    degenerate = _nominal_counts(Counter({("a", "a"): 2}))
    assert degenerate["raw_agreement"] == 1.0
    assert degenerate["cohen_kappa"] is None
    assert degenerate["krippendorff_alpha"] is None


def test_reliability_uses_raw_primary_review_and_packet_tools_only(tmp_path):
    for folder in ("packets", "annotations", "reviews", "adjudications"):
        (tmp_path / folder).mkdir()
    jobs = []
    for sample_id, random_review, calls in (
        ("random", True, [{"call_id": "r1", "tool": "file_read"}, {"call_id": "r2", "tool": "shell"}]),
        ("additional", False, [{"call_id": "a1", "tool": "read"}]),
    ):
        packet = {"calls": calls}
        packet_path = tmp_path / "packets" / f"{sample_id}.json"
        write_sealed_json(packet_path, packet)
        primary = {
            "sample_id": sample_id,
            "calls": [
                {"call_id": calls[0]["call_id"], "primary_intent": "inspect_verify"},
                *([{"call_id": calls[1]["call_id"], "primary_intent": "discover_candidates"}] if len(calls) > 1 else []),
            ],
            "strategies": [{"tag": "local_verification", "evidence": [calls[0]["call_id"]]}],
        }
        review = {
            "sample_id": sample_id,
            "calls": [
                {"call_id": calls[0]["call_id"], "primary_intent": "inspect_verify"},
                *([{"call_id": calls[1]["call_id"], "primary_intent": "unknown"}] if len(calls) > 1 else []),
            ],
            "strategies": [{"tag": "local_verification", "evidence": [calls[0]["call_id"]]}],
        }
        _write_record(tmp_path, "annotations", sample_id, primary)
        _write_record(tmp_path, "reviews", sample_id, review)
        jobs.append({"sample_id": sample_id, "packet": str(packet_path), "review_required": random_review})

    # This record must not affect reliability; the function never reads it.
    _write_record(tmp_path, "adjudications", "random", {
        "sample_id": "random", "calls": [{"call_id": "r2", "primary_intent": "discover_candidates"}],
    })
    tables = reliability_tables(tmp_path, {"annotations": jobs})
    random_all = next(row for row in tables["reliability"]
                      if row["selection"] == "random" and row["tool"] == "all")
    assert random_all["denominator"] == 2
    assert random_all["raw_agreement"] == 0.5
    assert tables["reliability"][-1]["selection"] == "additional"
    random_bash = next(row for row in tables["reliability"]
                       if row["selection"] == "random" and row["tool"] == "bash")
    assert random_bash["denominator"] == 1 and random_bash["raw_agreement"] == 0.0
    random_read = next(row for row in tables["reliability"]
                       if row["selection"] == "random" and row["tool"] == "read")
    assert random_read["denominator"] == 1 and random_read["raw_agreement"] == 1.0
    assert all(row["selection"] == "random" for row in tables["strategy_reliability"])


def test_deterministic_behaviors_exclude_baselines_and_leave_semantics_blank():
    samples = [
        {"sample_id": "llm", "model": "m", "model_kind": "llm_agent", "task": "t", "query_id": "q"},
        {"sample_id": "baseline", "model": "bm", "model_kind": "lexical", "task": "t", "query_id": "b"},
        {"sample_id": "observed", "model": "m", "model_kind": "embedding", "task": "t", "query_id": "o"},
        {"sample_id": "annotated", "model": "m", "model_kind": "embedding", "task": "t", "query_id": "a"},
    ]
    behaviors = [
        {"sample_id": "llm", "availability": True, "calls": [
            {"call_id": "c1", "tool": "command", "operation_tags": ["search"], "result_status": "success"},
            {"call_id": "c2", "tool": "bash", "operation_tags": [], "result_status": "success"},
            {"call_id": "c3", "tool": "bash", "operation_tags": [], "result_status": "nonzero_exit"},
            {"call_id": "c4", "tool": "bash", "operation_tags": ["search"], "result_status": "success"},
            {"call_id": "c5", "tool": "bash", "operation_tags": ["shell_python"], "result_status": "success"},
        ]},
        {"sample_id": "observed", "availability": True, "calls": [{"call_id": "o1", "tool": "document_read"}]},
    ]
    annotations = [
        {"sample_id": "llm", "call_id": "c1", "primary_intent": "inspect_verify", "review_status": "reviewed"},
        {"sample_id": "llm", "call_id": "c2", "primary_intent": "discover_candidates", "review_status": "reviewed"},
        {"sample_id": "llm", "call_id": "c3", "primary_intent": "inspect_verify", "review_status": "reviewed"},
        {"sample_id": "llm", "call_id": "c4", "primary_intent": "inspect_verify", "review_status": "reviewed"},
        {"sample_id": "llm", "call_id": "c5", "primary_intent": "compare_rank", "review_status": "reviewed"},
        {"sample_id": "annotated", "call_id": "missing", "primary_intent": "inspect_verify", "review_status": "reviewed"},
    ]
    rows = deterministic_behaviors(samples, behaviors, annotations)
    assert {row["sample_id"] for row in rows} == {"llm", "observed", "annotated"}
    llm = next(row for row in rows if row["sample_id"] == "llm")
    assert llm["inspect_share"] == 3 / 5
    assert llm["inspect_majority"] is True
    assert llm["read_tool_majority"] is False
    assert llm["missed_by_read_count"] == 1
    assert llm["iterative_check_then_find_count"] == 1
    assert llm["bash_inspect_used"] is True
    assert llm["bash_inspect_count"] == 3
    assert llm["compare_rank_used"] is True
    assert llm["error_then_recovery"] is True
    assert llm["scripted_compute_used"] is True
    observed = next(row for row in rows if row["sample_id"] == "observed")
    assert observed["read_tool_majority"] is True
    assert observed["inspect_share"] is None
    annotated = next(row for row in rows if row["sample_id"] == "annotated")
    assert annotated["call_count"] is None and annotated["inspect_share"] is None


def test_extend_intent_tables_adds_weighted_views_tools_sampling_and_ci():
    samples = [
        {"sample_id": "s1", "model": "m1", "model_kind": "llm_agent", "task": "t1", "query_id": "q1", "group_id": "g1", "valid": True, "returned_k": 2, "metrics": {"f1_at_10": 0.0, "recall_at_10": 0.0}},
        {"sample_id": "s2", "model": "m2", "model_kind": "llm_agent", "task": "t2", "query_id": "q2", "group_id": "g2", "valid": True, "returned_k": 4, "metrics": {"f1_at_10": 1.0, "recall_at_10": 1.0}},
    ]
    behaviors = [
        {"sample_id": "s1", "availability": True, "calls": [{"call_id": "a", "tool": "read"}, {"call_id": "b", "tool": "bash"}]},
        {"sample_id": "s2", "availability": True, "calls": [{"call_id": "c", "tool": "bash"}]},
    ]
    annotations = [
        {"sample_id": "s1", "call_id": "a", "primary_intent": "inspect_verify", "review_status": "reviewed"},
        {"sample_id": "s1", "call_id": "b", "primary_intent": "discover_candidates", "review_status": "reviewed"},
        {"sample_id": "s2", "call_id": "c", "primary_intent": "inspect_verify", "review_status": "reviewed"},
    ]
    tables = {"intent": [], "intent_by_model": [], "intent_by_tool_model": []}
    extend_intent_tables(tables, samples, behaviors, annotations, seed=42, replicates=50)
    inspect = next(row for row in tables["intent"] if row["primary_intent"] == "inspect_verify")
    assert inspect["micro_fraction"] == 2 / 3
    assert inspect["task_equal_fraction"] == 0.75
    assert inspect["model_equal_fraction"] == 0.75
    assert inspect["micro_fraction_ci95"] is not None
    assert {row["tool"] for row in tables["intent_by_tool"]} == {"read", "bash"}
    assert len(tables["deterministic_behaviors"]) == 2
    assert {row["task"] for row in tables["sampling_representativeness"]} == {"t1", "t2", "__all__"}
    assert tables["intent_summary"][0]["bootstrap_seed"] == 42


def test_extend_without_behaviors_preserves_accepted_intent_and_raw_tool_names():
    samples = [{"sample_id": "s", "model": "m", "model_kind": "llm_agent", "task": "t", "query_id": "q", "group_id": "g"}]
    annotations = [{"sample_id": "s", "call_id": "c", "primary_intent": "inspect_verify", "review_status": "reviewed"}]
    tables = {
        "intent": [{"primary_intent": "inspect_verify", "count": 1, "frequency": 1.0}],
        "intent_by_model": [{"model": "m", "primary_intent": "inspect_verify", "call_count": 1, "call_fraction": 1.0}],
        "intent_by_tool_model": [{"model": "m", "tool": "rg", "primary_intent": "inspect_verify", "call_count": 1}],
    }
    extend_intent_tables(tables, samples, None, annotations, seed=42, replicates=10)
    assert tables["intent"][0]["count"] == 1
    assert tables["intent_by_model"][0]["call_count"] == 1
    assert tables["intent_by_tool_model"][0]["tool"] == "rg"
    assert tables["intent_by_tool"] == []

    empty = {}
    extend_intent_tables(empty, samples, [], annotations, seed=42, replicates=10)
    assert not empty["intent_by_tool_model"] and not empty["intent_by_tool"]
    assert empty["intent_by_model"][0]["call_count"] == 1

    behavior = {"sample_id": "s", "availability": True, "calls": [{"call_id": "c", "tool": "rg"}]}
    tables = {"intent": [], "intent_by_model": [], "intent_by_tool_model": []}
    extend_intent_tables(tables, samples, [behavior], annotations, seed=42, replicates=10)
    assert {row["tool"] for row in tables["intent_by_tool_model"]} == {"rg"}
    assert "other" not in {row["tool"] for row in tables["intent_by_tool_model"]}
