from __future__ import annotations

from copy import deepcopy

from dci_bench.analysis.statistics import analyze


def sample(
    sample_id: str,
    *,
    model: str = "m1",
    task: str = "task_a",
    query_id: str = "q1",
    tier: str = "lite",
    group_id: str | None = None,
    valid: bool = True,
    ranked: list[str] | None = None,
    qrels: dict[str, float] | None = None,
    returned_k: int | None = None,
    data_identity: str = "data-1",
    metrics: dict | None = None,
    failure: str | None = None,
):
    ranked = ["d1", "d2"] if ranked is None and valid else ranked
    qrels = {"d1": 1.0} if qrels is None else qrels
    if returned_k is None and ranked is not None:
        returned_k = len(ranked)
    return {
        "sample_id": sample_id,
        "model": model,
        "model_kind": "test",
        "task": task,
        "split": "test",
        "tier": tier,
        "query_id": query_id,
        "group_id": group_id or f"{task}:{query_id}",
        "valid": valid,
        "failure": failure,
        "ranked_doc_ids": ranked,
        "qrels": qrels,
        "metrics": metrics or {},
        "returned_k": returned_k,
        "gold_k": sum(value > 0 for value in qrels.values()),
        "data_identity": data_identity,
    }


def test_window_uses_actual_prefixes_and_keeps_fixed_metrics_distinct():
    row = sample(
        "short",
        ranked=["wrong", "d1"],
        returned_k=2,
        qrels={"d1": 1.0, "d2": 1.0, "d3": 1.0},
    )
    result = analyze("A", [row])

    distribution = result["tables"]["k_distribution"]
    assert [(item["k"], item["count"]) for item in distribution] == [(2, 1)]
    # Rank 3 is absent because only two positions were observed.
    assert max(item["rank"] for item in result["tables"]["rank_hits"]) == 2
    fixed = {item["metric"]: item["value"] for item in result["tables"]["fixed_metrics"]}
    assert fixed["r_precision"] == 1 / 3
    assert fixed["oracle_k_f1"] == 0.4
    assert fixed["best_observed_prefix_f1"] == 0.4
    regret = result["tables"]["truncation_regret"][0]
    assert regret["actual_k"] == 2
    assert regret["observed_k"] == 2
    assert regret["regret"] == 0.0


def test_window_invalids_are_separate_and_duplicate_rank_ids_do_not_double_count_hits():
    rows = [
        sample("valid", ranked=["d1", "d1"], qrels={"d1": 1.0}),
        sample("bad", valid=False, ranked=None, failure="timeout"),
    ]
    result = analyze("window", rows)
    assert result["tables"]["invalids"][0]["count"] == 1
    rank_one = next(item for item in result["tables"]["rank_hits"] if item["rank"] == 1)
    rank_two = next(item for item in result["tables"]["rank_hits"] if item["rank"] == 2)
    assert rank_one["hits"] == 1
    assert rank_two["hits"] == 1
    assert rank_one["observed"] == rank_two["observed"] == 1


def test_operations_distinguish_missing_behavior_from_available_zero_call_queries():
    rows = [sample("one"), sample("two", query_id="q2"), sample("three", query_id="q3")]
    behaviors = [
        {"sample_id": "one", "availability": True, "calls": []},
        {
            "sample_id": "two",
            "availability": True,
            "calls": [{"tool": "search", "operation_tags": ["search"], "result_status": "ok"}],
        },
    ]
    result = analyze("B", rows, behaviors=behaviors)
    query_row = result["tables"]["query_macro"][0]
    assert query_row["available_query_count"] == 2
    assert query_row["zero_call_query_count"] == 1
    assert query_row["missing_query_count"] == 1
    assert query_row["observed_query_count"] == 1
    behavior_available = next(item for item in result["observations"] if item["name"] == "behavior_available_sample_count")
    assert behavior_available["value"] == 2


def test_operation_denominators_model_preferences_and_unknown_outcomes():
    rows = [sample("one", model="A"), sample("two", model="B"), sample("bad", model="B")]
    behaviors = [
        {"sample_id": "one", "availability": "available", "calls": [
            {"tool": "bash", "operation_tags": ["search", "limit"], "result_status": "unknown"}]},
        {"sample_id": "two", "availability": "available", "calls": [
            {"tool": "read", "operation_tags": ["read"], "result_status": "success"}]},
        {"sample_id": "bad", "availability": "malformed", "calls": []},
    ]
    result = analyze("B", rows, behaviors=behaviors)["tables"]
    assert sum(row["call_share"] for row in result["operation_micro"]) == 1.5
    bash = next(row for row in result["tool_by_model"] if row["model"] == "A" and row["tool"] == "bash")
    assert bash["call_share"] == 1 and bash["unknown_status_count"] == 1
    assert bash["success_count"] == bash["error_count"] == 0
    read = next(row for row in result["query_by_model"] if row["model"] == "B" and row.get("tool") == "read")
    assert read["available_query_count"] == 1 and read["missing_query_count"] == 1


def test_evidence_uses_visible_documents_and_actual_selection_not_call_count():
    row = sample("one", ranked=["a"], qrels={"a": 1, "b": 1})
    behavior = {"sample_id": "one", "availability": "available", "calls": [
        {"explicit_doc_ids": ["c"], "observed_doc_ids": ["a", "b"], "read_doc_ids": ["a"]},
        {"explicit_doc_ids": ["c"], "observed_doc_ids": ["b"], "read_doc_ids": []},
        {"explicit_doc_ids": ["c"], "observed_doc_ids": [], "read_doc_ids": []},
    ]}
    result = analyze("D", [row], behaviors=[behavior])["tables"]["sample_evidence"][0]
    assert result["exposure_lower_bound"] == 2
    assert result["read_lower_bound"] == result["selection_lower_bound"] == 1
    assert result["gold_exposed_count"] == 2 and result["exposed_gold_not_selected_count"] == 1
    assert result["first_gold_exposure_call"] == 1
    missing = analyze("D", [row], behaviors=[])["tables"]["sample_evidence"][0]
    assert missing["exposure_lower_bound"] is None


def test_strategy_tags_are_counted_once_per_accepted_sample_and_unknown_is_retained():
    rows = [sample("one"), sample("two", query_id="q2")]
    behaviors = [
        {
            "sample_id": "one",
            "availability": True,
            "calls": [{"call_id": "c1"}, {"call_id": "c2"}],
        },
        {"sample_id": "two", "availability": True, "calls": [{"call_id": "c3"}]},
    ]
    annotations = [
        {"sample_id": "one", "call_id": "c1", "primary_intent": "unknown", "review_status": "accepted", "strategy_tags": ["direct"]},
        {"sample_id": "one", "call_id": "c2", "primary_intent": "mixed", "review_status": "accepted", "strategy_tags": ["direct"]},
        {"sample_id": "two", "call_id": "c3", "primary_intent": "search", "review_status": "rejected", "strategy_tags": ["ignored"]},
    ]
    result = analyze("C", rows, behaviors=behaviors, annotations=annotations)
    intents = {item["primary_intent"] for item in result["tables"]["intent"]}
    assert intents == {"mixed", "unknown"}
    strategy = next(item for item in result["tables"]["strategy"] if "model" not in item)
    assert strategy["strategy_tag"] == "direct"
    assert strategy["count"] == 1
    assert strategy["annotated_trajectory_count"] == 1
    assert strategy["trajectory_prevalence"] == 1.0


def test_bash_intent_uses_bash_denominator_and_counts_zero_tool_queries():
    rows = [sample("one"), sample("two", query_id="q2")]
    behaviors = [
        {"sample_id": "one", "availability": "available", "calls": [
            {"call_id": "c1", "tool": "bash"}, {"call_id": "c2", "tool": "read"}]},
        {"sample_id": "two", "availability": "available", "calls": [{"call_id": "c3", "tool": "read"}]},
    ]
    annotations = [
        {"sample_id": "one", "call_id": "c1", "primary_intent": "discover_candidates", "review_status": "accepted"},
        {"sample_id": "one", "call_id": "c2", "primary_intent": "inspect_verify", "review_status": "accepted"},
        {"sample_id": "two", "call_id": "c3", "primary_intent": "inspect_verify", "review_status": "accepted"},
    ]
    table = analyze("C", rows, behaviors=behaviors, annotations=annotations)["tables"]["intent_by_tool_model"]
    bash = next(row for row in table if row["tool"] == "bash")
    assert bash["call_count"] == bash["labeled_tool_call_count"] == 1
    assert bash["call_fraction"] == bash["per_query_fraction_mean_using_tool"] == 1.0
    assert bash["labeled_queries_using_tool"] == bash["zero_tool_queries"] == 1
    assert bash["labeled_queries_model"] == 2


def test_strategy_exposes_model_grouped_call_and_per_query_fractions():
    rows = [sample("one", model="m1"), sample("two", model="m2", query_id="q2")]
    annotations = [
        {"sample_id": "one", "call_id": "c1", "primary_intent": "search", "review_status": "accepted"},
        {"sample_id": "one", "call_id": "c2", "primary_intent": "search", "review_status": "accepted"},
        {"sample_id": "two", "call_id": "c3", "primary_intent": "inspect", "review_status": "accepted"},
    ]
    result = analyze("C", rows, annotations=annotations)
    m1_search = next(
        item for item in result["tables"]["intent_by_model"]
        if item["model"] == "m1" and item["primary_intent"] == "search"
    )
    assert m1_search["call_fraction"] == 1.0
    assert m1_search["per_query_fraction_mean"] == 1.0
    assert {item["model"] for item in result["tables"]["intent_by_model"]} == {"m1", "m2"}


def test_lite_full_pair_requires_matching_data_and_uses_task_macro_bootstrap():
    rows = [
        sample("l1", tier="lite", ranked=["wrong"], qrels={"d1": 1.0}),
        sample("f1", tier="full", ranked=["d1"], qrels={"d1": 1.0}),
        sample("l2", tier="lite", query_id="q2", group_id="g2", ranked=["wrong"], qrels={"d2": 1.0}),
        sample("f2", tier="full", query_id="q2", group_id="g2", ranked=["d2"], qrels={"d2": 1.0}),
    ]
    result = analyze("E", rows, replicates=200)
    row = next(item for item in result["tables"]["paired_lite_full"] if item["metric"] == "recall_at_10")
    assert row["pairs"] == 2
    assert row["estimate"] == 1.0
    assert row["tasks"] == 1

    changed = deepcopy(rows)
    changed[1]["data_identity"] = "other"
    changed[3]["data_identity"] = "other"
    no_pair = analyze("E", changed, replicates=100)
    assert no_pair["status"] == "not_applicable"


def test_lite_full_pair_allows_nested_full_pool_growth_with_common_query_hash():
    lite = sample("lite", tier="lite", ranked=["d1"], qrels={"d1": 1.0}, data_identity="lite-pool")
    full = sample("full", tier="full", ranked=["d1"], qrels={"d1": 1.0}, data_identity="full-pool")
    for row in (lite, full):
        row["query_sha256"] = "qhash"
    lite["candidate_pool"] = {"candidate_doc_ids": ["d1", "d2"]}
    full["candidate_pool"] = {"candidate_doc_ids": ["d1", "d2", "d3"]}
    result = analyze("E", [lite, full], replicates=100)
    assert result["status"] == "complete"
    assert result["tables"]["pairing"][0]["matched_data"] == 1

    full["candidate_pool"] = {"candidate_doc_ids": ["d1", "d3"]}
    result = analyze("E", [lite, full], replicates=100)
    assert result["status"] == "not_applicable"


def test_complementarity_short_rankings_use_scorer_metrics_in_paired_ci():
    rows = [
        sample("a", model="a", ranked=["d1", "d2"], qrels={"d1": 1.0, "d2": 1.0, "d3": 1.0}),
        sample("b", model="b", ranked=["d1"], qrels={"d1": 1.0, "d2": 1.0, "d3": 1.0}),
    ]
    result = analyze("G", rows, replicates=100)
    delta = next(item for item in result["tables"]["performance_delta"] if item["metric"] == "oracle_k_f1")
    assert delta["pairs"] == 1
    assert delta["estimate"] < 0
    assert result["tables"]["overlap"][0]["mean_jaccard"] == 0.5


def test_paired_bootstrap_gives_equal_weight_to_tasks_not_raw_query_counts():
    rows = []
    for task, query_ids, a_rank, b_rank in (
        ("small", ["q1"], ["wrong"], ["d1"]),
        ("large", ["q1", "q2", "q3"], ["d1"], ["d1"]),
    ):
        for query_id in query_ids:
            qrels = {"d1": 1.0}
            rows.extend(
                [
                    sample(f"a-{task}-{query_id}", model="a", task=task, query_id=query_id, ranked=a_rank, qrels=qrels),
                    sample(f"b-{task}-{query_id}", model="b", task=task, query_id=query_id, ranked=b_rank, qrels=qrels),
                ]
            )
    result = analyze("G", rows, replicates=100)
    recall_delta = next(item for item in result["tables"]["performance_delta"] if item["metric"] == "recall_at_10")
    assert recall_delta["estimate"] == 0.5


def test_capped_windows_keep_short_and_invalid_answers_in_the_denominator():
    rows = [sample("one", ranked=["d1"]), sample("later", query_id="q2", ranked=["x", "d1"]),
            sample("noise", query_id="q3", ranked=["d1", "x", "y"]),
            sample("missing", query_id="q4", valid=False)]
    tables = analyze("A", rows, replicates=100)["tables"]
    caps = {r["k"]: r for r in tables["capped_prefix_metrics"]
            if r["model"] == "m1" and r["task"] == r["tier"] == "all"}
    assert set(caps) == {1, 3, 5, 10}
    first = caps[1]
    assert first["f1"] == first["precision"] == first["recall"] == 0.5
    assert first["lost_hits"] == first["lost_all_count"] == 1
    assert [first[k + "_count"] for k in ("better", "worse", "unchanged")] == [1, 1, 2]
    assert caps[10]["delta_f1_vs_actual"] == caps[3]["delta_f1_vs_actual"] == 0
    assert caps[10]["unchanged_count"] == 4
    assert caps[10]["delta_interval_low"] == caps[10]["delta_interval_high"] == 0


def test_fair_comparison_freezes_cell_cutoff_and_distinguishes_valid_micro_k():
    import pytest
    rows = [sample("a", ranked=["d1"], qrels={"d1": 1, "d2": 1}),
            sample("b", query_id="q2", valid=False, qrels={"d1": 1, "d2": 1}),
            sample("c", task="other", ranked=["d1", "x", "y"]),
            sample("d", task="other", query_id="q2", ranked=["x", "d1", "y"])]
    for row in rows:
        row["model_kind"] = "api_llm"
    tables = analyze("A", rows, replicates=0)["tables"]
    fair, = tables["baseline_fair_comparison"]
    assert fair["model_kind"] == "llm_agent"
    assert fair["valid_mean_k"] == 2
    assert fair["micro_mean_k"] == fair["valid_micro_mean_k"] == 7 / 3
    assert fair["avg_gold_k"] == 1.5
    assert fair["f1_at_avg_k"] == pytest.approx((2 / 3 + 1) / 4)
    assert fair["f1_at_10"] == pytest.approx((2 / 3 + 0.5 + 0.5) / 4)
    assert fair["r_precision"] < fair["oracle_k_f1"]
    assert {r["task"]: r["avg_k_cutoff"] for r in tables["execution_scores"]} == {"other": 1, "task_a": 2}


def test_profile_length_bands_share_all_six_score_denominators():
    from dci_bench.analysis.statistics import _METRICS, _profile_rows
    rows = [dict(sample("ok", ranked=["d1"]), gold_mean_bytes=1024),
            dict(sample("bad", valid=False), gold_mean_bytes=4095)]
    row, = [r for r in _profile_rows(rows) if r["dimension"] == "gold_mean_bytes_band"]
    assert row["level"] == "1024-4095" and row["valid_fraction"] == 0.5
    for key in _METRICS:
        assert row["all_mean_" + key] == 0.5
        assert row["all_observed_" + key] == 2
        assert row["valid_mean_" + key] == row["mean_" + key] == 1
        assert row["valid_observed_" + key] == 1
    assert row["legacy_mean_alias"] == "valid_mean"


def test_shared_clusters_remain_bound_across_languages_and_tiers():
    import numpy as np
    from dci_bench.analysis.statistics import _bootstrap_interval
    rows = [{"task": task, "group_id": group, "delta": delta}
            for task, signs in (("en", (0, 1)), ("zh", (1, 0)))
            for group, delta in zip(("q", "r"), signs) for _ in range(2)]
    summary = _bootstrap_interval(rows, seed=42, replicates=100)
    assert summary["groups"] == 2 and summary["pairs"] == 8
    assert np.allclose(summary["interval_95"], [0.5, 0.5], rtol=0, atol=1e-14)
    single = _bootstrap_interval(rows[:4], seed=42, replicates=100)
    draws = np.random.default_rng(42).exponential(size=(100, 2))
    expected = np.quantile(draws[:, 1] / draws.sum(axis=1), [0.025, 0.975], method="linear")
    assert np.allclose(single["interval_95"], expected)


def test_rrf_is_symmetric_and_distinct_from_an_unbounded_union():
    import pytest
    from dci_bench.analysis.statistics import rrf_ranking
    first = ["common"] + [f"a{i}" for i in range(9)]
    second = ["common"] + [f"b{i}" for i in range(9)]
    ranking = rrf_ranking(first, second)
    assert ranking == rrf_ranking(second, first)
    assert ranking[0] == "common" and len(set(ranking)) == len(ranking) == 10
    gold = {"common": 1, "b8": 1}
    pair = [sample("a", model="a", ranked=first, qrels=gold), sample("b", model="b", ranked=second, qrels=gold)]
    row, = analyze("G", pair, replicates=0)["tables"]["overlap"]
    assert row["mean_union_recall"] == 1
    assert row["mean_rrf_top10_recall"] == 0.5
    assert row["mean_rrf_top10_f1"] == row["mean_rrf_avg_k_f1"] == pytest.approx(1 / 6)
    assert row["mean_rrf_top10_ndcg"] < 1


def test_rrf_normalizes_average_length_ndcg_at_its_own_cutoff():
    qrels = {"a": 1, "b": 1, "c": 1}
    pair = [sample(model, model=model, ranked=[model], qrels=qrels) for model in ("a", "b")]
    row, = analyze("G", pair, replicates=0)["tables"]["overlap"]
    assert row["mean_rrf_avg_k_k"] == 1
    assert row["mean_rrf_avg_k_ndcg"] == 1
    assert row["mean_rrf_top10_ndcg"] < 1


def test_bash_matches_are_deduplicated_and_snippets_are_not_full_text():
    a = sample("a", ranked=["x", "y", "unseen"], qrels={"x": 1, "y": 1, "z": 1})
    behavior = {"sample_id": "a", "calls": [
        {"call_id": "c0", "read_doc_ids": ["z"]},
        {"call_id": "c1", "bash_snippet_doc_ids": ["x", "y"]},
        {"call_id": "c2", "bash_full_text_doc_ids": ["x", "z"], "output_truncated": True},
    ]}
    tables = analyze("D", [a], [behavior])["tables"]
    for key in ("sample_evidence", "evidence_profile"):
        row, = tables[key]
        assert row["bash_full_text_doc_count"] == 2 and row["bash_snippet_doc_count"] == 1
        assert row["gold_bash_full_text_without_read_count"] == 1 and row["gold_any_body_evidence_count"] == 2
        assert row["selected_without_any_exposure_count"] == 1
    assert tables["selected_without_observed_exposure"][0]["unseen_with_truncation"] == 1


def test_efficiency_observations_do_not_impute_cache_or_conflate_steps_with_calls():
    samples = [dict(sample("a"), usage={"available": True, "input_tokens": 100, "output_tokens": 5,
                                        "cache_read_tokens": 30, "cache_write_tokens": 3}),
               dict(sample("b", query_id="q2", valid=False), usage={"available": True, "input_tokens": 100},
                    failure={"kind": "context_overflow"}, execution={"agent_steps": 120, "tool_calls": 180})]
    tables = analyze("F", samples, [])["tables"]
    tokens, = tables["tokens"]
    assert tokens["cache_read_tokens_mean"] == 30 and tokens["cache_write_tokens_mean"] == 3
    assert tokens["non_cached_input_tokens_sum"] == tokens["non_cached_input_tokens_mean"] == 70
    assert tokens["cache_hit_rate"] == 0.3 and tokens["cache_paired_count"] == 1
    fail, = tables["failure_breakdown"]
    assert fail["category"] == "context_limit"
    assert fail["mean_steps"] == fail["median_steps"] == 120 and fail["mean_tool_calls"] == 180
    assert len(tables["pareto_frontier"]) == 5
    assert tables["pareto_frontier"][0]["is_pareto_optimal"] is None
    samples[0]["usage"]["cache_read_tokens"] = 105
    tokens, = analyze("F", samples, [])["tables"]["tokens"]
    assert tokens["cache_hit_rate"] is None and tokens["cache_incompatible_count"] == 1
    assert tokens["non_cached_input_tokens_sum"] == 0


def test_process_links_use_median_ties_and_missing_features_explicitly():
    from dci_bench.analysis.efficiency import process_outcomes
    rows, features = [], []
    for i in range(3):
        rows.append({"model": "agent", "sample_id": str(i), "task": "t", "tier": "lite",
                     "query_id": str(i), "valid": True, "call_count": i + 1,
                     "read_share": 0.5, "first_gold_exposure_call": None, "valid_k": 1,
                     "all_f1_at_10": 1 - i / 2, "all_recall_at_10": int(i < 2),
                     "wall_seconds": i + 1, "request_output_tokens": None})
        features.append({"sample_id": str(i), "compare_rank_used": i == 0})
    summary = [row for row in process_outcomes(rows, features) if row["stratum"] == "within_model"]
    calls = next(r for r in summary if r["feature"] == "mean_calls")
    assert calls["tied"] == calls["high_n"] == calls["low_n"] == 1
    assert calls["delta_f1"] == -1 and calls["pearson_f1"] == -1
    rank = next(r for r in summary if r["feature"] == "compare_rank")
    assert rank["high_n"] == 1 and rank["low_n"] == 2
    assert all(r["feature"] != "first_gold_exposure_call" for r in summary)


def test_operations_separate_three_denominators_and_deduplicate_tags():
    rows = [sample("a"), sample("b", query_id="q2"), sample("c", task="task_b")]
    calls = [{"sample_id": sid, "calls": [{"tool": tool, "operation_tags": [tool, tool]} for tool in tools]}
             for sid, tools in [("a", ["read"] * 4), ("b", ["bash"]), ("c", ["bash"])]]
    tables = analyze("B", rows, calls)["tables"]
    read = next(row for row in tables["query_macro"] if row.get("operation") == "read")
    assert read["micro_call_count"] == 4
    assert read["mean_call_share_on_nonempty_queries"] == 1 / 3
    assert read["task_equal_fraction"] == 0.4
    pooled = next(row for row in tables["tool_micro"] if row["tool"] == "read")
    assert pooled["call_share"] == 2 / 3


def test_pareto_ties_missing_costs_and_distinct_timing_boundaries():
    from dci_bench.analysis.efficiency import pareto_rows
    costs = ("wall_seconds_mean", "request_output_tokens_mean", "non_cached_input_tokens_mean", "mean_calls")
    models = []
    for model, cost in [("a", 1), ("b", 1), ("c", 2), ("d", None), ("base", 0.1)]:
        models.append({"model": model, "model_kind": "reranker" if model == "base" else "llm_agent",
                       "f1_at_10": 0.5, "ndcg_at_10": 0.6, **dict.fromkeys(costs, cost),
                       **{name + "_observed": int(cost is not None) for name in costs}})
    results = pareto_rows(models)
    assert len(results) == 25
    assert [r["is_pareto_optimal"] for r in results[:5]] == [True, True, False, None, True]
    assert results[2]["dominated_by"] == ["a", "b"]


def test_rejected_labels_break_adjacency():
    calls = [{"call_id": str(i), "tool": "bash"} for i in range(4)]
    labels = [{"sample_id": "a", "call_id": str(i), "primary_intent": intent,
               "review_status": "rejected" if i == 1 else "accepted"}
              for i, intent in enumerate(["inspect_verify", "unknown", "discover_candidates", "compare_rank"])]
    tables = analyze("C", [sample("a")], [{"sample_id": "a", "calls": calls}], labels, replicates=0)["tables"]
    for key in ("transitions", "transitions_by_model"):
        row, = tables[key]
        assert row["from_intent"] == "discover_candidates"
        assert row["to_intent"] == "compare_rank" and row["conditional_probability"] == 1
