from __future__ import annotations

import pytest

from dci_bench.analysis.strata import heterogeneity_tables


def sample(
    sample_id: str,
    *,
    model: str = "m1",
    model_kind: str = "test",
    task: str = "task_a",
    query_id: str = "q1",
    tier: str = "lite",
    ranked: list[str] | None = None,
    qrels: dict[str, float] | None = None,
    valid: bool = True,
    group_id: str | None = "same-group",
    language: str | None = None,
    candidate_doc_ids: list[str] | None = None,
    data_identity: str = "same-query",
    metrics: dict[str, float] | None = None,
    gold_k: int | None = None,
):
    if ranked is None and valid:
        ranked = ["d"]
    qrels = {"d": 1.0} if qrels is None else qrels
    return {
        "sample_id": sample_id,
        "model": model,
        "model_kind": model_kind,
        "task": task,
        "split": "test",
        "tier": tier,
        "query_id": query_id,
        "group_id": group_id,
        "language": language,
        "query_sha256": f"query-{task}-{query_id}",
        "data_identity": data_identity,
        "valid": valid,
        "ranked_doc_ids": ranked,
        "returned_k": len(ranked) if ranked is not None else None,
        "candidate_doc_ids": candidate_doc_ids,
        "candidate_count": len(candidate_doc_ids) if candidate_doc_ids is not None else None,
        "qrels": qrels,
        "gold_k": sum(value > 0 for value in qrels.values()) if gold_k is None else gold_k,
        "metrics": metrics or {},
    }


def test_gold_k_strata_has_four_buckets_and_task_equal_quality_means():
    rows = [
        sample("a1", task="task_a", query_id="a1", ranked=["d"], qrels={"d": 1}),
        sample("a2", task="task_a", query_id="a2", ranked=["x"], qrels={"d": 1, "e": 1}, gold_k=2),
        sample("b1", task="task_b", query_id="b1", ranked=["d"], qrels={"d": 1}, valid=False),
        sample(
            "b2",
            task="task_b",
            query_id="b2",
            ranked=["d"],
            qrels={"d": 1, "e": 1, "f": 1, "g": 1, "h": 1, "i": 1},
            gold_k=6,
        ),
    ]
    table = heterogeneity_tables(rows, seed=42, replicates=0)["gold_k_strata"]
    assert [row["gold_k_bucket"] for row in table] == ["1", "2-3", "4-5", "6+"]
    one = next(row for row in table if row["gold_k_bucket"] == "1")
    assert one["sample_count"] == 2
    assert one["valid_count"] == 1
    assert one["f1_at_10"] == pytest.approx(0.5)
    assert one["valid_mean_k"] == pytest.approx(1.0)
    six = next(row for row in table if row["gold_k_bucket"] == "6+")
    assert six["f1_at_10"] == pytest.approx(2 / 7)
    assert six["valid_mean_k"] == pytest.approx(1.0)


def test_lite_full_decomposition_uses_query_key_and_additive_categories():
    rows = []

    def add_pair(
        query_id: str,
        lite_ranked: list[str] | None,
        full_ranked: list[str] | None,
        *,
        lite_valid: bool = True,
        full_valid: bool = True,
        full_pool: list[str] | None = None,
    ):
        qrels = {"d": 1.0}
        lite_pool = ["x", "d"]
        full_pool = lite_pool if full_pool is None else full_pool
        rows.extend(
            [
                sample(
                    f"{query_id}-lite",
                    query_id=query_id,
                    group_id="g",
                    tier="lite",
                    ranked=lite_ranked,
                    valid=lite_valid,
                    qrels=qrels,
                    candidate_doc_ids=lite_pool,
                ),
                sample(
                    f"{query_id}-full",
                    query_id=query_id,
                    group_id="g",
                    tier="full",
                    ranked=full_ranked,
                    valid=full_valid,
                    qrels=qrels,
                    candidate_doc_ids=full_pool,
                ),
            ]
        )

    # The same group deliberately appears on every query: joining by group_id
    # would collapse these six independent pairs.
    add_pair("q1", ["x"], ["d", "x"], full_pool=["x", "d", "new"])
    add_pair("q2", ["d"], ["d", "x"])
    add_pair("q3", None, ["d"], lite_valid=False)
    add_pair("q4", ["d"], ["new"], full_pool=["x", "d", "new"])
    add_pair("q5", ["d"], ["x"], full_pool=["x", "d"])
    add_pair("q6", ["x"], ["d"], full_pool=["x", "d", "new"])

    tables = heterogeneity_tables(rows, seed=42, replicates=0)
    decomposition = tables["lite_full_decomposition"]
    total = next(
        row
        for row in decomposition
        if row["scope"] == "model_total" and row["model"] == "m1"
    )
    assert total["pairs"] == 6
    assert total["lost_all_count"] == 2
    assert total["selected_new_candidate_count"] == 1
    assert total["only_old_200_count"] == 1
    assert total["gained_from_zero_count"] == 2
    assert total["validity_changed_count"] == 1
    assert total["hit_count_changed_count"] == 4
    assert total["same_hits_length_changed_count"] == 1
    assert total["f1_delta_components_sum"] == pytest.approx(total["f1_delta"])
    assert total["interval_95"] == [None, None]
    all_models = next(row for row in decomposition if row["scope"] == "all_models_total")
    assert all_models["pairs"] == 6
    assert not any(row["scope"].startswith("all_llm") for row in decomposition)
    assert not any(
        row["scope"] == "all_models_task" and row["task"] == "all"
        for row in decomposition
    )


def test_translation_pairs_freeze_same_query_not_shared_group():
    rows = []
    for query_id in ("q1", "q2"):
        for tier in ("lite", "full"):
            rows.append(
                sample(
                    f"en-{query_id}-{tier}",
                    task="demo_en",
                    query_id=query_id,
                    tier=tier,
                    group_id=f"frozen-{query_id}",
                    language="en",
                    candidate_doc_ids=["d", "x"],
                )
            )
            rows.append(
                sample(
                    f"zh-{query_id}-{tier}",
                    task="demo_zh",
                    query_id=f"translated-{query_id}",
                    tier=tier,
                    group_id=f"frozen-{query_id}",
                    language="zh",
                    candidate_doc_ids=["d", "x"],
                )
            )
    # A row without the frozen group is never paired.
    rows.append(
        sample(
            "zh-decoy",
            task="demo_zh",
            query_id="q3",
            tier="lite",
            group_id=None,
            language="zh",
            candidate_doc_ids=["d", "x"],
        )
    )
    rows.extend(
        [
            sample(
                "orphan-en",
                task="demo_en",
                query_id="q4",
                tier="lite",
                group_id=None,
                language="en",
                candidate_doc_ids=["d", "x"],
            ),
            sample(
                "orphan-zh",
                task="demo_zh",
                query_id="translated-q4",
                tier="lite",
                group_id="frozen-q4",
                language="zh",
                candidate_doc_ids=["d", "x"],
            ),
        ]
    )
    first = heterogeneity_tables(rows, seed=7, replicates=0)
    second = heterogeneity_tables(rows, seed=7, replicates=0)
    assert first == second
    translation = first["translation_pairs"]
    assert {row["tier"] for row in translation} == {"lite", "full", "all"}
    totals = next(row for row in translation if row["tier"] == "all")
    assert totals["pairs"] == 4
    assert totals["f1_delta"] == pytest.approx(0.0)
    assert totals["interval_95"] == [None, None]



def test_pair_contributions_include_tasks_missing_a_bucket_and_every_model_pair():
    rows = []
    for task, gold in [("a", {"d": 1}), ("b", {"d": 1, "e": 1})]:
        for name, ranked in [("alpha", ["x"]), ("beta", ["d"]), ("gamma", ["x"])]:
            rows.append(sample(task + name, task=task, model=name, qrels=gold, ranked=ranked))
    comparisons = heterogeneity_tables(rows, seed=42, replicates=0)["gold_k_comparison"]
    assert len(comparisons) == 3 * 5
    by_bucket = {row["gold_k_bucket"]: row for row in comparisons if row["model_left"] == "beta"}
    assert by_bucket["1"]["f1_delta"] == 1
    assert by_bucket["1"]["f1_delta_contribution"] == 0.5
    total = sum(row["f1_delta_contribution"] for key, row in by_bucket.items() if key != "all")
    assert total == pytest.approx(by_bucket["all"]["f1_delta"])
