"""Pure, offline summaries for the DCI-Bench analysis panels.

All metrics use sealed, normalized executions. The diagnostic panel can also
resolve read-only excerpts from the frozen corpus through enrichment.py.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import math
from statistics import fmean
from typing import Any

import numpy as np

from dci_bench.analysis.bootstrap import paired_draws
from dci_bench.analysis.efficiency import (
    cache_metrics, cache_summary, failure_breakdown, model_category, pareto_rows, process_outcomes, task_mean,
)

from dci_bench.scoring.retrieval import (
    compute_pr_curve,
    f1_at_avg_k,
    f1_at_k,
    ndcg_at_k,
    oracle_k_f1,
    precision_at_k,
    recall_at_k,
    r_precision,
)


_METRICS = (
    "recall_at_10",
    "precision_at_10",
    "f1_at_10",
    "ndcg_at_10",
    "r_precision",
    "oracle_k_f1",
)
_PREFIX_METRICS = ("precision", "recall", "f1", "ndcg")
_DEFAULT_CUTOFFS = (1, 3, 5, 10, 20)
_MISSING = object()


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _nonnegative_number(value: Any) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number >= 0 else None


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _sum(values: Sequence[float]) -> float | None:
    return sum(values) if values else None


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def _label(value: Any, default: str = "unknown") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _lower_label(value: Any, default: str = "unknown") -> str:
    return _label(value, default).lower()


def _failure_label(value: Any) -> str:
    if isinstance(value, Mapping):
        value = value.get("kind", value.get("type", value.get("code")))
    return _label(value)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return list(value)
    return []


def _ids(value: Any) -> list[str]:
    return [str(item) for item in _as_list(value) if isinstance(item, (str, int)) and str(item)]


def _qrels(row: Mapping[str, Any]) -> dict[str, float]:
    raw = row.get("qrels")
    if isinstance(raw, Mapping):
        result: dict[str, float] = {}
        for key, value in raw.items():
            score = _finite_number(value)
            if score is not None:
                result[str(key)] = score
            elif isinstance(value, Mapping):
                nested = _finite_number(value.get("relevance", value.get("score")))
                if nested is not None:
                    result[str(key)] = nested
        return result
    return {doc_id: 1.0 for doc_id in _ids(raw)}


def _relevant_ids(row: Mapping[str, Any]) -> set[str]:
    return {doc_id for doc_id, score in _qrels(row).items() if score > 0}


def _ranked_ids(row: Mapping[str, Any]) -> list[str] | None:
    raw = row.get("ranked_doc_ids", _MISSING)
    if raw is _MISSING or raw is None:
        return None
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        return None
    return [str(item) for item in raw if isinstance(item, (str, int)) and str(item)]


def _actual_k(row: Mapping[str, Any], ranked: Sequence[str] | None) -> int | None:
    if ranked is None:
        returned = _integer(row.get("returned_k"))
        return returned
    reported = _integer(row.get("returned_k"))
    # A reported K can never expose positions outside the returned list.  When
    # it is absent, the list length is the observed K.
    return min(len(ranked), len(ranked) if reported is None else reported)


def _duplicate_count(values: Sequence[str]) -> int:
    return len(values) - len(set(values))


def _raw_prefix_metric(row: Mapping[str, Any], metric: str, cutoff: int) -> float | None:
    if row.get("valid") is not True:
        return None
    ranked = _ranked_ids(row)
    if ranked is None:
        metrics = row.get("metrics")
        if isinstance(metrics, Mapping):
            value = _finite_number(metrics.get(metric))
            return value if value is not None else None
        return None
    # A prefix metric is observed only for a prefix that exists in the trace.
    if cutoff > len(ranked):
        return None
    qrels = _qrels(row)
    if metric.startswith("precision_at_"):
        return precision_at_k(ranked, qrels, cutoff)
    if metric.startswith("recall_at_"):
        return recall_at_k(ranked, qrels, cutoff)
    if metric.startswith("f1_at_"):
        return f1_at_k(ranked, qrels, cutoff)
    if metric.startswith("ndcg_at_"):
        return ndcg_at_k(ranked, qrels, cutoff)
    return _metric_value(row, metric)


def _metric_value(row: Mapping[str, Any], metric: str) -> float | None:
    metrics = row.get("metrics")
    # Ingested sample metrics are authoritative.  The scorer records invalid
    # outputs with explicit zero metrics, so those zeros remain distinguishable
    # from a missing metric key and can participate in a paired comparison.
    value = metrics.get(metric) if isinstance(metrics, Mapping) else None
    numeric = _finite_number(value)
    if numeric is not None:
        return numeric
    if row.get("valid") is not True:
        return 0.0 if row.get("valid") is False and metric in _METRICS else None

    ranked = _ranked_ids(row)
    # When the raw ranking is retained it is the source of truth for observed
    # prefixes.  Full quality metrics are still defined for short outputs by
    # the repository scorer, while hypothetical prefix panels below retain an
    # observed-position denominator.
    if ranked is None:
        return None
    qrels = _qrels(row)
    if metric == "r_precision":
        return r_precision(ranked, qrels, max_k=10)
    if metric == "oracle_k_f1":
        return oracle_k_f1(ranked, qrels, max_k=10)
    if metric.endswith("_at_10"):
        if metric.startswith("precision_"):
            return precision_at_k(ranked, qrels, 10)
        if metric.startswith("recall_"):
            return recall_at_k(ranked, qrels, 10)
        if metric.startswith("f1_"):
            return f1_at_k(ranked, qrels, 10)
        if metric.startswith("ndcg_"):
            return ndcg_at_k(ranked, qrels, 10)
    return None


def _qrels_signature(row: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
    return tuple(sorted(_qrels(row).items()))


def _candidate_ids(row: Mapping[str, Any]) -> set[str] | None:
    """Extract an optional candidate pool from normalized or nested records."""
    raw = row.get("candidate_doc_ids", row.get("candidate_ids", _MISSING))
    if raw is _MISSING:
        pool = row.get("candidate_pool", row.get("pool", _MISSING))
        if isinstance(pool, Mapping):
            raw = pool.get("candidate_doc_ids", pool.get("ids", _MISSING))
    if raw is _MISSING or raw is None:
        return None
    values = _ids(raw)
    return set(values)


def _data_matches(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    left_identity = left.get("data_identity")
    right_identity = right.get("data_identity")
    if left_identity is None or right_identity is None or left_identity != right_identity:
        return False
    if _qrels_signature(left) != _qrels_signature(right):
        return False
    left_pool = left.get("candidate_count")
    right_pool = right.get("candidate_count")
    if left_pool is not None and right_pool is not None and left_pool != right_pool:
        return False
    # The normalized pools are already ordered lists of aliases. Most comparisons
    # can use exact equality without re-creating both sets for every model pair.
    if "candidate_doc_ids" in left and left["candidate_doc_ids"] is not None:
        if left["candidate_doc_ids"] == right.get("candidate_doc_ids"):
            return True
    left_candidates, right_candidates = _candidate_ids(left), _candidate_ids(right)
    if (left_candidates is None) != (right_candidates is None):
        return False
    if left_candidates is not None and left_candidates != right_candidates:
        return False
    return True


def _tier_data_matches(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Compare Lite/Full query identity while allowing nested pool growth."""
    query_hash_left = left.get("query_sha256")
    query_hash_right = right.get("query_sha256")
    if query_hash_left is not None or query_hash_right is not None:
        if not query_hash_left or query_hash_left != query_hash_right:
            return False
    elif left.get("data_identity") != right.get("data_identity"):
        # Compact test records may only carry the common query/data identity.
        return False
    if _qrels_signature(left) != _qrels_signature(right):
        return False
    if left.get("group_id") and right.get("group_id") and left.get("group_id") != right.get("group_id"):
        return False
    left_candidates, right_candidates = _candidate_ids(left), _candidate_ids(right)
    if left_candidates is not None or right_candidates is not None:
        if left_candidates is None or right_candidates is None:
            return False
        # The Full pool is permitted to add candidates, while dropping a Lite
        # candidate would change the query's retrieval universe.
        if not left_candidates.issubset(right_candidates):
            return False
    return True


def _query_key(row: Mapping[str, Any], *, include_model: bool = True) -> tuple[Any, ...]:
    values: tuple[Any, ...] = (
        _label(row.get("task")),
        _label(row.get("split")),
        _label(row.get("query_id")),
        _label(row.get("tier")),
    )
    if include_model:
        values += (_label(row.get("model")), _label(row.get("model_kind")))
    return values


def _identity_key(value: Any) -> Any:
    """Build a stable key for string or nested mapping data identities."""
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _identity_key(item)) for key, item in value.items()))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_identity_key(item) for item in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _cluster_key(row: Mapping[str, Any], fallback: Any = None) -> Any:
    group = row.get("group_id")
    if group is not None and str(group).strip():
        # An explicit group id is global.  Do not add model or tier to it.
        return str(group)
    return fallback if fallback is not None else _query_key(row)


def _group_label(row: Mapping[str, Any]) -> tuple[str, str, str, str, str, str, str]:
    return (
        _label(row.get("model")),
        _label(row.get("model_kind")),
        _label(row.get("task")),
        _label(row.get("split")),
        _label(row.get("tier")),
        _label(row.get("language")),
        _label(row.get("domain")),
    )


def _group_fields(values: tuple[str, ...]) -> dict[str, str]:
    return {
        "model": values[0],
        "model_kind": values[1],
        "task": values[2],
        "split": values[3],
        "tier": values[4],
        "language": values[5],
        "domain": values[6],
    }


def _grouped_samples(samples: Sequence[Mapping[str, Any]]) -> dict[tuple[str, ...], list[Mapping[str, Any]]]:
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in samples:
        groups[_group_label(row)].append(row)
    return groups


def _fact(name: str, value: Any, **fields: Any) -> dict[str, Any]:
    result = {"name": name, "value": value}
    result.update(fields)
    return result


def _observations_from_counts(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    valid = sum(row.get("valid") is True for row in samples)
    invalid = len(samples) - valid
    return [
        _fact("sample_count", len(samples)),
        _fact("valid_sample_count", valid),
        _fact("invalid_sample_count", invalid),
        _fact("valid_fraction", valid / len(samples) if samples else None),
    ]


def _bootstrap_interval(
    rows: Sequence[Mapping[str, Any]], *, seed: int, replicates: int
) -> dict[str, Any] | None:
    """Fixed-task mean with shared positive cluster weights.

    Each row is a matched query difference.  Tasks receive equal weight and
    query groups receive one multiplier shared by every row in that group.
    This keeps a repeated query family from being counted as independent
    observations while retaining the task-level macro convention.
    """
    usable = [row for row in rows if _finite_number(row.get("delta")) is not None]
    if not usable:
        return None
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in usable:
        by_task[_label(row.get("task"))].append(row)
    clusters = [row["cluster"] if row.get("cluster") is not None else _cluster_key(
        row, (_label(row.get("task")), _label(row.get("query_id")))
    ) for row in usable]
    point = fmean(fmean(row["delta"] for row in task_rows) for task_rows in by_task.values())
    interval = [None, None]
    if replicates > 0:
        draws = paired_draws([row["delta"] for row in usable], [_label(row.get("task")) for row in usable],
                             clusters, seed=seed, replicates=replicates)
        interval = np.quantile(draws, [0.025, 0.975], method="linear").tolist()
    return {
        "estimate": point,
        "interval_95": interval,
        "interval_low": interval[0],
        "interval_high": interval[1],
        "method": "paired_cluster_multiplier_bootstrap",
        "replicates": replicates,
        "seed": seed,
        "pairs": len(usable),
        "tasks": len(by_task),
        "groups": len(set(clusters)),
        "quantile_method": "linear",
        "multiple_comparisons_adjusted": False,
    }


def _empty_result(
    analysis_id: str,
    status: str,
    reason: str | None,
    *,
    tables: dict[str, list[dict[str, Any]]] | None = None,
    observations: list[dict[str, Any]] | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "analysis_id": analysis_id,
        "status": status,
        "reason": reason,
        "tables": tables or {},
        "observations": observations or [],
        "limitations": limitations or [],
    }


def _window_comparisons(samples, *, seed, replicates):
    """Single source for the leaderboard and fixed-cohort prefix comparisons."""
    executions, comparison, caps, curves = [], [], [], []
    by_model, groups = defaultdict(list), defaultdict(list)
    for (model, kind, task, split, tier, language, _), cell in sorted(_grouped_samples(samples).items()):
        qrels = {i: _qrels(row) for i, row in enumerate(cell)}
        ranked = {i: _ranked_ids(row) or [] for i, row in enumerate(cell) if row.get("valid")}
        threshold = f1_at_avg_k(ranked, qrels)["cutoff"]
        if model_category(kind) != "llm_agent":
            curves.extend({"model": model, "task": task, "language": language, "tier": tier,
                           "executions": len(cell), **point}
                          for point in compute_pr_curve(ranked, qrels))
        for i, sample in enumerate(cell):
            docs = ranked.get(i, [])
            gold = {d for d, gain in qrels[i].items() if gain > 0}
            values = {
                "sample_id": sample.get("sample_id"), "task": task, "model": model, "tier": tier,
                "split": split, "language": language, "model_kind": model_category(kind),
                "query_id": sample.get("query_id"),
                "group_id": sample.get("group_id"), "valid": bool(sample.get("valid")),
                "valid_k": len(docs) if sample.get("valid") else None, "gold_k": len(gold),
                "avg_k_cutoff": threshold, "f1_at_avg_k": f1_at_k(docs, qrels[i], threshold),
                **{metric: _metric_value(sample, metric) for metric in _METRICS},
            }
            for k in (1, 3, 5, 10):
                values[f"hits_at_{k}"] = len(gold.intersection(docs[:k]))
            executions.append(values)
            by_model[model].append(values)
            for m in ([model, "all_agents"] if model_category(kind) == "llm_agent" else [model]):
                for t in (task, "all"):
                    for level in (tier, "all"):
                        groups[m, t, level].append(values)
    for model, rows in sorted(by_model.items()):
        lengths = [row["valid_k"] for row in rows if row["valid"]]
        micro = _mean(lengths)
        comparison.append({
            "model": model, "model_kind": rows[0]["model_kind"],
            "executions": len(rows), "valid": len(lengths), "tasks": len({r["task"] for r in rows}),
            "tasks_with_valid": len({r["task"] for r in rows if r["valid"]}),
            "avg_gold_k": task_mean(rows, "gold_k"), "valid_mean_k": task_mean(rows, "valid_k"),
            "valid_micro_mean_k": micro, "micro_mean_k": micro,
            **{field: task_mean(rows, field) for field in (*_METRICS, "f1_at_avg_k")},
        })
    for (model, task, tier), rows in sorted(groups.items()):
        for k in (1, 3, 5, 10):
            metrics = []
            lost_hits = lost_all = better = worse = 0
            for row in rows:
                n, gold = min(k, row["valid_k"] or 0), row["gold_k"]
                hits, initial = row[f"hits_at_{k}"], row["hits_at_10"]
                f1 = 2 * hits / (n + gold) if hits else 0.0
                delta = f1 - (row["f1_at_10"] or 0.0)
                if abs(delta) < 1e-12:
                    delta = 0.0
                metrics.append({
                    "task": row["task"], "query_id": row["query_id"], "cluster": row["group_id"],
                    "f1": f1, "recall": hits / gold if gold else 0.0, "precision": hits / n if n else 0.0,
                    "delta": delta, "valid_k": n if row["valid"] else None,
                })
                lost_hits += initial - hits
                lost_all += initial > 0 and not hits
                better += delta > 0
                worse += delta < 0
            result = {
                "model": model, "task": task, "tier": tier, "k": k,
                "executions": len(rows), "valid": sum(r["valid"] for r in rows),
                "f1": task_mean(metrics, "f1"), "recall": task_mean(metrics, "recall"),
                "precision": task_mean(metrics, "precision"), "valid_mean_k": task_mean(metrics, "valid_k"),
                "delta_f1_vs_actual": task_mean(metrics, "delta"), "lost_hits": lost_hits,
                "lost_all_count": lost_all, "better_count": better, "worse_count": worse,
                "unchanged_count": len(rows) - better - worse,
            }
            if tier == "all" and (task == "all" or model == "all_agents"):
                interval = _bootstrap_interval(metrics, seed=seed, replicates=replicates)
                result.update({f"delta_{key}": interval[key] for key in (
                    "interval_low", "interval_high", "groups", "replicates", "seed", "method")})
            caps.append(result)
    return {"baseline_fair_comparison": comparison, "baseline_pr_curve": curves,
            "capped_prefix_metrics": caps, "execution_scores": executions}


def _analysis_window(
    analysis_id: str, samples: list[dict], *, seed: int, replicates: int
) -> dict[str, Any]:
    valid_rows = [row for row in samples if row.get("valid") is True]
    ranked_rows = [(row, _ranked_ids(row)) for row in valid_rows]
    ranked_rows = [(row, ranked) for row, ranked in ranked_rows if ranked is not None]
    tables: dict[str, list[dict[str, Any]]] = {
        "k_distribution": [],
        "invalids": [],
        "rank_hits": [],
        "prefix_metrics": [],
        "truncation_regret": [],
        "fixed_metrics": [],
    }

    tables.update(_window_comparisons(samples, seed=seed, replicates=replicates))
    cell_sizes = Counter((_label(row.get("model")), _label(row.get("task")), _label(row.get("tier")),
                          _label(row.get("split"))) for row in samples)
    invalid_groups: dict[tuple[str, str, str, str, str], int] = Counter()
    for row in samples:
        if row.get("valid") is not True:
            key = (
                _label(row.get("model")),
                _label(row.get("task")),
                _label(row.get("tier")),
                _failure_label(row.get("failure")),
                _label(row.get("split")),
            )
            invalid_groups[key] += 1
    for key, count in sorted(invalid_groups.items(), key=lambda item: repr(item[0])):
        model, task, tier, failure, split = key
        tables["invalids"].append(
            {
                "model": model,
                "task": task,
                "tier": tier,
                "split": split,
                "failure": failure,
                "count": count,
                "denominator_all": cell_sizes[model, task, tier, split],
            }
        )

    # K rows are valid-output rows only.  A reported K larger than the list is
    # capped; no position outside the observed output is manufactured.
    k_groups: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for row, ranked in ranked_rows:
        actual = _actual_k(row, ranked)
        if actual is not None:
            k_groups[
                (
                    _label(row.get("model")),
                    _label(row.get("task")),
                    _label(row.get("tier")),
                    _label(row.get("split")),
                )
            ].append(actual)
    for key, values in sorted(k_groups.items(), key=lambda item: repr(item[0])):
        model, task, tier, split = key
        counts = Counter(values)
        denominator = len(values)
        all_count = cell_sizes[model, task, tier, split]
        for cutoff, count in sorted(counts.items()):
            tables["k_distribution"].append(
                {
                    "model": model,
                    "task": task,
                    "tier": tier,
                    "split": split,
                    "k": cutoff,
                    "count": count,
                    "denominator_valid": denominator,
                    "denominator_all": all_count,
                    "proportion_valid": count / denominator if denominator else None,
                }
            )

    hit_groups: dict[tuple[str, str, str, str, int], list[int]] = defaultdict(list)
    prefix_groups: dict[tuple[str, str, str, str, int, str], list[float]] = defaultdict(list)
    prefix_missing: Counter[tuple[str, str, str, str, int, str]] = Counter()
    for row, ranked in ranked_rows:
        actual = _actual_k(row, ranked)
        if actual is None:
            continue
        relevant = _relevant_ids(row)
        base = (
            _label(row.get("model")),
            _label(row.get("task")),
            _label(row.get("tier")),
            _label(row.get("split")),
        )
        for rank, doc_id in enumerate(ranked[:actual], start=1):
            hit_groups[base + (rank,)].append(int(doc_id in relevant))
        candidate_cutoffs = sorted(
            set(_DEFAULT_CUTOFFS).union({actual, len(ranked)})
        )
        for cutoff in candidate_cutoffs:
            if cutoff <= 0:
                continue
            for metric_name, metric in (
                ("precision", "precision_at_" + str(cutoff)),
                ("recall", "recall_at_" + str(cutoff)),
                ("f1", "f1_at_" + str(cutoff)),
                ("ndcg", "ndcg_at_" + str(cutoff)),
            ):
                key = base + (cutoff, metric_name)
                if cutoff > len(ranked):
                    prefix_missing[key] += 1
                    continue
                value = _raw_prefix_metric(row, metric, cutoff)
                if value is not None:
                    prefix_groups[key].append(value)

        # Select only among already returned prefixes. A shorter prefix may win.
        prefix_scores = []
        for cutoff in range(1, len(ranked) + 1):
            value = _raw_prefix_metric(row, "f1_at_" + str(cutoff), cutoff)
            if value is not None:
                prefix_scores.append((cutoff, value))
        actual_f1 = (
            _raw_prefix_metric(row, "f1_at_" + str(actual), actual)
            if actual > 0
            else (0.0 if _relevant_ids(row) else None)
        )
        if prefix_scores:
            best_k, best_value = max(prefix_scores, key=lambda item: (item[1], -item[0]))
            regret = None if actual_f1 is None else max(0.0, best_value - actual_f1)
            tables["truncation_regret"].append(
                {
                    "sample_id": row.get("sample_id"),
                    "model": base[0],
                    "task": base[1],
                    "tier": base[2],
                    "split": base[3],
                    "actual_k": actual,
                    "observed_k": len(ranked),
                    "best_observed_k": best_k,
                    "actual_f1": actual_f1,
                    "best_observed_f1": best_value,
                    "regret": regret,
                }
            )
            tables["fixed_metrics"].append(
                {
                    "sample_id": row.get("sample_id"),
                    "model": base[0],
                    "task": base[1],
                    "tier": base[2],
                    "split": base[3],
                    "metric": "best_observed_prefix_f1",
                    "value": best_value,
                    "best_observed_k": best_k,
                }
            )
        for metric in ("r_precision", "oracle_k_f1"):
            value = _metric_value(row, metric)
            if value is not None:
                tables["fixed_metrics"].append(
                    {
                        "sample_id": row.get("sample_id"),
                        "model": base[0],
                        "task": base[1],
                        "tier": base[2],
                        "split": base[3],
                        "metric": metric,
                        "value": value,
                    }
                )

    for key, values in sorted(hit_groups.items(), key=lambda item: repr(item[0])):
        model, task, tier, split, rank = key
        tables["rank_hits"].append(
            {
                "model": model,
                "task": task,
                "tier": tier,
                "split": split,
                "rank": rank,
                "hits": sum(values),
                "observed": len(values),
                "hit_rate": _mean([float(value) for value in values]),
            }
        )
    for key in sorted(set(prefix_groups) | set(prefix_missing), key=repr):
        model, task, tier, split, cutoff, metric = key
        values = prefix_groups.get(key, [])
        tables["prefix_metrics"].append(
            {
                "model": model,
                "task": task,
                "tier": tier,
                "split": split,
                "k": cutoff,
                "metric": metric,
                "mean": _mean(values),
                "observed": len(values),
                "missing": prefix_missing.get(key, 0),
                "denominator_valid": len(values) + prefix_missing.get(key, 0),
            }
        )

    observations = _observations_from_counts(samples)
    observations.extend(
        [
            _fact("valid_ranked_output_count", len(ranked_rows)),
            _fact("invalid_failure_category_count", len(invalid_groups)),
            _fact(
                "mean_actual_k",
                _mean(
                    [
                        float(_actual_k(row, ranked))
                        for row, ranked in ranked_rows
                        if _actual_k(row, ranked) is not None
                    ]
                ),
            ),
            _fact(
                "mean_truncation_regret",
                _mean(
                    [
                        float(row["regret"])
                        for row in tables["truncation_regret"]
                        if row.get("regret") is not None
                    ]
                ),
            ),
        ]
    )
    limitations = [
        "返回篇数分布和逐名次命中只用有效清单。无效输出在全样本截断表和主榜计零。",
        "已有前缀按实际达到该长度的清单计分。固定批次截断保留不足 K 篇的原清单。",
        "Oracle-K F1 与 R-Precision 在短清单上可以不同。按 gold 选择最佳已有前缀只供离线诊断。",
    ]
    return _empty_result(analysis_id, "complete", None, tables=tables, observations=observations, limitations=limitations)


def _behavior_map(behaviors: Sequence[Mapping[str, Any]] | None) -> dict[Any, Mapping[str, Any]]:
    result: dict[Any, Mapping[str, Any]] = {}
    if behaviors is None:
        return result
    for behavior in behaviors:
        sample_id = behavior.get("sample_id")
        if sample_id not in result:
            result[sample_id] = behavior
    return result


def _behavior_available(behavior: Mapping[str, Any] | None) -> bool:
    if behavior is None:
        return False
    value = behavior.get("availability", True)
    if value is False or value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in {
        "missing",
        "unavailable",
        "failed",
        "error",
        "not_available",
        "not_applicable",
        "malformed",
    }:
        return False
    return True


def _calls(behavior: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not _behavior_available(behavior):
        return []
    raw = behavior.get("calls") if behavior is not None else None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    return [call for call in raw if isinstance(call, Mapping)]


def _operation_tags(call: Mapping[str, Any]) -> list[str]:
    values = call.get("operation_tags", call.get("operation"))
    return [_label(value) for value in _as_list(values)] or ["unknown"]


def tool_family(value: str | None) -> str:
    """Match the sealed parser's read and shell aliases while retaining other tool names."""
    tool = _label(value)
    if tool.lower() in {"read", "file_read", "document_read", "inspect"}:
        return "read"
    if tool.lower() in {"bash", "shell", "sh", "command"}:
        return "bash"
    return tool


def _call_status(call: Mapping[str, Any]) -> str:
    return _lower_label(call.get("result_status"), "unknown")


def _is_call_error(call: Mapping[str, Any]) -> bool:
    return _call_status(call) in {"error", "failed", "failure", "timeout", "invalid", "exception",
                                  "terminated", "nonzero_exit"}


def _analysis_operations(
    analysis_id: str,
    samples: list[dict],
    behaviors: list[dict] | None,
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    if behaviors is None:
        return _empty_result(analysis_id, "not_applicable", "没有可用的行为记录。")
    behavior_by_id = _behavior_map(behaviors)
    tables = {name: [] for name in (
        "availability", "tool_micro", "operation_micro", "query_macro", "tool_by_model",
        "operation_by_model", "query_by_model",
    )}
    totals = Counter(row["model"] for row in samples)
    records = defaultdict(list)
    states = defaultdict(Counter)
    outputs = defaultdict(list)
    names = {"tool": set(), "operation": set()}
    available = []
    repeats = failures = 0
    # Count overlapping operations once per call. Reuse each query's counts
    # for the pooled, per-answer and model-by-task denominators.
    for sample in samples:
        behavior = behavior_by_id.get(sample["sample_id"])
        if not _behavior_available(behavior):
            continue
        model, task = sample["model"], sample["task"]
        calls = _calls(behavior)
        counts = Counter()
        for call in calls:
            tool = tool_family(call.get("tool"))
            if (chars := _nonnegative_number(call.get("output_chars"))) is not None:
                outputs[tool].append(chars)
            state = "unknown"
            if _is_call_error(call):
                state = "error"
                failures += 1
            elif _call_status(call) in {"success", "ok", "no_match"}:
                state = "success"
            repeats += bool(call.get("repeated"))
            for dimension, labels in (("tool", (tool,)), ("operation", set(_operation_tags(call)))):
                for name in labels:
                    names[dimension].add(name)
                    counts[dimension, name] += 1
                    states[model, dimension, name][state] += 1
        record = (model, task, len(calls), counts)
        records[model].append(record)
        available.append(record)

    missing = len(samples) - len(available)
    tables["availability"] = [
        {"status": status, "count": count, "denominator_samples": len(samples)}
        for status, count in (("available", len(available)), ("missing", missing)) if count
    ]
    for model, rows in [(None, available), *sorted(records.items())]:
        total_calls = sum(size for _, _, size, _ in rows)
        if not total_calls:
            continue
        zero_count = sum(not size for _, _, size, _ in rows)
        for dimension, labels in names.items():
            for name in sorted(labels):
                present = count = 0
                fractions = []
                cells = defaultdict(Counter)
                for identity, task, size, counts in rows:
                    if not size:
                        continue
                    observed = counts[dimension, name]
                    present += bool(observed)
                    count += observed
                    fractions.append(observed / size)
                    cells[identity, task]["matches"] += observed
                    cells[identity, task]["calls"] += size
                equal = fmean(cell["matches"] / cell["calls"] for cell in cells.values())
                summary = {
                    dimension: name, "available_query_count": len(rows),
                    "missing_query_count": missing if model is None else totals[model] - len(rows),
                    "zero_call_query_count": zero_count, "mean_calls_per_available_query": count / len(rows),
                    "presence_rate": present / len(rows), "mean_call_share_on_nonempty_queries": _mean(fractions),
                    "call_share_denominator_queries": len(fractions), "task_equal_fraction": equal,
                }
                outcomes = Counter()
                for identity in records if model is None else (model,):
                    outcomes.update(states[identity, dimension, name])
                micro = {
                    dimension: name, "call_count": count, "available_sample_count": len(rows),
                    "call_share": count / total_calls, "success_count": outcomes["success"],
                    "error_count": outcomes["error"], "unknown_status_count": outcomes["unknown"],
                }
                if model is None:
                    tables["query_macro"].append({
                        **summary, "query_count": len(rows), "observed_query_count": present,
                        "micro_call_count": count, "model_task_count": len(cells),
                    })
                    micro.update(sample_count=present, calls_per_available_sample=count / len(rows),
                                 success_rate_on_calls=outcomes["success"] / count)
                    if dimension == "tool":
                        micro.update(mean_output_chars_observed=_mean(outputs[name]),
                                     output_chars_observed=len(outputs[name]))
                    tables[f"{dimension}_micro"].append(micro)
                else:
                    tables["query_by_model"].append({**summary, "model": model})
                    tables[f"{dimension}_by_model"].append({
                        **micro, "model": model, "denominator_calls": total_calls,
                        "task_equal_fraction": equal, "observed_tasks": len(cells),
                    })
    observations = _observations_from_counts(samples)
    observations.extend([
        _fact("behavior_available_sample_count", len(available)),
        _fact("behavior_missing_sample_count", missing),
        _fact("behavior_zero_call_sample_count", sum(not size for _, _, size, _ in available)),
        _fact("behavior_call_count", sum(size for _, _, size, _ in available)),
        _fact("behavior_repeated_call_count", repeats),
        _fact("behavior_error_call_count", failures),
    ])
    limitations = [
        "微平均按观测调用计。回答均值保留零调用次数，工具占比只对有调用的回答计算。",
        "没有行为记录的样本单列，不进入操作占比。",
        "一次调用可能有多项操作标签，合计可超过 100%。工具错误与最终回答有效性分列。",
    ]
    return _empty_result(analysis_id, "complete", None, tables=tables, observations=observations, limitations=limitations)


_ACCEPTED_REVIEW_STATUSES = {
    "accepted",
    "approved",
    "gold",
    "labeled",
    "labelled",
    "reviewed",
    "valid",
}


def _annotation_accepted(row: Mapping[str, Any]) -> bool:
    status = row.get("review_status")
    if status is True:
        return True
    return _lower_label(status) in _ACCEPTED_REVIEW_STATUSES


def _analysis_strategy(
    analysis_id: str,
    samples: list[dict],
    annotations: list[dict] | None,
    behaviors: list[dict] | None,
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    if annotations is None:
        return _empty_result(analysis_id, "not_applicable", "没有提供标注记录。")
    accepted = [row for row in annotations if _annotation_accepted(row)]
    if not accepted:
        return _empty_result(analysis_id, "not_applicable", "没有通过复核流程的标注。")
    sample_by_id = {row.get("sample_id"): row for row in samples}
    labels_by_id: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for annotation in accepted:
        labels_by_id[annotation.get("sample_id")].append(annotation)
    intents = Counter()
    labels_by_sample: Counter[Any] = Counter()
    for annotation in accepted:
        intent = _label(annotation.get("primary_intent"))
        intents[intent] += 1
        labels_by_sample[annotation.get("sample_id")] += 1
    tables: dict[str, list[dict[str, Any]]] = {
        "intent": [],
        "intent_by_model": [],
        "intent_by_tool_model": [],
        "transitions": [],
        "transitions_by_model": [],
        "strategy": [],
        "coverage": [],
        "labeled_subset": [],
    }
    # A rejected or absent label breaks adjacency. Count transitions in actual
    # call order, using input order only for legacy rows without a trace.
    trace_by_id = _behavior_map(behaviors)
    transitions = Counter()
    transition_by_model = Counter()
    for sample_id, rows in labels_by_id.items():
        model = _label(sample_by_id.get(sample_id, {}).get("model"))
        calls = _calls(trace_by_id.get(sample_id))
        labels = {row["call_id"]: row["primary_intent"] for row in rows}
        ordered = ([labels.get(call.get("call_id")) for call in calls] if calls
                   else [row["primary_intent"] for row in rows])
        for left, right in zip(ordered, ordered[1:]):
            if left is not None and right is not None:
                transitions[left, right] += 1
                transition_by_model[model, left, right] += 1
    total_transitions = sum(transitions.values())
    outgoing = Counter()
    for (left, _), count in transitions.items():
        outgoing[left] += count
    for (left, right), count in sorted(transitions.items()):
        tables["transitions"].append({
            "from_intent": left, "to_intent": right, "count": count,
            "accepted_transition_count": total_transitions, "outgoing_count": outgoing[left],
            "conditional_probability": count / outgoing[left], "frequency": count / total_transitions,
        })
    totals, model_outgoing = Counter(), Counter()
    for (model, left, _), count in transition_by_model.items():
        totals[model] += count
        model_outgoing[model, left] += count
    for (model, left, right), count in sorted(transition_by_model.items()):
        tables["transitions_by_model"].append({
            "model": model, "from_intent": left, "to_intent": right, "count": count,
            "accepted_transition_count_model": totals[model], "outgoing_count": model_outgoing[model, left],
            "conditional_probability": count / model_outgoing[model, left], "frequency": count / totals[model],
        })

    # Strategy tags are repeated on every flattened call annotation.  Count a
    # tag once per accepted sample so prevalence is not proportional to the
    # number of calls in a trace.
    strategy_by_sample: dict[Any, set[str]] = defaultdict(set)
    for annotation in accepted:
        strategy_by_sample[annotation.get("sample_id")].update(
            _label(tag) for tag in _as_list(annotation.get("strategy_tags"))
        )
    for sample in samples:
        status = sample.get("strategy_review_status")
        if _lower_label(status) in _ACCEPTED_REVIEW_STATUSES or status is True:
            strategy_by_sample[sample.get("sample_id")].update(
                _label(tag) for tag in _as_list(sample.get("strategy_tags"))
            )
    strategy_counts = Counter(tag for tags in strategy_by_sample.values() for tag in tags)
    annotated_trajectory_count = len(strategy_by_sample)
    strategy_models: dict[str, set[Any]] = defaultdict(set)
    for sample_id in strategy_by_sample:
        strategy_models[_label(sample_by_id.get(sample_id, {}).get("model"))].add(sample_id)
    for tag, count in sorted(strategy_counts.items()):
        tables["strategy"].append(
            {
                "strategy_tag": tag,
                "count": count,
                "annotated_trajectory_count": annotated_trajectory_count,
                "trajectory_prevalence": count / annotated_trajectory_count if annotated_trajectory_count else None,
                "frequency": count / annotated_trajectory_count if annotated_trajectory_count else None,
            }
        )
    for model, sample_ids in sorted(strategy_models.items()):
        for tag in sorted({tag for sample_id in sample_ids for tag in strategy_by_sample[sample_id]}):
            count = sum(tag in strategy_by_sample[sample_id] for sample_id in sample_ids)
            tables["strategy"].append(
                {
                    "model": model,
                    "strategy_tag": tag,
                    "count": count,
                    "annotated_trajectory_count": len(sample_ids),
                    "trajectory_prevalence": count / len(sample_ids) if sample_ids else None,
                    "frequency": count / len(sample_ids) if sample_ids else None,
                }
            )

    labeled_sample_ids = {row.get("sample_id") for row in accepted}
    for sample in samples:
        sample_id = sample.get("sample_id")
        tables["labeled_subset"].append(
            {
                "sample_id": sample_id,
                "labeled": sample_id in labeled_sample_ids,
                "accepted_annotation_count": labels_by_sample.get(sample_id, 0),
            }
        )
    tables["coverage"].append(
        {
            "sample_count": len(samples),
            "labeled_sample_count": len(labeled_sample_ids & set(sample_by_id)),
            "accepted_annotation_count": len(accepted),
            "annotation_row_count": len(annotations),
            "sample_coverage": len(labeled_sample_ids & set(sample_by_id)) / len(samples) if samples else None,
            "accepted_annotation_coverage": len(accepted) / len(annotations) if annotations else None,
            "labeled_subset_only": True,
        }
    )
    observations = _observations_from_counts(samples)
    observations.extend(
        [
            _fact("accepted_annotation_count", len(accepted)),
            _fact("labeled_sample_count", len(labeled_sample_ids & set(sample_by_id))),
            _fact("primary_intent_category_count", len(intents)),
            _fact("transition_count", total_transitions),
            _fact("strategy_tag_category_count", len(strategy_counts)),
            _fact("annotated_trajectory_count", annotated_trajectory_count),
        ]
    )
    from dci_bench.analysis.semantics import extend_intent_tables

    extend_intent_tables(tables, samples, behaviors or [], accepted, seed=seed, replicates=replicates)
    limitations = [
        "语义频次只使用已通过复核流程的标注。原始信度取自裁定、勘误前的独立判断。",
        "保留 unknown 和 mixed。三级策略仅供探索，不参与结论排名。",
        "抽样题与全量成绩存在偏移。额外定向复核不能估计随机样本一致率。",
    ]
    return _empty_result(analysis_id, "complete", None, tables=tables, observations=observations, limitations=limitations)


def _first_gold_call(calls, gold) -> int | None:
    for step, call in enumerate(calls, 1):
        for field in ("observed_doc_ids", "read_doc_ids", "bash_full_text_doc_ids", "bash_snippet_doc_ids"):
            if not gold.isdisjoint(call.get(field) or ()):
                return step
    return None


def _evidence_row(sample: Mapping[str, Any], behavior: Mapping[str, Any] | None) -> dict[str, Any]:
    calls = _calls(behavior)
    selected = set(_ranked_ids(sample) or []) if sample.get("valid") is True else None
    gold = _relevant_ids(sample)
    base = {"sample_id": sample.get("sample_id"), "model": _label(sample.get("model")),
            "task": _label(sample.get("task")), "tier": _label(sample.get("tier")),
            "selected_count": len(selected) if selected is not None else None, "gold_count": len(gold),
            "unit": "unique_documents"}
    if not _behavior_available(behavior):
        return {**base, "availability": "missing", "exposure_lower_bound": None, "read_lower_bound": None,
                "selection_lower_bound": None, "trace_observed": None, "evidence_pointer_count": None,
                **{field: None for field in _EXPOSURE_FIELDS}}
    read_docs, observed_docs, full, snippets = set(), set(), set(), set()
    bash_steps = []
    for step, call in enumerate(calls, 1):
        read_docs.update(call.get("read_doc_ids") or ())
        observed_docs.update(call.get("observed_doc_ids") or ())
        body = call.get("bash_full_text_doc_ids") or []
        parts = call.get("bash_snippet_doc_ids") or []
        full.update(body)
        snippets.update(parts)
        if body or parts:
            bash_steps.append({"step": step, "call_id": call.get("call_id"),
                               "bash_full_text_doc_ids": body, "bash_snippet_doc_ids": parts})
    candidates = _candidate_ids(sample)
    if candidates is not None:
        for ids in (read_docs, observed_docs, full, snippets):
            ids.intersection_update(candidates)
    snippets -= full
    observed_docs |= read_docs
    any_exposure = observed_docs | full | snippets
    missing = selected - any_exposure if selected is not None else None
    truncated = any(call.get("output_truncated") for call in calls)
    return {
        **base, "availability": "available", "trace_availability": behavior.get("availability"),
        "exposure_lower_bound": len(observed_docs), "read_lower_bound": len(read_docs),
        "selection_lower_bound": len(selected & observed_docs) if selected is not None else None,
        "selected_read_count": len(selected & read_docs) if selected is not None else None,
        "selected_without_observed_exposure_count": len(selected - observed_docs) if selected is not None else None,
        "gold_exposed_count": len(gold & observed_docs), "gold_read_count": len(gold & read_docs),
        "gold_selected_count": len(gold & selected) if selected is not None else None,
        "exposed_gold_not_selected_count": len((gold & observed_docs) - selected) if selected is not None else None,
        "gold_exposure_recall": len(gold & observed_docs) / len(gold) if gold else None,
        "selected_read_fraction": len(selected & read_docs) / len(selected) if selected else None,
        "first_gold_exposure_call": _first_gold_call(calls, gold), "output_truncated": truncated,
        "trace_observed": bool(sample.get("trace_path") or sample.get("trace_sha256")),
        "evidence_pointer_count": sum(bool(call.get("evidence_pointer")) for call in calls),
        "bash_full_text_doc_ids": sorted(full), "bash_snippet_doc_ids": sorted(snippets),
        "bash_exposure_steps": bash_steps, "bash_full_text_doc_count": len(full),
        "bash_snippet_doc_count": len(snippets), "id_only_exposure_count": len(observed_docs - read_docs - full - snippets),
        "gold_bash_full_text_without_read_count": len((gold & full) - read_docs),
        "gold_any_body_evidence_count": len(gold & (read_docs | full)),
        "gold_snippet_only_count": len((gold & snippets) - read_docs),
        "selected_without_any_exposure_count": len(missing) if missing is not None else None,
        "selected_without_any_exposure_ids": sorted(missing) if missing is not None else None,
        "selected_without_body_count": len(selected - read_docs - full) if selected is not None else None,
    }


_EXPOSURE_FIELDS = (
    "bash_full_text_doc_count", "bash_snippet_doc_count", "gold_bash_full_text_without_read_count",
    "gold_any_body_evidence_count", "selected_without_any_exposure_count", "id_only_exposure_count",
    "gold_snippet_only_count", "selected_without_body_count",
)


def _analysis_evidence(
    analysis_id: str,
    samples: list[dict],
    behaviors: list[dict] | None,
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    if behaviors is None:
        return _empty_result(analysis_id, "not_applicable", "没有可用的行为记录。")
    behavior_by_id = _behavior_map(behaviors)
    sample_rows = [_evidence_row(sample, behavior_by_id.get(sample.get("sample_id"))) for sample in samples]
    tables: dict[str, list[dict[str, Any]]] = {"sample_evidence": sample_rows, "evidence_profile": []}
    by_group: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        by_group[(row["model"], row["task"], row["tier"], row.get("availability", "unknown"))].append(row)
    for (model, task, tier, availability), rows in sorted(by_group.items(), key=lambda item: repr(item[0])):
        available_rows = [row for row in rows if row["availability"] == "available"]
        tables["evidence_profile"].append(
            {
                "model": model,
                "task": task,
                "tier": tier,
                "availability": availability,
                "sample_count": len(rows),
                "available_sample_count": len(available_rows),
                "exposure_lower_bound_sum": _sum([float(row["exposure_lower_bound"]) for row in available_rows]),
                "read_lower_bound_sum": _sum([float(row["read_lower_bound"]) for row in available_rows]),
                "selection_lower_bound_sum": _sum([float(row["selection_lower_bound"]) for row in available_rows if row["selection_lower_bound"] is not None]),
                "mean_exposure_lower_bound": _mean([float(row["exposure_lower_bound"]) for row in available_rows]),
                "mean_read_lower_bound": _mean([float(row["read_lower_bound"]) for row in available_rows]),
                "mean_selection_lower_bound": _mean([float(row["selection_lower_bound"]) for row in available_rows if row["selection_lower_bound"] is not None]),
                **{f"mean_{field}": _mean([float(row[field]) for row in available_rows if row.get(field) is not None])
                   for field in ("gold_exposure_recall", "selected_read_fraction", "gold_exposed_count",
                                 "gold_selected_count", "exposed_gold_not_selected_count",
                                 "selected_without_observed_exposure_count", "first_gold_exposure_call")},
                **{field: _sum([row[field] for row in available_rows if row.get(field) is not None])
                   for field in _EXPOSURE_FIELDS},
                **{f"mean_{field}": _mean([row[field] for row in available_rows if row.get(field) is not None])
                   for field in _EXPOSURE_FIELDS},
                "trace_observed_count": sum(row.get("trace_observed") is True for row in available_rows),
            }
        )
    by_model = defaultdict(list)
    for row in sample_rows:
        if row["availability"] == "available":
            by_model[row["model"]].append(row)
    tables["selected_without_observed_exposure"] = []
    for model, rows in sorted(by_model.items()):
        valid = [row for row in rows if row["selected_count"] is not None]
        unseen = [row for row in valid if row["selected_without_any_exposure_count"]]
        tables["selected_without_observed_exposure"].append({
            "model": model, "available": len(rows), "valid": len(valid),
            "selected": sum(r["selected_count"] for r in valid),
            "original_missing": sum(r["selected_without_observed_exposure_count"] for r in valid),
            "unseen_outputs": len(unseen), "unseen_with_truncation": sum(r["output_truncated"] for r in unseen),
            "unseen_with_partial_trace": sum(r["trace_availability"] == "partial" for r in unseen),
            **{field: sum(r[field] for r in valid) for field in _EXPOSURE_FIELDS},
        })
    observations = _observations_from_counts(samples)
    observations.extend(
        [
            _fact("behavior_available_sample_count", sum(row["availability"] == "available" for row in sample_rows)),
            _fact("behavior_missing_sample_count", sum(row["availability"] == "missing" for row in sample_rows)),
            _fact("observable_exposure_lower_bound", _sum([float(row["exposure_lower_bound"]) for row in sample_rows if row["exposure_lower_bound"] is not None])),
            _fact("observable_read_lower_bound", _sum([float(row["read_lower_bound"]) for row in sample_rows if row["read_lower_bound"] is not None])),
            _fact("observable_selection_lower_bound", _sum([float(row["selection_lower_bound"]) for row in sample_rows if row["selection_lower_bound"] is not None])),
        ]
    )
    limitations = [
        "按输出中可见的文档编号及读取凭据去重。仅参数中出现的路径不能证明正文可见。",
        "选择下界仅计已见且已提交的文档，分母为提交篇数。正文覆盖合并结构化凭据和 Bash 全文，片段另列。",
        "截断、缺少编号等情况会低估正文暴露。未见凭据无法排除曾经检查。",
        "缺少轨迹按未知处理。可见性不能直接证明相关性或最终使用。",
    ]
    return _empty_result(analysis_id, "complete", None, tables=tables, observations=observations, limitations=limitations)


def _profile_rows(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for sample in samples:
        model = _label(sample.get("model"))
        for dimension in ("task", "language", "tier"):
            groups[dimension, model, _label(sample.get(dimension))].append(sample)
        size = _nonnegative_number(sample.get("gold_mean_bytes"))
        if size is None:
            band = "unknown"
        elif size < 1024:
            band = "<1024"
        elif size < 4096:
            band = "1024-4095"
        elif size < 16384:
            band = "4096-16383"
        else:
            band = ">=16384"
        groups["gold_mean_bytes_band", model, band].append(sample)
    tables = []
    for (dimension, model, level), rows in sorted(groups.items()):
        valid = [row for row in rows if row.get("valid") is True]
        output = {
            "dimension": dimension, "model": model, "level": level, "sample_count": len(rows),
            "valid_count": len(valid), "invalid_count": len(rows) - len(valid),
            "valid_fraction": len(valid) / len(rows), "legacy_mean_alias": "valid_mean",
        }
        for scope, subset in (("all", rows), ("valid", valid)):
            for metric in _METRICS:
                values = [value for row in subset if (value := _metric_value(row, metric)) is not None]
                output[f"{scope}_mean_{metric}"] = _mean(values)
                output[f"{scope}_observed_{metric}"] = len(values)
            counts = [row["gold_k"] if row.get("gold_k") is not None else len(_relevant_ids(row))
                      for row in subset if row.get("gold_k") is not None or _qrels(row)]
            output[f"{scope}_mean_gold_k"] = _mean(counts)
            output[f"{scope}_observed_gold_k"] = len(counts)
        for metric in _METRICS:
            output[f"mean_{metric}"] = output[f"valid_mean_{metric}"]
            output[f"observed_{metric}"] = output[f"valid_observed_{metric}"]
        if dimension == "gold_mean_bytes_band":
            output["bytes_unit"] = "bytes"
            for key in ("gold_mean_bytes", "pool_mean_bytes"):
                values = [value for row in rows if (value := _nonnegative_number(row.get(key))) is not None]
                output[key + "_mean"] = _mean(values)
                output[key + "_observed"] = len(values)
        tables.append(output)
    return tables


def _tier_pairs(samples: Sequence[Mapping[str, Any]]) -> tuple[list[tuple[Mapping, Mapping]], dict[str, int]]:
    matrix: dict[tuple[str, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in samples:
        if _label(row.get("tier")) not in {"lite", "full"}:
            continue
        key = (
            _label(row.get("model")),
            _label(row.get("model_kind")),
            _label(row.get("task")),
            _label(row.get("split")),
            _label(row.get("query_id")),
        )
        tier = _label(row.get("tier"))
        if tier not in matrix[key]:
            matrix[key][tier] = row
    pairs = []
    diagnostics = Counter()
    for key, tiers in matrix.items():
        lite, full = tiers.get("lite"), tiers.get("full")
        if lite is None or full is None:
            diagnostics["missing_tier"] += 1
            continue
        diagnostics["tier_pairs"] += 1
        if lite.get("group_id") and full.get("group_id") and lite.get("group_id") != full.get("group_id"):
            diagnostics["group_mismatch"] += 1
            continue
        if not _tier_data_matches(lite, full):
            diagnostics["data_mismatch"] += 1
            continue
        diagnostics["matched_data"] += 1
        pairs.append((lite, full))
    return pairs, dict(diagnostics)


def _analysis_heterogeneity(
    analysis_id: str,
    samples: list[dict],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    from dci_bench.analysis.strata import heterogeneity_tables

    pairs, diagnostics = _tier_pairs(samples)
    tables = {
        "profiles": _profile_rows(samples),
        **heterogeneity_tables(samples, seed=seed, replicates=replicates, pairs=pairs),
        "paired_lite_full": [], "pairing": [diagnostics],
    }
    differences = defaultdict(list)
    for lite, full in pairs:
        for metric in _METRICS:
            left, right = _metric_value(lite, metric), _metric_value(full, metric)
            if left is None or right is None:
                key = "missing_" + metric
                diagnostics[key] = diagnostics.get(key, 0) + 1
                continue
            differences[lite["model"], metric].append({
                "task": lite["task"], "query_id": lite["query_id"],
                "group_id": full.get("group_id") or lite.get("group_id"), "delta": right - left,
            })
    for (model, metric), rows in sorted(differences.items()):
        interval = _bootstrap_interval(rows, seed=seed, replicates=replicates)
        tables["paired_lite_full"].append({
            "model": model, "metric": metric, "direction": "full_minus_lite", **interval,
        })
    if not tables["paired_lite_full"]:
        status = "not_applicable"
        reason = "没有符合数据条件的 Lite/Full 配对。"
    else:
        status = "complete"
        reason = None
    observations = _observations_from_counts(samples)
    observations.extend(
        [
            _fact("matched_lite_full_metric_pairs", sum(map(len, differences.values()))),
            _fact("matched_lite_full_query_pairs", diagnostics.get("matched_data", 0)),
            _fact("profile_dimension_count", len({row["dimension"] for row in tables["profiles"]})),
        ]
    )
    limitations = [
        "Lite 与 Full 只比较题目、计分标注一致且候选池嵌套的样本，变化方向为 Full 减 Lite。",
        "仅冻结题组确认的同源译题进入翻译对照。不同语料的语言分层无法推断因果。",
    ]
    return _empty_result(analysis_id, status, reason, tables=tables, observations=observations, limitations=limitations)


def _analysis_efficiency(
    analysis_id: str,
    samples: list[dict],
    behaviors: list[dict] | None,
    annotations: list[dict] | None,
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    from dci_bench.analysis.semantics import deterministic_behaviors

    behavior_by_id = _behavior_map(behaviors)
    grouped = _grouped_samples(samples)
    tables: dict[str, list[dict[str, Any]]] = {
        "tokens": [],
        "wall": [],
        "repeats_errors": [],
        "sample_efficiency": [],
    }
    for group, rows in sorted(grouped.items(), key=lambda item: repr(item[0])):
        fields = _group_fields(group)
        usage_by_name: dict[str, list[float]] = defaultdict(list)
        usage_available = 0
        trajectory: list[float] = []
        walls: list[float] = []
        repeated = error_calls = 0
        repair_values: list[float] = []
        cell_efficiency = []
        behavior_available = 0
        failures = Counter()
        for row in rows:
            usage = row.get("usage")
            if isinstance(usage, Mapping) and usage.get("available") is True:
                usage_available += 1
                for name in ("input_tokens", "output_tokens"):
                    value = _nonnegative_number(usage.get(name))
                    if value is not None:
                        usage_by_name[name].append(value)
                total_value = _nonnegative_number(usage.get("total_tokens"))
                if total_value is not None:
                    usage_by_name["total_tokens"].append(total_value)
            token_value = _nonnegative_number(row.get("trajectory_tokens"))
            if token_value is not None:
                trajectory.append(token_value)
            wall_value = _nonnegative_number(row.get("wall_seconds"))
            if wall_value is not None:
                walls.append(wall_value)
            if row.get("valid") is not True:
                failures[_failure_label(row.get("failure"))] += 1
            execution = row.get("execution")
            repair_value = None
            if isinstance(execution, Mapping):
                repair_value = _nonnegative_number(execution.get("repair_attempts"))
                if repair_value is not None:
                    repair_values.append(repair_value)
            behavior = behavior_by_id.get(row.get("sample_id"))
            available = _behavior_available(behavior)
            calls = _calls(behavior)
            repeats = errors = None
            if available:
                behavior_available += 1
                repeats = sum(bool(call.get("repeated")) for call in calls)
                errors = sum(_is_call_error(call) for call in calls)
                repeated += repeats
                error_calls += errors
            usage_map = (
                usage
                if isinstance(usage, Mapping) and usage.get("available") is True
                else {}
            )
            sample_efficiency = {
                "sample_id": row.get("sample_id"), "query_id": row.get("query_id"),
                "model_kind": model_category(_label(row.get("model_kind"))),
                "valid_k": row.get("returned_k") if row.get("valid") else None,
                "read_share": sum(tool_family(c.get("tool")) == "read" for c in calls) / len(calls) if calls else None,
                "first_gold_exposure_call": _first_gold_call(calls, _relevant_ids(row)),
                **cache_metrics(usage_map),
                "model": _label(row.get("model")),
                "task": _label(row.get("task")),
                "tier": _label(row.get("tier")),
                "valid": row.get("valid") is True,
                "failure": _failure_label(row.get("failure")) if row.get("valid") is not True else None,
                "request_input_tokens": _nonnegative_number(usage_map.get("input_tokens")),
                "request_output_tokens": _nonnegative_number(usage_map.get("output_tokens")),
                "request_total_tokens": _nonnegative_number(usage_map.get("total_tokens")),
                "trajectory_tokens": token_value,
                "wall_seconds": wall_value,
                "behavior_available": available if behaviors is not None else None,
                "call_count": len(calls) if available else None,
                "repeated_call_count": repeats,
                "error_call_count": errors,
                "repair_attempts": repair_value if isinstance(execution, Mapping) else None,
            }
            for metric in _METRICS:
                value = _metric_value(row, metric)
                sample_efficiency[f"all_{metric}"] = value
                sample_efficiency[f"valid_{metric}"] = value if row.get("valid") is True else None
            tables["sample_efficiency"].append(sample_efficiency)
            cell_efficiency.append(sample_efficiency)
        tables["tokens"].append(
            {
                **fields,
                "sample_count": len(rows),
                "usage_available_count": usage_available,
                "trajectory_available_count": len(trajectory),
                "request_input_tokens_sum": _sum(usage_by_name["input_tokens"]),
                "request_input_tokens_mean": _mean(usage_by_name["input_tokens"]),
                "request_output_tokens_sum": _sum(usage_by_name["output_tokens"]),
                "request_output_tokens_mean": _mean(usage_by_name["output_tokens"]),
                "request_total_tokens_sum": _sum(usage_by_name["total_tokens"]),
                "request_total_tokens_mean": _mean(usage_by_name["total_tokens"]),
                **cache_summary(cell_efficiency),
                "trajectory_tokens_sum": _sum(trajectory),
                "trajectory_tokens_mean": _mean(trajectory),
                "trajectory_tokens_p50": _percentile(trajectory, 0.5),
                "trajectory_tokens_p95": _percentile(trajectory, 0.95),
                "trajectory_tokens_missing_count": len(rows) - len(trajectory),
            }
        )
        tables["wall"].append(
            {
                **fields,
                "sample_count": len(rows),
                "wall_available_count": len(walls),
                "wall_missing_count": len(rows) - len(walls),
                "wall_seconds_sum": _sum(walls),
                "wall_seconds_mean": _mean(walls),
                "wall_seconds_p50": _percentile(walls, 0.5),
                "wall_seconds_p95": _percentile(walls, 0.95),
            }
        )
        tables["repeats_errors"].append(
            {
                **fields,
                "sample_count": len(rows),
                "valid_count": sum(row.get("valid") is True for row in rows),
                "invalid_count": sum(row.get("valid") is not True for row in rows),
                "failure_counts": dict(sorted(failures.items())),
                "behavior_available_count": behavior_available,
                "behavior_missing_count": len(rows) - behavior_available if behaviors is not None else None,
                "repeated_call_count": repeated if behaviors is not None else None,
                "error_call_count": error_calls if behaviors is not None else None,
                "repair_attempts_sum": _sum(repair_values),
                "repair_attempts_observed": len(repair_values),
            }
        )
    models = defaultdict(list)
    for row in tables["sample_efficiency"]:
        models[row["model"]].append(row)
    summaries = []
    for model, values in sorted(models.items()):
        totals = cache_summary(values)
        summary = {"model": model, "model_kind": values[0]["model_kind"],
                   "f1_at_10": task_mean(values, "all_f1_at_10"), "ndcg_at_10": task_mean(values, "all_ndcg_at_10"),
                   "cache_hit_rate": totals["cache_hit_rate"], "cache_paired_count": totals["cache_paired_count"],
                   "cache_incompatible_count": totals["cache_incompatible_count"]}
        for field in ("call_count", "wall_seconds", "request_input_tokens", "request_output_tokens",
                      "non_cached_input_tokens", "cache_read_tokens", "cache_write_tokens", "trajectory_tokens"):
            name = "mean_calls" if field == "call_count" else f"{field}_mean"
            summary[name] = task_mean(values, field)
            summary[name + "_observed"] = sum(row[field] is not None for row in values)
        summaries.append(summary)
    tables["model_efficiency"] = summaries
    tables["pareto_frontier"] = pareto_rows(summaries)
    tables["failure_breakdown"] = failure_breakdown(samples)
    features = deterministic_behaviors(samples, behaviors or [], [a for a in annotations or [] if _annotation_accepted(a)])
    agents = [row for row in tables["sample_efficiency"] if row["model_kind"] == "llm_agent"]
    tables["process_outcome_links"] = process_outcomes(agents, features)
    strata = defaultdict(list)
    for link in tables["process_outcome_links"]:
        strata[link["stratum"], link["feature"]].append(link)
    tables["process_outcome_summary"] = [
        {"stratum": stratum, "feature": feature, "strata": len(rows),
         "paired_strata": sum(r["delta_f1"] is not None for r in rows),
         **{key: sum(r[key] for r in rows) for key in ("observed", "tied", "high_n", "low_n")},
         **{key: task_mean(rows, key) for key in ("delta_f1", "delta_zero_hit_rate", "delta_recall",
                                                   "delta_valid_k", "delta_wall_seconds", "delta_output_tokens",
                                                   "pearson_f1", "pearson_zero_hit")}}
        for (stratum, feature), rows in sorted(strata.items())
    ]
    observations = _observations_from_counts(samples)
    observations.extend(
        [
            _fact("usage_available_sample_count", sum(row.get("usage", {}).get("available") is True for row in samples if isinstance(row.get("usage"), Mapping))),
            _fact("trajectory_token_available_sample_count", sum(_nonnegative_number(row.get("trajectory_tokens")) is not None for row in samples)),
            _fact("wall_available_sample_count", sum(_nonnegative_number(row.get("wall_seconds")) is not None for row in samples)),
            _fact("trajectory_token_total", _sum([float(row["trajectory_tokens"]) for row in samples if _nonnegative_number(row.get("trajectory_tokens")) is not None])),
            _fact("wall_seconds_total", _sum([float(row["wall_seconds"]) for row in samples if _nonnegative_number(row.get("wall_seconds")) is not None])),
            _fact("failure_category_count", len({_failure_label(row.get("failure")) for row in samples if row.get("valid") is not True})),
        ]
    )
    limitations = [
        "只统计顶层可用的累计 API token。最后一次请求的轨迹 token 单列，未审计重试不在内。",
        "基线查询耗时与 Agent 端到端计时边界不同，Pareto 前沿分别计算。没有定价依据，不推算费用。",
        "过程关联受题目难度混杂。中位数切分剔除相等项，分差为高组减低组。零命中率只看有效回答，无得分率含无效回答。",
        "缓存命中率只使用输入与缓存读量都有记录的样本。输入不含缓存时不可直接相减，异常口径单列。",
    ]
    return _empty_result(analysis_id, "complete", None, tables=tables, observations=observations, limitations=limitations)


def rrf_ranking(first: Sequence[str], second: Sequence[str]) -> list[str]:
    """Symmetric RRF with one vote per returned list, ties resolved by document ID."""
    scores = defaultdict(float)
    for ranking in (first, second):
        for rank, doc_id in enumerate(dict.fromkeys(ranking), 1):
            scores[doc_id] += 1 / (60 + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:10]


def _model_pairs(samples: Sequence[Mapping[str, Any]]) -> tuple[dict[tuple[str, str, str, str, Any], dict[str, Mapping[str, Any]]], Counter]:
    matrix: dict[tuple[str, str, str, str, Any], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    duplicate = Counter()
    for row in samples:
        model = _label(row.get("model"))
        key = (
            _label(row.get("task")),
            _label(row.get("split")),
            _label(row.get("query_id")),
            _label(row.get("tier")),
            _identity_key(row.get("data_identity")),
        )
        if model in matrix[key]:
            duplicate["duplicate_model_query"] += 1
            continue
        matrix[key][model] = row
    return matrix, duplicate


def _analysis_complementarity(
    analysis_id: str,
    samples: list[dict],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    matrix, diagnostics = _model_pairs(samples)
    models = sorted({_label(row.get("model")) for row in samples})
    tables: dict[str, list[dict[str, Any]]] = {
        "performance_delta": [],
        "errors": [],
        "per_query_outcomes": [],
        "overlap": [],
        "pairing": [],
    }
    if len(models) < 2:
        return _empty_result(
            analysis_id,
            "not_applicable",
            "互补分析至少需要两个模型。",
            tables=tables,
            observations=_observations_from_counts(samples),
            limitations=["互补性比较至少需要两个模型的同题结果。"],
        )
    for model_a_index, model_a in enumerate(models):
        for model_b in models[model_a_index + 1 :]:
            pair_rows: list[dict[str, Any]] = []
            for key, by_model in matrix.items():
                left, right = by_model.get(model_a), by_model.get(model_b)
                if left is None or right is None:
                    continue
                if not _data_matches(left, right):
                    diagnostics["data_mismatch"] += 1
                    continue
                task, split, query_id, tier, _ = key
                pair_rows.append(
                    {
                        "task": task,
                        "split": split,
                        "query_id": query_id,
                        "tier": tier,
                        "group_id": right.get("group_id") or left.get("group_id"),
                        "left": left,
                        "right": right,
                    }
                )
            tables["pairing"].append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "matched_query_count": len(pair_rows),
                    "data_identity_required": True,
                }
            )
            error_counts = Counter()
            overlap_rows: list[dict[str, Any]] = []
            for pair in pair_rows:
                left = pair["left"]
                right = pair["right"]
                left_valid = left.get("valid") is True
                right_valid = right.get("valid") is True
                error_counts[
                    "both_valid" if left_valid and right_valid else
                    "a_only_valid" if left_valid else
                    "b_only_valid" if right_valid else "both_invalid"
                ] += 1
                left_recall = _metric_value(left, "recall_at_10")
                right_recall = _metric_value(right, "recall_at_10")
                left_f1 = _metric_value(left, "f1_at_10")
                right_f1 = _metric_value(right, "f1_at_10")
                if left_recall is not None and right_recall is not None:
                    if left_recall <= 0 and right_recall <= 0:
                        recall_category = "both_zero_recall"
                    elif left_recall > 0 and right_recall > 0:
                        recall_category = "both_positive_recall"
                    elif left_recall > 0:
                        recall_category = "only_a_positive_recall"
                    else:
                        recall_category = "only_b_positive_recall"
                    error_counts[recall_category] += 1
                else:
                    recall_category = None
                if left_f1 is not None and right_f1 is not None:
                    if right_f1 > left_f1:
                        f1_outcome = "b_win"
                    elif left_f1 > right_f1:
                        f1_outcome = "a_win"
                    else:
                        f1_outcome = "tie"
                    error_counts[f"f1_{f1_outcome}"] += 1
                else:
                    f1_outcome = None
                tables["per_query_outcomes"].append(
                    {
                        "model_a": model_a,
                        "model_b": model_b,
                        "task": pair["task"],
                        "query_id": pair["query_id"],
                        "tier": pair["tier"],
                        "a_recall_at_10": left_recall,
                        "b_recall_at_10": right_recall,
                        "recall_category": recall_category,
                        "a_f1_at_10": left_f1,
                        "b_f1_at_10": right_f1,
                        "f1_outcome": f1_outcome,
                    }
                )
                left_ranked, right_ranked = _ranked_ids(left), _ranked_ids(right)
                row: dict[str, Any] = {
                    "task": pair["task"],
                    "query_id": pair["query_id"],
                    "tier": pair["tier"],
                    "jaccard": None,
                    "unique_relevant_a": None,
                    "unique_relevant_b": None,
                    "union_recall": None,
                    "best_model_recall": None,
                }
                if left_ranked is not None and right_ranked is not None and left_valid and right_valid:
                    left_actual = _actual_k(left, left_ranked)
                    right_actual = _actual_k(right, right_ranked)
                    fused = rrf_ranking(left_ranked[:left_actual], right_ranked[:right_actual])
                    qrels = _qrels(left)
                    average_k = min(10, round((left_actual + right_actual) / 2))
                    for name, cutoff in (("top10", 10), ("avg_k", average_k)):
                        row[f"rrf_{name}_f1"] = f1_at_k(fused, qrels, cutoff)
                        row[f"rrf_{name}_recall"] = recall_at_k(fused, qrels, cutoff)
                        row[f"rrf_{name}_ndcg"] = ndcg_at_k(fused, qrels, cutoff)
                        row[f"rrf_{name}_k"] = min(cutoff, len(fused))
                    left_set = set(left_ranked[:left_actual])
                    right_set = set(right_ranked[:right_actual])
                    union = left_set | right_set
                    row["jaccard"] = len(left_set & right_set) / len(union) if union else None
                    relevant = _relevant_ids(left)
                    left_hits, right_hits = left_set & relevant, right_set & relevant
                    row["unique_relevant_a"] = len(left_hits - right_hits)
                    row["unique_relevant_b"] = len(right_hits - left_hits)
                    row["union_recall"] = len((left_hits | right_hits)) / len(relevant) if relevant else None
                    row["best_model_recall"] = max(
                        len(left_hits) / len(relevant) if relevant else 0.0,
                        len(right_hits) / len(relevant) if relevant else 0.0,
                    ) if relevant else None
                overlap_rows.append(row)
            tables["errors"].append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "matched_query_count": len(pair_rows),
                    **{name: error_counts.get(name, 0) for name in ("both_valid", "a_only_valid", "b_only_valid", "both_invalid")},
                    **{
                        name: error_counts.get(name, 0)
                        for name in (
                            "both_zero_recall",
                            "only_a_positive_recall",
                            "only_b_positive_recall",
                            "both_positive_recall",
                            "f1_a_win",
                            "f1_b_win",
                            "f1_tie",
                        )
                    },
                    "error_disagreement_count": error_counts.get("a_only_valid", 0) + error_counts.get("b_only_valid", 0),
                    "error_disagreement_rate": (
                        (error_counts.get("a_only_valid", 0) + error_counts.get("b_only_valid", 0)) / len(pair_rows)
                        if pair_rows else None
                    ),
                }
            )
            observed_overlap = [row for row in overlap_rows if row["jaccard"] is not None]
            if observed_overlap:
                tables["overlap"].append(
                    {
                        "model_a": model_a,
                        "model_b": model_b,
                        "matched_query_count": len(pair_rows),
                        "jaccard_observed_count": len(observed_overlap),
                        "mean_jaccard": _mean([row["jaccard"] for row in observed_overlap]),
                        "fusion_denominator": "both_valid", "rrf_constant": 60,
                        "union_note": "集合并集可超过十篇，仅作理论互补诊断。",
                        **{f"mean_rrf_{name}_{metric}": task_mean(observed_overlap, f"rrf_{name}_{metric}")
                           for name in ("top10", "avg_k") for metric in ("f1", "recall", "ndcg", "k")},
                        "mean_unique_relevant_a": _mean([float(row["unique_relevant_a"]) for row in observed_overlap]),
                        "mean_unique_relevant_b": _mean([float(row["unique_relevant_b"]) for row in observed_overlap]),
                        "mean_union_recall": _mean([row["union_recall"] for row in observed_overlap if row["union_recall"] is not None]),
                        "mean_best_model_recall": _mean([row["best_model_recall"] for row in observed_overlap if row["best_model_recall"] is not None]),
                    }
                )
                fusion = tables["overlap"][-1]
                fusion["compliant_fusion_f1"] = fusion["mean_rrf_top10_f1"]
                fusion["compliant_fusion_recall"] = fusion["mean_rrf_top10_recall"]
                fusion["task_equal_union_recall"] = task_mean(observed_overlap, "union_recall")
            for metric in _METRICS:
                deltas = []
                for pair in pair_rows:
                    left = _metric_value(pair["left"], metric)
                    right = _metric_value(pair["right"], metric)
                    if left is None or right is None:
                        continue
                    deltas.append(
                        {
                            "task": pair["task"],
                            "query_id": pair["query_id"],
                            "cluster": _cluster_key(pair["right"], (pair["task"], pair["query_id"])),
                            "delta": right - left,
                        }
                    )
                interval = _bootstrap_interval(deltas, seed=seed, replicates=replicates)
                if interval is not None:
                    tables["performance_delta"].append(
                        {
                            "model_a": model_a,
                            "model_b": model_b,
                            "metric": metric,
                            "direction": "model_b_minus_model_a",
                            "comparison_type": "descriptive",
                            "causal_claim_allowed": False,
                            **interval,
                        }
                    )
    observations = _observations_from_counts(samples)
    observations.extend(
        [
            _fact("model_count", len(models)),
            _fact("model_pair_count", len(models) * (len(models) - 1) // 2),
            _fact("matched_model_query_count", sum(row["matched_query_count"] for row in tables["pairing"])),
            _fact("performance_delta_count", len(tables["performance_delta"])),
            _fact("per_query_outcome_count", len(tables["per_query_outcomes"])),
            _fact("overlap_profile_count", len(tables["overlap"])),
        ]
    )
    if not tables["per_query_outcomes"]:
        return _empty_result(
            analysis_id,
            "not_applicable",
            "未找到满足数据一致性的同题配对。",
            tables=tables,
            observations=observations,
            limitations=[
                "互补性分析要求题目、qrels、候选池与数据标识一致。",
                "代码或后端条件不同，区间只能描述差异，不能作因果推断。",
            ],
        )
    limitations = [
        "分差仅使用数据标识、qrels 与候选池匹配的样本。缺测不计零。",
        "文档重叠与 RRF 融合仅统计双方均有效的配对。并集可能超过十篇，不能当作合规成绩。",
        "代码或后端条件不同，区间只能描述差异，不能作因果推断。",
    ]
    return _empty_result(analysis_id, "complete", None, tables=tables, observations=observations, limitations=limitations)


_ANALYSIS_NAMES = {
    "a": "window",
    "analysis_a": "window",
    "window": "window",
    "b": "operations",
    "analysis_b": "operations",
    "operations": "operations",
    "c": "strategy",
    "analysis_c": "strategy",
    "strategy": "strategy",
    "d": "evidence",
    "analysis_d": "evidence",
    "evidence": "evidence",
    "e": "heterogeneity",
    "analysis_e": "heterogeneity",
    "heterogeneity": "heterogeneity",
    "f": "efficiency",
    "analysis_f": "efficiency",
    "efficiency": "efficiency",
    "g": "complementarity",
    "analysis_g": "complementarity",
    "complementarity": "complementarity",
    "h": "diagnostics", "analysis_h": "diagnostics", "diagnostics": "diagnostics",
}


def analyze(
    analysis_id: str,
    samples: list[dict],
    behaviors: list[dict] | None = None,
    annotations: list[dict] | None = None,
    seed: int = 42,
    replicates: int = 2000,
    *, data_root=None, cache_dir=None, sampled_ids=(),
) -> dict[str, Any]:
    """Run one offline analysis and return serializable tables.

    The dispatcher accepts both the panel letters (``A`` through ``H``) and
    their descriptive names.  Invalid input shape is a blocked analysis so a
    report generator can retain the reason alongside the other panels.
    """
    if not isinstance(analysis_id, str) or not analysis_id.strip():
        raise ValueError("analysis_id must be a non-empty string")
    if not isinstance(samples, list):
        raise TypeError("samples must be a list")
    if behaviors is not None and not isinstance(behaviors, list):
        raise TypeError("behaviors must be a list or None")
    if annotations is not None and not isinstance(annotations, list):
        raise TypeError("annotations must be a list or None")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 0:
        raise ValueError("replicates must be a nonnegative integer")
    canonical = _ANALYSIS_NAMES.get(analysis_id.strip().lower())
    if canonical is None:
        return _empty_result(analysis_id, "blocked", "未登记的分析模块。")
    if not samples:
        return _empty_result(analysis_id, "not_applicable", "没有已接纳的执行。")
    if any(not isinstance(row, dict) for row in samples):
        return _empty_result(analysis_id, "blocked", "样本须为结构化对象。")

    if canonical == "window":
        return _analysis_window(analysis_id, samples, seed=seed, replicates=replicates)
    if canonical == "operations":
        return _analysis_operations(analysis_id, samples, behaviors, seed=seed, replicates=replicates)
    if canonical == "strategy":
        return _analysis_strategy(analysis_id, samples, annotations, behaviors, seed=seed, replicates=replicates)
    if canonical == "evidence":
        return _analysis_evidence(analysis_id, samples, behaviors, seed=seed, replicates=replicates)
    if canonical == "heterogeneity":
        return _analysis_heterogeneity(analysis_id, samples, seed=seed, replicates=replicates)
    if canonical == "efficiency":
        return _analysis_efficiency(analysis_id, samples, behaviors, annotations, seed=seed, replicates=replicates)
    if canonical == "diagnostics":
        from dci_bench.analysis.enrichment import diagnostic_tables

        tables = diagnostic_tables(samples, behaviors or [], data_root=data_root, cache_dir=cache_dir,
                                   sampled_ids=sampled_ids)
        return _empty_result(analysis_id, "complete", None, tables=tables,
                             observations=_observations_from_counts(samples),
                             limitations=["多数首选、文本重合和残缺问句仅供人工筛查。原始 qrels 与所有得分不变。",
                                          "合并两档的有效回答按次投票。同题同模型两档存在相关性。"])
    return _analysis_complementarity(analysis_id, samples, seed=seed, replicates=replicates)


__all__ = ["analyze"]
