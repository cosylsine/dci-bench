"""Cross-module analysis of observed costs, validity and retrieval outcomes."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import sqrt
from statistics import fmean, median


def model_category(raw: str) -> str:
    if "llm" in raw:
        return "llm_agent"
    if raw in {"bm25", "lexical"}:
        return "lexical"
    return raw


def task_mean(rows, field: str) -> float | None:
    """Give each task with observations one vote, regardless of valid sample count."""
    groups = defaultdict(list)
    for row in rows:
        if (value := row.get(field)) is not None:
            groups[row["task"]].append(value)
    return fmean(fmean(values) for values in groups.values()) if groups else None


def cache_metrics(usage: dict) -> dict:
    read, written = usage.get("cache_read_tokens"), usage.get("cache_write_tokens")
    inputs = usage.get("input_tokens")
    paired = inputs is not None and read is not None
    return {
        "cache_read_tokens": read,
        "cache_write_tokens": written,
        "cache_pair_incompatible": bool(paired and read > inputs),
        "cache_paired_input_tokens": inputs if paired else None,
        "non_cached_input_tokens": max(0, inputs - read) if paired else None,
    }


def cache_summary(rows: list[dict]) -> dict:
    paired = [row for row in rows if row["cache_paired_input_tokens"] is not None]
    denominator = sum(r["cache_paired_input_tokens"] for r in paired)
    incompatible = sum(r["cache_pair_incompatible"] for r in paired)
    summary = {
        "cache_paired_count": len(paired), "cache_incompatible_count": incompatible,
        "cache_paired_input_tokens_sum": denominator if paired else None,
        "cache_hit_rate": (sum(r["cache_read_tokens"] for r in paired) / denominator
                           if denominator and not incompatible else None),
    }
    for field in ("cache_read_tokens", "cache_write_tokens", "non_cached_input_tokens"):
        values = [r[field] for r in rows if r[field] is not None]
        summary[field + "_observed"] = len(values)
        summary[field + "_sum"] = sum(values) if values else None
        summary[field + "_mean"] = fmean(values) if values else None
    return summary


def pareto_rows(models: list[dict]) -> list[dict]:
    output = []
    for cost, quality in (
        ("wall_seconds_mean", "f1_at_10"), ("wall_seconds_mean", "ndcg_at_10"),
        ("request_output_tokens_mean", "f1_at_10"), ("non_cached_input_tokens_mean", "f1_at_10"),
        ("mean_calls", "f1_at_10"),
    ):
        for model in models:
            x, y = model.get(cost), model.get(quality)
            eligible = x is not None and y is not None
            # Agent end-to-end wall times and baseline query timers are distinct.
            boundary = "agent" if model["model_kind"] == "llm_agent" else "baseline"
            dominated_by = []
            if eligible:
                for other in models:
                    if (other["model_kind"] == "llm_agent") != (boundary == "agent"):
                        continue
                    ox, oy = other.get(cost), other.get(quality)
                    if ox is not None and oy is not None and ox <= x and oy >= y and (ox < x or oy > y):
                        dominated_by.append(other["model"])
            output.append({
                "model": model["model"], "model_kind": model["model_kind"], "comparison_group": boundary,
                "cost_metric": cost, "quality_metric": quality, "cost": x, "quality": y,
                "cost_observed": model[cost + "_observed"], "is_pareto_optimal": not dominated_by if eligible else None,
                "dominated_by": sorted(dominated_by),
            })
    return output


def failure_breakdown(samples: list[dict]) -> list[dict]:
    categories = {"invalid_json": "format_error", "format_error": "format_error",
                  "agent_error": "agent_error", "agent_limit": "agent_error",
                  "context_overflow": "context_limit", "context_limit": "context_limit"}
    totals = Counter(sample["model"] for sample in samples)
    invalid = Counter()
    groups = defaultdict(list)
    for sample in samples:
        if sample["valid"]:
            continue
        failure = sample.get("failure")
        kind = failure.get("kind") if isinstance(failure, dict) else failure
        invalid[sample["model"]] += 1
        groups[sample["model"], categories.get(kind, "other")].append(sample)
    output = []
    for (model, category), rows in sorted(groups.items()):
        steps = [r["execution"]["agent_steps"] for r in rows if r.get("execution", {}).get("agent_steps") is not None]
        calls = [r["execution"]["tool_calls"] for r in rows if r.get("execution", {}).get("tool_calls") is not None]
        messages = [str(r.get("failure") or "").lower() for r in rows]
        output.append({
            "model": model, "category": category, "count": len(rows), "executions": totals[model],
            "invalid": invalid[model], "fraction_of_failures": len(rows) / invalid[model],
            "fraction_of_executions": len(rows) / totals[model],
            "steps_observed": len(steps), "mean_steps": fmean(steps) if steps else None,
            "median_steps": median(steps) if steps else None, "max_steps": max(steps, default=None),
            "at_least_120_steps": sum(s >= 120 for s in steps),
            "mean_tool_calls": fmean(calls) if calls else None,
            "length_stop_count": sum("stop_reason" in msg and "length" in msg for msg in messages),
        })
    return output


def _correlation(rows, feature, outcome):
    pairs = [(r[feature], r[outcome]) for r in rows if r[feature] is not None and r[outcome] is not None]
    if len(pairs) < 2:
        return None
    mx, my = fmean(x for x, _ in pairs), fmean(y for _, y in pairs)
    xx = sum((x - mx) ** 2 for x, _ in pairs)
    yy = sum((y - my) ** 2 for _, y in pairs)
    if not xx or not yy:
        return None
    return sum((x - mx) * (y - my) for x, y in pairs) / sqrt(xx * yy)


def process_outcomes(executions, features):
    """Median splits within a model/task/tier and, separately, the same question."""
    by_id = {f["sample_id"]: f for f in features}
    groups = defaultdict(list)
    for row in executions:
        feature = by_id.get(row["sample_id"])
        if not feature:
            continue
        common = {
            "mean_calls": row["call_count"], "read_share": row["read_share"],
            "first_gold_exposure_call": row["first_gold_exposure_call"],
            "inspect_share": feature.get("inspect_share"),
            "check_then_find": feature.get("iterative_check_then_find"),
            "compare_rank": feature.get("compare_rank_used"),
            "f1": row["all_f1_at_10"], "recall": row["all_recall_at_10"],
            "valid_k": row["valid_k"], "wall_seconds": row["wall_seconds"],
            "output_tokens": row["request_output_tokens"],
            "zero_hit_rate": int(row["all_recall_at_10"] == 0) if row["valid"] else None,
            "no_credit_rate": int(row["all_recall_at_10"] == 0),
        }
        groups["within_model", row["task"], row["tier"], row["model"]].append(common)
        groups["within_query", row["task"], row["tier"], row["query_id"]].append(common)

    output = []
    for (stratum, task, tier, key), rows in sorted(groups.items()):
        for feature in ("mean_calls", "read_share", "first_gold_exposure_call", "inspect_share",
                        "check_then_find", "compare_rank"):
            observed = [r for r in rows if r[feature] is not None]
            if not observed:
                continue
            binary = feature in ("check_then_find", "compare_rank")
            cutoff = 0.5 if binary else median(r[feature] for r in observed)
            high = [r for r in observed if r[feature] > cutoff]
            low = [r for r in observed if r[feature] < cutoff]
            result = {
                "stratum": stratum, "model" if stratum == "within_model" else "query_id": key,
                "task": task, "tier": tier, "feature": feature,
                "split_rule": "presence" if binary else "strict_median",
                "cutoff": cutoff, "n": len(rows), "observed": len(observed), "missing": len(rows) - len(observed),
                "tied": len(observed) - len(high) - len(low), "high_n": len(high), "low_n": len(low),
                "pearson_f1": _correlation(observed, feature, "f1"),
                "pearson_zero_hit": _correlation(observed, feature, "zero_hit_rate"),
                "causal_claim_allowed": False,
            }
            for field in ("f1", "recall", "valid_k", "zero_hit_rate", "no_credit_rate", "wall_seconds", "output_tokens"):
                for name, group in (("high", high), ("low", low)):
                    values = [r[field] for r in group if r[field] is not None]
                    result[f"{name}_{field}"] = fmean(values) if values else None
                    if field == "zero_hit_rate":
                        result[f"{name}_valid_n"] = len(values)
                a, b = result[f"high_{field}"], result[f"low_{field}"]
                result[f"delta_{field}"] = a - b if a is not None and b is not None else None
            output.append(result)
    return output
