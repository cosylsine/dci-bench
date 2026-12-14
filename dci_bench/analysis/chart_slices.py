"""Compute offline chart variants without changing the frozen cohort."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import fmean

from dci_bench.analysis.efficiency import pareto_rows, task_mean
from dci_bench.analysis.statistics import _bootstrap_interval


def _model_overview(scores, usage):
    by_model = defaultdict(list)
    for row in scores:
        by_model[row["model"]].append(row)
    board = []
    for model, rows in sorted(by_model.items()):
        costs = [usage[r["sample_id"]] for r in rows if r["sample_id"] in usage]
        result = {"model": model, "model_kind": rows[0]["model_kind"], "executions": len(rows),
                  "valid": sum(r["valid"] for r in rows), "valid_mean_k": task_mean(rows, "valid_k"),
                  "avg_gold_k": task_mean(rows, "gold_k")}
        for field in ("f1_at_10", "f1_at_avg_k", "oracle_k_f1", "r_precision",
                      "precision_at_10", "recall_at_10", "ndcg_at_10"):
            result[field] = task_mean(rows, field)
        for field in ("wall_seconds", "call_count", "request_output_tokens", "non_cached_input_tokens"):
            name = "mean_calls" if field == "call_count" else field + "_mean"
            result[name] = task_mean(costs, field)
            result[name + "_observed"] = sum(row[field] is not None for row in costs)
        board.append(result)
    return board


def _forest(pairs, tasks, *, seed, replicates):
    by_model = defaultdict(list)
    for row in pairs:
        if row["task"] in tasks:
            by_model[row["model"]].append({
                "task": row["task"], "query_id": row["query_id"], "cluster": row["group_id"], "delta": row["delta"],
            })
    output = []
    for model, values in sorted(by_model.items()):
        interval = _bootstrap_interval(values, seed=seed, replicates=replicates)
        if interval:
            output.append({"scope": "model_total", "model": model, **interval, "f1_delta": interval["estimate"]})
    return output


def _intent_tables(scores, calls):
    """A missing label breaks adjacency. Count only calls in the tool's own denominator."""
    counts = defaultdict(lambda: defaultdict(Counter))
    transitions, outgoing = Counter(), Counter()
    for row in scores:
        previous = None
        for tool, intent in calls.get(row["sample_id"], ()):
            if intent:
                for group in (None, tool):
                    counts[row["model"], group][row["task"]][intent] += 1
                if previous:
                    transitions[previous, intent] += 1
                    outgoing[previous] += 1
            previous = intent

    result = {"intent_by_model": [], "intent_by_tool_model": [], "transitions": []}
    for (model, tool), per_task in counts.items():
        totals = Counter()
        for values in per_task.values():
            totals.update(values)
        for intent, n in sorted(totals.items()):
            row = {"model": model, "primary_intent": intent, "call_count": n, "micro_fraction": n / totals.total(),
                   "task_equal_fraction": fmean(v[intent] / v.total() for v in per_task.values())}
            if tool is None:
                result["intent_by_model"].append(row)
            else:
                result["intent_by_tool_model"].append({**row, "tool": tool})
    for (left, right), n in sorted(transitions.items()):
        result["transitions"].append({
            "from_intent": left, "to_intent": right, "count": n,
            "conditional_probability": n / outgoing[left], "outgoing_count": outgoing[left],
        })
    return result


def chart_slices(tables: dict, annotations: list[dict], *, tools: dict, seed: int, replicates: int):
    """The forest always compares two tiers. Reuse the same interval for each language."""
    a = tables.get("A", {})
    usage = {r["sample_id"]: r for r in tables.get("F", {}).get("sample_efficiency", [])}
    labels = {(r["sample_id"], r["call_id"]): r["primary_intent"] for r in annotations}
    calls = defaultdict(list)
    # build_trajectories inserts calls in packet order, including unlabelled steps.
    for (sid, cid), tool in tools.items():
        calls[sid].append((tool, labels.get((sid, cid))))
    for language in ("all", "en", "zh"):
        scope = [r for r in a.get("execution_scores", []) if language == "all" or r["language"] == language]
        tasks = {r["task"] for r in scope}
        forest = _forest(tables.get("E", {}).get("lite_full_pairs", []), tasks, seed=seed, replicates=replicates)
        for tier in ("all", "lite", "full"):
            if tier == language == "all":
                continue
            scores = [row for row in scope if tier == "all" or row["tier"] == tier]
            if not scores:
                continue
            board = _model_overview(scores, usage)
            curve = [r for r in a.get("baseline_pr_curve", [])
                     if r["task"] in tasks and (tier == "all" or r["tier"] == tier)]
            yield language, tier, board, {
                "A": {"execution_scores": scores, "baseline_pr_curve": curve},
                "C": _intent_tables(scores, calls),
                "E": {"lite_full_decomposition": forest},
                "F": {"pareto_frontier": pareto_rows(board) if usage else []},
            }
