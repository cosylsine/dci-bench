"""Independent review agreement, clustered intent shares and observable behaviors."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from dci_bench.analysis.bootstrap import multiplier_weights
from dci_bench.analysis.common import file_hash, read_json, read_sealed_json
from dci_bench.analysis.efficiency import model_category, task_mean
from dci_bench.analysis.statistics import (
    _behavior_available, _behavior_map, _calls, _call_status, _cluster_key, _metric_value, _operation_tags, tool_family,
)
from dci_bench.analysis.workflow import STRATEGY_TAGS


ERROR_STATUSES = {"error", "nonzero_exit", "terminated"}
RECOVERY_TAGS = {"document_read", "read_receipt", "search"}


def _nominal_counts(counts: Counter) -> dict:
    """Nominal alpha uses the combined margins, sampling two labels without replacement."""
    n = counts.total()
    if not n:
        return {"denominator": 0, "matched": 0, "raw_agreement": None,
                "cohen_kappa": None, "krippendorff_alpha": None}
    left, right = Counter(), Counter()
    matched = 0
    for (a, b), count in counts.items():
        left[a] += count
        right[b] += count
        if a == b:
            matched += count
    chance = sum(left[tag] * right[tag] for tag in left) / n ** 2
    total = 2 * n
    disagreement = sum(v * (total - v) for v in (left + right).values()) / (total * (total - 1))
    return {
        "denominator": n, "matched": matched, "raw_agreement": matched / n,
        "cohen_kappa": (matched / n - chance) / (1 - chance) if chance < 1 else None,
        "krippendorff_alpha": 1 - (1 - matched / n) / disagreement if disagreement else None,
    }


def _strategy_tier(jaccard: float | None, kappa: float | None) -> str:
    if (jaccard is not None and jaccard >= 0.70) or (kappa is not None and kappa >= 0.60):
        return "tier1_primary"
    if jaccard is not None and jaccard >= 0.40:
        return "tier2_secondary"
    return "tier3_exploratory_only"


def reliability_tables(directory: Path, plan: dict) -> dict[str, list[dict]]:
    """Measure independent label agreement before any arbitration or errata."""
    confusion = defaultdict(Counter)
    strategies, packets = [], []
    for job in plan["annotations"]:
        sid = job["sample_id"]
        review_path = directory / "reviews" / f"{sid}.json"
        if not review_path.with_suffix(".json.seal").exists():
            continue
        primary_path = directory / "annotations" / f"{sid}.json"
        primary, review = read_sealed_json(primary_path), read_sealed_json(review_path)
        packet = read_json(Path(job["packet"])) if job.get("packet") else {"calls": []}
        tools = {call["call_id"]: tool_family(call.get("tool")) for call in packet["calls"]}
        initial = {call["call_id"]: call["primary_intent"] for call in primary["calls"]}
        selection = "random" if job["review_required"] else "additional"
        matched = 0
        for call in review["calls"]:
            cid = call["call_id"]
            pair = initial[cid], call["primary_intent"]
            matched += pair[0] == pair[1]
            tool = tools.get(cid)
            confusion[selection, tool if tool in ("read", "bash") else "other"][pair] += 1
            confusion[selection, "all"][pair] += 1
        left = {item["tag"] for item in primary["strategies"]}
        right = {item["tag"] for item in review["strategies"]}
        if job["review_required"]:
            strategies.append((left, right))
        packets.append({
            "sample_id": sid, "random_review": job["review_required"], "calls": len(review["calls"]),
            "matched_calls": matched, "strategy_set_agrees": left == right,
            "adjudicated": (directory / "adjudications" / f"{sid}.json.seal").exists(),
            "primary_sha256": file_hash(primary_path), "review_sha256": file_hash(review_path),
        })

    reliability, matrix = [], []
    for selection in ("random", "additional"):
        for tool in ("all", "read", "bash", "other"):
            counts = confusion[selection, tool]
            scope = {"selection": selection, "tool": tool}
            reliability.append({**scope, **_nominal_counts(counts)})
            for (a, b), count in sorted(counts.items()):
                matrix.append({**scope, "primary_intent": a, "review_intent": b, "count": count})

    tags = []
    for tag in sorted(STRATEGY_TAGS):
        counts = Counter((tag in left, tag in right) for left, right in strategies)
        either, both = len(strategies) - counts[False, False], counts[True, True]
        jaccard = both / either if either else None
        kappa = _nominal_counts(counts)["cohen_kappa"]
        tags.append({
            "selection": "random", "strategy_tag": tag, "either": either, "both": both,
            "jaccard": jaccard, "both_among_either": jaccard, "cohen_kappa": kappa,
            "reliability_tier": _strategy_tier(jaccard, kappa), "trajectory_denominator": len(strategies),
        })
    return {"reliability": reliability, "intent_confusion_matrix": matrix,
            "strategy_reliability": tags, "reviewed_packets": packets}


def _recovered_errors(calls, labels):
    """Count a failed step once if any later step provides recovery evidence."""
    recovered = []
    later_success = False
    for call in reversed(calls):
        status = _call_status(call)
        if status in ERROR_STATUSES and later_success:
            recovered.append(call.get("call_id"))
        action = not RECOVERY_TAGS.isdisjoint(call.get("operation_tags") or ())
        if labels.get(call.get("call_id")) == "recover_control" or (action and status in {"success", "ok", "no_match"}):
            later_success = True
    return list(reversed(recovered))


def deterministic_behaviors(
    samples: Sequence[Mapping[str, Any]],
    behaviors: Sequence[Mapping[str, Any]] | None,
    annotations: Sequence[Mapping[str, Any]] | None,
) -> list[dict]:
    """Derive observable features, leaving semantic fields blank when unlabeled."""

    behavior_by_id = _behavior_map(behaviors)
    annotation_by_id = defaultdict(dict)
    for row in annotations or []:
        annotation_by_id[row["sample_id"]][row["call_id"]] = row["primary_intent"]
    rows = []
    for sample in samples:
        sid = sample["sample_id"]
        behavior = behavior_by_id.get(sid)
        available = _behavior_available(behavior)
        calls = _calls(behavior)
        if model_category(sample.get("model_kind", "")) != "llm_agent" and not calls and sid not in annotation_by_id:
            continue
        accepted = annotation_by_id.get(sid, {})
        labels = {c["call_id"]: accepted[c["call_id"]] for c in calls if c.get("call_id") in accepted}
        semantic_count = len(labels)
        semantic_observed = semantic_count > 0
        inspect_count = sum(intent == "inspect_verify" for intent in labels.values())
        inspect_share = inspect_count / semantic_count if semantic_count else None
        inspect_majority = inspect_share > 0.5 if inspect_share is not None else None

        read_count = sum(tool_family(call.get("tool")) == "read" for call in calls)
        read_share = read_count / len(calls) if calls else (0.0 if available else None)
        read_majority = read_share > 0.5 if read_share is not None else None
        missed_by_read = (
            int(bool(inspect_majority) and not bool(read_majority))
            if inspect_majority is not None and read_majority is not None else None
        )

        transition_count = 0
        transition_pairs: list[list[str]] = []
        semantic_pair_count = 0
        for left, right in zip(calls, calls[1:]):
            left_id, right_id = left.get("call_id"), right.get("call_id")
            if left_id not in labels or right_id not in labels:
                continue
            semantic_pair_count += 1
            if labels[left_id] == "inspect_verify" and labels[right_id] in {
                "discover_candidates", "narrow_candidates"
            }:
                transition_count += 1
                transition_pairs.append([left_id, right_id])
        transition_share = transition_count / semantic_pair_count if semantic_pair_count else None

        compare_count = sum(intent == "compare_rank" for intent in labels.values())
        compare_share = compare_count / semantic_count if semantic_count else None
        bash_inspect_count = sum(
            labels.get(call.get("call_id")) == "inspect_verify" and
            tool_family(call.get("tool")) == "bash"
            for call in calls
        )
        bash_count = sum(tool_family(call.get("tool")) == "bash" and call.get("call_id") in labels for call in calls)
        recovered_ids = _recovered_errors(calls, labels)
        recovered_count = len(recovered_ids)
        error_count = sum(_call_status(call) in ERROR_STATUSES for call in calls)
        scripted_count = sum(
            labels.get(call.get("call_id")) in {"compare_rank", "aggregate_measure"}
            and bool(set(_operation_tags(call)) & {"shell_python", "shell_awk"})
            for call in calls
        )
        rows.append({
            "sample_id": sid,
            "model": sample.get("model"),
            "task": sample.get("task"),
            "tier": sample.get("tier"),
            "query_id": sample.get("query_id"),
            "behavior_available": available,
            "semantic_observed": semantic_observed,
            "call_count": len(calls) if available else None,
            "annotated_call_count": semantic_count if semantic_observed else None,
            "inspect_count": inspect_count if semantic_observed else None,
            "inspect_share": inspect_share,
            "inspect_majority": inspect_majority,
            "read_tool_count": read_count if available else None,
            "read_tool_share": read_share,
            "read_tool_majority": read_majority,
            "missed_by_read_count": missed_by_read,
            "iterative_check_then_find": bool(transition_count) if semantic_observed else None,
            "iterative_check_then_find_count": transition_count if semantic_observed else None,
            "iterative_check_then_find_share": transition_share,
            "iterative_check_then_find_call_id_pairs": transition_pairs if semantic_pair_count else None,
            "bash_inspect_used": bool(bash_inspect_count) if semantic_observed else None,
            "bash_inspect_count": bash_inspect_count if semantic_observed else None,
            "bash_inspect_share": bash_inspect_count / bash_count if bash_count else None,
            "bash_share_of_inspect": bash_inspect_count / inspect_count if inspect_count else None,
            "compare_rank_used": bool(compare_count) if semantic_observed else None,
            "compare_rank_count": compare_count if semantic_observed else None,
            "compare_rank_share": compare_share,
            "error_count": error_count if available else None,
            "recovered_error_count": recovered_count if available else None,
            "error_then_recovery": bool(recovered_count) if available else None,
            "error_then_recovery_call_ids": recovered_ids if available else None,
            "scripted_compute_used": bool(scripted_count) if semantic_observed else None,
            "scripted_compute_count": scripted_count if semantic_observed else None,
            "scripted_compute_share": scripted_count / semantic_count if semantic_count else None,
        })
    return rows


def _intent_proportions(rows, weights, cluster_index):
    """Aggregate a whole intent distribution at once, using the same draws.

    Each row is one call. Within a task or a model, the denominator is
    the observed number of calls, including those labelled mixed/unknown.
    """
    intents = sorted({row["intent"] for row in rows})
    columns = {intent: i for i, intent in enumerate(intents)}
    counts = Counter(row["intent"] for row in rows)
    answers = defaultdict(Counter)
    for row in rows:
        answers[row["sample_id"]][row["intent"]] += 1
    proportions = {}
    for intent in intents:
        proportions[intent] = {
            "primary_intent": intent, "call_count": counts[intent], "labeled_call_count": len(rows),
            "call_fraction": counts[intent] / len(rows), "labeled_query_count": len(answers),
            "per_query_fraction_mean": fmean(c[intent] / c.total() for c in answers.values()),
        }
    for target, field in (("micro", None), ("model_equal", "model"), ("task_equal", "task")):
        strata = defaultdict(Counter)
        for row in rows:
            key = row[field] if field else None
            strata[key][cluster_index[row["cluster"]], columns[row["intent"]]] += 1
        draws = np.zeros((len(weights), len(intents)))
        point = np.zeros(len(intents))
        for frequencies in strata.values():
            indices = sorted({index for index, _ in frequencies})
            positions = {index: position for position, index in enumerate(indices)}
            matrix = np.zeros((len(indices), len(intents)))
            for (cluster, column), count in frequencies.items():
                matrix[positions[cluster], column] = count
            point += matrix.sum(axis=0) / matrix.sum()
            if len(weights):
                weighted = np.einsum("ij,jk->ik", weights[:, indices], matrix)
                draws += weighted / weighted.sum(axis=1, keepdims=True)
        point /= len(strata)
        if len(weights):
            quantiles = np.quantile(draws / len(strata), [0.025, 0.975], axis=0, method="linear")
        for intent, i in columns.items():
            result = proportions[intent]
            name = target + "_fraction"
            result[name] = float(point[i])
            interval = quantiles[:, i].tolist() if len(weights) else [None, None]
            result[name + "_ci_low"], result[name + "_ci_high"] = interval
            result[name + "_ci95"] = interval
    return proportions.values()


def _sampling_table(samples, features):
    """Compare sampled question groups against all LLM executions, including invalid ones."""
    by_id = {row["sample_id"]: row for row in features}
    tasks = defaultdict(list)
    for row in samples:
        if model_category(row["model_kind"]) != "llm_agent":
            continue
        feature = by_id[row["sample_id"]]
        item = {
            "task": row["task"], "query_id": row["query_id"], "sampled": feature["semantic_observed"],
            "f1_at_10": _metric_value(row, "f1_at_10"), "recall_at_10": _metric_value(row, "recall_at_10"),
            "valid_mean_k": row.get("returned_k") if row.get("valid") else None, "mean_calls": feature["call_count"],
        }
        tasks[item["task"]].append(item)
        tasks["__all__"].append(item)
    result = []
    for task, full in sorted(tasks.items()):
        sampled = [r for r in full if r["sampled"]]
        summary = {"task": task}
        for key, observations in (("full", full), ("sample", sampled)):
            summary[key + "_count"] = len(observations)
            summary[key + "_query_count"] = len({(r["task"], r["query_id"]) for r in observations})
        for name in ("f1_at_10", "recall_at_10", "valid_mean_k", "mean_calls"):
            sample_value, full_value = task_mean(sampled, name), task_mean(full, name)
            delta = sample_value - full_value if None not in (sample_value, full_value) else None
            summary["sample_" + name] = sample_value
            summary["full_" + name] = full_value
            summary["sample_minus_full_" + name] = delta
            if name in {"f1_at_10", "recall_at_10"}:
                summary[name + "_shift_over_5pp"] = abs(delta) > 0.05 if delta is not None else None
        result.append(summary)
    return result


def extend_intent_tables(tables, samples, behaviors, annotations, *, seed, replicates):
    """Join by sample/call ID. Preserve original per-tool and per-answer fields."""
    behavior_by_id = _behavior_map(behaviors)
    identities = {row["sample_id"]: row for row in samples}
    tools = {}
    calls = []
    model_samples = defaultdict(set)
    for row in annotations:
        sid = row["sample_id"]
        if sid not in identities:
            continue
        if sid not in tools:
            tools[sid] = {c.get("call_id"): tool_family(c.get("tool")) for c in _calls(behavior_by_id.get(sid))}
        sample = identities[sid]
        model_samples[sample["model"]].add(sid)
        calls.append({
            "sample_id": sid, "model": sample["model"], "task": sample["task"],
            "cluster": _cluster_key(sample, (sample["task"], sample["query_id"])),
            "intent": row["primary_intent"], "tool": tools[sid].get(row.get("call_id")),
        })
    groups = sorted({row["cluster"] for row in calls}, key=repr)
    cluster_index = {key: i for i, key in enumerate(groups)}
    weights = multiplier_weights(len(groups), seed, replicates)
    for table, fields in (("intent", ()), ("intent_by_tool", ("tool",)), ("intent_by_model", ("model",)),
                          ("intent_by_tool_model", ("model", "tool"))):
        if not behaviors and "tool" in fields:
            tables.setdefault(table, [])
            continue
        scopes = defaultdict(list)
        for row in calls:
            if "tool" in fields and row["tool"] is None:
                continue
            scopes[tuple(row[field] for field in fields)].append(row)
        tables[table] = []
        for scope, steps in sorted(scopes.items()):
            for result in _intent_proportions(steps, weights, cluster_index):
                result.update(zip(fields, scope))
                if table == "intent":
                    result.update(count=result["call_count"], accepted_annotation_count=len(steps),
                                  frequency=result["call_fraction"], labeled_sample_count=result["labeled_query_count"])
                if table == "intent_by_tool_model":
                    total = len(model_samples[result["model"]])
                    result.update(labeled_tool_call_count=len(steps), labeled_queries_using_tool=result["labeled_query_count"],
                                  labeled_queries_model=total, zero_tool_queries=total - result["labeled_query_count"],
                                  per_query_fraction_mean_using_tool=result["per_query_fraction_mean"])
                tables[table].append(result)
    features = deterministic_behaviors(samples, behaviors, annotations)
    tables["deterministic_behaviors"] = features
    tables["sampling_representativeness"] = _sampling_table(samples, features)
    summary = {
        "sample_count": len(features), "call_row_count": len(calls),
        "behavior_available_sample_count": sum(r["behavior_available"] for r in features),
        "semantic_sample_count": sum(r["semantic_observed"] for r in features),
        "missed_by_read_count": sum(r["missed_by_read_count"] or 0 for r in features),
        "groups": len(groups), "bootstrap_seed": seed, "bootstrap_replicates": replicates,
        "bootstrap_method": "paired_cluster_multiplier_bootstrap", "multiple_comparisons_adjusted": False,
    }
    tables["intent_summary"] = [summary]
