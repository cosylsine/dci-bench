"""Task-equal gold strata, candidate-pool decomposition and linked translations."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from statistics import fmean

from dci_bench.analysis.efficiency import model_category, task_mean
from dci_bench.analysis.statistics import (
    _actual_k, _bootstrap_interval, _candidate_ids, _data_matches, _metric_value, _model_pairs,
    _qrels_signature, _ranked_ids, _relevant_ids, _tier_pairs,
)

BUCKETS = ("1", "2-3", "4-5", "6+")
QUALITY = ("f1_at_10", "precision_at_10", "recall_at_10", "ndcg_at_10")
COMPONENTS = ("hit_count_changed", "same_hits_length_changed", "validity_changed")


def gold_bucket(k: int) -> str:
    if k == 1:
        return "1"
    if k <= 3:
        return "2-3"
    return "4-5" if k <= 5 else "6+"


def _gold_tables(samples):
    strata, scored = defaultdict(list), {}
    for row in samples:
        gold = row.get("gold_k")
        if gold is None:
            gold = len(_relevant_ids(row))
        if not gold:
            continue
        values = {
            "task": row["task"], "bucket": gold_bucket(gold),
            "valid_k": _actual_k(row, _ranked_ids(row)) if row["valid"] else None,
            **{key: _metric_value(row, key) for key in QUALITY},
        }
        scored[row["sample_id"]] = values
        strata[row["model"], values["bucket"]].append(values)
    table = []
    for model in sorted({row["model"] for row in samples}):
        for bucket in BUCKETS:
            rows = strata[model, bucket]
            table.append({
                "model": model, "gold_k_bucket": bucket, "sample_count": len(rows),
                "valid_count": sum(r["valid_k"] is not None for r in rows),
                "tasks": len({r["task"] for r in rows}), "valid_mean_k": task_mean(rows, "valid_k"),
                **{key: task_mean(rows, key) for key in QUALITY},
            })

    # The same matching contract and direction as G. An absent bucket contributes
    # zero in a task, but does not contribute a synthetic zero to the bucket mean.
    by_query, _ = _model_pairs(samples)
    comparison = []
    models = sorted({row["model"] for row in samples})
    for right_name, left_name in combinations(models, 2):
        tasks = Counter()
        pairs = []
        for results in by_query.values():
            left, right = results.get(left_name), results.get(right_name)
            if not left or not right or not _data_matches(left, right):
                continue
            a, b = scored.get(left["sample_id"]), scored.get(right["sample_id"])
            if a is None or b is None:
                continue
            tasks[a["task"]] += 1
            pairs.append({
                "task": a["task"], "bucket": a["bucket"], "both_valid": left["valid"] and right["valid"],
                **{metric: a[metric] - b[metric] if None not in (a[metric], b[metric]) else None
                   for metric in QUALITY},
            })
        if not pairs:
            continue
        for bucket in (*BUCKETS, "all"):
            rows = pairs if bucket == "all" else [r for r in pairs if r["bucket"] == bucket]
            contribution = sum(r["f1_at_10"] / tasks[r["task"]] for r in rows if r["f1_at_10"] is not None)
            comparison.append({
                "model_left": left_name, "model_right": right_name, "direction": "left_minus_right",
                "gold_k_bucket": bucket, "pairs": len(rows), "both_valid_count": sum(r["both_valid"] for r in rows),
                "tasks": len({r["task"] for r in rows}), "f1_delta_contribution": contribution / len(tasks),
                **{metric.removesuffix("_at_10") + "_delta": task_mean(rows, metric) for metric in QUALITY},
            })
    return table, comparison


def _decomposition(pairs, *, seed, replicates):
    groups = defaultdict(list)
    details = []
    for lite, full in pairs:
        before, after = _metric_value(lite, "f1_at_10"), _metric_value(full, "f1_at_10")
        if before is None or after is None:
            continue
        gold = _relevant_ids(lite)
        first, last = _ranked_ids(lite) or [], _ranked_ids(full) or []
        lite_hits, full_hits = len(gold.intersection(first)), len(gold.intersection(last))
        both = lite["valid"] and full["valid"]
        if lite["valid"] != full["valid"]:
            category = "validity_changed"
        elif not both:
            category = "both_invalid"
        elif lite_hits != full_hits:
            category = "hit_count_changed"
        elif len(first) != len(last):
            category = "same_hits_length_changed"
        else:
            category = "unchanged"
        lost = both and lite_hits > 0 and full_hits == 0
        original = _candidate_ids(lite) if lost else None
        new = bool(set(last) - original) if original is not None else None
        row = {
            "model": lite["model"], "task": lite["task"], "query_id": lite["query_id"],
            "group_id": lite.get("group_id"), "lite_sample_id": lite["sample_id"],
            "full_sample_id": full["sample_id"], "lite_f1": before, "full_f1": after,
            "delta": after - before, "category": category, "both_valid": both,
            "invalid_to_valid": not lite["valid"] and full["valid"],
            "valid_to_invalid": lite["valid"] and not full["valid"],
            "lost_all": lost, "selected_new_candidate": new,
            "gained_from_zero": both and not lite_hits and full_hits > 0,
        }
        for component in COMPONENTS:
            row[component] = row["delta"] if category == component else 0.0
        details.append(row)
        targets = [("model", row["model"]), ("all_models", "all_models")]
        if model_category(lite["model_kind"]) == "llm_agent":
            targets.append(("all_llm", "all_agents"))
        for name, model in targets:
            groups[name + "_task", model, row["task"]].append(row)
            groups[name + "_total", model, "all"].append(row)

    summaries = []
    for (scope, model, task), rows in sorted(groups.items()):
        interval = _bootstrap_interval(rows, seed=seed, replicates=replicates)
        components = {name: task_mean(rows, name) for name in COMPONENTS}
        counts = Counter(r["category"] for r in rows)
        summaries.append({
            "scope": scope, "task": task, "model": model, "model_count": len({r["model"] for r in rows}),
            "direction": "full_minus_lite", **interval, "f1_delta": interval["estimate"],
            "lite_f1": task_mean(rows, "lite_f1"), "full_f1": task_mean(rows, "full_f1"),
            "f1_delta_components_sum": sum(components.values()),
            **{"f1_delta_" + key: value for key, value in components.items()},
            **{name + "_count": counts[name] for name in (*COMPONENTS, "both_invalid", "unchanged")},
            **{key + "_count": sum(r[key] for r in rows) for key in (
                "both_valid", "invalid_to_valid", "valid_to_invalid", "lost_all", "gained_from_zero")},
            "selected_new_candidate_count": sum(r["selected_new_candidate"] is True for r in rows),
            "only_old_200_count": sum(r["selected_new_candidate"] is False for r in rows),
            "unknown_pool_count": sum(r["lost_all"] and r["selected_new_candidate"] is None for r in rows),
        })
    return summaries, details


def _translation_pairs(samples, *, seed, replicates):
    # Translations may have different local question IDs. Only an unambiguous
    # frozen group with matching qrels and candidate pools can link them.
    linked = defaultdict(lambda: defaultdict(list))
    for row in samples:
        if row.get("group_id") and row.get("language") in {"en", "zh"}:
            key = row["model"], row.get("split"), row["tier"], row["group_id"]
            linked[key][row["language"]].append(row)
    groups = defaultdict(list)
    for (model, _, tier, _), languages in linked.items():
        if len(languages["en"]) != 1 or len(languages["zh"]) != 1:
            continue
        source, translated = languages["en"][0], languages["zh"][0]
        if _qrels_signature(source) != _qrels_signature(translated):
            continue
        if _candidate_ids(source) != _candidate_ids(translated):
            continue
        if source.get("candidate_count") != translated.get("candidate_count"):
            continue
        for scale in (tier, "all"):
            groups[model, source["task"], translated["task"], scale].append((source, translated))

    results = []
    for (model, source_task, target_task, tier), pairs in sorted(groups.items()):
        summary = {"model": model, "source_task": source_task, "translated_task": target_task, "tier": tier,
                   "direction": "translated_minus_source", "pairs": len(pairs),
                   "source_valid_count": sum(x["valid"] for x, _ in pairs),
                   "translated_valid_count": sum(y["valid"] for _, y in pairs)}
        for short in ("f1", "recall", "ndcg"):
            rows = []
            for source, translated in pairs:
                left, right = (_metric_value(row, short + "_at_10") for row in (source, translated))
                if left is not None and right is not None:
                    rows.append({"task": source_task, "group_id": source["group_id"], "delta": right - left,
                                 "source": left, "translated": right})
            interval = _bootstrap_interval(rows, seed=seed, replicates=replicates)
            if not interval:
                continue
            summary["source_" + short] = fmean(r["source"] for r in rows)
            summary["translated_" + short] = fmean(r["translated"] for r in rows)
            summary[short + "_delta"] = interval["estimate"]
            summary[short + "_interval_95"] = interval["interval_95"]
            if short == "f1":
                for key in ("groups", "seed", "replicates", "method", "interval_95"):
                    summary[key] = interval[key]
        results.append(summary)
    return results


def heterogeneity_tables(samples, *, seed, replicates, pairs=None):
    if pairs is None:
        pairs, _ = _tier_pairs(samples)
    gold, comparison = _gold_tables(samples)
    summary, details = _decomposition(pairs, seed=seed, replicates=replicates)
    return {
        "gold_k_strata": gold, "gold_k_comparison": comparison, "lite_full_decomposition": summary,
        "lite_full_pairs": details, "translation_pairs": _translation_pairs(samples, seed=seed, replicates=replicates),
    }
