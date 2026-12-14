"""Reader-facing summaries. All displayed statistics come from the same published tables."""

from __future__ import annotations

from collections import Counter
from itertools import groupby
from pathlib import Path
from urllib.parse import quote

from dci_bench.analysis.charts import CHART_TITLES, GROUPS, INTENTS, ordered
from dci_bench.analysis.workflow import CATALOG

TIER_NAMES = {
    "tier1_primary": "一级 · 主报",
    "tier2_secondary": "二级 · 附注",
    "tier3_exploratory_only": "三级 · 仅探索",
}
METRICS = {
    "f1_at_10": "F1@10", "f1_at_avg_k": "F1@Avg-K", "oracle_k_f1": "Oracle-K F1",
    "r_precision": "R-Precision", "precision_at_10": "Precision", "recall_at_10": "Recall@10",
    "ndcg_at_10": "nDCG@10", "avg_gold_k": "Avg. Gold K", "valid_mean_k": "平均 K（任务等权）",
    "mean_calls": "平均调用", "wall_seconds_mean": "平均耗时（秒）",
}
COST_FIELDS = ("mean_calls", "wall_seconds_mean")
LENGTH_FIELDS = ("avg_gold_k", "valid_mean_k")


def pct(value, digits=2):
    return "—" if value is None else f"{value:.{digits}%}"


def number(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def pp(value):
    return "—" if value is None else f"{value * 100:+.2f}"


def interval(low, high):
    return "—" if low is None or high is None else f"[{pp(low)}, {pp(high)}]"


def _cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def _table(columns, rows):
    body = list(rows)
    if not body:
        return ["当前范围没有可用观测。", ""]
    header = "| " + " | ".join(columns) + " |"
    return [header, "|---|" + "---:|" * (len(columns) - 1),
            *["| " + " | ".join(map(_cell, row)) + " |" for row in body], ""]


def metric_text(key, value):
    return number(value) if key in COST_FIELDS + LENGTH_FIELDS else pct(value)


def leaderboard(overview: list[dict]) -> str:
    """This exact Markdown block is also used by both archive entry points."""
    lines = []
    best = {}
    for key in METRICS:
        if key in LENGTH_FIELDS:
            continue
        values = [r[key] for r in overview if r.get(key) is not None]
        best[key] = (min if key in COST_FIELDS else max)(values, default=None)
    for kind, group in groupby(ordered(overview), key=lambda r: r["model_kind"]):
        lines += [f"### {GROUPS.get(kind, kind)}", ""]
        rows = []
        for item in group:
            row = [item["model"], f"{item['valid']:,}/{item['executions']:,}"]
            for key in METRICS:
                value = item.get(key)
                display = metric_text(key, value)
                if value is not None and value == best.get(key):
                    display = f"**{display}**"
                row.append(display)
            rows.append(row)
        lines += _table(["模型", "有效/执行", *METRICS.values()], rows)
    return "\n".join(lines).rstrip()


def executive_summary(overview, tables):
    """Plain text shared by the report and the offline landing page."""
    items = []
    if overview:
        top = max(overview, key=lambda row: row["f1_at_10"])
        text = (f"{top['model']} 的 F1@10 最高，达到 {pct(top['f1_at_10'])}。"
                f"其 Recall@10 为 {pct(top['recall_at_10'])}，有效清单平均 {number(top['valid_mean_k'])} 篇。")
        runners = [row for row in overview if row["model"] != top["model"]]
        if runners:
            second = max(runners, key=lambda row: row["f1_at_10"])
            for row in tables.get("G", {}).get("performance_delta", []):
                if row["metric"] != "f1_at_10" or {row["model_a"], row["model_b"]} != {top["model"], second["model"]}:
                    continue
                low, high = row["interval_95"]
                if row["model_a"] == top["model"]:
                    low, high = -high, -low
                text += (f"相对 {second['model']} 高 {(top['f1_at_10'] - second['f1_at_10']) * 100:.2f} 个百分点"
                         f"（配对差的 95% 区间 {interval(low, high)}）。")
                break
        items.append({"title": "主榜表现", "text": text, "view": "leaderboard"})
        fixed = [r for r in overview if r["model_kind"] != "llm_agent"]
        if fixed:
            best = max(fixed, key=lambda row: row["ndcg_at_10"])
            items.append({"title": "排序与清单长度", "view": "leaderboard",
                          "text": f"检索基线中，{best['model']} 的 nDCG@10 最高，为 {pct(best['ndcg_at_10'])}。"
                                  f"沿用同一排序，原清单 F1@10 为 {pct(best['f1_at_10'])}，"
                                  f"按任务与档位的平均相关篇数截短后为 {pct(best['f1_at_avg_k'])}。"})
    caps = {r["k"]: r for r in tables.get("A", {}).get("capped_prefix_metrics", [])
            if r["model"] == "all_agents" and r["task"] == r["tier"] == "all"}
    if 3 in caps and 10 in caps:
        r = caps[3]
        items.append({"title": "只保留前三篇", "view": "window",
                      "text": f"Agent 的 F1 从 {pct(caps[10]['f1'])} 变为 {pct(r['f1'])}，差 {pp(r['delta_f1_vs_actual'])} "
                              f"个百分点（95% 区间 {interval(r.get('delta_interval_low'), r.get('delta_interval_high'))}）。"
                              f"召回率从 {pct(caps[10]['recall'])} 变为 {pct(r['recall'])}，"
                              f"{r['lost_all_count']:,} 次回答失去全部命中。"})
    for r in tables.get("E", {}).get("lite_full_decomposition", []):
        if r["scope"] == "all_llm_total":
            items.append({"title": "候选池扩大五倍", "view": "window",
                          "text": f"在 {r['pairs']:,} 对 Agent 回答中，Full 相对 Lite 的 F1 变化为 "
                                  f"{pp(r['f1_delta'])} 个百分点（95% 区间 {interval(r['interval_low'], r['interval_high'])}）。"
                                  f"其中命中数变化贡献 {pp(r['f1_delta_hit_count_changed'])} 个百分点。"})
    c = tables.get("C", {})
    for row in c.get("intent", []):
        if row["primary_intent"] == "inspect_verify":
            missed = c["intent_summary"][0]["missed_by_read_count"]
            items.append({"title": "用哪些工具核对文档", "view": "trajectories",
                          "text": f"抽样中的 {row['count']:,}/{row['labeled_call_count']:,} 步用于核对文档"
                                  f"（{pct(row['micro_fraction'], 1)}，95% 区间 "
                                  f"{pct(row['micro_fraction_ci_low'], 1)} 至 {pct(row['micro_fraction_ci_high'], 1)}）。"
                                  f"只看 read 是否过半会漏掉 {missed:,} 条核对占多数的轨迹。"})
    broken = Counter()
    for row in tables.get("F", {}).get("failure_breakdown", []):
        broken[row["category"]] += row["count"]
    if broken:
        category, count = broken.most_common(1)[0]
        items.append({"title": "无效回答", "view": "leaderboard",
                      "text": f"{sum(broken.values()):,} 次无效执行中，{category} 最多，"
                              f"占 {count:,} 次（{pct(count / sum(broken.values()), 1)}）。"
                              "无效回答在质量主表计零，耗时与用量仍按实际记录计入。"})
    h = tables.get("H", {})
    if h.get("first_choice_votes"):
        shared = h["shared_uncredited_first"]
        zero = {(r["task"], r["query_id"]) for r in h["all_model_zero_hits"] if r["all_model_zero_hit"]}
        items.append({"title": "优先复查的题目", "view": "review",
                      "text": f"{len(h['first_choice_votes']):,} 道题中有 {len(shared):,} 道的多数有效 Agent 回答"
                              f"把同一篇未计分文档排在首位，其中 {sum(r['both_tiers_majority'] for r in shared)} 道两档分别过半。"
                              f"另按全模型统计，有 {len(zero)} 道题至少一档全员零命中。两组可重叠。"})
    return items


def _finding(card):
    labels = {"observation": "观察", "association": "关联", "hypothesis": "假设"}
    scope = card["scope"]
    if isinstance(scope, dict):
        scope = scope.get("scope") or scope.get("description")
    lines = [f"**{card['analysis_id']} · {labels[card['claim_type']]}**　{card['statement']}", ""]
    if isinstance(scope, str):
        lines += [f"- 范围　{scope}"]
    for point in card.get("key_points", []):
        lines.append(f"- {point}")
    if card.get("limitations"):
        lines.append("- 局限　" + " ".join(card["limitations"]))
    if card.get("counterexamples"):
        lines.append("- 反例与例外　" + " ".join(card["counterexamples"]))
    if card.get("superseded_by"):
        lines.append(f"- 新版结论　`{card['superseded_by']}`")
    lines += ["", f"<details><summary>核验证据 · {card['finding_id']}</summary>", ""]
    for entry in card["evidence"]:
        href = quote(entry["path"], safe="/-._")
        lines += [f"- [{Path(entry['path']).name}](../../{href})　`{entry['pointer']}`  ",
                  f"  SHA-256 `{entry['sha256']}`"]
    lines += ["", f"[封存原卡](../../findings/{card['finding_id']}.json) · {card['reproduction']}", "",
              "</details>", ""]
    return lines


def _module_summary(key, tables, overview):
    rows = tables[key]
    lines = []
    if key == "A":
        lines += ["只截短原始清单，短于上限的回答保持原样。下面按全部 Agent 执行汇总，"
                  "分差以原清单为参照，单位为百分点。失去全部命中按回答计，丢失命中按篇计。", ""]
        caps = [r for r in rows["capped_prefix_metrics"]
                if r["model"] == "all_agents" and r["task"] == r["tier"] == "all"]
        if caps:
            lines += _table(["上限", "F1", "Precision", "Recall", "ΔF1", "95% 区间", "丢失命中", "全部丢失", "改善 / 变差 / 不变"],
                            ([f"{r['k']} 篇", pct(r["f1"]), pct(r["precision"]), pct(r["recall"]),
                              pp(r["delta_f1_vs_actual"]), interval(r.get("delta_interval_low"), r.get("delta_interval_high")),
                              f"{r['lost_hits']:,}", f"{r['lost_all_count']:,}",
                              f"{r['better_count']:,} / {r['worse_count']:,} / {r['unchanged_count']:,}"]
                             for r in sorted(caps, key=lambda r: r["k"])))
        by_task = [r for r in rows["capped_prefix_metrics"]
                   if r["model"] == "all_agents" and r["tier"] == "all" and r["task"] != "all" and r["k"] == 3]
        if by_task:
            low = min(by_task, key=lambda r: r["delta_f1_vs_actual"])
            high = max(by_task, key=lambda r: r["delta_f1_vs_actual"])
            lines += [f"同样保留前三篇，{high['task']} 的 F1 差为 {pp(high['delta_f1_vs_actual'])} 个百分点，"
                      f"{low['task']} 为 {pp(low['delta_f1_vs_actual'])} 个百分点。"
                      "应在开发集上验证按题停止的规则。", ""]
        lines += ["PR 等高线表示均值 Precision 与 Recall 的调和均值。主表先对每次执行计算 F1，再按任务平均。", ""]
    elif key == "B":
        micro = {r.get("tool", r.get("operation")): r for r in rows["tool_micro"] + rows["operation_micro"]}
        operations = {"search", "document_read", "bash_exposure", "shell_python", "shell_awk",
                      "output_limit", "truncated_output"}
        scope = [r for r in rows["query_macro"] if r.get("tool") in {"bash", "read"} or r.get("operation") in operations]
        scope.sort(key=lambda r: ("tool" not in r, -r["micro_call_count"]))
        lines += ["下表选取两类常用工具与七类操作。同一工具调用只计一次。一次 Bash 调用可以同时包含搜索和读取等操作。"
                  "回答内占比只对有调用的回答计算，最后一列让模型与任务的每个组合权重相同。", ""]
        lines += _table(["工具或操作", "调用", "错误", "调用占比", "回答内占比均值", "模型 × 任务等权"],
                        ([name, f"{r['micro_call_count']:,}", f"{micro[name]['error_count']:,}",
                          pct(micro[name]["call_share"]), pct(r["mean_call_share_on_nonempty_queries"]),
                          pct(r["task_equal_fraction"])] for r in scope
                         for name in (r.get("tool", r.get("operation")),)))
    elif key == "C":
        lines += ["每一步只计一个主意图。调用微平均会给长轨迹更大权重。"
                  "模型等权先在模型内合并调用，任务等权先在任务内合并调用。", ""]
        lines += _table(["主意图", "步数", "调用微平均", "模型等权", "任务等权", "任务等权 95% 区间"],
                        ([f"{INTENTS.get(r['primary_intent'], (r['primary_intent'],))[0]} · `{r['primary_intent']}`",
                          f"{r['count']:,}", pct(r["micro_fraction"]), pct(r["model_equal_fraction"]),
                          pct(r["task_equal_fraction"]),
                          f"{pct(r['task_equal_fraction_ci_low'])} 至 {pct(r['task_equal_fraction_ci_high'])}"]
                         for r in sorted(rows["intent"], key=lambda r: -r["count"])))
        semantic = [r for r in rows["deterministic_behaviors"] if r["semantic_observed"]]
        if semantic:
            total = len(semantic)
            lines += [f"**可直接计数的行为**　下表只看有意图标注的 {total:,} 条轨迹。"
                      "没有标注的调用不补意图。工具错误后出现有效检索或核对才计入恢复。", ""]
            names = [
                ("核对步骤超过一半", "inspect_majority"), ("read 超过一半", "read_tool_majority"),
                ("核对后紧接着找或筛候选", "iterative_check_then_find"),
                ("用 Bash 核对内容", "bash_inspect_used"), ("出错后恢复", "error_then_recovery"),
                ("用脚本比较或汇总", "scripted_compute_used"),
            ]
            lines += _table(["特征", "轨迹数", "占比"], ([f"{text} · `{name}`", f"{n:,}", pct(n / total)]
                            for text, name in names for n in [sum(bool(r.get(name)) for r in semantic)]))
    elif key == "D":
        lines += ["下表统计有工具记录的有效清单，按回答内的文档编号去重。全文合并结构化 read 凭据与 Bash 完整正文。"
                  "“仅 Bash 全文”指来自 Bash 且没有 read 凭据的相关文档。"
                  "片段与仅见编号分别记录，均不能证明读过全文。", ""]
        lines += _table(["模型", "有效 / 有记录", "提交篇数", "提交但未见编号", "提交但未见全文", "相关全文", "仅 Bash 全文", "相关仅片段"],
                        ([r["model"], f"{r['valid']:,} / {r['available']:,}", *[number(r.get(k), 0) for k in (
                            "selected", "selected_without_any_exposure_count", "selected_without_body_count",
                            "gold_any_body_evidence_count", "gold_bash_full_text_without_read_count", "gold_snippet_only_count")]]
                         for r in rows["selected_without_observed_exposure"]))
    elif key == "E":
        lines += ["差值方向为 Full 减 Lite，单位为百分点。先检查有效性，再检查命中篇数，最后看命中相同但清单长度改变。"
                  "三项均除以全部配对数，再按任务等权，显示值可能有舍入差。", ""]
        groups = [r for r in rows["lite_full_decomposition"] if r["scope"] in ("all_llm_total", "model_total")
                  and (r["model"] == "all_agents" or r["model"] in {m["model"] for m in overview if m["model_kind"] == "llm_agent"})]
        lines += _table(["模型", "配对数", "命中变化", "长度变化", "有效性变化", "ΔF1", "95% 区间", "失去全部 / 从零命中"],
                        (["全部 Agent" if r["model"] == "all_agents" else r["model"], f"{r['pairs']:,}",
                          pp(r["f1_delta_hit_count_changed"]), pp(r["f1_delta_same_hits_length_changed"]),
                          pp(r["f1_delta_validity_changed"]), pp(r["f1_delta"]), interval(r["interval_low"], r["interval_high"]),
                          f"{r['lost_all_count']} / {r['gained_from_zero_count']}"] for r in groups))
        translations = {(r["source_task"], r["translated_task"]) for r in rows["translation_pairs"]}
        if translations:
            lines += ["可按同源题组比较的翻译任务有 " + "、".join(f"`{a}` → `{b}`" for a, b in sorted(translations))
                      + "。其他中英文任务只作分层描述。[查看译题配对](E-translation_pairs.csv)", ""]
            leaders = sorted(overview, key=lambda r: -r["f1_at_10"])[:2]
            for model in leaders:
                for pair in rows["translation_pairs"]:
                    if pair["tier"] != "all" or pair["model"] != model["model"]:
                        continue
                    lines += [f"- {pair['model']} 在 {pair['source_task']} → {pair['translated_task']} 的 "
                              f"{pair['groups']} 个同源题组、{pair['pairs']} 对执行中，译文减原文的 F1 差为 "
                              f"{pp(pair['f1_delta'])} 个百分点（95% 区间 {interval(*pair['f1_interval_95'])}），"
                              f"Recall 差为 {pp(pair['recall_delta'])} 个百分点。"]
            lines.append("")
        lines += ["[按所需篇数分层](E-gold_k_strata.csv) · [各桶对模型分差的贡献](E-gold_k_comparison.csv) · "
                  "[文档长度与质量](E-profiles.csv)。全样本只取 `all_mean_*`，兼容别名 `mean_*` 指向有效样本均值。", ""]
    elif key == "F":
        lines += ["**过程与结果**　固定模型、任务和档位后，连续指标按中位数严格分为高低两组，剔除相等项。"
                  "二元指标按有无分组。分差为高组减低组。首次出现步越大，见到相关编号越晚。难题可能同时带来更多调用和更低得分。", ""]
        features = {"mean_calls": "调用次数", "read_share": "read 占比", "first_gold_exposure_call": "首次出现步",
                    "check_then_find": "核对后回搜", "compare_rank": "显式比较", "inspect_share": "核对占比"}
        lines += _table(["指标", "可用执行", "可比较层", "ΔF1（百分点）", "ΔRecall（百分点）", "ΔK", "Δ耗时（秒）"],
                        ([features.get(r["feature"], r["feature"]), f"{r['observed']:,}", f"{r['paired_strata']:,}",
                          pp(r["delta_f1"]), pp(r["delta_recall"]), number(r["delta_valid_k"]), number(r["delta_wall_seconds"])]
                         for r in rows["process_outcome_summary"] if r["stratum"] == "within_model"))
        failures = sorted(rows["failure_breakdown"], key=lambda r: -r["count"])
        if failures:
            lines += ["**无效回答较多的模型与类别**　步骤取 Agent 执行记录，工具调用次数单独统计。", ""]
            lines += _table(["模型", "失败类别", "次数", "占本模型执行", "平均步数", "中位步数", "至少 120 步"],
                            ([r["model"], r["category"], r["count"], pct(r["fraction_of_executions"]),
                              number(r["mean_steps"], 1), number(r["median_steps"], 1), r["at_least_120_steps"]]
                             for r in failures[:8]))
        lines += ["前沿表示同一计时边界内，没有另一模型在成本与质量上都不差且至少一项更好。"
                  "不同硬件、后端和缓存条件会影响观测。缺失用量不按零处理。", ""]
    elif key == "G":
        lines += ["RRF 将两份清单中同一编号的 `1/(60+名次)` 相加，去重后最多取十篇。"
                  "另一档按两份清单的平均长度用 Python `round` 取整，最多同样只取十篇。"
                  "每档 nDCG 的理想排序按同一截断位置计算。"
                  "按双方均有效时的 Top-10 融合 F1 展示前八对，未在独立数据上验证选对过程。", ""]
        pairs = sorted((r for r in rows["overlap"] if r["mean_rrf_top10_f1"] is not None),
                       key=lambda r: -r["mean_rrf_top10_f1"])
        lines += _table(["模型组合", "双方有效", "并集 Recall", "Top-10 Recall", "Top-10 F1", "Top-10 nDCG", "平均长度 F1"],
                        ([f"{r['model_a']} + {r['model_b']}", f"{r['jaccard_observed_count']:,}",
                          pct(r["task_equal_union_recall"]), pct(r["mean_rrf_top10_recall"]), pct(r["mean_rrf_top10_f1"]),
                          pct(r["mean_rrf_top10_ndcg"]), pct(r["mean_rrf_avg_k_f1"])] for r in pairs[:8]))
    elif key == "H":
        shared = rows["shared_uncredited_first"]
        zeros = [r for r in rows["all_model_zero_hits"] if r["all_model_zero_hit"]]
        counts = Counter(r["cohort"] for r in rows["all_model_zero_hits"])
        lines += [f"{len(shared)} 道多数首选未计分题中，{sum(r['all_valid_agree'] for r in shared)} 道的全部有效回答一致。"
                  f"投给未计分首选的回答中，{sum(r['first_then_later_hit'] for r in shared):,} 次后来命中，"
                  f"{sum(r['no_hit_with_first'] for r in shared):,} 次最终未命中。", "",
                  f"按题与档位计算，全模型零命中 {len(zeros)} 次，其中 "
                  f"{sum(r['invalid_model_count'] == 0 for r in zeros)} 次所有模型都有效。"
                  f"仅 Agent 命中 {counts['llm_only']} 次，仅基线命中 {counts['baseline_only']} 次。"
                  "下表列出多数首选未计分题较多的任务。", ""]
        tasks = sorted(rows["task_diagnostic_summary"],
                       key=lambda r: (-r["shared_uncredited_first_question_count"], r["task"]))
        lines += _table(["任务", "题数", "单篇题", "Avg. Gold K", "多数首选未计分题", "全员零命中题", "零命中题档"],
                        ([r["task"], r["question_count"], pct(r["single_gold_fraction"]), number(r["mean_gold_count"]),
                          r["shared_uncredited_first_question_count"], r["all_model_zero_hit_question_count"],
                          r["all_model_zero_hit_tier_count"]] for r in tasks[:8]))
        lines += ["[并排查看问题、首选文档与计分文档](index.html#review)。优先核对近重复、问句缺失上下文及潜在漏标。"
                  "人工复查前，不能将这些题直接判为标注错误。", ""]
    return lines


def _reliability(quality, semantic):
    groups = {"random": "随机", "additional": "定向"}
    lines = ["## 信度、抽样与统计边界", "",
             "两名标注者先独立判断。下表用裁定和勘误前的原始标签衡量一致性。随机复核用于估计信度，定向复核定位疑难样本。"
             "κ 按各自边际分布扣除机会一致，名义 α 使用合并标签的边际分布。分母为零或没有类别变异时记为 —。", ""]
    lines += _table(["复核", "工具", "一致 / 步数", "原始一致率", "Cohen's κ", "Krippendorff's α"],
                    ([groups[r["selection"]], {"all": "全部", "other": "其他"}.get(r["tool"], r["tool"]),
                      f"{r['matched']:,} / {r['denominator']:,}", pct(r["raw_agreement"]),
                      number(r["cohen_kappa"], 3), number(r["krippendorff_alpha"], 3)] for r in quality["reliability"]))
    confused = sorted((r for r in quality["intent_confusion_matrix"]
                       if r["selection"] == "random" and r["tool"] == "all" and r["primary_intent"] != r["review_intent"]),
                      key=lambda r: -r["count"])
    if confused:
        lines += ["类别分布偏斜时，原始一致率可能很高。read 的判断尤其集中在文档核对。"
                  "随机复核中常见的分歧方向如下，箭头从初判指向独立复核。", ""]
        lines += _table(["分歧方向", "次数"], ([f"`{r['primary_intent']}` → `{r['review_intent']}`", r["count"]]
                                               for r in confused[:5]))
    random = quality["initial_agreement"]["random"]
    lines += ["### 策略标签分级", "",
              f"随机复核 {random['packets']:,} 条轨迹，整套策略完全一致率为 {pct(random['strategy_set_agreement'], 1)}。"
              "Jaccard 为双方均标记的轨迹数除以至少一方标记的轨迹数。一级要求 Jaccard ≥ 0.70 或 κ ≥ 0.60。"
              "余下标签中 Jaccard ≥ 0.40 为二级。**三级仅供探索，不进入主结论和模型排名。**"
              "接近人人都有的一级标签也缺少区分力。", ""]
    lines += _table(["策略", "双方 / 任一方", "Jaccard", "κ", "使用范围"],
                    ([f"`{r['strategy_tag']}`", f"{r['both']} / {r['either']}", pct(r["jaccard"]),
                      number(r["cohen_kappa"], 3), TIER_NAMES[r["reliability_tier"]]]
                     for r in sorted(quality["strategy_reliability"],
                                     key=lambda r: (r["reliability_tier"], -(r["jaccard"] or 0)))))
    lines += ["### 抽样代表性", "",
              "抽样与全量均只看 Agent。差值为抽样减全量，F1 与 Recall 差值单位为百分点。"
              "加粗标出 F1 或 Recall 绝对偏移超过 5 个百分点的任务。抽样意图结论不能直接外推到全部执行。", ""]
    sample_rows = []
    for r in semantic.get("sampling_representativeness", []):
        label = "全任务" if r["task"] == "__all__" else r["task"]
        if r["f1_at_10_shift_over_5pp"] or r["recall_at_10_shift_over_5pp"]:
            label = f"**{label}**"
        sample_rows.append([label, f"{r['sample_query_count']} / {r['full_query_count']}",
                            pct(r["sample_f1_at_10"]), pct(r["full_f1_at_10"]), pp(r["sample_minus_full_f1_at_10"]),
                            pp(r["sample_minus_full_recall_at_10"]), number(r["sample_minus_full_valid_mean_k"]),
                            number(r["sample_minus_full_mean_calls"])])
    lines += _table(["任务", "抽样 / 全量题数", "抽样 F1", "全量 F1", "ΔF1", "ΔRecall", "ΔK", "Δ调用"], sample_rows)
    lines += ["[复核明细](annotation-quality.json) · [任务偏移完整表](C-sampling_representativeness.csv)", ""]
    return lines


DICTIONARY = {
    "A": "按 model、task、tier 和 k 区分窗口。execution_scores 用 sample_id 连接 D、F。hits_at_k 为前缀命中篇数。",
    "B": "tool 与 operation 分表。call_share 按调用计，presence_rate 按含该操作的回答计，多操作可重叠。",
    "C": "按 selection、tool 与 primary_intent 分层。strategy_tag 为多选策略，sample_id 连接行为与问答。",
    "D": "sample_id 标识一次执行。正文、片段、仅编号按可见证据归类。以 call_id 追溯具体 Bash 步骤。",
    "E": "lite_sample_id 和 full_sample_id 连接两档。f1_delta 为 Full 减 Lite。gold_k_comparison 使用左模型减右模型。",
    "F": "sample_id 连执行，model 连主榜。observed 给出观测数。cache_hit_rate 用可比记录缓存读取总量除以输入总量。",
    "G": "model_a、model_b 标识模型对。performance_delta 为 B 减 A。融合只用双方有效的配对。",
    "H": "题目以 task、query_id 连接。零命中表另需 tier 和 cohort。文档用 task、doc_id 定位，摘要最多 400 字。",
}


def render_report(overview, results, findings, quality, coverage, change, figures, summary, *, seed, replicates):
    tables = {k: result["tables"] for k, result in results.items()}
    n_tasks = len({row["task"] for row in tables.get("A", {}).get("execution_scores", [])})
    counts = coverage["annotation_summary"]
    amendments = "、".join(f"[{aid}](../../amendments/{aid}.json)" for aid in counts["amendment_ids"])
    lines = ["# DCI-Bench 检索表现与工具轨迹分析", "",
             "**[打开交互式分析门户](index.html)**　·　[主表数据](overview.json)　·　[覆盖清单](coverage.json)　·　[证据卡](findings.jsonl)", "",
             f"快照 `{coverage['snapshot_id']}`", "",
             f"本批覆盖 **{len(overview)} 个模型、{n_tasks} 项任务、{coverage['samples']:,} 次执行**，"
             f"接纳 {coverage['admitted_cells']:,}/{coverage['candidate_cells']:,} 个评测单元。"
             f"完成 {counts['annotations']:,} 条轨迹标注、{counts['reviews']:,} 条独立复核、{counts['adjudications']:,} 条裁定。"
             f"已应用 {counts['amendments']} 条原生勘误" + (f"（{amendments}）。" if amendments else "。"), "",
             f"主表按任务等权。配对差使用冻结 `query_groups` 的正指数乘子聚簇 bootstrap，"
             f"共 {replicates:,} 次，seed={seed}。同题两档与同源译题共享权重。"
             "95% 区间按线性插值计算，以当前任务集合为条件，未做多重比较校正。", ""]
    if not coverage["complete"]:
        missing = [job["analysis_id"] for job in coverage["jobs"] if job["status"] not in ("complete", "not_applicable")]
        lines += [f"> **部分报告**　尚未满足全部覆盖要求。待完成模块为 {'、'.join(missing) or '无'}，详见覆盖清单。", ""]
    if change:
        lines += [f"与上批相比保留 {change['retained_samples']:,} 次执行，新增 {change['added_samples']:,} 次，"
                  f"移除或变化 {change['removed_or_changed_samples']:,} 次。[查看同数据配对与覆盖变化](changes.json)", ""]
    lines += ["## 执行摘要", ""]
    lines += [f"- **{item['title']}**　{item['text']}" for item in summary]
    lines += ["", "**阅读路径**", "",
              "- 项目总览可从[分组主榜](index.html#leaderboard)和任务热力图了解质量差异。",
              "- 模型与 Agent 研发可查看[截断与规模变化](index.html#window)、[核对与回搜轨迹](index.html#trajectories)，再看 F 的失败与效率。",
              "- 评测与数据维护可从[复查台](index.html#review)对照未计分首选、全员零命中题和原始计分文档。", "",
              "## 分组主榜", "",
              "组内按 F1@10 降序。粗体标出各质量列最高值和有记录的最低用量或耗时。返回篇数只描述长度。"
              "计数按实际相加，均值先在任务内按执行平均，再让每项任务权重相同。无效执行质量计零。"
              "平均 K 仅用有效清单，缺测为 —。Agent 端到端耗时与基线查询计时范围不同。", "",
              leaderboard(overview) or "本次没有可发布的主表。", "",
              "F1@Avg-K 按任务和档位的平均 Gold 篇数取整截短。Oracle-K F1 按题目实际所需篇数截短，"
              "R-Precision 的分母为所需篇数（最多十篇），短清单上两项可能不同。两者均使用题级真值。"
              "主表平均 K 取 `valid_mean_k`，另见 [A 的微平均对照](A-baseline_fair_comparison.csv) 中的 `valid_micro_mean_k`。", ""]
    if "A" not in tables:
        lines.pop(-2)
    current, history = [], []
    for card in findings:
        target = current if card["scope_level"] == "cohort_final" and not card.get("superseded_by") else history
        target.append(card)
    lines += ["## 已复核发现", ""]
    if not current:
        lines += ["本版尚未收录全量发现卡。以下统计仅作描述。", ""]
    for key, cards in groupby(current, key=lambda r: r["analysis_id"]):
        lines += [f"### {key} · {CATALOG[key][1]}", ""]
        for card in cards:
            lines += _finding(card)
    if history:
        lines += ["<details><summary>历史分轮阶段性发现（已被全量结论覆盖）</summary>", "",
                  "保留当时的样本范围、旧区间和单题反例。主文使用本版统一口径。", ""]
        for card in history:
            lines += _finding(card)
        lines += ["</details>", ""]
    chapter_charts = {"A": ["pr.svg", "leaderboard-fair.svg", "returned-k.svg"],
                      "C": ["intents-compare.svg", "intent-transitions.svg"],
                      "E": ["task-heatmap.svg", "lite-full-forest.svg"], "F": ["pareto-efficiency.svg"]}
    for key, job_name in CATALOG.items():
        result = results.get(key)
        lines += [f"## {key} · {job_name[1]}", ""]
        if result and result["status"] == "complete":
            lines += _module_summary(key, tables, overview)
        else:
            lines += [(result or {}).get("reason") or "本次暂缺适用结果。", ""]
        for name in chapter_charts.get(key, []):
            if name in figures:
                lines += [f"![{CHART_TITLES[name]}]({name})", ""]
        if result:
            lines += ["**统计边界**　" + " ".join(result.get("limitations", [])), "",
                      f"<details><summary>{key} 数据字典与下载</summary>", "",
                      DICTIONARY[key], "", f"[完整 JSON]({key}.json)", ""]
            lines += [f"- [{name}]({key}-{name}.csv) · {len(rows):,} 行" for name, rows in tables[key].items()]
            lines += ["", "</details>", ""]
    if "sampling_representativeness" in tables.get("C", {}):
        lines += _reliability(quality, tables["C"])
    lines += ["## 复核与复现", "",
              "机器表内的比例使用 0 到 1，正文按百分比展示。题目键为 `task + query_id`，"
              "同题同档比较还需 `tier`，执行级明细用 `sample_id` 连接。"
              "引用的证据路径以批次根目录为准。", "",
              "[发布清单](manifest.json) · [产物哈希](_COMPLETE) · [原始快照](../../snapshot.json) · [工作计划](../../work-plan.json)", ""]
    return "\n".join(lines)
