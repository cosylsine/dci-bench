"""Generate one portable interactive report and a script-free reading copy."""

from __future__ import annotations

from base64 import b64encode
from collections import Counter, defaultdict
import gzip
from html import escape
import json
from pathlib import Path
import re
from string import Template

from dci_bench.analysis.chart_slices import chart_slices
from dci_bench.analysis.charts import (
    CHART_TITLES, GROUPS, INTENTS, TASKS, chart_svgs, tool_intent_figure,
)
from dci_bench.analysis.common import write_text
from dci_bench.analysis.narrative import METRICS, TIER_NAMES, metric_text, number, pct, pp
from dci_bench.analysis.trajectory import build_trajectories
from dci_bench.models.display import display_model_names

WEB = Path(__file__).with_name("web")
SCORES = ("tier", "gold_k", "valid", "valid_k", "hits_at_1", "hits_at_3", "hits_at_5", "hits_at_10",
          "f1_at_10", "precision_at_10", "recall_at_10", "ndcg_at_10", "f1_at_avg_k", "oracle_k_f1", "r_precision")
USAGE = ("call_count", "read_share", "wall_seconds", "request_input_tokens", "request_output_tokens",
         "cache_read_tokens", "cache_write_tokens", "non_cached_input_tokens", "cache_paired_input_tokens",
         "cache_pair_incompatible", "trajectory_tokens")
PAIR = ("hit_count_changed", "same_hits_length_changed", "validity_changed",
        "lost_all", "selected_new_candidate", "gained_from_zero")


def _execution_shards(tables, overview):
    usage = {r["sample_id"]: r for r in tables.get("F", {}).get("sample_efficiency", [])}
    evidence = {r["sample_id"]: r for r in tables.get("D", {}).get("sample_evidence", [])}
    comparisons = {r["lite_sample_id"]: [r[k] for k in PAIR] for r in tables.get("E", {}).get("lite_full_pairs", [])}
    models = {r["model"]: i for i, r in enumerate(overview)}
    tasks = defaultdict(list)
    languages = {}
    for row in tables.get("A", {}).get("execution_scores", []):
        sid, task = row["sample_id"], row["task"]
        languages[task] = row["language"]
        trace = evidence.get(sid, {})
        seen = trace.get("exposed_gold_not_selected_count") if row["valid"] else None
        unseen = row["gold_k"] - row["hits_at_10"] - seen if seen is not None else None
        tasks[task].append([
            models[row["model"]], *[row[k] for k in SCORES], *[usage.get(sid, {}).get(k) for k in USAGE],
            seen, unseen, comparisons.get(sid),
        ])
    index, shards = [], {}
    for i, (task, rows) in enumerate(sorted(tasks.items())):
        language = languages[task]
        label = TASKS.get(task.rsplit("_", 1)[0], task)
        key = f"scores-{i:02d}"
        shards[key] = rows
        index.append({"id": task, "language": language, "label": f"{label} · {language.upper()}", "shard": key})
    return index, shards


def _pack(key: str, content: bytes) -> str:
    """Only base64 enters the inert script element. No packet text is executable."""
    encoded = b64encode(gzip.compress(content, compresslevel=9, mtime=0)).decode("ascii")
    return f'<script id="block-{key}" type="application/octet-stream">{encoded}</script>'


# Keep the source charts intact. These prompts also appear above the interactive versions.
CHART_GUIDES = {
    "leaderboard-fair.svg": ("同一份清单，少看几篇会怎样？",
                             "横着读一行。先看原清单的 F1@10，再看按平均篇数和按本题篇数截短后的两列 F1。模型没有重新作答。"),
    "pr.svg": ("哪些模型选得准，哪些找得全？",
               "点越高，交上来的资料里命中比例越大。点越靠右，漏掉的参考资料越少。沿同一条实线看，可以比较保留 1 到 10 篇的差别。"),
    "task-heatmap.svg": ("同一个模型，在哪类题上更擅长？",
                         "横着看同一个模型在各项任务的 F1，竖着看同一项任务里谁的分数高。EN 是英文题，ZH 是中文题。"),
    "returned-k.svg": ("模型通常交几篇，参考清单有几篇？",
                       "看实线和虚线的高峰。比如实线在 10 篇最高、虚线在 1 篇最高，说明模型最常交满 10 篇，而题目最常只计 1 篇。"),
    "lite-full-forest.svg": ("能选的文章变多，分数怎么变？",
                            "看圆点在零线哪一侧。左侧表示从 200 篇换到 1,000 篇后 F1 下降，右侧表示上升。线段跨过零时，升降方向还不确定。"),
    "pareto-efficiency.svg": ("拿到相近的分数，谁用得更少？",
                              "在同一组里找高度相近的点。越靠左，用时、调用次数或用量越少。连线标出兼顾得分与开销的选择。"),
    "intents-compare.svg": ("模型把工具用在了哪里？",
                            "左边看全部工具，右边只看 Bash 命令。两边绿色都表示核对资料。图里先算每项任务的比例再平均，和直接数所有步骤的结果可能不同。"),
    "intent-transitions.svg": ("核对一篇后，模型会接着做什么？",
                               "从左侧找到“核对”这一行，再往右看“找候选”这一列。交叉处是核对完又去找资料的比例，只统计还有下一步的情况。"),
}


def _reading_findings(models: list[dict], tables: dict, counts: dict) -> str:
    """Answer readers' questions from the published aggregates, including partial reports."""
    articles = []

    def add(view, question, answer):
        articles.append(f'<article data-view="{view}"><h3>{question}</h3><p>{answer}</p></article>')

    if models:
        best = max(models, key=lambda row: row["f1_at_10"])
        recall = max(models, key=lambda row: row["recall_at_10"])
        rank = max(models, key=lambda row: row["ndcg_at_10"])
        add("leaderboard", "谁最能兼顾查准率和召回率？",
            f'<b>{escape(best["model"])}</b> 的 F1@10 最高，达到 <b>{pct(best["f1_at_10"])}</b>，'
            f'平均每份有效清单交 {number(best["valid_mean_k"])} 篇。'
            f'如果更怕漏掉资料，可以看 <b>{escape(recall["model"])}</b>，'
            f'它的召回率最高，达到 {pct(recall["recall_at_10"])}，平均交 {number(recall["valid_mean_k"])} 篇。')
        add("leaderboard", "谁最能把有用的资料排在前面？",
            f'<b>{escape(rank["model"])}</b> 的排序得分 nDCG@10 最高，达到 <b>{pct(rank["ndcg_at_10"])}</b>。'
            f'它平均交 {number(rank["valid_mean_k"])} 篇，F1@10 为 {pct(rank["f1_at_10"])}。'
            '把好资料排到前面能提高排序分，清单后面多交的无关资料仍会拉低 F1。')

    caps = {r["k"]: r for r in tables.get("A", {}).get("capped_prefix_metrics", [])
            if r["model"] == "all_agents" and r["task"] == r["tier"] == "all"}
    if 3 in caps and 10 in caps:
        full, short = caps[10], caps[3]
        rows = []
        for key, label in (("precision", "查准率"), ("recall", "召回率"), ("f1", "F1")):
            delta = short[key] - full[key]
            color = "negative" if delta < 0 else "positive"
            rows.append(f'<tr><th scope="row">{label}</th><td>{pct(full[key])}</td>'
                        f'<td><b>{pct(short[key])}</b></td><td class="{color}">{pp(delta)}</td></tr>')
        articles.append(f"""<article class="status-card" data-view="window">
          <div><h3>真实测试中，只留前三篇会怎样？</h3>
          <p>对 {full['executions']:,} 份 Agent 回答，只保留原清单的前 3 篇，不足 3 篇的保持原样。
          <b>{short['better_count']:,}</b> 份的 F1 提高了，<b>{short['worse_count']:,}</b> 份下降了，另有 {short['unchanged_count']:,} 份不变。</p>
          <p><b>{short['lost_all_count']:,}</b> 份回答原本至少选对一篇，截短后一篇都没选对。它们选对的资料全排在第 4 篇或更后面。</p>
          <a id="window-link" class="interactive">比较保留 1、3、5、10 篇的结果 →</a></div>
          <div><table aria-label="所有 Agent 回答截短前后的平均分">
          <thead><tr><th>平均分</th><th>原清单</th><th>前三篇</th><th>差值（百分点）</th></tr></thead>
          <tbody>{''.join(rows)}</tbody></table>
          <p class="muted">从 40% 到 45% 就是增加 5 个百分点。表中先算差，再四舍五入。</p></div>
        </article>""")

    for row in tables.get("E", {}).get("lite_full_decomposition", []):
        if row["scope"] == "all_llm_total":
            add("window", "从 200 篇里挑，换成从 1,000 篇里挑呢？",
                f'同一个 Agent 做同一道题，两份回答算一对。对比 <b>{row["pairs"]:,} 对</b>回答，'
                f'平均 F1 从 <b>{pct(row["lite_f1"])}</b> 变为 <b>{pct(row["full_f1"])}</b>。'
                f'在两份回答都有效的情况下，{row["lost_all_count"]:,} 对从至少选对一篇变成一篇也没选对，'
                f'{row["gained_from_zero_count"]:,} 对恰好相反。')

    calls = counts["accepted_calls"]
    if calls:
        inspected = counts["inspect_verify"]
        add("trajectories", "模型用工具时，有多少步在核对资料？",
            f'抽查的 {counts["annotations"]:,} 次检索共有 {calls:,} 步工具调用。'
            f'其中 <b>{inspected:,} 步（{pct(inspected / calls, 1)}）</b>在核对资料。'
            '比如打开一篇文章确认周六是否开门。用 read 打开和用 Bash 命令查看，都可能是在做这件事。')

    failures = Counter()
    for row in tables.get("F", {}).get("failure_breakdown", []):
        failures[row["category"]] += row["count"]
    if failures:
        category, count = failures.most_common(1)[0]
        reason = {"format_error": "提交格式不符合要求", "agent_error": "模型执行出错",
                  "context_limit": "内容超出上下文长度限制", "other": "其他原因"}.get(category, category)
        add("leaderboard", "没交出有效清单，怎么算分？",
            f'有 <b>{sum(failures.values()):,} 次</b>回答无效。最常见的原因是{escape(reason)}，共 {count:,} 次。'
            '这些回答的检索得分按零分算，已经花掉的时间和用量仍按记录统计。')

    review = tables.get("H", {})
    if review.get("first_choice_votes"):
        zero = {(r["task"], r["query_id"]) for r in review["all_model_zero_hits"] if r["all_model_zero_hit"]}
        add("review", "哪些题值得人工再看一眼？",
            f'把两档的有效 Agent 回答合在一起看，{len(review["first_choice_votes"]):,} 道题里有 '
            f'<b>{len(review["shared_uncredited_first"]):,} 道</b>，超过一半的回答把同一篇资料排在第一，参考清单却没收录它。'
            f'还有 <b>{len(zero):,} 道</b>题在至少一档里所有模型都没选中参考资料。两类题可能重叠，判断有无漏标还要看原文。')
    return "".join(articles)


def _reading_copy(config: dict, figures: dict, tables: dict) -> dict:
    """Pre-render the cover, findings, leaderboard and eight charts for restricted embeds."""
    models = config["models"]
    counts = config["counts"]
    total = sum(r["executions"] for r in models)
    valid = sum(r["valid"] for r in models)
    languages = Counter(t["language"] for t in config["tasks"])
    n_agents = sum(m["model_kind"] == "llm_agent" for m in models)
    scope = "、".join(f"{label} {languages[key]} 项" for key, label in (("zh", "中文"), ("en", "英文"))
                     if languages[key])
    if not scope:
        scope = f'{len(config["tasks"])} 项任务'

    labels = ("模型", "类别", "综合分", "按平均篇数", "按本题篇数", "命中数 ÷ 上限",
              "查准率", "召回率", "排序分", "平均参考篇数", "平均提交篇数", "工具调用", "用时")
    rows = []
    for row, formatted in zip(models, config["formatted"]):
        group = escape(GROUPS.get(row["model_kind"], ""))
        cells = "".join(f"<td>{formatted[k]}</td>" for k in METRICS)
        rows.append(f'<tr><td>{escape(row["model"])}</td>'
                    f'<td>{group}<small>{row["valid"]:,} / {row["executions"]:,}</small></td>{cells}</tr>')
    headings = "".join(f'<th scope="col">{label}<small>{metric}</small></th>'
                       for label, metric in zip(labels, ("", "有效 / 总次数", *METRICS.values()), strict=True))
    board = f'<thead><tr>{headings}</tr></thead><tbody>{"".join(rows)}</tbody>'
    charts = "".join(
        f'<details class="static-chart" data-figure="{name}"><summary>{CHART_GUIDES[name][0]}</summary>'
        f'<p class="chart-guide">{CHART_GUIDES[name][1]}</p>'
        f'<div class="figure">{svg}</div></details>' for name, svg in figures.items()
    )
    notes = "".join(f'<p><b>{escape(item["title"])}</b>　{escape(item["text"])}</p>'
                    for item in config["summary"] if not item.get("highlight"))
    highlights = "".join(
        f'<article data-view="{item["view"]}"><h3>{escape(item["title"])}</h3><p>{escape(item["text"])}</p></article>'
        for item in config["summary"] if item.get("highlight")
    )
    return {
        "snapshot": escape(config["snapshot"][:16]), "complete": "" if config["complete"] else "部分结果 · ",
        "models": len(models), "tasks": len(config["tasks"]), "scope": scope, "total": f"{total:,}",
        "valid": f"{valid:,}", "agents": n_agents, "baselines": len(models) - n_agents,
        "pools": config["pools"],
        "replicates": f'{config["replicates"]:,}', "seed": config["seed"],
        "findings": highlights + _reading_findings(models, tables, counts), "notes": notes, "board": board, "charts": charts,
    }


def _render_pages(output: Path, config: dict, blocks: dict, tables: dict) -> None:
    html = (WEB / "portal.html").read_text(encoding="utf-8")
    css = (WEB / "portal.css").read_text(encoding="utf-8")
    figures = {name: (output / name).read_text(encoding="utf-8") for name in CHART_TITLES}
    fields = _reading_copy(config, figures, tables)
    for field in ("board", "findings", "notes"):
        fields[field] = display_model_names(fields[field])
    # The same static markup also survives a renderer that removes every script.
    reader = re.sub(r"<!-- interactive -->.*?<!-- /interactive -->", "", html, flags=re.DOTALL)
    comparison = tool_intent_figure(tables)
    if comparison:
        write_text(output / "figures/tool-intents.svg", comparison)
        reader_chart = (
            f'<figure id="tool-intents" lang="en" class="figure panel scroll" tabindex="0">{comparison}</figure>'
            '<p class="footnote">每个模型左边的柱子列出全部工具调用。右边把抽样里的 Bash 命令放大，展示每一步想做什么。'
            '这里每次调用算一票，长轨迹的影响更大。下方的意图对比图会先分任务计算，再让每项任务各占一票。</p>'
        )
    else:
        reader_chart = ""
    reading_page = Template(reader).substitute(fields, css=css, reader_chart=reader_chart)
    write_text(output / "reader.html", reading_page)

    packed = [_pack(key, json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())
              for key, value in blocks.items()]
    for name in ("report.md", "overview.json", "coverage.json", "manifest.json"):
        packed.append(_pack(name, (output / name).read_bytes()))
    metadata = json.dumps(config, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    write_text(output / "index.html", Template(html).substitute(
        fields, css=css, reader_chart="", config=metadata, blocks="\n".join(packed),
        runtime=(WEB / "portal.js").read_text(encoding="utf-8"),
    ))


def build_portal(output: Path, overview: list[dict], tables: dict, summary: list[dict], plan: dict,
                 samples: list[dict], annotations: list[dict], annotation_coverage: list[dict],
                 coverage: dict, *, replicates: int) -> None:
    """Inline every view, preserving per-task scores and per-question trajectory access."""
    tasks, blocks = _execution_shards(tables, overview)
    semantics = tables.get("C", {})
    questions = tables.get("H", {}).get("question_index", [])
    zero = tables.get("H", {}).get("all_model_zero_hits", [])
    blocks["review"] = {"questions": questions, "zeros": [r for r in zero if r["all_model_zero_hit"]]}
    tools, index, traces = build_trajectories(plan, samples, annotations, annotation_coverage, tables)
    blocks["trajectories"] = index
    blocks.update(traces)
    slices = ["all-all"]
    for language, tier, board, subset in chart_slices(tables, annotations, tools=tools,
                                                      seed=plan["seed"], replicates=replicates):
        key = f"{language}-{tier}"
        blocks["charts-" + key] = chart_svgs(board, subset)
        slices.append(key)
    tiers = {sample["tier"] for sample in samples}
    pools = " · ".join(label for key, label in (("lite", "Lite 200 篇"), ("full", "Full 1,000 篇")) if key in tiers)
    config = {
        "snapshot": plan["snapshot_id"], "complete": coverage["complete"], "summary": summary,
        "seed": plan["seed"], "replicates": replicates, "counts": coverage["annotation_summary"],
        "models": overview, "groups": GROUPS, "metrics": METRICS,
        "modelLabels": {row["model"]: display_model_names(row["model"]) for row in overview},
        "formatted": [{k: metric_text(k, model.get(k)) for k in METRICS} for model in overview],
        "tasks": tasks, "pools": pools, "columns": ["model", *SCORES, *USAGE, "seen", "unseen", "pair"],
        "pairColumns": PAIR,
        "intents": INTENTS, "tiers": TIER_NAMES, "figures": CHART_TITLES, "slices": slices,
        "amendments": {r["sample_id"] + "/" + r["call_id"]: {"old": r["old_primary_intent"],
                                       "reason": r["amendment_rationale"], "reviewer": r["amendment_reviewer"]}
                       for r in annotations if r.get("amended")},
        "reviewCount": sum(r["shared_uncredited_first"] for r in questions),
        "reviewAvailable": "question_index" in tables.get("H", {}),
        "reliability": semantics.get("reliability", []), "strategies": semantics.get("strategy_reliability", []),
    }
    _render_pages(output, config, blocks, tables)
