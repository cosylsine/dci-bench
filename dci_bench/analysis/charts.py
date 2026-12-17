"""Deterministic report charts. Pure SVG strings from precomputed statistics, using only the standard library."""

from __future__ import annotations

from collections import Counter, defaultdict
from html import escape
from itertools import groupby
from math import ceil, cos, log10, pi, sin
from statistics import fmean

from dci_bench.models.display import display_model_names

PAPER, BG, INK, MUTED, GRID = "#fffefb", "#f6f4ee", "#1c2a26", "#6e7973", "#e2ded2"
GREEN, AMBER, BLUE, RED = "#1f6f5c", "#b0631a", "#3d5aa8", "#a4472d"
GROUPS = {
    "llm_agent": "LLM Agent", "reranker": "Reranker",
    "embedding": "Embedding", "lexical": "Lexical (BM25)",
}
GROUP_COLORS = dict(zip(GROUPS, (GREEN, BLUE, AMBER, RED)))
TASKS = {
    "argumentation": "论证", "encyclopedia": "百科", "enterprise": "企业", "finance": "金融",
    "general_qa": "问答", "legal": "法律", "medical": "医疗", "scientific": "科学",
    "software": "软件", "web": "网页",
}
INTENTS = {
    "inspect_verify": ("核对", GREEN), "discover_candidates": ("找候选", BLUE),
    "narrow_candidates": ("筛选", AMBER), "mixed": ("混合", "#839591"),
    "explore_structure": ("看结构", "#84b6a3"), "aggregate_measure": ("计量", "#d4a554"),
    "compare_rank": ("比较排序", "#8180b5"), "recover_control": ("恢复", RED),
    "other": ("其他", "#b4ac98"), "unknown": ("未知", "#d5d5d1"),
}
CHART_TITLES = {
    "pr.svg": "查准率与召回率的权衡",
    "leaderboard-fair.svg": "同一份排序，不同的返回窗口",
    "task-heatmap.svg": "各任务的 F1@10",
    "returned-k.svg": "模型返回多少篇，题目需要多少篇",
    "lite-full-forest.svg": "候选池从 200 篇增至 1,000 篇",
    "pareto-efficiency.svg": "质量与成本的 Pareto 前沿",
    "intents-compare.svg": "全部调用与 Bash 内部的意图构成",
    "intent-transitions.svg": "核对之后，下一步做什么",
}


def ordered(rows):
    order = {key: i for i, key in enumerate(GROUPS)}
    return sorted(rows, key=lambda r: (order.get(r["model_kind"], 4), -(r.get("f1_at_10") or 0), r["model"]))


def _pct(value, precision=1):
    return "—" if value is None else f"{value * 100:.{precision}f}%"


def _tip(label):
    return f"<title>{escape(str(label))}</title>" if label else ""


class _Svg:
    def __init__(self, name, subtitle, height, width=1200):
        self.width, self.height = width, height
        title = CHART_TITLES.get(name, name)
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" '
            'font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" '
            'style="font-variant-numeric:tabular-nums">',
            _tip(title), f"<desc>{escape(subtitle)}</desc>",
        ]
        self.rect(0, 0, width, height, PAPER)
        self.text(32, 37, title, size=25, bold=True)
        self.text(32, 75, subtitle, size=15, color=MUTED)
        self.line(32, 100, width - 32, 100)

    def text(self, x, y, label, *, size=14, color=INK, anchor="start", bold=False, title=None):
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" dominant-baseline="central" '
            f'fill="{color}" font-size="{size}" font-weight="{600 if bold else 400}">'
            f'{_tip(title)}{escape(str(label))}</text>'
        )

    def rect(self, x, y, w, h, fill, title=None, radius=0, stroke="none"):
        self.items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" rx="{radius}" stroke="{stroke}">{_tip(title)}</rect>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=""):
        self.poly([(x1, y1), (x2, y2)], color, width, dash)

    def poly(self, points, color, width=2, dash="", title=None):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="{coords}"'
            f'{pattern} stroke-linejoin="round" stroke-linecap="round">{_tip(title)}</polyline>'
        )

    def dot(self, x, y, radius, color, title=None, *, diamond=False, edge=PAPER):
        if diamond:
            path = f"M{x:.2f},{y-radius:.2f}l{radius},{radius} -{radius},{radius} -{radius},-{radius}z"
            shape = f'path d="{path}"'
        else:
            shape = f'circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}"'
        tag = shape.split()[0]
        self.items.append(f'<{shape} fill="{color}" stroke="{edge}" stroke-width="1.3">{_tip(title)}</{tag}>')

    def finish(self):
        return display_model_names("\n".join([*self.items, "</svg>", ""]))


def _badges(svg, marks, bounds):
    """Keep the true data point fixed. Move only its numbered key and leader."""
    left, top, right, bottom = bounds
    occupied = []
    for number, x, y, color, title, diamond in marks:
        for radius in range(19, 210, 9):
            for step in range(16):
                angle = (step * 5 - 2) * pi / 8
                px, py = x + radius * cos(angle), y + radius * sin(angle)
                if not (left + 13 <= px <= right - 13 and top + 13 <= py <= bottom - 13):
                    continue
                if any((px-a)**2 + (py-b)**2 < 24**2 for a, b in occupied):
                    continue
                if any((px-a)**2 + (py-b)**2 < 15**2 for _, a, b, *_ in marks):
                    continue
                break
            else:
                continue
            break
        occupied.append((px, py))
        svg.line(x, y, px, py, color, 1)
        svg.dot(px, py, 10, PAPER, title, edge=color)
        svg.text(px, py, number, color=color, anchor="middle", size=11, bold=True, title=title)
    for _, x, y, color, title, diamond in marks:
        svg.dot(x, y, 6 if diamond else 4.5, color, title, diamond=diamond)


def _pr(board, curve):
    svg = _Svg("pr.svg", "实线为基线前 1–10 篇，菱形为 Agent 实际清单。虚线是平均 P 与平均 R 的调和均值，和逐题 F1 的平均值不同。", 737)
    x0, x1, y0, y1 = 90, 754, 151, 651
    svg.text(x0, 121, "Precision（%）", bold=True)
    svg.text((x0+x1)/2, 703, "Recall（%）", anchor="middle", bold=True)
    for i in range(6):
        x, y = x0 + (x1-x0)*i/5, y1 - (y1-y0)*i/5
        svg.line(x, y0, x, y1)
        svg.line(x0, y, x1, y)
        svg.text(x, y1+20, i*20, anchor="middle", color=MUTED, size=13)
        svg.text(x0-16, y, i*20, anchor="end", color=MUTED, size=13)
    for level in (0.2, 0.4, 0.6, 0.8):
        first = level/(2-level)
        points = [(x0+(x1-x0)*first, y0)]
        for i in range(1, 201):
            recall = first + (1-first)*(i/200)**2
            precision = level*recall / (2*recall-level)
            points.append((x0+(x1-x0)*recall, y1-(y1-y0)*precision))
        svg.poly(points, "#a6b2aa", 1.3, "5 5", f"等高线 F1 = {level:.1f}")
    svg.text(796, 123, "模型", bold=True)
    svg.text(1088, 123, "P", anchor="end", bold=True)
    svg.text(1164, 123, "R", anchor="end", bold=True)
    cells = defaultdict(list)
    for row in curve:
        cells[row["model"], row["k"], row["task"]].append(row)
    by_cutoff = defaultdict(list)
    for (model, cutoff, _), group in cells.items():
        count = sum(r["executions"] for r in group)
        by_cutoff[model, cutoff].append({
            key: sum(r[key] * r["executions"] for r in group) / count for key in ("precision", "recall")
        })
    baseline_colors = iter(("#3d5aa8", "#67589d", "#2d7195", "#b0631a", "#82612b", "#cb8b32", RED))
    row_height = min(32, (644 - 128) / max(len(board), 1))
    marks = []
    for n, row in enumerate(board, 1):
        agent = row["model_kind"] == "llm_agent"
        model = row["model"]
        color = GREEN if agent else next(baseline_colors, BLUE)
        p, r = row.get("precision_at_10"), row.get("recall_at_10")
        y = 128 + row_height * n
        svg.dot(807, y, 10, color)
        svg.text(807, y, n, size=11, color=PAPER, anchor="middle", bold=True)
        svg.text(827, y, model, size=12.8)
        svg.text(1088, y, _pct(p), size=13, anchor="end")
        svg.text(1164, y, _pct(r), size=13, anchor="end")
        if p is None or r is None:
            continue
        if not agent:
            points = []
            for k in range(1, 11):
                values = by_cutoff[model, k]
                if not values:
                    continue
                pk = fmean(v["precision"] for v in values)
                rk = fmean(v["recall"] for v in values)
                x, py = x0+(x1-x0)*rk, y1-(y1-y0)*pk
                points.append((x, py))
                svg.dot(x, py, 2.8, color, f"{model} · 前 {k} 篇 · P {_pct(pk, 2)} · R {_pct(rk, 2)}")
            svg.poly(points, color, 1.8, title=model)
        title = f"{model} · P {_pct(p, 2)} · R {_pct(r, 2)}"
        marks.append((n, x0+(x1-x0)*r, y1-(y1-y0)*p, color, title, agent))
    _badges(svg, marks, (x0, y0, x1, y1))
    svg.line(796, 666, 1166, 666)
    svg.text(796, 693, "等高线从左下至右上为 0.2、0.4、0.6、0.8。", size=14, color=MUTED)
    return svg.finish()


def _fair(board):
    groups = [(kind, list(rows)) for kind, rows in groupby(board, key=lambda row: row["model_kind"])]
    height = 173 + 34*len(groups) + 36*len(board)
    svg = _Svg("leaderboard-fair.svg", "各列统一为 0–100%，按任务等权。Oracle-K F1 和 R-Precision 分列，短清单上二者可能不同。", height)
    metrics = (("f1_at_10", "F1@10", GREEN), ("f1_at_avg_k", "F1@Avg-K", BLUE),
               ("oracle_k_f1", "Oracle-K F1", AMBER), ("r_precision", "R-Precision", "#91643a"),
               ("ndcg_at_10", "nDCG@10", "#426c81"))
    svg.text(34, 128, "模型", bold=True)
    for i, (_, name, color) in enumerate(metrics):
        svg.text(304+175*i, 128, name, color=color, bold=True)
    y = 153
    for kind, rows in groups:
        svg.rect(25, y, 1150, 29, BG, radius=5)
        svg.text(35, y+14, GROUPS.get(kind, kind), bold=True, color=GROUP_COLORS.get(kind, INK))
        y += 34
        for row in rows:
            svg.text(34, y+16, row["model"], size=14)
            for i, (field, name, color) in enumerate(metrics):
                x, value = 304+175*i, row.get(field)
                svg.rect(x, y+10, 103, 12, BG, radius=2)
                title = f'{row["model"]} · {name} {_pct(value, 2)}'
                if value is not None:
                    svg.rect(x, y+10, 103*value, 12, color, title, radius=2)
                svg.text(x+151, y+16, _pct(value), anchor="end", size=13, title=title)
            y += 36
    return svg.finish()


def _heat(value):
    if value is None:
        return BG, MUTED
    scale = min(1.0, max(0.0, value))
    start, end = (246, 244, 238), (24, 95, 78)
    rgb = tuple(round(a + (b-a)*scale) for a, b in zip(start, end))
    return "#%02x%02x%02x" % rgb, PAPER if scale >= 0.66 else INK


def _heatmap(board, scored):
    by_cell = defaultdict(list)
    languages = {}
    for row in scored:
        by_cell[row["model"], row["task"]].append(row["f1_at_10"])
        languages[row["task"]] = row.get("language") or row["task"].rsplit("_", 1)[-1]
    tasks = sorted(languages, key=lambda task: (languages[task], task))
    width = max(1200, 350 + len(tasks)*49)
    svg = _Svg("task-heatmap.svg", "单元格为全样本 F1（%），无效回答计零。右侧为任务等权均值，末行为每个任务的模型均值。", 282+34*len(board), width)
    dx = (width-351)/max(1, len(tasks))
    x0 = 262
    index = 0
    for language, group in groupby(tasks, key=languages.get):
        names = list(group)
        x = x0 + index*dx
        svg.rect(x, 117, len(names)*dx-3, 29, BG, radius=3)
        label = {"en": "英文 · EN", "zh": "中文 · ZH"}.get(language, language)
        svg.text(x+len(names)*dx/2, 131, label, anchor="middle", color=GREEN, bold=True)
        index += len(names)
    svg.text(32, 168, "模型", bold=True)
    for i, task in enumerate(tasks):
        base = task.rsplit("_", 1)[0]
        svg.text(x0+(i+.5)*dx, 168, TASKS.get(base, base[:4]), anchor="middle", size=13, title=task)
    svg.text(width-53, 168, "均值", anchor="middle", bold=True)
    column_values = defaultdict(list)
    for j, row in enumerate(board):
        y = 190 + j*34
        svg.rect(24, y+5, 4, 22, GROUP_COLORS.get(row["model_kind"], MUTED), radius=2)
        svg.text(35, y+15, row["model"], size=13.5)
        for i, task in enumerate(tasks):
            values = by_cell[row["model"], task]
            value = fmean(values) if values else None
            if value is not None:
                column_values[task].append(value)
            bg, fg = _heat(value)
            x = x0+i*dx
            title = f'{row["model"]} · {task} · {_pct(value, 2)}'
            svg.rect(x, y, dx-2, 31, bg, title, 3)
            svg.text(x+(dx-2)/2, y+15, _pct(value).rstrip("%"), size=13, anchor="middle", color=fg, title=title)
        svg.text(width-53, y+15, _pct(row.get("f1_at_10")).rstrip("%"), size=14, anchor="middle", color=GREEN, bold=True)
    y = 190+len(board)*34
    svg.text(35, y+16, "模型均值", bold=True)
    for i, task in enumerate(tasks):
        values = column_values[task]
        svg.text(x0+(i+.5)*dx-1, y+16, _pct(fmean(values) if values else None).rstrip("%"),
                 size=13, anchor="middle", bold=True)
    svg.line(28, y+39, width-28, y+39)
    svg.text(32, y+64, "F1@10", color=MUTED)
    for i in range(6):
        color, _ = _heat(i/5)
        svg.rect(116+83*i, y+56, 20, 16, color, radius=2)
        svg.text(142+83*i, y+64, f"{20*i}%", size=12)
    for j, (kind, name) in enumerate(GROUPS.items()):
        svg.rect(width-568+139*j, y+57, 5, 14, GROUP_COLORS[kind])
        svg.text(width-556+139*j, y+64, name, size=13)
    return svg.finish()


def _returned(board, scored):
    agents = [r for r in board if r["model_kind"] == "llm_agent"]
    height = 170 + max(1, ceil(len(agents)/3))*212
    svg = _Svg("returned-k.svg", "实线为有效回答的返回篇数分布，虚线为同批题目的 gold 篇数分布。横轴是篇数 K，纵轴是该篇数的占比。", height)
    gold = {}
    counts = defaultdict(Counter)
    for row in scored:
        gold[row["task"], row.get("query_id")] = row["gold_k"]
        if row["valid_k"] is not None:
            counts[row["model"]][row["valid_k"]] += 1
    gold_counts = Counter(gold.values())
    if gold:
        svg.text(32, 125, f"Avg. Gold K  {fmean(gold.values()):.2f} 篇    ·    {len(gold):,} 道去重题", bold=True)
    svg.line(752, 125, 786, 125, GREEN, 3)
    svg.text(796, 125, "有效回答", size=13)
    svg.line(938, 125, 972, 125, AMBER, 2, "5 4")
    svg.text(982, 125, "题库 gold", size=13)
    for i, row in enumerate(agents):
        x0, y0 = 73+(i % 3)*385, 202+(i//3)*212
        series = counts[row["model"]]
        avg = row["valid_mean_k"]
        svg.text(x0-34, y0-33, row["model"], bold=True, size=15)
        svg.text(x0+308, y0-33, f"Avg. K  {avg:.2f}" if avg is not None else "无有效回答",
                 anchor="end", color=GREEN, size=13)
        for p in (0, .5, 1):
            y = y0 + 123*(1-p)
            svg.line(x0, y, x0+306, y)
            svg.text(x0-10, y, _pct(p, 0), color=MUTED, anchor="end", size=12)
        for k in range(1, 11):
            svg.text(x0+34*(k-1), y0+141, k, color=MUTED, size=12, anchor="middle")
        for name, values, color, dash in (("gold", gold_counts, AMBER, "5 4"), (row["model"], series, GREEN, "")):
            if not values:
                continue
            total = sum(values.values())
            points = []
            for k in range(1, 11):
                fraction = values[k]/total
                x = x0+34*(k-1)
                y = y0 + 123*(1-fraction)
                points.append((x, y))
            svg.poly(points, color, 2.4 if not dash else 1.8, dash)
            for k, (x, y) in enumerate(points, 1):
                svg.dot(x, y, 3.5, color, f"{name} · {k} 篇 · {values[k]:,}/{total:,} · {_pct(values[k]/total, 2)}")
    if not agents:
        svg.text(32, 200, "该范围没有 Agent 回答。", color=MUTED)
    return svg.finish()


def _forest(board, decomposition):
    intervals = {r["model"]: r for r in decomposition if r["scope"] == "model_total"}
    svg = _Svg("lite-full-forest.svg", "横轴为 Full − Lite 的 F1 变化（百分点）。线段是 95% 题组聚簇区间。砖红表示整个区间低于零，未校正多重比较。", 213+35*len(board))
    limit = max([1, *(abs(x)*100 for r in intervals.values() for x in r["interval_95"] if x is not None)])
    bound = max(2, ceil(limit/2)*2)
    x0, x1, top, bottom = 284, 891, 147, 151+35*len(board)
    svg.text(33, 123, "模型", bold=True)
    svg.text(1166, 123, "变化与 95% 区间（百分点）", anchor="end", bold=True)
    for i in range(-2, 3):
        x = (x0+x1)/2 + i*(x1-x0)/4
        svg.line(x, top, x, bottom, MUTED if i == 0 else GRID, 1.6 if i == 0 else 1)
        svg.text(x, bottom+21, str(int(bound*i/2)), anchor="middle", size=13, color=MUTED)
    svg.text((x0+x1)/2, bottom+43, "← 下降                         上升 →", size=13, anchor="middle", color=MUTED)
    for i, row in enumerate(board):
        model, y = row["model"], top+19+i*35
        svg.text(33, y, model, size=14)
        interval = intervals.get(model)
        if not interval or None in interval["interval_95"]:
            svg.text(1166, y, "无可用配对区间", anchor="end", color=MUTED, size=13)
            continue
        low, high = interval["interval_95"]
        estimate = interval["f1_delta"]
        color = RED if high < 0 else GREEN if low > 0 else MUTED
        a, x, b = [(x0+x1)/2 + n*100*(x1-x0)/(2*bound) for n in (low, estimate, high)]
        label = f"{estimate*100:+.2f}  [{low*100:+.2f}, {high*100:+.2f}]"
        svg.line(a, y, b, y, color, 2)
        svg.line(a, y-5, a, y+5, color, 1.7)
        svg.line(b, y-5, b, y+5, color, 1.7)
        svg.dot(x, y, 5.5, color, f"{model} · {label} 个百分点 · {interval['pairs']:,} 对")
        svg.text(1166, y, label, anchor="end", color=color, bold=high < 0, size=14)
    return svg.finish()


def _pareto(board, frontier):
    height = 852 + ceil(len(board)/4)*31
    svg = _Svg("pareto-efficiency.svg", "越靠左上，成本越低、质量越高。按计时边界分组连线，绿色菱形为 Agent，蓝色圆点为基线。无成本记录的模型不参与该面板。", height)
    identity = {row["model"]: i for i, row in enumerate(board, 1)}
    panels = (
        ("wall_seconds_mean", "ndcg_at_10", "nDCG@10", "平均墙钟时间（秒，对数轴）"),
        ("wall_seconds_mean", "f1_at_10", "F1@10", "平均墙钟时间（秒，对数轴）"),
        ("request_output_tokens_mean", "f1_at_10", "F1@10", "平均输出 token 数"),
        ("mean_calls", "f1_at_10", "F1@10", "平均工具调用次数"),
    )
    for i, (cost, quality, ylabel, xlabel) in enumerate(panels):
        x0, y0 = 86+(i % 2)*580, 159+(i//2)*346
        x1, y1 = x0+488, y0+230
        svg.text(x0, y0-32, f"{ylabel}（%）", bold=True)
        rows = [r for r in frontier if r["cost_metric"] == cost and r["quality_metric"] == quality
                and r["is_pareto_optimal"] is not None and r["model"] in identity]
        if not rows:
            svg.text(x0, y0+60, "无可比成本观测。", color=MUTED)
            continue
        maximum = max(r["cost"] for r in rows)
        if cost == "wall_seconds_mean" and min(r["cost"] for r in rows) > 0:
            lower = int(log10(min(r["cost"] for r in rows))//1)
            upper = max(lower+1, ceil(log10(maximum)))
            ticks = [(n, f"{10.0**n:g}") for n in range(lower, upper+1)]
            transform = log10
        else:
            unit = 10**max(0, int(log10(max(1, maximum/4))))
            step = next(n*unit for n in (1, 2, 2.5, 3, 4, 5, 8, 10) if n*unit >= maximum/4)
            upper = step*4
            lower = 0
            ticks = [(step*n, f"{step*n:,g}") for n in range(5)]
            transform = float
            xlabel = xlabel.replace("秒，对数轴", "秒")
        svg.text((x0+x1)/2, y1+46, xlabel, anchor="middle", color=MUTED)
        max_y = max(.2, ceil(max(r["quality"] for r in rows)*5)/5)
        for j in range(5):
            y = y1-j*(y1-y0)/4
            svg.line(x0, y, x1, y)
            svg.text(x0-13, y, f"{max_y*j*25:.0f}", anchor="end", color=MUTED, size=12)
        for value, label in ticks:
            x = x0+(x1-x0)*(value-lower)/(upper-lower)
            svg.line(x, y0, x, y1)
            svg.text(x, y1+19, label, anchor="middle", color=MUTED, size=12)
        marks = []
        fronts = defaultdict(list)
        for row in rows:
            x = x0+(x1-x0)*(transform(row["cost"])-lower)/(upper-lower)
            y = y1-(y1-y0)*row["quality"]/max_y
            agent = row["comparison_group"] == "agent"
            color = GREEN if agent else BLUE
            title = f'{row["model"]} · {xlabel} {row["cost"]:,.3f} · {ylabel} {_pct(row["quality"], 2)}'
            if row["is_pareto_optimal"]:
                fronts[color].append((x, y))
                title += " · 位于前沿"
            marks.append((identity[row["model"]], x, y, color, title, agent))
        for color, points in fronts.items():
            if len(points) > 1:
                svg.poly(sorted(points), color, 2.3, title="该组观测到的 Pareto 前沿")
        _badges(svg, marks, (x0, y0, x1, y1))
    svg.line(32, 810, 1168, 810)
    for i, row in enumerate(board):
        x, y = 47 + (i % 4)*287, 842 + (i//4)*31
        color = GREEN if row["model_kind"] == "llm_agent" else BLUE
        svg.dot(x, y, 10, color)
        svg.text(x, y, i+1, size=11, color=PAPER, bold=True, anchor="middle")
        svg.text(x+18, y, row["model"], size=13)
    return svg.finish()


def tool_intent_figure(tables):
    """Compare full tool counts with the sampled Bash intent mix, weighting each call equally."""
    names = {
        "gpt-6.1-terra": ("GPT-6.1 Terra", "Terra"),
        "gpt-6-luna": ("GPT-6 Luna", "Luna"),
        "qwen3.8-flash": ("Qwen3.8-Flash", "Flash"),
        "MiniCPM5-15B-A2.5B": ("MiniCPM5-15B-A2.5B", "MiniCPM5"),
        "Qwen3.8-27B": ("Qwen3.8-27B", "Qwen3.8-27B"),
        "Qwen4-35B-A3B": ("Qwen4-35B-A3B", "Qwen4-35B"),
        "Qwen3.6-35B-A3B": ("Qwen3.6-35B-A3B", "Qwen3.6-35B"),
        "gemma-4-31B-it": ("Gemma-4-31B-it", "Gemma-31B"),
        "gemma-4-E4B-it": ("Gemma-4-E4B-it", "Gemma-E4B"),
        "deepseek-v4.1-flash-1017-tokenplus-low": ("DS 1017 Low", "1017 Low"),
        "deepseek-v4.1-flash-1017-tokenplus": ("DS 1017 High", "1017 High"),
        "deepseek-v4.1-flash-1017-tokenplus-1-max": ("DS 1017 Max", "1017 Max"),
        "deepseek-v4.1-flash-1214-tokenplus": ("DS 1214 High", "1214 High"),
        "glm-5.3-flash-tokenplus-1-low": ("GLM 5.3 Flash Low", "GLM 5.3 Low"),
        "glm-5.3-flash": ("GLM 5.3 Flash High", "GLM 5.3 High"),
        "glm-5.3-flash-tokenplus-1-max": ("GLM 5.3 Flash Max", "GLM 5.3 Max"),
    }
    tools = [
        ("bash", "Bash", "", "#f6a26c"),
        ("read", "Read", "", "#9dc9e7"),
        ("other", "Other tools", "", "#909da8"),
    ]
    intents = [
        ("discover_candidates", "Candidate Discovery", "rg -il", "#ed958b"),
        ("inspect_verify", "Document Inspection", "cat d004708.md", "#f2b079"),
        ("mixed", "Mixed Intents", "head …; rg -il …", "#f2cf77"),
        ("narrow_candidates", "Candidate Filtering", "grep -v -E", "#cdcf7c"),
        ("explore_structure", "Corpus Exploration", "ls", "#a9ca80"),
        ("recover_control", "Error Recovery and Cleanup", "command -v", "#76c9a3"),
        ("aggregate_measure", "Counting and Aggregation", "wc -l", "#70bdbd"),
        ("compare_rank", "Comparison and Ranking", "sort -nr", "#83b0d1"),
        ("other", "Other", "echo ok", "#af9ecc"),
    ]
    semantics = tables.get("C", {})
    scope = next((r for r in semantics.get("sampling_representativeness", []) if r["task"] == "__all__"), None)
    calls = defaultdict(Counter)
    bash = defaultdict(Counter)
    for row in tables.get("B", {}).get("tool_by_model", []):
        tool = row["tool"] if row["tool"] in ("bash", "read") else "other"
        calls[row["model"]][tool] += row["call_count"]
    models = {key: value for key, value in names.items() if calls.get(key)}
    for key in sorted(calls.keys() - models.keys()):
        models[key] = (key, key)
    labeled_calls = 0
    for row in semantics.get("intent_by_tool_model", []):
        if row["model"] in models:
            labeled_calls += row["call_count"]
            if row["tool"] == "bash":
                bash[row["model"]][row["primary_intent"]] = row["call_count"]
    if not models or not scope or any(not calls[m].total() or not bash[m].total() for m in models):
        return None

    total_calls = sum(calls[m].total() for m in models)
    total_bash = sum(bash[m].total() for m in models)
    if any(values["unknown"] for values in bash.values()):
        intents.append(("unknown", "Unknown", "", "#d5d5d1"))
    page_width = max(1666, 46 + 180 * len(models))
    footer = 1036 + 30 * (len(intents) - 9)
    svg = _Svg(f"Tool Calls and Bash Intents Across {len(models)} Language Models",
               f"Left bars show all {total_calls:,} tool calls. Ribbons expand the Bash share into the intent mix "
               f"of {total_bash:,} sampled Bash calls. Each bar totals 100%. Counts appear below the bars.",
               footer + 44, page_width)
    top, bottom, width = 161, 495, 58
    height = bottom - top
    for i, (model, (name, _)) in enumerate(models.items()):
        center = 113 + 180*i
        svg.text(center, 130, name, size=13 if len(name) > 21 else 15, bold=True, anchor="middle")
        bash_share = calls[model]["bash"] / calls[model].total()
        for x, heading, rows, counts in [
            (center-81, "Tools", tools, calls[model]),
            (center+23, "Intents", intents, bash[model]),
        ]:
            svg.text(x+width/2, 518, heading, size=16, anchor="middle", bold=True)
            svg.text(x+width/2, 541, f"{counts.total():,}", size=15, color=MUTED, anchor="middle")
            y = bottom
            for key, label, _, color in rows:
                share = counts[key] / counts.total()
                if not share:
                    continue
                h = share * height
                tip = f"{name} · {label} · {counts[key]:,} / {counts.total():,}"
                svg.rect(x, y-h, width, h, color, title=tip)
                if y < bottom:
                    svg.line(x, y, x+width, y, PAPER, width=0.6)
                if h >= 17:
                    svg.text(x+width/2, y-h/2, _pct(share), size=14, bold=True, anchor="middle")
                if rows is intents:
                    # Scale the sampled breakdown to the height of the full Bash segment on the left.
                    left, right = center-20, center+20
                    low = bottom - (bottom-y) * bash_share
                    high = low - h * bash_share
                    svg.items.append(
                        f'<path d="M{left},{low:.2f} C{center},{low:.2f} {center},{y:.2f} {right},{y:.2f} '
                        f'V{y-h:.2f} C{center},{y-h:.2f} {center},{high:.2f} {left},{high:.2f} Z" '
                        f'fill="{color}" fill-opacity=".60">{_tip(tip)}</path>'
                    )
                y -= h

    columns = [493 + (page_width - 586)*i/max(1, len(models)-1) for i in range(len(models))]
    for y, heading, queries, rows, counts in [
        (589, "Tool Call Distribution", f"{scope['full_query_count']:,} queries", tools, calls),
        (741, "Bash Intent Distribution", f"{scope['sample_query_count']:,} sampled queries", intents, bash),
    ]:
        svg.text(32, y, heading, size=19, bold=True)
        svg.text(274, y, queries, size=15, color=MUTED)
        for x, (_, short) in zip(columns, models.values()):
            svg.text(x, y, short, size=16, anchor="middle", bold=True)
        svg.line(32, y+18, page_width-32, y+18, "#b9c4bf")
        for i, (key, label, example, color) in enumerate(rows):
            cy = y + 36 + 30*i
            if i % 2:
                svg.rect(32, cy-15, page_width-64, 30, "#f4f5f3")
            svg.rect(36, cy-7, 14, 14, color, radius=2)
            svg.text(60, cy, label, size=16, bold=True)
            if example:
                svg.text(304, cy, example, color=MUTED, size=14)
            for x, model in zip(columns, models):
                values = counts[model]
                share = values[key] / values.total()
                svg.text(x, cy, "<0.1%" if 0 < share < .0005 else _pct(share), anchor="middle", size=17,
                         title=f"{model} · {label} · {values[key]:,} / {values.total():,}")

    svg.line(32, footer, page_width-32, footer)
    svg.text(32, footer+20, f"Lite and Full combined  ·  {scope['full_count']:,} trajectories overall  ·  "
             f"{scope['sample_count']:,} annotated trajectories with {labeled_calls:,} calls  ·  "
             "Only annotated Bash calls enter the intent distribution. Commands are illustrative.", size=15, color=MUTED)
    return svg.finish()


def _intents(board, semantics):
    agents = [r for r in board if r["model_kind"] == "llm_agent"]
    height = 355 + max(1, len(agents))*44
    svg = _Svg("intents-compare.svg", "按任务等权，每个条形合计 100%。右栏仅用各任务的 Bash 调用作分母。条内标注核对占比，悬停查看其他意图。", height)
    all_rows, bash_rows = defaultdict(dict), defaultdict(dict)
    for row in semantics.get("intent_by_model", []):
        all_rows[row["model"]][row["primary_intent"]] = row["task_equal_fraction"]
    for row in semantics.get("intent_by_tool_model", []):
        if row["tool"] == "bash":
            bash_rows[row["model"]][row["primary_intent"]] = row["task_equal_fraction"]
    for x, label in [(32, "Agent"), (245, "全部工具"), (715, "仅 Bash")]:
        svg.text(x, 129, label, bold=True, size=16)
    for i, row in enumerate(agents):
        y = 166 + i*44
        model = row["model"]
        svg.text(32, y, model)
        for origin, values in ((245, all_rows[model]), (715, bash_rows[model])):
            if not values:
                svg.text(origin, y, "该范围无标注调用", color=MUTED, size=13)
                continue
            x = origin
            for key, (label, color) in INTENTS.items():
                fraction = values.get(key) or 0
                if not fraction:
                    continue
                width = fraction*444
                title = f"{model} · {label} · {key} · {_pct(fraction, 2)}"
                svg.rect(x, y-13, width, 26, color, title)
                if key == "inspect_verify" and width >= 51:
                    svg.text(x+width/2, y, _pct(fraction), size=13, color=PAPER, anchor="middle", bold=True, title=title)
                x += width
    y0 = 174 + max(1, len(agents))*44
    svg.line(32, y0, 1168, y0)
    for i, (key, (name, color)) in enumerate(INTENTS.items()):
        x, y = 33+229*(i % 5), y0+35+(i//5)*65
        svg.rect(x, y-7, 14, 14, color, radius=2)
        svg.text(x+22, y, name, bold=True)
        svg.text(x+22, y+24, key, color=MUTED, size=13)
    if not agents:
        svg.text(32, 165, "该范围没有 Agent 回答。", color=MUTED)
    return svg.finish()


def _transitions(semantics):
    svg = _Svg("intent-transitions.svg", "行是当前意图，列是下一步。数值为条件概率（%），分母为该行存在下一步的调用。琥珀框标出核对后回搜，轨迹之间不连线。", 812)
    values = {(r["from_intent"], r["to_intent"]): r for r in semantics.get("transitions", [])}
    observed = {a for a, _ in values}
    svg.text(33, 137, "当前意图  ↓", bold=True)
    svg.text(33, 164, "下一步  →", color=MUTED)
    for i, (intent, (label, _)) in enumerate(INTENTS.items()):
        x, y = 252+90*i, 209+55*i
        svg.text(x, 151, label, size=14, anchor="middle", bold=True, title=intent)
        svg.text(32, y, label, size=14, bold=True, title=intent)
        svg.text(32, y+18, intent, size=12.5, color=MUTED)
    for i, left in enumerate(INTENTS):
        for j, right in enumerate(INTENTS):
            x, y = 252+90*j, 216+55*i
            row = values.get((left, right), {})
            value = row.get("conditional_probability", 0 if left in observed else None)
            title = f'{left} → {right} · {row.get("count", 0):,} 次 · {_pct(value, 2)}'
            loop = left == "inspect_verify" and right in ("discover_candidates", "narrow_candidates")
            bg, fg = _heat(value**.5 if value is not None else None)
            if loop:
                svg.rect(x-44, y-26, 88, 52, AMBER, radius=5)
            svg.rect(x-41, y-23, 82, 46, bg, title, 3)
            svg.text(x, y, _pct(value).rstrip("%"), anchor="middle", color=fg, bold=loop, title=title)
    svg.text(32, 770, "从浅至深", color=MUTED)
    for i, p in enumerate((0, .05, .1, .2, .4, .6, .8, 1)):
        svg.rect(132+86*i, 762, 23, 16, _heat(p**.5)[0], radius=2)
        svg.text(162+86*i, 770, _pct(p, 0), size=13)
    svg.text(1165, 770, "—  该意图无可观察的后继步骤", anchor="end", size=13, color=MUTED)
    return svg.finish()


def chart_svgs(overview, tables):
    """Render one coherent slice. The portal embeds the same bytes for its default view."""
    board = ordered(overview)
    scored = tables.get("A", {}).get("execution_scores", [])
    semantics = tables.get("C", {})
    return {
        "pr.svg": _pr(board, tables.get("A", {}).get("baseline_pr_curve", [])),
        "leaderboard-fair.svg": _fair(board),
        "task-heatmap.svg": _heatmap(board, scored),
        "returned-k.svg": _returned(board, scored),
        "lite-full-forest.svg": _forest(board, tables.get("E", {}).get("lite_full_decomposition", [])),
        "pareto-efficiency.svg": _pareto(board, tables.get("F", {}).get("pareto_frontier", [])),
        "intents-compare.svg": _intents(board, semantics),
        "intent-transitions.svg": _transitions(semantics),
    }
