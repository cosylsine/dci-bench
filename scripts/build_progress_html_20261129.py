#!/usr/bin/env python3
"""Generate standalone HTML progress page docs/project-progress-20261129/index.html from verified JSON."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_PATH = ROOT / "results/analysis/test16-round2-20261129/comparison.json"
OUTPUT_HTML = ROOT / "docs/project-progress-20261129/index.html"

TASK_META = [
    ("argumentation", "论证检索", "en", "argumentation_en", "gapfill_arguana_en", "ArguAna · 辩论反驳检索", "1–1", True, "已完成 16 项正式评测"),
    ("argumentation", "论证检索", "zh", "argumentation_zh", "gapfill_cedar_zh_v2", "CEDAR-zh v2 · 中文辩论证据", "1–8", True, "已完成 16 项正式评测"),
    ("enterprise", "企业知识", "en", "enterprise_en", "wixqa_expertwritten", "WixQA ExpertWritten · 客服/帮助文档", "1–3", True, "已完成 16 项正式评测"),
    ("enterprise", "企业知识", "zh", "enterprise_zh", "gapfill_cfqa_enterprise_zh", "CFQA 年报检索（低区分度，待替换）", "1–4", False, "BM25 Dev 召回 90%；已审计 AIOps 中兴文档页级改造方案，待正式补标"),
    ("finance", "金融", "en", "finance_en", "domain_fiqa_test", "FiQA · 英文金融问答语料", "1–10", True, "已完成 16 项正式评测"),
    ("finance", "金融", "zh", "finance_zh", "r4_rawqa_hc3_zh_finance", "HC3-zh Finance · 中文金融问答", "1–6", True, "已完成 16 项正式评测"),
    ("general_qa", "通用问答", "en", "general_qa_en", "gapfill_beir_quora_exact_dedup", "BEIR Quora（精确去重版）", "1–6", True, "已完成 16 项正式评测"),
    ("general_qa", "通用问答", "zh", "general_qa_zh", "r4_rawqa_hc3_zh_open_qa", "HC3-zh OpenQA · 中文开放问答", "1–3", True, "已完成 16 项正式评测"),
    ("legal", "法律", "en", "legal_en", "gapfill_privacyqa_legal_en", "PrivacyQA · 隐私条款句子检索", "1–10", True, "已完成 16 项正式评测（pos10 新源）"),
    ("legal", "法律", "zh", "legal_zh", "gapfill_stard_legal_zh", "STARD · 中文法条咨询检索", "1–7", True, "已完成 16 项正式评测（pos10 新源）"),
    ("medical", "医疗", "en", "medical_en", "gapfill_medquad_rawqa", "MedQuAD · 英文医疗权威问答", "1–1", True, "已完成 16 项正式评测"),
    ("medical", "医疗", "zh", "medical_zh", "gapfill_mteb_cmedqa_retrieval", "cMedQA Retrieval · 中文医疗检索", "1–9", True, "已完成 16 项正式评测"),
    ("scientific", "科研", "en", "scientific_en", "domain_qasper_dev_fullcorpus", "QASPER FullCorpus · 英文学术论文", "1–1", True, "已完成 16 项正式评测"),
    ("scientific", "科研", "zh", "scientific_zh", "r4_rawqa_csl_zh", "CSL-zh 摘要检索（低区分度，待替换）", "1–1", False, "BM25 Dev 召回 100%；已完成 NeuCLIRTech 中文科研预审流程 smoke 验证"),
    ("software", "软件技术", "en", "software_en", "gapfill_android_en", "Android / SE StackExchange · 英文技术", "1–7", True, "已完成 16 项正式评测"),
    ("software", "软件技术", "zh", "software_zh", "gapfill_t2ranking_software_zh", "T2Ranking Software · 中文软件问答", "1–6", True, "已完成 16 项正式评测"),
    ("web", "网页检索", "en", "web_en", "gapfill_browsecomp_plus_en", "BrowseComp-Plus · 多跳复杂网页", "2–10", True, "已完成 16 项正式评测"),
    ("web", "网页检索", "zh", "web_zh", "gapfill_mteb_duretrieval", "DuRetrieval · 中文网页搜索", "1–10", True, "已完成 16 项正式评测"),
    ("encyclopedia", "百科", "en", "encyclopedia_en", "gapfill_mlqa_en", "MLQA-en（低区分度，替换已构池）", "1–1", False, "MuSiQue 新池（21,100 篇）2026-11-28 完成 BM25 Dev 验收（R@10 100%→53–62%）"),
    ("encyclopedia", "百科", "zh", "encyclopedia_zh", "qa_cmrc2018_zh", "CMRC2018（低区分度，替换已构池）", "1–1", False, "MIRACL-zh 新池（493 万篇）2026-11-28 完成 BM25 Dev 验收（R@10 100%→17–29%）"),
]

SYSTEM_COLORS = {
    "Qwen3.8-27B": "#176b56",
    "Gemma-4-31B-it": "#b45309",
    "Qwen3.6-35B-A3B": "#2563eb",
    "BM25": "#64748b",
}

SYSTEM_DISPLAY = [
    ("Qwen3.8-27B", "Qwen3.8-27B", "Dense · 27B · Think(med)"),
    ("Gemma-4-31B-it", "Gemma-4-31B-it", "Dense · 31B · Think"),
    ("Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", "MoE · 35B-A3B · Think"),
    ("BM25", "BM25", "Lexical · CPU k1=1.2 b=0.75"),
]


def pct(v: float, digits: int = 2) -> str:
    return f"{v * 100:.{digits}f}%"


def build_html(data: dict[str, Any]) -> str:
    macro = data["macro_by_system"]
    diffs = data["paired_differences"]
    langs = data["languages"]
    eff = data["efficiency"]
    lv = data["live_verification"]
    tasks_16 = data["tasks_16"]
    per_task = data["per_task"]
    mean_gold = data["overall_mean_gold_positives"]

    q38 = macro["Qwen3.8-27B"]
    q36 = macro["Qwen3.6-35B-A3B"]
    g4 = macro["Gemma-4-31B-it"]
    bm = macro["BM25"]

    q38_ov = q38["overall"]
    q36_ov = q36["overall"]
    g4_ov = g4["overall"]
    bm_ov = bm["overall"]

    web_before = lv["Qwen3.6_web_en"]["before"]
    web_after = lv["Qwen3.6_web_en"]["after"]
    q38_arg_b = lv["Qwen3.8_argumentation_en"]["before_stage1"]
    q38_arg_a = lv["Qwen3.8_argumentation_en"]["after_stage2"]
    q36_arg_b = lv["Qwen3.6_argumentation_en"]["before_stage1"]
    q36_arg_a = lv["Qwen3.6_argumentation_en"]["after_stage2"]

    q36_fail_total = eff["Qwen3.6-35B-A3B"]["total_count"] - eff["Qwen3.6-35B-A3B"]["valid_count"]
    q36_fail_kinds = eff["Qwen3.6-35B-A3B"]["failure_kinds"]
    q36_fail_desc = "、".join(f"<code>{k}</code> {v} 次" for k, v in sorted(q36_fail_kinds.items(), key=lambda kv: -kv[1]))
    q38_arg_speed = q38_arg_b["eval_elapsed_seconds"] / q38_arg_a["eval_elapsed_seconds"]
    q36_arg_speed = q36_arg_b["eval_elapsed_seconds"] / q36_arg_a["eval_elapsed_seconds"]
    g4_fl = g4_ov["full_minus_lite"]

    # Build 20-task coverage matrix HTML rows (10 domains x en/zh)
    domains_order = [
        ("encyclopedia", "百科"),
        ("general_qa", "通用问答"),
        ("scientific", "科研"),
        ("medical", "医疗"),
        ("finance", "金融"),
        ("legal", "法律"),
        ("enterprise", "企业知识"),
        ("web", "网页检索"),
        ("software", "软件技术"),
        ("argumentation", "论证检索"),
    ]
    meta_by_id = {row[3]: row for row in TASK_META}
    matrix_rows_html = []
    list_rows_html = []
    for dom_id, dom_zh in domains_order:
        cells = {}
        for lang in ("en", "zh"):
            tid = f"{dom_id}_{lang}"
            _, _, _, _, src_id, src_desc, pos_range, active, note = meta_by_id[tid]
            cls = "cell active" if active else "cell replacing"
            badge = '<span class="badge ok">已评测 · Test 50</span>' if active else '<span class="badge warn">替换中 · 待纳入</span>'
            eval_hint = ""
            if active and tid in per_task:
                q38_f1 = per_task[tid]["systems"]["Qwen3.8-27B"]["mean"]["f1_at_10"]
                g4_f1 = per_task[tid]["systems"]["Gemma-4-31B-it"]["mean"]["f1_at_10"]
                eval_hint = f"<div class='cell-score'>F1@10: Q3.8 <b>{pct(q38_f1,1)}</b> · G4 <b>{pct(g4_f1,1)}</b></div>"
            cells[lang] = (
                f'<div class="{cls}" data-active="{str(active).lower()}" data-lang="{lang}" data-task="{tid}">'
                f'<div class="cell-top"><b>{html.escape(tid)}</b>{badge}</div>'
                f'<div class="mono-src">{html.escape(src_id)}</div>'
                f'<div class="cell-desc">{html.escape(src_desc)} · 正例 {pos_range}</div>'
                f'{eval_hint}'
                f'<div class="cell-note">{html.escape(note)}</div>'
                f'</div>'
            )
            list_rows_html.append(
                f'<tr data-active="{str(active).lower()}" data-lang="{lang}" data-task="{tid}">'
                f'<th>{html.escape(dom_zh)}<small class="mono">{tid}</small></th>'
                f'<td>{lang.upper()}</td>'
                f'<td>{badge}</td>'
                f'<td><code>{html.escape(src_id)}</code><small>{html.escape(src_desc)}</small></td>'
                f'<td>10 / 50 / 1</td>'
                f'<td>{pos_range}</td>'
                f'<td>{html.escape(note)}</td>'
                f'</tr>'
            )
        matrix_rows_html.append(f'<tr><th scope="row">{dom_zh}<small class="mono">{dom_id}</small></th><td>{cells["en"]}</td><td>{cells["zh"]}</td></tr>')

    # Main leaderboard rows (Overall, Lite, Full)
    def make_leaderboard_rows(tier_key: str) -> str:
        rows = []
        # Find column leaders within this tier
        f1s = [macro[s][tier_key]["macro"]["f1_at_10"]["estimate"] if tier_key != "overall" else macro[s]["overall"]["f1_at_10"] for s, _, _ in SYSTEM_DISPLAY]
        ndcgs = [macro[s][tier_key]["macro"]["ndcg_at_10"]["estimate"] if tier_key != "overall" else macro[s]["overall"]["ndcg_at_10"] for s, _, _ in SYSTEM_DISPLAY]
        recs = [macro[s][tier_key]["macro"]["recall_at_10"]["estimate"] if tier_key != "overall" else macro[s]["overall"]["recall_at_10"] for s, _, _ in SYSTEM_DISPLAY]
        best_f1, best_ndcg, best_rec = max(f1s), max(ndcgs), max(recs)

        for idx, (s, disp, subtitle) in enumerate(SYSTEM_DISPLAY):
            color = SYSTEM_COLORS[s]
            if tier_key == "overall":
                e = macro[s]["overall"]
                f1_cell = f'<strong class="metric-main">{pct(e["f1_at_10"])}</strong>'
                ndcg_cell = pct(e["ndcg_at_10"])
                rec_cell = pct(e["recall_at_10"])
                f1_val, ndcg_val, rec_val = e["f1_at_10"], e["ndcg_at_10"], e["recall_at_10"]
                pred_str = f'{e["mean_pred_valid_macro"]:.2f}'
                valid_str = f'{e["valid"]}/1600 ({pct(e["valid_rate"])})'
                fr_zr = f'{e["full_recall_pct"]*100:.1f}% / {e["zero_recall_pct"]*100:.1f}%'
            else:
                e = macro[s][tier_key]
                m = e["macro"]
                f1_val = m["f1_at_10"]["estimate"]
                ndcg_val = m["ndcg_at_10"]["estimate"]
                rec_val = m["recall_at_10"]["estimate"]
                f1_ci = m["f1_at_10"]["interval_95"]
                ndcg_ci = m["ndcg_at_10"]["interval_95"]
                rec_ci = m["recall_at_10"]["interval_95"]
                f1_cell = f'<strong class="metric-main">{pct(f1_val)}</strong><small>[{f1_ci[0]*100:.2f}, {f1_ci[1]*100:.2f}]</small>'
                ndcg_cell = f'{pct(ndcg_val)}<small>[{ndcg_ci[0]*100:.2f}, {ndcg_ci[1]*100:.2f}]</small>'
                rec_cell = f'{pct(rec_val)}<small>[{rec_ci[0]*100:.2f}, {rec_ci[1]*100:.2f}]</small>'
                pred_str = f'{e["mean_pred_valid_macro"]:.2f}'
                valid_str = f'{e["valid"]}/800 ({pct(e["valid_rate"])})'
                fr_zr = f'{e["full_recall_pct"]*100:.1f}% / {e["zero_recall_pct"]*100:.1f}%'

            def wrap_best(content: str, val: float, best: float) -> str:
                return f'<td class="num is-best">{content}</td>' if abs(val - best) < 1e-9 else f'<td class="num">{content}</td>'

            rows.append(
                f'<tr>'
                f'<th><span class="dot" style="background:{color}"></span>{html.escape(disp)}<small>{html.escape(subtitle)}</small></th>'
                f'{wrap_best(f1_cell, f1_val, best_f1)}'
                f'{wrap_best(ndcg_cell, ndcg_val, best_ndcg)}'
                f'{wrap_best(rec_cell, rec_val, best_rec)}'
                f'<td class="num">{pred_str}</td>'
                f'<td class="num">{valid_str}</td>'
                f'<td class="num">{fr_zr}</td>'
                f'</tr>'
            )
        return "\n".join(rows)

    # Pre-render embedded compact JSON payload for interactive charts & 16-task table
    embedded_payload = {
        "systems": [s for s, _, _ in SYSTEM_DISPLAY],
        "colors": SYSTEM_COLORS,
        "tasks_16": tasks_16,
        "task_labels": {r[3]: f"{r[1]} · {r[2].upper()}" for r in TASK_META},
        "mean_gold": mean_gold,
        "macro": {
            s: {
                tier: {
                    "f1": macro[s][tier]["macro"]["f1_at_10"]["estimate"],
                    "f1_ci": macro[s][tier]["macro"]["f1_at_10"]["interval_95"],
                    "ndcg": macro[s][tier]["macro"]["ndcg_at_10"]["estimate"],
                    "ndcg_ci": macro[s][tier]["macro"]["ndcg_at_10"]["interval_95"],
                    "recall": macro[s][tier]["macro"]["recall_at_10"]["estimate"],
                    "recall_ci": macro[s][tier]["macro"]["recall_at_10"]["interval_95"],
                    "pred": macro[s][tier]["mean_pred_valid_macro"],
                    "valid_rate": macro[s][tier]["valid_rate"],
                }
                for tier in ("lite", "full")
            } | {
                "overall": {
                    "f1": macro[s]["overall"]["f1_at_10"],
                    "ndcg": macro[s]["overall"]["ndcg_at_10"],
                    "recall": macro[s]["overall"]["recall_at_10"],
                    "pred": macro[s]["overall"]["mean_pred_valid_macro"],
                    "valid_rate": macro[s]["overall"]["valid_rate"],
                }
            }
            for s, _, _ in SYSTEM_DISPLAY
        },
        "per_task": {
            t: {
                "gold": per_task[t]["mean_gold_positives"],
                "systems": {
                    s: {
                        tier: {
                            "f1": per_task[t]["systems"][s][tier]["f1_at_10"],
                            "ndcg": per_task[t]["systems"][s][tier]["ndcg_at_10"],
                            "recall": per_task[t]["systems"][s][tier]["recall_at_10"],
                            "pred": per_task[t]["systems"][s][tier]["mean_pred_valid"],
                            "valid": per_task[t]["systems"][s][tier]["valid"],
                        }
                        for tier in ("lite", "full", "mean")
                    }
                    for s, _, _ in SYSTEM_DISPLAY
                },
            }
            for t in tasks_16
        },
    }
    payload_json = json.dumps(embedded_payload, ensure_ascii=False)

    # Language comparison rows
    lang_rows = []
    for lang_key, lang_label in [("en", "英文 EN (8任务)"), ("zh", "中文 ZH (8任务)")]:
        for s, disp, _ in SYSTEM_DISPLAY:
            lo = langs[lang_key][s]
            ov = lo["overall"]
            color = SYSTEM_COLORS[s]
            lang_rows.append(
                f'<tr>'
                f'<th>{lang_label}</th>'
                f'<td><span class="dot" style="background:{color}"></span>{html.escape(disp)}</td>'
                f'<td class="num"><b>{pct(ov["f1_at_10"])}</b><small>L {pct(lo["lite"]["f1_at_10"],1)} / F {pct(lo["full"]["f1_at_10"],1)}</small></td>'
                f'<td class="num">{pct(ov["ndcg_at_10"])}</td>'
                f'<td class="num">{pct(ov["recall_at_10"])}</td>'
                f'<td class="num">{ov["mean_pred_valid"]:.2f}</td>'
                f'<td class="num">{pct(ov["valid_rate"])}</td>'
                f'</tr>'
            )

    # Paired difference highlights
    pair_rows = []
    pair_labels = [
        ("Qwen3.8-27B__vs__Gemma-4-31B-it", "Qwen3.8-27B − Gemma-4-31B-it"),
        ("Qwen3.8-27B__vs__Qwen3.6-35B-A3B", "Qwen3.8-27B − Qwen3.6-35B-A3B"),
        ("Qwen3.6-35B-A3B__vs__Gemma-4-31B-it", "Qwen3.6-35B-A3B − Gemma-4-31B-it"),
        ("Qwen3.8-27B__vs__BM25", "Qwen3.8-27B − BM25"),
        ("Gemma-4-31B-it__vs__BM25", "Gemma-4-31B-it − BM25"),
        ("Qwen3.6-35B-A3B__vs__BM25", "Qwen3.6-35B-A3B − BM25"),
    ]
    for pkey, plabel in pair_labels:
        for tier in ("lite", "full"):
            d = diffs[pkey][tier]
            def pcell(m: str) -> str:
                est = d[m]["estimate"] * 100
                lo, hi = d[m]["interval_95"][0] * 100, d[m]["interval_95"][1] * 100
                sig = lo > 0 or hi < 0
                cls = "pos" if (sig and est > 0) else ("neg" if (sig and est < 0) else "neutral")
                return f'<td class="num delta {cls}">{est:+.2f} pp<small>[{lo:+.2f}, {hi:+.2f}]</small></td>'
            pair_rows.append(
                f'<tr><th>{html.escape(plabel)}</th><td>{"Lite 200" if tier=="lite" else "Full 1,000"}</td>'
                f'{pcell("f1_at_10")}{pcell("ndcg_at_10")}{pcell("recall_at_10")}</tr>'
            )

    # Live verification rows (XML fix & Stage2 backfill)
    def lv_tr(label: str, stage: str, d: dict[str, Any], is_after: bool) -> str:
        lx = d["live_xml"]
        xml_str = f'{lx["xml_recovered_samples"]}题/{lx["xml_recovered_calls"]}次(有效{lx["xml_recovered_valid_samples"]})' if lx["xml_recovered_samples"] > 0 else "—"
        cls = ' class="after-row"' if is_after else ""
        return (
            f'<tr{cls}><th>{html.escape(label)}</th><td>{html.escape(stage)}</td>'
            f'<td class="num">{d["valid_total"]}/{d["samples_total"]} ({d["valid_rate"]*100:.0f}%)</td>'
            f'<td class="num"><b>{pct(d["f1_at_10"])}</b><small>L {pct(d["lite"]["f1_at_10"],1)} / F {pct(d["full"]["f1_at_10"],1)}</small></td>'
            f'<td class="num">{pct(d["ndcg_at_10"])}</td>'
            f'<td class="num">{pct(d["recall_at_10"])}</td>'
            f'<td class="num">{d["mean_pred_valid"]:.2f}</td>'
            f'<td class="num">{d["eval_elapsed_seconds"]/60:.1f} min</td>'
            f'<td class="num">{xml_str}</td></tr>'
        )
    lv_rows_html = "\n".join([
        lv_tr("Qwen3.6 · web_en", "修复前 (Stage2)", lv["Qwen3.6_web_en"]["before"], False),
        lv_tr("Qwen3.6 · web_en", "修复后 (XML Fix)", lv["Qwen3.6_web_en"]["after"], True),
        lv_tr("Qwen3.8 · argumentation_en", "修复前 (Stage1 c=4)", lv["Qwen3.8_argumentation_en"]["before_stage1"], False),
        lv_tr("Qwen3.8 · argumentation_en", "补跑后 (Stage2 c=8)", lv["Qwen3.8_argumentation_en"]["after_stage2"], True),
        lv_tr("Qwen3.6 · argumentation_en", "修复前 (Stage1 c=4)", lv["Qwen3.6_argumentation_en"]["before_stage1"], False),
        lv_tr("Qwen3.6 · argumentation_en", "补跑后 (Stage2 c=8)", lv["Qwen3.6_argumentation_en"]["after_stage2"], True),
    ])

    # Efficiency comparison table
    eff_rows_html = []
    eff_specs = [
        ("有效提交 / 总样本", lambda s: f'{eff[s]["valid_count"]} / {eff[s]["total_count"]} ({eff[s]["valid_count"]/eff[s]["total_count"]*100:.2f}%)'),
        ("平均提交文档数（中位数）", lambda s: f'{eff[s]["mean_pred_valid"]:.2f} ({eff[s]["median_pred_valid"]:.1f})'),
        ("提交分布：仅 1 篇 / ≤3 篇 / 满 10 篇", lambda s: f'{eff[s]["pred_eq_1_pct"]*100:.1f}% / {eff[s]["pred_le_3_pct"]*100:.1f}% / {eff[s]["pred_eq_10_pct"]*100:.1f}%'),
        ("有效样本平均 Agent 步数 / 工具调用", lambda s: f'{eff[s]["mean_steps_valid"]:.2f} 步 / {eff[s]["mean_tools_valid"]:.2f} 次' if eff[s]["mean_steps_valid"] else "—（纯词法索引）"),
        ("有效样本 Bash / Host Read 次数", lambda s: f'{eff[s]["mean_bash_valid"]:.2f} / {eff[s]["mean_reads_valid"]:.2f}' if eff[s]["mean_bash_valid"] else "—"),
        ("单题 P50 / P95 耗时（有效）", lambda s: f'{eff[s]["p50_wall_seconds_valid"]:.1f}s / {eff[s]["p95_wall_seconds_valid"]:.1f}s' if eff[s]["p50_wall_seconds_valid"] else "0.02s / 0.04s"),
        ("均值 / P95 完整轨迹 Tokens", lambda s: f'{eff[s]["mean_traj_tokens_all"]:,.0f} / {eff[s]["p95_traj_tokens_all"]:,}' if eff[s]["mean_traj_tokens_all"] else "—"),
        ("累计 API 输入 / 输出 Tokens（均/题）", lambda s: f'{eff[s]["mean_in_tokens_valid"]:,.0f} / {eff[s]["mean_out_tokens_valid"]:,.0f}' if eff[s]["mean_in_tokens_valid"] else "—"),
        ("失败原因统计", lambda s: ", ".join(f'{k}: {v}' for k, v in sorted(eff[s]["failure_kinds"].items())) if eff[s]["failure_kinds"] else "无失败 (0)"),
    ]
    for label, fn in eff_specs:
        eff_rows_html.append(
            f'<tr><th>{label}</th><td>{fn("Qwen3.8-27B")}</td><td>{fn("Gemma-4-31B-it")}</td><td>{fn("Qwen3.6-35B-A3B")}</td><td>{fn("BM25")}</td></tr>'
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DCI-Bench 项目进展报告 · 2026-11-29</title>
<style>
:root {{
  --ink: #193b36;
  --muted: #5b6d63;
  --green: #176b56;
  --green-soft: #eaf3ed;
  --amber: #b45309;
  --amber-soft: #fef3c7;
  --blue: #2563eb;
  --slate: #64748b;
  --line: #d8dfd5;
  --paper: #f7f8f2;
  --card: #ffffff;
  --warn-bg: #fff5e2;
  --warn-border: #d9a043;
}}
* {{ box-sizing: border-box; }}
[hidden] {{ display: none !important; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font: 15px/1.72 "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
}}
a {{ color: var(--green); text-underline-offset: 4px; }}
button, input, select {{ font: inherit; color: inherit; }}
button, select, summary {{ cursor: pointer; }}
code, .mono, .mono-src {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12.5px; }}
.shell {{ max-width: 1320px; margin: 0 auto; padding: 0 32px; }}

/* Sticky Top Nav */
.nav {{
  position: sticky; top: 0; z-index: 20;
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px 24px;
  padding: 14px 0;
  background: rgba(247, 248, 242, 0.94);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line);
}}
.brand {{ font-size: 17px; font-weight: 800; letter-spacing: .04em; text-decoration: none; color: var(--ink); }}
.brand span {{ font-weight: 500; color: var(--muted); font-size: 14px; }}
.navlinks {{ display: flex; flex-wrap: wrap; gap: 8px 20px; font-size: 14px; }}
.navlinks a {{ text-decoration: none; color: var(--ink); padding: 4px 2px; border-bottom: 2px solid transparent; transition: border-color .15s, color .15s; }}
.navlinks a:hover {{ color: var(--green); border-bottom-color: var(--green); }}

section {{ padding: 42px 0; border-bottom: 1px solid var(--line); scroll-margin-top: 72px; }}
h1 {{ font-size: clamp(28px, 3.4vw, 42px); line-height: 1.25; margin: 12px 0 14px; letter-spacing: -.01em; }}
h2 {{ font-size: 25px; line-height: 1.35; margin: 0 0 8px; display: flex; align-items: center; gap: 10px; }}
h3 {{ font-size: 18px; line-height: 1.4; margin: 24px 0 10px; }}
p {{ margin: 8px 0 12px; }}
.lead {{ font-size: 16px; color: #2b4e48; max-width: 78ch; }}
.muted {{ color: var(--muted); font-size: 13.5px; }}
.eyebrow {{ font: 600 12px/1.4 ui-monospace, monospace; letter-spacing: .14em; text-transform: uppercase; color: var(--green); }}
.sec-num {{ font: 700 13px/1 ui-monospace, monospace; background: var(--green-soft); color: var(--green); padding: 5px 9px; border-radius: 6px; }}

/* Hero */
.hero {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 32px; align-items: center; padding-top: 10px; }}
.status-card {{
  background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--green);
  border-radius: 12px; padding: 20px 24px; box-shadow: 0 2px 10px rgba(25,59,54,.04);
}}
.status-card .big {{ display: block; font: 700 24px/1.3 ui-monospace, monospace; color: var(--ink); margin-bottom: 6px; }}
.pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
.pill {{
  display: inline-flex; align-items: center; gap: 6px;
  background: var(--green-soft); color: var(--green); border: 1px solid #c6dcd0;
  border-radius: 999px; padding: 3px 11px; font-size: 12.5px; font-weight: 600;
}}
.pill.neutral {{ background: #edf0ea; color: var(--muted); border-color: var(--line); }}

/* KPI Strip */
.stats {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  border: 1px solid var(--line); border-radius: 12px; background: var(--card);
  margin: 28px 0 6px; overflow: hidden; box-shadow: 0 2px 8px rgba(25,59,54,.03);
}}
.stat {{ padding: 18px 22px; border-right: 1px solid var(--line); }}
.stat:last-child {{ border-right: 0; }}
.stat .k-label {{ font-size: 12px; font-weight: 600; color: var(--green); text-transform: uppercase; letter-spacing: .05em; }}
.stat strong {{ display: block; font: 700 28px/1.35 ui-monospace, monospace; margin: 4px 0; font-variant-numeric: tabular-nums; }}
.stat span {{ display: block; font-size: 12.5px; color: var(--muted); }}

/* Cards & Grids */
.grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; margin: 18px 0; }}
.grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin: 18px 0; }}
.card {{
  background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  padding: 18px 20px; min-width: 0;
}}
.card h3 {{ margin: 0 0 8px; font-size: 16.5px; }}
.card p {{ font-size: 13.5px; margin: 6px 0 0; color: #2b4a44; }}
.card-tag {{ font: 600 11.5px/1 ui-monospace, monospace; color: var(--green); margin-bottom: 6px; display: block; }}
.note {{
  border-left: 3px solid var(--warn-border); background: var(--warn-bg);
  padding: 12px 16px; border-radius: 0 8px 8px 0; font-size: 13.5px; margin: 16px 0;
}}
.note.info {{ border-left-color: var(--green); background: var(--green-soft); }}

/* Flow Steps */
.flow {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; list-style: none; padding: 0; margin: 20px 0; }}
.flow li {{ background: var(--card); border: 1px solid var(--line); border-top: 3px solid var(--green); border-radius: 8px; padding: 14px 16px; }}
.flow .num {{ font: 700 11.5px ui-monospace, monospace; color: var(--green); display: block; }}
.flow b {{ display: block; margin: 4px 0 6px; font-size: 15px; }}
.flow p {{ font-size: 12.5px; color: var(--muted); margin: 0; }}

/* Tables */
.table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--card); margin: 14px 0; }}
table {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 13px; }}
th, td {{ padding: 10px 13px; text-align: left; border-bottom: 1px solid #e7ece4; vertical-align: middle; }}
thead th {{ background: #edf2e9; font-weight: 600; white-space: nowrap; color: var(--ink); position: sticky; top: 0; }}
tbody tr:last-child th, tbody tr:last-child td {{ border-bottom: 0; }}
tbody tr:hover td, tbody tr:hover th {{ background: #fafcf8; }}
th small, td small {{ display: block; font-size: 11.5px; color: var(--muted); font-weight: 400; font-family: ui-monospace, monospace; }}
td.num, th.num {{ text-align: right; font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; white-space: nowrap; }}
.metric-main {{ font-size: 14px; color: var(--ink); }}
.is-best {{ background: #eef7f1 !important; }}
.is-best .metric-main, .is-best {{ color: #0f5644; font-weight: 700; }}
.dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; vertical-align: middle; }}
.delta.pos {{ color: #176b56; font-weight: 600; }}
.delta.neg {{ color: #a1462c; font-weight: 600; }}
.delta.neutral {{ color: var(--muted); }}
tr.after-row td, tr.after-row th {{ background: #f3faf6; }}

/* Data Coverage Matrix */
.toolbar {{
  display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; justify-content: space-between;
  background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px; margin: 16px 0;
}}
.btn-group {{ display: inline-flex; gap: 4px; background: var(--paper); padding: 3px; border-radius: 7px; border: 1px solid var(--line); }}
.btn-tab {{
  border: 0; background: transparent; padding: 6px 12px; border-radius: 5px; font-size: 13px; color: var(--muted); font-weight: 500;
}}
.btn-tab[aria-pressed="true"] {{ background: var(--green); color: white; font-weight: 600; }}
.toolbar-filters {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
.toolbar select, .toolbar input {{
  border: 1px solid #cbd5c9; border-radius: 6px; padding: 6px 10px; font-size: 13px; background: white;
}}
.coverage {{ table-layout: fixed; }}
.coverage th:first-child {{ width: 130px; }}
.coverage td {{ padding: 8px; vertical-align: top; }}
.cell {{
  border-radius: 8px; padding: 11px 13px; border: 1px solid #cce0cf; background: #eff7f1;
}}
.cell.replacing {{ background: #fff7e6; border-color: #ecd8ae; }}
.cell-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 4px; }}
.mono-src {{ color: #2d554d; font-size: 11.5px; word-break: break-all; margin-bottom: 3px; }}
.cell-desc {{ font-size: 12.5px; color: var(--ink); }}
.cell-score {{ font-size: 12px; color: #145b49; margin-top: 5px; font-family: ui-monospace, monospace; }}
.cell-note {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; line-height: 1.45; }}
.badge {{ display: inline-block; font-size: 11px; font-weight: 600; border-radius: 4px; padding: 2px 7px; white-space: nowrap; }}
.badge.ok {{ background: #d6ede0; color: #125845; }}
.badge.warn {{ background: #fde6b8; color: #83540a; }}

/* SVG Diagrams & Charts */
.figure-card {{
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: 18px 20px; margin: 18px 0; overflow: hidden;
}}
.figure-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 12px; }}
.figure-head h3 {{ margin: 0; font-size: 16.5px; }}
.svg-scroll {{ overflow-x: auto; }}
.svg-scroll svg {{ display: block; width: 100%; height: auto; }}
.formula-box {{
  background: #f2f6ef; border: 1px solid var(--line); border-radius: 10px;
  padding: 16px 20px; margin: 16px 0; font-size: 14px;
}}
.formula-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 12px; }}
.formula-item {{ background: white; border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }}
.formula-item b {{ display: block; color: var(--green); font-size: 13.5px; margin-bottom: 4px; }}
.formula-item .math {{ font: 600 13.5px/1.5 ui-monospace, monospace; color: var(--ink); margin: 4px 0; }}
.formula-item span {{ font-size: 12px; color: var(--muted); display: block; }}

details {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 18px; margin: 16px 0; }}
summary {{ font-weight: 600; color: var(--green); }}
footer {{ padding: 28px 0 44px; font-size: 12.5px; color: var(--muted); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; }}

@media (max-width: 960px) {{
  .hero, .grid-2, .grid-3, .formula-grid {{ grid-template-columns: 1fr; }}
  .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .flow {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .shell {{ padding: 0 18px; }}
}}
@media (max-width: 600px) {{
  .stats, .flow {{ grid-template-columns: 1fr; }}
  .coverage th:first-child {{ width: 85px; }}
}}
@media print {{
  .nav, .toolbar, .btn-group {{ display: none !important; }}
  body {{ font-size: 12px; background: white; }}
  section {{ padding: 20px 0; break-inside: avoid-page; }}
  .shell {{ max-width: none; padding: 0; }}
}}
</style>
</head>
<body id="top" tabindex="-1">
<div class="shell" id="top">
<nav class="nav" aria-label="主导航">
  <a class="brand" href="#top">DCI-BENCH <span>/ 项目最新进展（2026-11-29）</span></a>
  <div class="navlinks">
    <a href="#overview">概览</a>
    <a href="#data">数据准备</a>
    <a href="#framework">协议与框架</a>
    <a href="#results">16任务评测结果</a>
    <a href="#analysis">深度分析</a>
    <a href="#roadmap">下一步</a>
  </div>
</nav>

<main>
<!-- ==================== HERO & KPI ==================== -->
<section id="overview" tabindex="-1">
  <div class="hero">
    <div>
      <div class="eyebrow">DIRECT CORPUS INTERACTION BENCHMARK · PROGRESS REPORT</div>
      <h1>基于无预算交互与冻结沙箱的<br>三模型 16 任务完整评测</h1>
      <p class="lead">
        DCI-Bench 评测大语言模型通过标准化工具（<code>bash</code> 与宿主 <code>read</code>）<strong>直接交互探索文档语料</strong>的检索与精排能力，而非依赖外部向量召回封装。本页面汇总最新冻结套件、<code>dci-document-pool-v3-unbudgeted</code> 协议、Frozen Debian 13 沙箱架构，以及 <strong>Qwen3.8-27B</strong>、<strong>Gemma-4-31B-it</strong>、<strong>Qwen3.6-35B-A3B</strong> 与同题同池 <strong>BM25 基线</strong> 的完整 16 任务评测进展。
      </p>
      <div class="pill-row">
        <span class="pill">主指标：F1@10（按实际返回篇数 1–10 计）</span>
        <span class="pill">16 活跃测试任务 × 1,600 次执行/系统</span>
        <span class="pill neutral">4 项低区分度任务替换中</span>
      </div>
    </div>
    <aside class="status-card">
      <span class="big">4 × 1,600 = 6,400 次评测</span>
      <p style="margin:0;font-size:13.5px;">三款本地 4×RTX 5090 推理模型与 8 核 CPU BM25 基线已在完全一致的 800 道独立 <code>test</code> 题（Lite 200 / Full 1,000）上完成全量配对计分与 2,000 次聚类 Bootstrap 检验。</p>
      <small style="display:block;margin-top:10px;color:var(--muted);">套件版本：<code>benchmark_v2_20261116_pos10_v1</code><br>篇均标注正例：<b>{mean_gold:.2f} 篇</b>（区间 1–10）</small>
    </aside>
  </div>

  <div class="stats" aria-label="核心里程碑指标">
    <div class="stat">
      <div class="k-label">F1@10 主指标榜首</div>
      <strong style="color:var(--amber)">{pct(g4_ov["f1_at_10"])}</strong>
      <span><b>Gemma-4-31B-it</b>（均值提交 {g4_ov["mean_pred_valid_macro"]:.2f} 篇）；Qwen3.8-27B 为 {pct(q38_ov["f1_at_10"])}，配对差异未显著</span>
    </div>
    <div class="stat">
      <div class="k-label">nDCG@10 / Recall@10 榜首</div>
      <strong style="color:var(--green)">{pct(q38_ov["ndcg_at_10"])} / {pct(q38_ov["recall_at_10"])}</strong>
      <span><b>Qwen3.8-27B</b>（有效率 {pct(q38_ov["valid_rate"])}）；nDCG 领先 Gemma-4 +{(q38_ov["ndcg_at_10"]-g4_ov["ndcg_at_10"])*100:.2f} pp，Recall 领先 +{(q38_ov["recall_at_10"]-g4_ov["recall_at_10"])*100:.2f} pp</span>
    </div>
    <div class="stat">
      <div class="k-label">相对 BM25 基线增益</div>
      <strong style="color:var(--ink)">+{(q38_ov["f1_at_10"] - bm_ov["f1_at_10"])*100:.1f} pp</strong>
      <span>F1@10 均值对比（{pct(q38_ov["f1_at_10"])} vs BM25 {pct(bm_ov["f1_at_10"])}）；nDCG@10 增益 +{(q38_ov["ndcg_at_10"] - bm_ov["ndcg_at_10"])*100:.1f} pp</span>
    </div>
    <div class="stat">
      <div class="k-label">XML 修复与 Stage2 补跑</div>
      <strong style="color:var(--blue)">{web_after["valid_rate"]*100:.0f}% / {q38_arg_a["valid_rate"]*100:.0f}%</strong>
      <span>Qwen3.6 <code>web_en</code> 有效率 {web_before["valid_rate"]*100:.0f}%→{web_after["valid_rate"]*100:.0f}%（F1 +{(web_after["f1_at_10"]-web_before["f1_at_10"])*100:.2f} pp）；<code>arg_en</code> Stage2 加速 {min(q38_arg_speed, q36_arg_speed):.1f}–{max(q38_arg_speed, q36_arg_speed):.1f}×</span>
    </div>
  </div>
</section>

<!-- ==================== 1. DATA PREPARATION ==================== -->
<section id="data" tabindex="-1">
  <div class="eyebrow">SECTION 01 · DATA PREPARATION</div>
  <h2><span class="sec-num">01</span>数据准备情况：双语 10 领域覆盖与低区分度任务替换进展</h2>
  <p class="lead">
    当前冻结评测套件 <code>benchmark_v2_20261116_pos10_v1</code> 覆盖 <strong>10 大领域 × 中英双语（共 20 项任务）</strong>。每道题严格筛选拥有 <strong>1–10 篇标注正例</strong> 的查询，采用 Seed 42 全局等价组约束划分（<code>dev 10 / test 50 / smoke 1</code>），并为每道题构建严格嵌套的候选池 <strong>Lite 200 ⊂ Full 1,000</strong>（全部已知正例 100% 入池，且对模型完全隔离真实 <code>qrels</code>）。
  </p>

  <div class="toolbar" aria-label="数据矩阵视图筛选">
    <div class="btn-group" role="group" aria-label="视图切换">
      <button type="button" class="btn-tab" id="data-view-matrix" aria-pressed="true">10 领域 × 双语矩阵</button>
      <button type="button" class="btn-tab" id="data-view-table" aria-pressed="false">20 任务明细列表</button>
    </div>
    <div class="toolbar-filters">
      <label>状态 <select id="data-filter-status">
        <option value="all">全部 20 任务</option>
        <option value="active">已正式评测（16 项）</option>
        <option value="replacing">替换建设中（4 项）</option>
      </select></label>
      <label>语言 <select id="data-filter-lang">
        <option value="all">中英双语</option>
        <option value="en">仅英文 EN</option>
        <option value="zh">仅中文 ZH</option>
      </select></label>
      <span id="data-filter-count" class="muted">显示 20 / 20 任务</span>
    </div>
  </div>

  <div id="data-matrix-wrap" class="table-wrap">
    <table class="coverage" id="data-matrix-table">
      <thead><tr><th>领域</th><th>英文任务（EN）</th><th>中文任务（ZH）</th></tr></thead>
      <tbody>{''.join(matrix_rows_html)}</tbody>
    </table>
  </div>

  <div id="data-list-wrap" class="table-wrap" hidden>
    <table id="data-list-table">
      <thead><tr><th>领域 / 任务</th><th>语言</th><th>状态</th><th>数据源与描述</th><th>Dev / Test / Smoke</th><th>正例数</th><th>当前进度说明</th></tr></thead>
      <tbody>{''.join(list_rows_html)}</tbody>
    </table>
  </div>

  <h3>4 项待替换任务（低区分度排查与替代数据建设最新进展）</h3>
  <p class="muted">在先期 BM25 Dev 基线校验中，原 20 任务中的以下 4 项任务出现关键词召回饱和（BM25 Recall@10 达 90%–100%，难以拉开深度检索模型差距），因此本轮正式评测聚焦于高区分度的 16 项任务，同时并行推进这 4 项任务的源替换工作：</p>
  <div class="grid-3">
    <article class="card">
      <span class="card-tag">READY TO INTEGRATE · 2026-11-28 验收通过</span>
      <h3>百科中英文：<code>encyclopedia_zh</code> / <code>encyclopedia_en</code></h3>
      <p><strong>原源问题</strong>：CMRC2018 与 MLQA-en 在 Dev 集上 BM25 Recall@10 均高达 <strong>100.0%</strong>。<br>
      <strong>最新进展</strong>：已完成 <strong>MIRACL-zh</strong>（4,934,368 篇全量中文维基片段）与 <strong>MuSiQue</strong>（21,100 篇多跳问答语料）独立构池。2026-11-28 实测 BM25 Recall@10 分别降至 <strong>29.17% / 16.67%</strong>（zh）与 <strong>61.67% / 53.33%</strong>（en），KaLM 自然召回保持 91.9%–98.7%，20 任务集成干跑已确认 <code>ready_for_formal: True</code>，可直接合入下一正式版套件。</p>
    </article>
    <article class="card">
      <span class="card-tag">PIPELINE VALIDATED · 待扩展人工复核</span>
      <h3>中文科研：<code>scientific_zh</code></h3>
      <p><strong>原源问题</strong>：CSL-zh 摘要标题配对在 Dev 集上 BM25 Recall@10 达 <strong>100.0%</strong>。<br>
      <strong>最新进展</strong>：已完成 TrendFact（仅 8.3% 抽样涉研究比较，多为热点新闻）与 NLPCC 2026 Science Track 2（全部 3,588 条 claim 无汉字）可行性审计，确认不可直接替代原生中文科研。现已基于 NeuCLIRTech 中文文献语料建成“BM25 + KaLM 双路召回 → LLM 预审 → 人工确认”审查链路，并完成 CPU Smoke 闭环验证，待组织扩量编题与双人人工确认。</p>
    </article>
    <article class="card">
      <span class="card-tag">SURVEY & PLAN READY · 待页级人工标注</span>
      <h3>中文企业知识：<code>enterprise_zh</code></h3>
      <p><strong>原源问题</strong>：CFQA 企业年报检索 BM25 Dev Recall@10 达 <strong>90.0%</strong>。<br>
      <strong>最新进展</strong>：已完成 AIOps 中兴产品文档（4 个 ZEDX 解析包、103 道初始问题）与 DomainRAG 候选题源审计，明确了排除 <code>software_zh</code> 领域重叠及通过 <code>nodetree.xml</code> 恢复独立语义页面的技术路径；当前正待启动面向 103 题的分诊筛选与页级人工 qrels 补标。</p>
    </article>
  </div>
</section>

<!-- ==================== 2. PROTOCOL & FRAMEWORK ==================== -->
<section id="framework" tabindex="-1">
  <div class="eyebrow">SECTION 02 · PROTOCOL &amp; ARCHITECTURE</div>
  <h2><span class="sec-num">02</span>评测协议设计与框架实现</h2>
  <p class="lead">
    为真实考察大模型“自主制定检索策略—阅读验证—收敛排序”的能力，框架在 2026-11-18 后全面切换至 <strong><code>dci-document-pool-v3-unbudgeted</code> 无累计预算协议</strong> 与 <strong>Frozen Debian 13 只读沙箱运行时</strong>，并于本轮完成了面向 Qwen XML 工具调用泄漏的流式桥接容错升级。
  </p>

  <figure class="figure-card">
    <div class="figure-head">
      <h3>端到端评测架构：控制面（Host）与隔离执行面（Bubblewrap + Frozen RootFS）</h3>
      <span class="muted">Inspect AI 编排 · Pi-DCI 循环 · 双通道工具与离线容错桥</span>
    </div>
    <div class="svg-scroll">
      <svg viewBox="0 0 1120 430" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="DCI-Bench 系统架构图">
        <defs>
          <marker id="arr" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto">
            <path d="M0,0 L8,4.5 L0,9 Z" fill="#176b56"/>
          </marker>
          <marker id="arr-muted" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto">
            <path d="M0,0 L8,4.5 L0,9 Z" fill="#64748b"/>
          </marker>
        </defs>
        <rect x="0" y="0" width="1120" height="430" rx="12" fill="#fafbf7"/>

        <!-- Column 1: Frozen Data -->
        <rect x="20" y="24" width="210" height="382" rx="10" fill="#ffffff" stroke="#d8dfd5" stroke-width="1.5"/>
        <text x="36" y="50" font-size="11" font-weight="700" fill="#176b56" letter-spacing="1">01 冻结输入与候选池</text>
        <rect x="34" y="68" width="182" height="74" rx="8" fill="#eaf3ed" stroke="#c3dacb"/>
        <text x="46" y="90" font-size="13" font-weight="700" fill="#193b36">Query + Task Prompt</text>
        <text x="46" y="110" font-size="11.5" fill="#46635b">Seed 42 防泄漏分组</text>
        <text x="46" y="128" font-size="11.5" fill="#46635b">1–10 篇标注正例</text>

        <rect x="34" y="158" width="182" height="114" rx="8" fill="#f3f6f0" stroke="#d8dfd5"/>
        <text x="46" y="182" font-size="13" font-weight="700" fill="#193b36">嵌套候选文档工作区</text>
        <text x="46" y="204" font-size="12" fill="#176b56" font-weight="600">Lite (200) ⊂ Full (1,000)</text>
        <text x="46" y="224" font-size="11.5" fill="#46635b">SHA-256 资产校验</text>
        <text x="46" y="242" font-size="11.5" fill="#46635b">全部正例 100% 入池</text>
        <text x="46" y="260" font-size="11.5" fill="#46635b">qrels 对代理全程隔离</text>

        <rect x="34" y="288" width="182" height="102" rx="8" fill="#fff7e6" stroke="#ecd8ae"/>
        <text x="46" y="310" font-size="12.5" font-weight="700" fill="#83540a">独立隐藏真值 qrels</text>
        <text x="46" y="330" font-size="11.5" fill="#6b5122">仅停留于 Host 评分器</text>
        <text x="46" y="348" font-size="11.5" fill="#6b5122">禁止挂载进沙箱目录</text>
        <text x="46" y="366" font-size="11.5" fill="#6b5122">评测后独立核算封存</text>

        <!-- Arrows Col 1 -> Col 2 -->
        <line x1="230" y1="105" x2="264" y2="105" stroke="#176b56" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="230" y1="215" x2="264" y2="215" stroke="#176b56" stroke-width="2" marker-end="url(#arr)"/>

        <!-- Column 2: Host Orchestrator & Pi-DCI -->
        <rect x="270" y="24" width="290" height="252" rx="10" fill="#ffffff" stroke="#176b56" stroke-width="1.8"/>
        <text x="288" y="50" font-size="11" font-weight="700" fill="#176b56" letter-spacing="1">02 HOST 控制面与 AGENT 循环</text>
        <rect x="286" y="68" width="258" height="60" rx="8" fill="#176b56"/>
        <text x="302" y="92" font-size="13.5" font-weight="700" fill="#ffffff">Inspect AI + Pi-DCI Solver</text>
        <text x="302" y="114" font-size="11.5" fill="#d9efe3">无累计 token 预算 · 最大 120 轮 / 3600s</text>

        <rect x="286" y="140" width="258" height="120" rx="8" fill="#eaf3ed" stroke="#c3dacb"/>
        <text x="300" y="162" font-size="12.5" font-weight="700" fill="#193b36">neutral-guardrails-v1 护栏</text>
        <text x="300" y="182" font-size="11.5" fill="#35564f">• 状态脚标：剩余轮次与上下文占用提示</text>
        <text x="300" y="200" font-size="11.5" fill="#35564f">• 防死循环：同命令 2/4 次、乒乓 2/3 次干预</text>
        <text x="300" y="218" font-size="11.5" fill="#35564f">• 85% 上下文优雅收尾 + 至多 1 次无工具修复</text>
        <text x="300" y="236" font-size="11.5" fill="#35564f">• 硬门槛：提交前须有 ≥1 次非空 read 回执</text>

        <!-- Dual Tool Channels below Col 2 -->
        <rect x="270" y="290" width="138" height="116" rx="9" fill="#ffffff" stroke="#176b56" stroke-width="1.5"/>
        <text x="282" y="314" font-size="12.5" font-weight="700" fill="#176b56">Host read 工具</text>
        <text x="282" y="335" font-size="11" fill="#46635b">路径合法性校验</text>
        <text x="282" y="353" font-size="11" fill="#46635b">单次输出 ≤ 8 KiB</text>
        <text x="282" y="371" font-size="11" fill="#46635b">签发正文 read 回执</text>

        <rect x="422" y="290" width="138" height="116" rx="9" fill="#193b36"/>
        <text x="434" y="314" font-size="12.5" font-weight="700" fill="#ffffff">Bubblewrap 沙箱</text>
        <text x="434" y="335" font-size="11" fill="#cfe3d7">Frozen Debian 13 [RO]</text>
        <text x="434" y="353" font-size="11" fill="#cfe3d7">/corpus [RO] · 禁网</text>
        <text x="434" y="371" font-size="11" fill="#cfe3d7">独立 /scratch · 60s/次</text>

        <line x1="339" y1="276" x2="339" y2="286" stroke="#176b56" stroke-width="1.8" marker-end="url(#arr)"/>
        <line x1="491" y1="276" x2="491" y2="286" stroke="#176b56" stroke-width="1.8" marker-end="url(#arr)"/>

        <!-- Column 3: Bridge & Model Serving -->
        <line x1="560" y1="120" x2="596" y2="120" stroke="#176b56" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="596" y1="165" x2="564" y2="165" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#arr-muted)"/>

        <rect x="602" y="24" width="248" height="382" rx="10" fill="#ffffff" stroke="#d8dfd5" stroke-width="1.5"/>
        <text x="618" y="50" font-size="11" font-weight="700" fill="#2563eb" letter-spacing="1">03 模型桥接与本地推理服务</text>

        <rect x="616" y="68" width="220" height="132" rx="8" fill="#eef4ff" stroke="#bfd3fb"/>
        <text x="630" y="90" font-size="12.5" font-weight="700" fill="#1e40af">inspect-bridge.ts 适配器</text>
        <text x="630" y="110" font-size="11.5" fill="#334155">• OpenAI Chat Completions 桥</text>
        <text x="630" y="128" font-size="11.5" fill="#334155">• 流式原生 tool_calls 解析</text>
        <text x="630" y="146" font-size="11.5" fill="#1d4ed8" font-weight="600">• XML &lt;tool_call&gt; 容错恢复</text>
        <text x="630" y="164" font-size="11" fill="#475569">  （content + reasoning_content）</text>
        <text x="630" y="182" font-size="11" fill="#475569">• 截断保护 &amp; 原生 usage 采集</text>

        <rect x="616" y="216" width="220" height="174" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
        <text x="630" y="238" font-size="12.5" font-weight="700" fill="#0f172a">4× RTX 5090 vLLM 部署</text>
        <text x="630" y="258" font-size="11.5" fill="#475569">TP=4 · BF16 · 65,536 上下文</text>
        <text x="630" y="276" font-size="11.5" fill="#475569">temp=1.0 · top_p=0.95 · thinking=on</text>
        <text x="630" y="298" font-size="11.5" fill="#176b56" font-weight="600">• Qwen3.8-27B (c=8, eff=med)</text>
        <text x="630" y="318" font-size="11.5" fill="#2563eb" font-weight="600">• Qwen3.6-35B-A3B (c=8)</text>
        <text x="630" y="338" font-size="11.5" fill="#b45309" font-weight="600">• Gemma-4-31B-it (c=4, top_k=64)</text>
        <text x="630" y="362" font-size="11" fill="#64748b">对比基线：CPU BM25 (k1=1.2, b=0.75)</text>

        <!-- Column 4: Host Independent Scorer -->
        <line x1="560" y1="340" x2="884" y2="180" stroke="#176b56" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="216" y1="340" x2="884" y2="230" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#arr-muted)"/>

        <rect x="890" y="24" width="210" height="382" rx="10" fill="#ffffff" stroke="#d8dfd5" stroke-width="1.5"/>
        <text x="906" y="50" font-size="11" font-weight="700" fill="#176b56" letter-spacing="1">04 独立计分与统计封存</text>
        <rect x="904" y="68" width="182" height="128" rx="8" fill="#eaf3ed" stroke="#c3dacb"/>
        <text x="916" y="92" font-size="12.5" font-weight="700" fill="#193b36">结构与证据校验</text>
        <text x="916" y="114" font-size="11.5" fill="#35564f">1. 合法 JSON · 唯一 1–10 ID</text>
        <text x="916" y="132" font-size="11.5" fill="#35564f">2. 文档 ID 均属本题候选池</text>
        <text x="916" y="150" font-size="11.5" fill="#35564f">3. 存在 ≥1 次非空 read 回执</text>
        <text x="916" y="168" font-size="11.5" fill="#a1462c">4. 失败样本统一记 0.0 分</text>

        <rect x="904" y="210" width="182" height="180" rx="8" fill="#ffffff" stroke="#d8dfd5"/>
        <text x="916" y="234" font-size="12.5" font-weight="700" fill="#193b36">四维指标输出</text>
        <text x="916" y="258" font-size="12" font-weight="700" fill="#176b56">★ F1@10（主指标）</text>
        <text x="916" y="278" font-size="11.5" fill="#334155">• nDCG@10（线性增益）</text>
        <text x="916" y="296" font-size="11.5" fill="#334155">• Recall@10（正例覆全率）</text>
        <text x="916" y="314" font-size="11.5" fill="#334155">• 平均提交篇数 |P|</text>
        <text x="916" y="338" font-size="11" fill="#5b6d63">2,000 次配对聚类 Bootstrap</text>
        <text x="916" y="356" font-size="11" fill="#5b6d63">全轨迹 trace &amp; 哈希封存</text>
      </svg>
    </div>
  </figure>

  <ol class="flow" aria-label="核心执行步骤">
    <li><span class="num">STEP 01 / 解耦</span><b>取消累计预算压迫</b><p>采用 <code>v3-unbudgeted</code> 协议，移除 64k 强收尾与 1,024 输出截断，保留 120 轮、1M 轨迹 token 及 3,600s 保护线。</p></li>
    <li><span class="num">STEP 02 / 护栏</span><b>中性反馈防死循环</b><p>通过 <code>neutral-guardrails-v1</code> 实时提示剩余轮次、捕获 2/4 次重复与 2/3 次乒乓搜索，并在 85% 上下文触发优雅收尾。</p></li>
    <li><span class="num">STEP 03 / 隔离</span><b>Frozen Debian 13 沙箱</b><p>每次 <code>bash</code> 通过 <code>bubblewrap</code> 进入只读无网 RootFS + 语料环境；支持 AFS 离线 <code>bwrap</code> 包与国内双镜像自动回退。</p></li>
    <li><span class="num">STEP 04 / 桥接</span><b>XML 工具调用恢复</b><p><code>inspect-bridge.ts</code> 自动恢复泄漏在文本或 <code>reasoning_content</code> 中的 <code>&lt;tool_call&gt;</code> 调用，防止长思考后误停机。</p></li>
    <li><span class="num">STEP 05 / 计分</span><b>阅读回执 + 精准口径</b><p>强制校验 ≥1 次宿主 <code>read</code> 凭据；JSON 合法但偏离格式时给予 1 次无工具修复机会；全部失败样本计零纳入宏平均。</p></li>
  </ol>

  <div class="formula-box">
    <strong>评测指标精确计算口径确认（以每题实际返回篇数为准）：</strong>
    DCI-Bench 允许模型对每道题提交 <strong>1 至 10 篇</strong> 去重候选文档（记返回列表前 <i>k</i> = 10 篇为集合 <i>P</i>，实际返回篇数 |<i>P</i>| ∈ [1, 10]；真实正例集合为 <i>G</i>，|<i>G</i>| ∈ [1, 10]，本轮 16 任务均值 <strong>{mean_gold:.2f} 篇</strong>）。经源码 <code>dci_bench/scoring/retrieval.py</code>（<code>precision_at_k</code> / <code>f1_at_k</code>）核实，<strong>F1@10 并非按固定窗口 10 分母计算，而是严格按每题实际返回文档数 |<i>P</i>| 计算 Precision</strong>：
    <div class="formula-grid">
      <div class="formula-item">
        <b>★ 主指标：F1@10</b>
        <div class="math">F1 = 2·TP / (|P| + |G|)</div>
        <span>Precision = TP / |<i>P</i>|，Recall = TP / |<i>G</i>|；同时惩罚漏检与末尾冗余凑数，对“精准收敛答案”极为敏感。</span>
      </div>
      <div class="formula-item">
        <b>排序质量：nDCG@10</b>
        <div class="math">DCG@10 / IDCG@10</div>
        <span>采用线性相关性增益与 log<sub>2</sub>(<i>i</i> + 1) 折损；反映核心正例排位是否靠前，受末尾低分补全影响极小。</span>
      </div>
      <div class="formula-item">
        <b>覆盖能力：Recall@10</b>
        <div class="math">TP / |G|</div>
        <span>衡量 1–10 篇候选内找全全部正例的能力；正例多于 1 篇时（如网页/医疗/法律），多轮深挖收益直接体现于此。</span>
      </div>
      <div class="formula-item">
        <b>决策粒度：平均提交数</b>
        <div class="math">mean(|P|) on valid</div>
        <span>与 F1@10 并列展示，直观揭示模型提交保守或激进倾向（Gemma-4 {g4_ov["mean_pred_valid_macro"]:.2f} 篇 vs Qwen {q38_ov["mean_pred_valid_macro"]:.2f}–{q36_ov["mean_pred_valid_macro"]:.2f} 篇 vs BM25 {bm_ov["mean_pred_valid_macro"]:.2f} 篇）。</span>
      </div>
    </div>
  </div>
</section>

<!-- ==================== 3. EVALUATION RESULTS ==================== -->
<section id="results" tabindex="-1">
  <div class="eyebrow">SECTION 03 · 16-TASK BENCHMARK RESULTS</div>
  <h2><span class="sec-num">03</span>评测结果总览：三款模型与 BM25 基线（16 任务 Test 集）</h2>
  <p class="lead">
    下表汇总 4 个系统在完全一致的 16 项活跃任务（每系统 800 道独立 <code>test</code> 题 × Lite 200 / Full 1,000 = <strong>1,600 次执行</strong>）上的总体成绩。<strong>所有均值均将失败样本按 <code>0.0</code> 计入（All-Sample Macro）</strong>，浅绿高亮列为对应分档最高分。
  </p>

  <div class="toolbar" aria-label="总榜分档切换">
    <div class="btn-group" role="group" aria-label="总榜档位">
      <button type="button" class="btn-tab lb-tab" data-tier="overall" aria-pressed="true">双档综合均值 (Lite+Full)</button>
      <button type="button" class="btn-tab lb-tab" data-tier="lite" aria-pressed="false">Lite · 200 候选池</button>
      <button type="button" class="btn-tab lb-tab" data-tier="full" aria-pressed="false">Full · 1,000 候选池</button>
    </div>
    <span class="muted">括号内为 2,000 次配对聚类 Bootstrap 95% 置信区间（单档共 800 次执行/系统）</span>
  </div>

  <div class="table-wrap" id="lb-overall">
    <table aria-label="双档综合均值总榜">
      <thead><tr><th>系统 / 模型</th><th class="num">★ F1@10（主指标）</th><th class="num">nDCG@10</th><th class="num">Recall@10</th><th class="num">平均提交数</th><th class="num">有效率 (Valid)</th><th class="num">全召回 / 零召回</th></tr></thead>
      <tbody>{make_leaderboard_rows("overall")}</tbody>
    </table>
  </div>

  <div class="table-wrap" id="lb-lite" hidden>
    <table aria-label="Lite 200 总榜">
      <thead><tr><th>系统 / 模型</th><th class="num">★ F1@10 [95% CI]</th><th class="num">nDCG@10 [95% CI]</th><th class="num">Recall@10 [95% CI]</th><th class="num">平均提交数</th><th class="num">有效率 (Valid)</th><th class="num">全召回 / 零召回</th></tr></thead>
      <tbody>{make_leaderboard_rows("lite")}</tbody>
    </table>
  </div>

  <div class="table-wrap" id="lb-full" hidden>
    <table aria-label="Full 1000 总榜">
      <thead><tr><th>系统 / 模型</th><th class="num">★ F1@10 [95% CI]</th><th class="num">nDCG@10 [95% CI]</th><th class="num">Recall@10 [95% CI]</th><th class="num">平均提交数</th><th class="num">有效率 (Valid)</th><th class="num">全召回 / 零召回</th></tr></thead>
      <tbody>{make_leaderboard_rows("full")}</tbody>
    </table>
  </div>

  <div class="grid-2">
    <figure class="figure-card">
      <div class="figure-head">
        <h3>核心指标横向对比（★ F1@10 / nDCG@10 / Recall@10）</h3>
        <span class="muted" id="bar-tier-label">当前展示：双档综合均值</span>
      </div>
      <div class="svg-scroll">
        <svg id="chart-bars" viewBox="0 0 560 285" xmlns="http://www.w3.org/2000/svg"></svg>
      </div>
    </figure>

    <figure class="figure-card">
      <div class="figure-head">
        <h3>提交篇数 vs 检索质量权衡（为什么 F1@10 与 nDCG/Recall 分化？）</h3>
        <span class="muted">横轴：平均提交篇数（越靠右提交越多）；篇均真值仅 {mean_gold:.2f} 篇</span>
      </div>
      <div class="svg-scroll">
        <svg id="chart-tradeoff" viewBox="0 0 560 285" xmlns="http://www.w3.org/2000/svg"></svg>
      </div>
    </figure>
  </div>

  <div class="note info">
    <strong>核心权衡洞察：</strong>在 800 道正式题上，篇均正例仅 <strong>{mean_gold:.2f} 篇</strong>。Gemma-4 平均仅提交 <strong>{g4_ov["mean_pred_valid_macro"]:.2f} 篇</strong>（最贴近真值规模），因此以 <strong>{pct(g4_ov["f1_at_10"])}</strong> 微弱位居 <code>F1@10</code> 第一（但与 Qwen3.8 的 {pct(q38_ov["f1_at_10"])} 差异在 Bootstrap 检验中跨零，无统计显著性）；而 <strong>Qwen3.8-27B</strong> 倾向于提交更多候选（<strong>{q38_ov["mean_pred_valid_macro"]:.2f} 篇</strong>），虽然末尾候选稀释了 Precision（压低了 F1@10），却使其 <strong><code>nDCG@10</code> 高出 Gemma-4 +{(q38_ov["ndcg_at_10"]-g4_ov["ndcg_at_10"])*100:.2f} pp</strong>、<strong><code>Recall@10</code> 高出 +{(q38_ov["recall_at_10"]-g4_ov["recall_at_10"])*100:.2f} pp</strong>，且在更严苛的头部截断指标 <code>F1@1</code>（<strong>{pct(q38_ov["f1_at_1"])}</strong> vs {pct(g4_ov["f1_at_1"])}）与 <code>F1@3</code>（<strong>{pct(q38_ov["f1_at_3"])}</strong> vs {pct(g4_ov["f1_at_3"])}）上同样保持大幅领先。
  </div>

  <h3>16 任务逐项完整矩阵（可筛选、可排序、自动高亮单题最佳）</h3>
  <div class="toolbar" aria-label="16 任务筛选器">
    <div class="toolbar-filters">
      <label>档位 <select id="task-tier">
        <option value="mean">双档均值 (Lite+Full)</option>
        <option value="lite">仅 Lite (200)</option>
        <option value="full">仅 Full (1,000)</option>
      </select></label>
      <label>语言 <select id="task-lang">
        <option value="all">全部 16 任务</option>
        <option value="en">英文 EN (8)</option>
        <option value="zh">中文 ZH (8)</option>
      </select></label>
      <label>排序依据 <select id="task-sort">
        <option value="default">任务名称 A→Z</option>
        <option value="q38_f1">按 Qwen3.8 F1@10 降序</option>
        <option value="g4_f1">按 Gemma-4 F1@10 降序</option>
        <option value="q38_ndcg">按 Qwen3.8 nDCG@10 降序</option>
        <option value="bm_rec">按 BM25 Recall@10 降序</option>
      </select></label>
      <label>搜索 <input id="task-search" type="search" placeholder="输入任务或领域..."></label>
    </div>
    <span id="task-matrix-count" class="muted">16 任务 × 4 系统</span>
  </div>

  <div class="table-wrap">
    <table id="task-matrix-table" aria-label="16 任务各系统表现">
      <thead>
        <tr>
          <th>任务 / 均正例</th>
          <th>系统</th>
          <th class="num">★ F1@10</th>
          <th class="num">nDCG@10</th>
          <th class="num">Recall@10</th>
          <th class="num">平均提交数</th>
          <th class="num">有效率 (Valid)</th>
        </tr>
      </thead>
      <tbody id="task-matrix-body"></tbody>
    </table>
  </div>
</section>

<!-- ==================== 4. DEEP ANALYSIS ==================== -->
<section id="analysis" tabindex="-1">
  <div class="eyebrow">SECTION 04 · DIAGNOSTICS, SIGNIFICANCE &amp; VERIFICATION</div>
  <h2><span class="sec-num">04</span>深度分析：显著性检验、中英表现、交互效率与工程修复实证</h2>

  <h3>4.1 配对聚类 Bootstrap 显著性对比（Lite / Full 分别检验，2,000 次重抽样）</h3>
  <div class="table-wrap">
    <table>
      <thead><tr><th>配对模型差值（A − B）</th><th>档位</th><th class="num">Δ F1@10 ★ [95% CI]</th><th class="num">Δ nDCG@10 [95% CI]</th><th class="num">Δ Recall@10 [95% CI]</th></tr></thead>
      <tbody>{''.join(pair_rows)}</tbody>
    </table>
  </div>

  <h3>4.2 中英文分组表现与扩池鲁棒性（Lite 200 → Full 1,000）</h3>
  <div class="table-wrap">
    <table>
      <thead><tr><th>语言分组</th><th>系统</th><th class="num">★ 均值 F1@10 (L / F)</th><th class="num">均值 nDCG@10</th><th class="num">均值 Recall@10</th><th class="num">平均提交数</th><th class="num">总有效率</th></tr></thead>
      <tbody>{''.join(lang_rows)}</tbody>
    </table>
  </div>
  <p class="muted">从 Lite 200 扩大 5 倍到 Full 1,000 候选池后，<strong>Gemma-4-31B-it</strong> 表现出最小的绝对指标衰减（ΔF1 {g4_fl["f1_at_10"]*100:+.2f} pp, ΔRecall {g4_fl["recall_at_10"]*100:+.2f} pp），<strong>Qwen3.8-27B</strong> 则在 1,000 篇大池上依然维持 <strong>{pct(q38["full"]["valid_rate"])}</strong> 高有效率与领先的 <strong>{pct(q38["full"]["macro"]["ndcg_at_10"]["estimate"])}</strong> nDCG@10；所有模型在中文 8 任务上的 F1@10 / nDCG@10 均普遍高于英文 8 任务（主要因英文包含 <code>web_en</code> 多跳与 <code>legal_en</code> 隐私条款等高难度长尾题）。</p>

  <h3>4.3 行为模式、稳定性与资源消耗画像</h3>
  <div class="table-wrap">
    <table>
      <thead><tr><th>诊断维度</th><th>Qwen3.8-27B</th><th>Gemma-4-31B-it</th><th>Qwen3.6-35B-A3B</th><th>BM25 基线</th></tr></thead>
      <tbody>{''.join(eff_rows_html)}</tbody>
    </table>
  </div>

  <h3>4.4 XML <code>&lt;tool_call&gt;</code> 桥接修复与 Stage2 补跑实测验证（2026-11-29）</h3>
  <p>本轮排查出 Qwen 系列在思考内容或文本体中泄漏原生 XML <code>&lt;tool_call&gt;</code> 标签时会被 OpenAI 适配层视为普通文本而过早停机。在 <code>pi-dci/scripts/adapters/inspect-bridge.ts</code> 实装结构化回退解析、并在 4× RTX 5090 上重跑受影响最明显的 3 组实验后，所有修复前/后实测提升均已合入上方 16 任务正式总榜：</p>
  <div class="table-wrap">
    <table>
      <thead><tr><th>实验对象</th><th>版本状态</th><th class="num">有效率</th><th class="num">★ F1@10 (L / F)</th><th class="num">nDCG@10</th><th class="num">Recall@10</th><th class="num">均值提交数</th><th class="num">任务耗时</th><th class="num"><code>tool_xml_*</code> 实况恢复</th></tr></thead>
      <tbody>{lv_rows_html}</tbody>
    </table>
  </div>
</section>

<!-- ==================== 5. ROADMAP ==================== -->
<section id="roadmap" tabindex="-1">
  <div class="eyebrow">SECTION 05 · NEXT STEPS</div>
  <h2><span class="sec-num">05</span>阶段总结与下一步计划</h2>
  <div class="grid-2">
    <article class="card">
      <span class="card-tag">NEXT 01 · 数据集闭环</span>
      <h3>发布完整 20 任务版本</h3>
      <p>合入已验收的 <code>encyclopedia_en</code>（MuSiQue）与 <code>encyclopedia_zh</code>（MIRACL-zh）新候选池，并推进 <code>scientific_zh</code>（NeuCLIRTech）与 <code>enterprise_zh</code>（AIOps）的人工复核与页级补标，恢复完整 20 任务 / 10 领域评测口径。</p>
    </article>
    <article class="card">
      <span class="card-tag">NEXT 02 · 提交尺度与指标校准</span>
      <h3>协同评估 F1@10、nDCG@10 与提交校准</h3>
      <p>当前实证表明各模型提交篇数习惯差异显著（Gemma-4 {g4_ov["mean_pred_valid_macro"]:.2f} vs Qwen3.8 {q38_ov["mean_pred_valid_macro"]:.2f} vs Qwen3.6 {q36_ov["mean_pred_valid_macro"]:.2f} 篇），在篇均正例仅 {mean_gold:.2f} 篇时直接决定 F1@10 排序。后续可在提示词中更清晰说明按相关性自信阈值截断提交，同时持续并列追踪 F1@10 / nDCG@10 / Recall@10。</p>
    </article>
    <article class="card">
      <span class="card-tag">NEXT 03 · 工程稳定性提升</span>
      <h3>收敛 Qwen3.6 无效输出与上下文管理</h3>
      <p>尽管 XML <code>&lt;tool_call&gt;</code> 修复已将 <code>web_en</code> 有效率拉升 +{(web_after["valid_rate"]-web_before["valid_rate"])*100:.0f} pp（{web_before["valid_rate"]*100:.0f}%→{web_after["valid_rate"]*100:.0f}%），Qwen3.6 全量仍有 {q36_fail_total} 次失败（{q36_fail_desc}）。下一步将细化多轮长思考下的停机修复提示与截断保护。</p>
    </article>
    <article class="card">
      <span class="card-tag">NEXT 04 · 模型横向扩展</span>
      <h3>扩展前沿闭源与开源模型基线</h3>
      <p>复用当前已稳定验证的 <code>dci-document-pool-v3-unbudgeted</code> 协议、Frozen Debian 13 沙箱及离线 <code>bubblewrap</code> 保障链路，补充前沿旗舰闭源 API 与更大尺寸开源推理模型，形成完整梯队榜。</p>
    </article>
  </div>
</section>
</main>

<footer>
  <div>DCI-Bench 进展报告（离线自包含版 · 2026-11-29）｜ 数据来源：<code>results/analysis/test16-round2-20261129/comparison.json</code></div>
  <div>全部 6,400 条评测轨迹、哈希清单与运行配置均不可变归档于仓库本地结果目录。</div>
</footer>
</div>

<script>
// Keep navigation inside the report when an embedded preview inherits the host URL.
document.addEventListener("click", (event) => {{
  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest('a[href^="#"]');
  if (!link) return;
  const target = document.getElementById(link.getAttribute("href").slice(1));
  if (!target) return;
  event.preventDefault();
  target.focus({{ preventScroll: true }});
  target.scrollIntoView({{
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
    block: "start"
  }});
}}, true);
</script>

<script>
const DATA = {payload_json};

// 1. Data coverage view & filter controls
(function initDataSection() {{
  const btnMatrix = document.getElementById("data-view-matrix");
  const btnTable = document.getElementById("data-view-table");
  const wrapMatrix = document.getElementById("data-matrix-wrap");
  const wrapTable = document.getElementById("data-list-wrap");
  const selStatus = document.getElementById("data-filter-status");
  const selLang = document.getElementById("data-filter-lang");
  const countEl = document.getElementById("data-filter-count");

  function switchView(mode) {{
    const isMatrix = mode === "matrix";
    btnMatrix.setAttribute("aria-pressed", String(isMatrix));
    btnTable.setAttribute("aria-pressed", String(!isMatrix));
    wrapMatrix.hidden = !isMatrix;
    wrapTable.hidden = isMatrix;
  }}
  btnMatrix.addEventListener("click", () => switchView("matrix"));
  btnTable.addEventListener("click", () => switchView("table"));

  function applyFilter() {{
    const st = selStatus.value;
    const lg = selLang.value;
    let shown = 0;
    document.querySelectorAll("#data-matrix-table .cell").forEach((cell) => {{
      const isAct = cell.dataset.active === "true";
      const okSt = st === "all" || (st === "active" && isAct) || (st === "replacing" && !isAct);
      const okLg = lg === "all" || cell.dataset.lang === lg;
      cell.style.opacity = (okSt && okLg) ? "1" : "0.22";
    }});
    document.querySelectorAll("#data-list-table tbody tr").forEach((tr) => {{
      const isAct = tr.dataset.active === "true";
      const okSt = st === "all" || (st === "active" && isAct) || (st === "replacing" && !isAct);
      const okLg = lg === "all" || tr.dataset.lang === lg;
      const show = okSt && okLg;
      tr.hidden = !show;
      if (show) shown++;
    }});
    if (st === "all" && lg === "all") {{
      countEl.textContent = "显示 20 / 20 任务（16 已评测 + 4 替换中）";
    }} else {{
      const activeTotal = document.querySelectorAll("#data-list-table tbody tr:not([hidden])").length;
      countEl.textContent = `筛选命中 ${{activeTotal}} / 20 任务`;
    }}
  }}
  selStatus.addEventListener("change", applyFilter);
  selLang.addEventListener("change", applyFilter);
  applyFilter();
}})();

// 2. Leaderboard tabs + Dynamic SVG Grouped Bar Chart + Trade-off Scatter SVG
(function initLeaderboardAndCharts() {{
  const tabs = document.querySelectorAll(".lb-tab");
  const panels = {{
    overall: document.getElementById("lb-overall"),
    lite: document.getElementById("lb-lite"),
    full: document.getElementById("lb-full"),
  }};
  const tierLabel = document.getElementById("bar-tier-label");
  const tierNames = {{ overall: "当前展示：双档综合均值", lite: "当前展示：Lite (200 候选池)", full: "当前展示：Full (1,000 候选池)" }};

  function renderBars(tier) {{
    const svg = document.getElementById("chart-bars");
    const metrics = [
      {{ key: "f1", label: "★ F1@10" }},
      {{ key: "ndcg", label: "nDCG@10" }},
      {{ key: "recall", label: "Recall@10" }},
    ];
    const W = 560, H = 285, padL = 44, padR = 16, padT = 32, padB = 46;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const groupW = plotW / metrics.length;
    const barW = 30, gap = 8;
    const yMax = 0.80;

    let parts = [];
    // Legend at top
    DATA.systems.forEach((sys, i) => {{
      const lx = padL + i * 130;
      parts.push(`<rect x="${{lx}}" y="8" width="11" height="11" rx="3" fill="${{DATA.colors[sys]}}"/>`);
      parts.push(`<text x="${{lx + 15}}" y="17.5" font-size="11.5" font-weight="600" fill="#193b36">${{sys}}</text>`);
    }});
    // Horizontal gridlines
    [0, 0.2, 0.4, 0.6, 0.8].forEach((v) => {{
      const y = padT + plotH * (1 - v / yMax);
      parts.push(`<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="#e4e9df" stroke-dasharray="${{v === 0 ? '' : '3 3'}}"/>`);
      parts.push(`<text x="${{padL - 7}}" y="${{(y + 4).toFixed(1)}}" text-anchor="end" font-size="11" fill="#5b6d63">${{Math.round(v * 100)}}%</text>`);
    }});

    metrics.forEach((m, gi) => {{
      const gx = padL + gi * groupW + groupW * 0.5;
      const totalBarsW = DATA.systems.length * barW + (DATA.systems.length - 1) * gap;
      const startX = gx - totalBarsW / 2;
      parts.push(`<text x="${{gx.toFixed(1)}}" y="${{H - 14}}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#193b36">${{m.label}}</text>`);

      DATA.systems.forEach((sys, si) => {{
        const val = DATA.macro[sys][tier][m.key];
        const h = Math.max(2, (val / yMax) * plotH);
        const bx = startX + si * (barW + gap);
        const by = padT + plotH - h;
        parts.push(`<rect x="${{bx.toFixed(1)}}" y="${{by.toFixed(1)}}" width="${{barW}}" height="${{h.toFixed(1)}}" rx="4" fill="${{DATA.colors[sys]}}"/>`);
        parts.push(`<text x="${{(bx + barW / 2).toFixed(1)}}" y="${{(by - 5).toFixed(1)}}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${{DATA.colors[sys]}}">${{(val * 100).toFixed(1)}}</text>`);
      }});
    }});
    svg.innerHTML = parts.join("");
  }}

  function renderTradeoff(tier) {{
    const svg = document.getElementById("chart-tradeoff");
    const W = 560, H = 285, padL = 46, padR = 24, padT = 26, padB = 46;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xMin = 2.0, xMax = 10.8, yMin = 0.0, yMax = 0.78;
    const mapX = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const mapY = (y) => padT + plotH * (1 - (y - yMin) / (yMax - yMin));

    let parts = [];
    // Legend for F1 vs nDCG
    parts.push(`<circle cx="${{padL + 6}}" cy="12" r="5" fill="#193b36"/><text x="${{padL + 16}}" y="16" font-size="11.5" font-weight="600" fill="#193b36">实心圆 = ★ F1@10</text>`);
    parts.push(`<rect x="${{padL + 140}}" y="7" width="10" height="10" rx="2" fill="none" stroke="#193b36" stroke-width="2"/><text x="${{padL + 156}}" y="16" font-size="11.5" font-weight="600" fill="#193b36">空心方框 = nDCG@10（虚线相连）</text>`);

    // Reference vertical line at mean_gold
    const gx = mapX(DATA.mean_gold);
    parts.push(`<line x1="${{gx.toFixed(1)}}" y1="${{padT}}" x2="${{gx.toFixed(1)}}" y2="${{padT + plotH}}" stroke="#d9a043" stroke-width="1.5" stroke-dasharray="4 3"/>`);
    parts.push(`<text x="${{(gx + 4).toFixed(1)}}" y="${{padT + 14}}" font-size="10.5" font-weight="600" fill="#9a6408">篇均正例 ${{DATA.mean_gold.toFixed(2)}}</text>`);

    // Gridlines
    [0.2, 0.4, 0.6].forEach((v) => {{
      const y = mapY(v);
      parts.push(`<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="#e4e9df" stroke-dasharray="3 3"/>`);
      parts.push(`<text x="${{padL - 7}}" y="${{(y + 4).toFixed(1)}}" text-anchor="end" font-size="11" fill="#5b6d63">${{Math.round(v * 100)}}%</text>`);
    }});
    parts.push(`<line x1="${{padL}}" y1="${{padT + plotH}}" x2="${{W - padR}}" y2="${{padT + plotH}}" stroke="#cbd5c9"/>`);
    [3, 4, 5, 6, 7, 8, 9, 10].forEach((xVal) => {{
      const x = mapX(xVal);
      parts.push(`<text x="${{x.toFixed(1)}}" y="${{H - 24}}" text-anchor="middle" font-size="11" fill="#5b6d63">${{xVal}}</text>`);
    }});
    parts.push(`<text x="${{(padL + plotW / 2).toFixed(1)}}" y="${{H - 7}}" text-anchor="middle" font-size="11.5" fill="#193b36" font-weight="600">有效样本平均提交篇数 |P|</text>`);

    DATA.systems.forEach((sys) => {{
      const d = DATA.macro[sys][tier];
      const cx = mapX(d.pred);
      const yF1 = mapY(d.f1);
      const yNdcg = mapY(d.ndcg);
      const col = DATA.colors[sys];

      parts.push(`<line x1="${{cx.toFixed(1)}}" y1="${{yF1.toFixed(1)}}" x2="${{cx.toFixed(1)}}" y2="${{yNdcg.toFixed(1)}}" stroke="${{col}}" stroke-width="2" stroke-dasharray="3 2" opacity="0.7"/>`);
      parts.push(`<rect x="${{(cx - 5.5).toFixed(1)}}" y="${{(yNdcg - 5.5).toFixed(1)}}" width="11" height="11" rx="2" fill="white" stroke="${{col}}" stroke-width="2.4"/>`);
      parts.push(`<circle cx="${{cx.toFixed(1)}}" cy="${{yF1.toFixed(1)}}" r="6.5" fill="${{col}}" stroke="white" stroke-width="1.5"/>`);

      const shortName = sys === "Gemma-4-31B-it" ? "Gemma4" : (sys === "Qwen3.8-27B" ? "Qwen3.8" : (sys === "Qwen3.6-35B-A3B" ? "Qwen3.6" : "BM25"));
      const anchor = sys === "BM25" ? "end" : "middle";
      const labelDx = sys === "BM25" ? -4 : 0;
      const topLabelY = Math.min(yF1, yNdcg) - 10;
      const botLabelY = Math.max(yF1, yNdcg) + 16;
      const topIsNdcg = yNdcg < yF1;
      parts.push(`<text x="${{(cx + labelDx).toFixed(1)}}" y="${{topLabelY.toFixed(1)}}" text-anchor="${{anchor}}" font-size="10.5" font-weight="700" fill="${{col}}">${{shortName}} ${{topIsNdcg ? 'nDCG ' + (d.ndcg*100).toFixed(1) : 'F1 ' + (d.f1*100).toFixed(1)}}%</text>`);
      parts.push(`<text x="${{(cx + labelDx).toFixed(1)}}" y="${{botLabelY.toFixed(1)}}" text-anchor="${{anchor}}" font-size="10.5" font-weight="700" fill="${{col}}">${{topIsNdcg ? 'F1 ' + (d.f1*100).toFixed(1) : 'nDCG ' + (d.ndcg*100).toFixed(1)}}%</text>`);
    }});
    svg.innerHTML = parts.join("");
  }}

  function setTier(tier) {{
    tabs.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tier === tier)));
    Object.entries(panels).forEach(([k, el]) => el.hidden = k !== tier);
    tierLabel.textContent = tierNames[tier];
    renderBars(tier);
    renderTradeoff(tier);
  }}
  tabs.forEach((b) => b.addEventListener("click", () => setTier(b.dataset.tier)));
  setTier("overall");
}})();

// 3. Interactive 16-Task Matrix
(function initTaskMatrix() {{
  const tierSel = document.getElementById("task-tier");
  const langSel = document.getElementById("task-lang");
  const sortSel = document.getElementById("task-sort");
  const searchEl = document.getElementById("task-search");
  const countEl = document.getElementById("task-matrix-count");
  const tbody = document.getElementById("task-matrix-body");

  function fmtPct(v) {{ return (v * 100).toFixed(2) + "%"; }}

  function render() {{
    const tier = tierSel.value;
    const lang = langSel.value;
    const sortBy = sortSel.value;
    const query = searchEl.value.trim().toLowerCase();

    let tasks = DATA.tasks_16.filter((t) => {{
      if (lang !== "all" && !t.endsWith("_" + lang)) return false;
      if (query) {{
        const lbl = (DATA.task_labels[t] || "").toLowerCase();
        if (!t.toLowerCase().includes(query) && !lbl.includes(query)) return false;
      }}
      return true;
    }});

    tasks.sort((a, b) => {{
      if (sortBy === "q38_f1") return DATA.per_task[b].systems["Qwen3.8-27B"][tier].f1 - DATA.per_task[a].systems["Qwen3.8-27B"][tier].f1;
      if (sortBy === "g4_f1") return DATA.per_task[b].systems["Gemma-4-31B-it"][tier].f1 - DATA.per_task[a].systems["Gemma-4-31B-it"][tier].f1;
      if (sortBy === "q38_ndcg") return DATA.per_task[b].systems["Qwen3.8-27B"][tier].ndcg - DATA.per_task[a].systems["Qwen3.8-27B"][tier].ndcg;
      if (sortBy === "bm_rec") return DATA.per_task[b].systems["BM25"][tier].recall - DATA.per_task[a].systems["BM25"][tier].recall;
      return a.localeCompare(b);
    }});

    countEl.textContent = `${{tasks.length}} / 16 任务 × 4 系统`;
    const rows = [];
    const totalDenom = tier === "mean" ? 100 : 50;

    tasks.forEach((task) => {{
      const tObj = DATA.per_task[task];
      const maxF1 = Math.max(...DATA.systems.map((s) => tObj.systems[s][tier].f1));
      const maxNdcg = Math.max(...DATA.systems.map((s) => tObj.systems[s][tier].ndcg));
      const maxRec = Math.max(...DATA.systems.map((s) => tObj.systems[s][tier].recall));

      DATA.systems.forEach((sys, idx) => {{
        const c = tObj.systems[sys][tier];
        const col = DATA.colors[sys];
        const taskCell = idx === 0
          ? `<th rowspan="4" style="vertical-align:top;background:#fafcf9;border-right:1px solid #e7ece4;">${{task}}<small>${{DATA.task_labels[task] || ""}}</small><small style="color:#176b56;margin-top:4px;">均正例 ${{tObj.gold.toFixed(2)}}</small></th>`
          : "";
        const f1Cls = Math.abs(c.f1 - maxF1) < 1e-9 ? "num is-best" : "num";
        const ndcgCls = Math.abs(c.ndcg - maxNdcg) < 1e-9 ? "num is-best" : "num";
        const recCls = Math.abs(c.recall - maxRec) < 1e-9 ? "num is-best" : "num";
        const borderStyle = idx === DATA.systems.length - 1 ? ' style="border-bottom:2px solid #cbd5c9"' : "";
        rows.push(
          `<tr>` +
          taskCell +
          `<td${{borderStyle}}><span class="dot" style="background:${{col}}"></span>${{sys}}</td>` +
          `<td class="${{f1Cls}}"${{borderStyle}}><b>${{fmtPct(c.f1)}}</b></td>` +
          `<td class="${{ndcgCls}}"${{borderStyle}}>${{fmtPct(c.ndcg)}}</td>` +
          `<td class="${{recCls}}"${{borderStyle}}>${{fmtPct(c.recall)}}</td>` +
          `<td class="num"${{borderStyle}}>${{c.pred.toFixed(2)}}</td>` +
          `<td class="num"${{borderStyle}}>${{c.valid}}/${{totalDenom}}</td>` +
          `</tr>`
        );
      }});
    }});
    tbody.innerHTML = rows.join("");
  }}

  [tierSel, langSel, sortSel].forEach((el) => el.addEventListener("change", render));
  searchEl.addEventListener("input", render);
  render();
}})();
</script>
</body>
</html>
"""


def main() -> None:
    data = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(build_html(data), encoding="utf-8")
    print(f"Wrote standalone HTML progress page to {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
