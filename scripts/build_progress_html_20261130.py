#!/usr/bin/env python3
"""Generate standalone HTML progress page docs/project-progress-20261130/index.html from verified JSON."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from progress_neural_baselines import EMBEDDING, RERANKER, NEW_PAIRS, add_neural_baselines

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_PATH = ROOT / "results/analysis/test18-round3-20261130/comparison.json"
OUTPUT_HTML = ROOT / "docs/project-progress-20261130/index.html"

TASK_META = [
    ("argumentation", "论证检索", "en", "argumentation_en", "gapfill_arguana_en", "ArguAna · 辩论反驳检索", "1–1", True, "已完成 18 项正式评测"),
    ("argumentation", "论证检索", "zh", "argumentation_zh", "gapfill_cedar_zh_v2", "CEDAR-zh v2 · 中文辩论证据", "1–8", True, "已完成 18 项正式评测"),
    ("enterprise", "企业知识", "en", "enterprise_en", "wixqa_expertwritten", "WixQA ExpertWritten · 客服/帮助文档", "1–3", True, "已完成 18 项正式评测"),
    ("enterprise", "企业知识", "zh", "enterprise_zh", "gapfill_cfqa_enterprise_zh", "CFQA 年报检索（低区分度，待替换）", "1–4", False, "BM25 Dev 召回 90%；已审计 AIOps 中兴文档页级改造方案，待正式补标"),
    ("finance", "金融", "en", "finance_en", "domain_fiqa_test", "FiQA · 英文金融问答语料", "1–10", True, "已完成 18 项正式评测"),
    ("finance", "金融", "zh", "finance_zh", "r4_rawqa_hc3_zh_finance", "HC3-zh Finance · 中文金融问答", "1–6", True, "已完成 18 项正式评测"),
    ("general_qa", "通用问答", "en", "general_qa_en", "gapfill_beir_quora_exact_dedup", "BEIR Quora（精确去重版）", "1–6", True, "已完成 18 项正式评测"),
    ("general_qa", "通用问答", "zh", "general_qa_zh", "r4_rawqa_hc3_zh_open_qa", "HC3-zh OpenQA · 中文开放问答", "1–3", True, "已完成 18 项正式评测"),
    ("legal", "法律", "en", "legal_en", "gapfill_privacyqa_legal_en", "PrivacyQA · 隐私条款句子检索", "1–10", True, "已完成 18 项正式评测（pos10 新源）"),
    ("legal", "法律", "zh", "legal_zh", "gapfill_stard_legal_zh", "STARD · 中文法条咨询检索", "1–7", True, "已完成 18 项正式评测（pos10 新源）"),
    ("medical", "医疗", "en", "medical_en", "gapfill_medquad_rawqa", "MedQuAD · 英文医疗权威问答", "1–1", True, "已完成 18 项正式评测"),
    ("medical", "医疗", "zh", "medical_zh", "gapfill_mteb_cmedqa_retrieval", "cMedQA Retrieval · 中文医疗检索", "1–9", True, "已完成 18 项正式评测"),
    ("scientific", "科研", "en", "scientific_en", "domain_qasper_dev_fullcorpus", "QASPER FullCorpus · 英文学术论文", "1–1", True, "已完成 18 项正式评测"),
    ("scientific", "科研", "zh", "scientific_zh", "r4_rawqa_csl_zh", "CSL-zh 摘要检索（低区分度，待替换）", "1–1", False, "BM25 Dev 召回 100%；已完成 NeuCLIRTech 中文科研预审流程 smoke 验证"),
    ("software", "软件技术", "en", "software_en", "gapfill_android_en", "Android / SE StackExchange · 英文技术", "1–7", True, "已完成 18 项正式评测"),
    ("software", "软件技术", "zh", "software_zh", "gapfill_t2ranking_software_zh", "T2Ranking Software · 中文软件问答", "1–6", True, "已完成 18 项正式评测"),
    ("web", "网页检索", "en", "web_en", "gapfill_browsecomp_plus_en", "BrowseComp-Plus · 多跳复杂网页", "2–10", True, "已完成 18 项正式评测"),
    ("web", "网页检索", "zh", "web_zh", "gapfill_mteb_duretrieval", "DuRetrieval · 中文网页搜索", "1–10", True, "已完成 18 项正式评测"),
    ("encyclopedia", "百科", "en", "encyclopedia_en", "encyclopedia_musique_ans_dev", "MuSiQue · 英文百科 2/3/4-hop 检索", "2–4", True, "新百科已合入；六系统正式 Test 50 × Lite/Full 完成"),
    ("encyclopedia", "百科", "zh", "encyclopedia_zh", "encyclopedia_miracl_zh_dev", "MIRACL-zh · 中文维基百科检索", "1–7", True, "新百科已合入；六系统正式 Test 50 × Lite/Full 完成"),
]

SYSTEM_COLORS = {
    "Qwen3.8-27B": "#1f6f5c",
    "Gemma-4-31B-it": "#b0631a",
    "Qwen3.6-35B-A3B": "#3d5aa8",
    "BM25": "#8a929b",
    EMBEDDING: "#70608f",
    RERANKER: "#32798a",
}

SYSTEM_DISPLAY = [
    ("Qwen3.8-27B", "Qwen3.8-27B", "Dense · 27B · Think(med)"),
    ("Gemma-4-31B-it", "Gemma-4-31B-it", "Dense · 31B · Think"),
    ("Qwen3.6-35B-A3B", "Qwen3.6-35B-A3B", "MoE · 35B-A3B · Think"),
    (EMBEDDING, EMBEDDING, "Embedding · 8B · Cosine · Top 10"),
    (RERANKER, RERANKER, "Reranker · 独立全池评分 · Top 10"),
    ("BM25", "BM25", "Lexical · CPU k1=1.2 b=0.75"),
]


def pct(v: float, digits: int = 2) -> str:
    return f"{v * 100:.{digits}f}%"


def update_neural_sections(page: str, data: dict[str, Any]) -> str:
    """Extend the existing report without changing its stylesheet or SVG shell."""
    replacements = [
        ("项目进展报告 · 2026-11-30", "项目进展报告 · 2026-12-02"),
        ("三模型 18 任务完整评测", "六系统 18 任务完整评测"),
        ("与同题同池 <strong>BM25 基线</strong>",
         f'与同题同池 <strong>BM25</strong>、<strong>{EMBEDDING}</strong>、<strong>{RERANKER}</strong> 基线'),
        ("4 × 1,800 = 7,200 次评测", "6 × 1,800 = 10,800 次评测"),
        ("三款本地 4×RTX 5090 推理模型与 8 核 CPU BM25 基线",
         "三款本地 LLM、8 核 CPU BM25，以及在 4×RTX 5090 上运行的 embedding / reranker 基线"),
        ("完成全量配对计分与 2,000 次聚类 Bootstrap 检验", "完成全量计分及主要系统对的 2,000 次聚类 Bootstrap 检验"),
        ("4.1 配对聚类 Bootstrap 显著性对比", "4.1 主要系统对的配对聚类 Bootstrap 显著性对比"),
        ("三款模型与 BM25 基线 · 18 任务 Test 集", "三款 LLM 与三条检索基线 · 18 任务 Test 集"),
        ("下表汇总 4 个系统", "下表汇总 6 个系统"),
        ("${tasks.length} / 18 任务 × 4 系统", "${tasks.length} / 18 任务 × ${DATA.systems.length} 系统"),
        ("18 任务 × 4 系统", "18 任务 × 6 系统"),
        ('<th rowspan="4" class="task-cell">', '<th rowspan="${DATA.systems.length}" class="task-cell">'),
        ("全部 7,200 条评测记录与模型轨迹、哈希清单与运行配置均不可变归档于仓库本地结果目录。",
         "10,800 条评测记录已归档；LLM 系统另存轨迹，各系统保留哈希清单与运行配置。"),
        ("离线自包含版 · 2026-11-30", "离线自包含版 · 2026-12-02"),
        ("与提交校准。</p>", "与提交校准；embedding、reranker 与 BM25 均固定返回 10 篇。</p>"),
        ("补充前沿旗舰闭源 API 与更大尺寸开源推理模型，形成完整梯队榜。",
         "已补充 Qwen3-Embedding-8B 与 KaLM 独立全池评分基线；后续继续补充前沿旗舰闭源 API 与更大尺寸开源推理模型。"),
    ]
    for before, after in replacements:
        page = page.replace(before, after)

    baseline_note = (
        '<p class="muted">新增基线（2026-12-02 更新）：Qwen3-Embedding-8B 编码 query，'
        '按归一化向量 cosine 在该 query 的完整候选池内检索；KaLM-Reranker-V1-Large-R2 '
        '独立对全部 200 / 1,000 篇候选打分，不依赖 embedding 第一阶段召回。'
        '两者均按任务与档位预编码 50 道题的候选池并集，逐 query 返回 top 10，任务结束释放临时索引；'
        '各 1,800 / 1,800 条结果有效，选题、题组与冻结 qrels 均已核对。它们直接编码与评分，不使用 LLM Agent 的工具交互沙箱。</p>'
    )
    page = page.replace('  <div class="toolbar" aria-label="总榜分档切换">',
                        baseline_note + '\n  <div class="toolbar" aria-label="总榜分档切换">')
    page = page.replace('<code>results/analysis/test18-round3-20261130/comparison.json</code></div>',
                        '<code>results/analysis/test18-round3-20261130/comparison.json</code>、'
                        '<code>results/neural-baselines/test18-20261201-v1/</code></div>')
    embedding_seconds = data["efficiency"][EMBEDDING]["elapsed_seconds_total"]
    reranker_seconds = data["efficiency"][RERANKER]["elapsed_seconds_total"]
    embedding_evidence = data["neural_baselines"][EMBEDDING]
    reranker_evidence = data["neural_baselines"][RERANKER]
    embedding_config = embedding_evidence["model_config"]
    reranker_config = reranker_evidence["model_config"]
    remaining_cache_files = embedding_evidence["remaining_cache_files"] + reranker_evidence["remaining_cache_files"]
    cache_note = '临时索引文件均已释放。' if remaining_cache_files == 0 else f'临时索引目录仍有 {remaining_cache_files} 个文件。'
    settings_note = (
        '<p class="muted">两条神经基线均为单卡单 worker（共 4 卡）。'
        f'Qwen Embedding：{embedding_config["dtype"]} / {embedding_config["attention"].upper()}、'
        f'max length {embedding_config["max_length"]:,}、batch {embedding_config["batch_size"]}、{embedding_config["pooling"]} pooling；'
        f'KaLM：{reranker_config["dtype"]} / {reranker_config["attention"].upper()}、'
        f'文档 {reranker_config["max_length"]:,} / query {reranker_config["query_max_length"]} tokens、'
        f'chunk {reranker_config["chunk_size"]}、编码 / 评分 batch {reranker_config["batch_size"]} / {reranker_config["score_batch_size"]}、'
        f'{reranker_config["score"]} 相关性分数。两者 query 优先使用冻结任务指令，为空时使用各自模型默认指令；Qwen 文档不加指令。'
        f'本次启动至汇总耗时分别为 {embedding_seconds / 3600:.2f} / {reranker_seconds / 3600:.2f} 小时，含语料编码与运行开销；'
        '表中神经基线单题耗时不含共享语料预编码，不能直接视为端到端成本。'
        f'两者分别编码 {embedding_evidence["documents_encoded"]:,} / {reranker_evidence["documents_encoded"]:,} 篇'
        f'（任务/档位内去重，跨任务可重复），被截断文档分别为 {embedding_evidence["truncated_documents"]:,} / {reranker_evidence["truncated_documents"]:,} 篇；'
        f'完成 {embedding_evidence["index_jobs"]} / {reranker_evidence["index_jobs"]} 个索引任务，{cache_note}'
        '完整设置、权重标识、逐任务索引审计与哈希见结果目录的 <code>launch.json</code>、<code>index-audits/</code> 与 <code>_COMPLETE</code>。</p>'
    )
    page = page.replace('  <h3>4.4 XML ', settings_note + '\n  <h3>4.4 XML ')

    # The six-system legend uses two rows inside the original SVG viewport.
    page = page.replace(
        'const W = 560, H = 285, padL = 44, padR = 16, padT = 32, padB = 46;',
        'const W = 560, H = 285, padL = 44, padR = 16, padT = 58, padB = 46;')
    page = page.replace('const barW = 30, gap = 8;',
                        'const gap = 6;\n    const barW = Math.min(30, Math.floor((groupW - 20 - gap * (DATA.systems.length - 1)) / DATA.systems.length));')
    page = page.replace('const lx = padL + i * 130;',
                        'const lx = padL + (i % 3) * (plotW / 3);\n      const ly = 8 + Math.floor(i / 3) * 20;')
    page = page.replace('x="${lx}" y="8"', 'x="${lx}" y="${ly}"')
    page = page.replace('y="17.5" font-size="11.5"', 'y="${ly + 9.5}" font-size="11.5"')
    page = page.replace('fill="#1c2a26">${sys}</text>', 'fill="#1c2a26">${DATA.legend_labels[sys]}</text>')
    page = page.replace('font-size="10.5" font-weight="700" fill="${DATA.colors[sys]}"',
                        'font-size="9.5" font-weight="700" fill="${DATA.colors[sys]}"')

    old_labels = '''      const shortName = sys === "Gemma-4-31B-it" ? "Gemma4" : (sys === "Qwen3.8-27B" ? "Qwen3.8" : (sys === "Qwen3.6-35B-A3B" ? "Qwen3.6" : "BM25"));
      const anchor = sys === "BM25" ? "end" : "middle";
      const labelDx = sys === "BM25" ? -4 : 0;
      const topLabelY = Math.min(yF1, yNdcg) - 10;
      const botLabelY = Math.max(yF1, yNdcg) + 16;
      const topIsNdcg = yNdcg < yF1;
      parts.push(`<text x="${(cx + labelDx).toFixed(1)}" y="${topLabelY.toFixed(1)}" text-anchor="${anchor}" font-size="10.5" font-weight="700" fill="${col}">${shortName} ${topIsNdcg ? 'nDCG ' + (d.ndcg*100).toFixed(1) : 'F1 ' + (d.f1*100).toFixed(1)}%</text>`);
      parts.push(`<text x="${(cx + labelDx).toFixed(1)}" y="${botLabelY.toFixed(1)}" text-anchor="${anchor}" font-size="10.5" font-weight="700" fill="${col}">${topIsNdcg ? 'F1 ' + (d.f1*100).toFixed(1) : 'nDCG ' + (d.ndcg*100).toFixed(1)}%</text>`);'''
    new_labels = '''      const shortName = DATA.short_names[sys];
      const fixedTen = d.pred === 10;
      const labelX = cx + (fixedTen ? -9 : 0);
      const anchor = fixedTen ? "end" : "middle";
      const topIsNdcg = yNdcg < yF1;
      labels.push({ x: labelX, y: Math.min(yF1, yNdcg) - 10, anchor, col,
        text: `${shortName} ${topIsNdcg ? 'nDCG ' + (d.ndcg*100).toFixed(1) : 'F1 ' + (d.f1*100).toFixed(1)}%` });
      labels.push({ x: labelX, y: Math.max(yF1, yNdcg) + 16, anchor, col,
        text: `${shortName} ${topIsNdcg ? 'F1 ' + (d.f1*100).toFixed(1) : 'nDCG ' + (d.ndcg*100).toFixed(1)}%` });'''
    if old_labels not in page:
        raise ValueError("Historical tradeoff label block changed")
    page = page.replace(old_labels, new_labels)
    start = page.index('  function renderTradeoff(tier) {')
    end = page.index('  function setTier(tier) {', start)
    tradeoff = page[start:end].replace('    let parts = [];', '    let parts = [];\n    const labels = [];')
    tradeoff = tradeoff.replace('    svg.innerHTML = parts.join("");', '''    // Move overlapping text only; metric markers retain their exact coordinates.
    const placed = [];
    labels.sort((a, b) => a.y - b.y).forEach((label) => {
      const width = label.text.length * 5.8;
      const left = label.anchor === "end" ? label.x - width : label.x - width / 2;
      const right = left + width;
      placed.forEach((other) => {
        if (left < other.right + 4 && right > other.left - 4 && Math.abs(label.y - other.y) < 14) {
          label.y = other.y + 14;
        }
      });
      placed.push({ left, right, y: label.y });
      parts.push(`<text x="${label.x.toFixed(1)}" y="${label.y.toFixed(1)}" text-anchor="${label.anchor}" font-size="10.5" font-weight="700" fill="${label.col}">${label.text}</text>`);
    });
    svg.innerHTML = parts.join("");''')
    page = page[:start] + tradeoff + page[end:]
    page = page.replace('<option value="bm_rec">按 BM25 Recall@10 降序</option>',
                        '<option value="bm_rec">按 BM25 Recall@10 降序</option>'
                        '<option value="embed_f1">按 Qwen Embedding F1@10 降序</option>'
                        '<option value="kalm_f1">按 KaLM F1@10 降序</option>'
                        '<option value="kalm_ndcg">按 KaLM nDCG@10 降序</option>')
    page = page.replace('      return a.localeCompare(b);',
                        f'''      if (sortBy === "embed_f1") return DATA.per_task[b].systems["{EMBEDDING}"][tier].f1 - DATA.per_task[a].systems["{EMBEDDING}"][tier].f1;
      if (sortBy === "kalm_f1") return DATA.per_task[b].systems["{RERANKER}"][tier].f1 - DATA.per_task[a].systems["{RERANKER}"][tier].f1;
      if (sortBy === "kalm_ndcg") return DATA.per_task[b].systems["{RERANKER}"][tier].ndcg - DATA.per_task[a].systems["{RERANKER}"][tier].ndcg;
      return a.localeCompare(b);''')
    return page


def build_html(data: dict[str, Any]) -> str:
    macro = data["macro_by_system"]
    diffs = data["paired_differences"]
    langs = data["languages"]
    eff = data["efficiency"]
    lv = data["live_verification"]
    tasks_18 = data["tasks_18"]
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
    embedding_ov = macro[EMBEDDING]["overall"]
    reranker_ov = macro[RERANKER]["overall"]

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
    enc = data["encyclopedia"]
    enc_tasks = enc["tasks"]
    enc_q36 = enc["systems"]["Qwen3.6-35B-A3B"]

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
                valid_str = f'{e["valid"]}/1800 ({pct(e["valid_rate"])})'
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
                valid_str = f'{e["valid"]}/900 ({pct(e["valid_rate"])})'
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

    # Pre-render embedded compact JSON payload for interactive charts & task table.
    embedded_payload = {
        "systems": [s for s, _, _ in SYSTEM_DISPLAY],
        "colors": SYSTEM_COLORS,
        "legend_labels": {s: s for s, _, _ in SYSTEM_DISPLAY} | {
            EMBEDDING: "Qwen Embed 8B", RERANKER: "KaLM Large-R2",
        },
        "short_names": {
            "Qwen3.8-27B": "Qwen3.8", "Gemma-4-31B-it": "Gemma4",
            "Qwen3.6-35B-A3B": "Qwen3.6", "BM25": "BM25",
            EMBEDDING: "Qwen Embed", RERANKER: "KaLM",
        },
        "neural_baselines": data["neural_baselines"],
        "tasks_18": tasks_18,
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
            for t in tasks_18
        },
    }
    payload_json = json.dumps(embedded_payload, ensure_ascii=False)

    # Language comparison rows
    lang_rows = []
    for lang_key in ("en", "zh"):
        lang_count = sum(task.endswith(f"_{lang_key}") for task in tasks_18)
        lang_label = f'{"英文 EN" if lang_key == "en" else "中文 ZH"} ({lang_count}任务)'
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
    pair_labels.extend((f"{left}__vs__{right}", f"{left} − {right}") for left, right in NEW_PAIRS)
    for pkey, plabel in pair_labels:
        for tier in ("overall", "lite", "full"):
            d = diffs[pkey][tier]
            def pcell(m: str) -> str:
                est = d[m]["estimate"] * 100
                lo, hi = d[m]["interval_95"][0] * 100, d[m]["interval_95"][1] * 100
                sig = lo > 0 or hi < 0
                cls = "pos" if (sig and est > 0) else ("neg" if (sig and est < 0) else "neutral")
                return f'<td class="num delta {cls}">{est:+.2f} pp<small>[{lo:+.2f}, {hi:+.2f}]</small></td>'
            pair_rows.append(
                f'<tr><th>{html.escape(plabel)}</th><td>{"Overall" if tier=="overall" else ("Lite 200" if tier=="lite" else "Full 1,000")}</td>'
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
        ("有效样本平均 Agent 步数 / 工具调用", lambda s: f'{eff[s]["mean_steps_valid"]:.2f} 步 / {eff[s]["mean_tools_valid"]:.2f} 次' if eff[s]["mean_steps_valid"] else ("—（独立检索 / 评分）" if s in (EMBEDDING, RERANKER) else "—（纯词法索引）")),
        ("有效样本 Bash / Host Read 次数", lambda s: f'{eff[s]["mean_bash_valid"]:.2f} / {eff[s]["mean_reads_valid"]:.2f}' if eff[s]["mean_bash_valid"] else "—"),
        ("单题 P50 / P95 耗时（有效）", lambda s: f'{eff[s]["p50_wall_seconds_valid"]:.1f}s / {eff[s]["p95_wall_seconds_valid"]:.1f}s' + ("（不含语料预编码）" if s in (EMBEDDING, RERANKER) else "") if eff[s]["p50_wall_seconds_valid"] else "—"),
        ("均值 / P95 完整轨迹 Tokens", lambda s: f'{eff[s]["mean_traj_tokens_all"]:,.0f} / {eff[s]["p95_traj_tokens_all"]:,}' if eff[s]["mean_traj_tokens_all"] else "—"),
        ("累计 API 输入 / 输出 Tokens（均/题）", lambda s: f'{eff[s]["mean_in_tokens_valid"]:,.0f} / {eff[s]["mean_out_tokens_valid"]:,.0f}' if eff[s]["mean_in_tokens_valid"] else "—"),
        ("JSON 修复触发 / 挽回", lambda s: "—" if s in (EMBEDDING, RERANKER) else f'{eff[s]["repair_triggered"]} / {eff[s]["repair_rescued"]}'),
        ("XML 实况恢复题 / 有效题 / 调用", lambda s: "—" if s in (EMBEDDING, RERANKER) else f'{eff[s]["live_xml"]["xml_recovered_samples"]} / {eff[s]["live_xml"]["xml_recovered_valid_samples"]} / {eff[s]["live_xml"]["xml_recovered_calls"]}'),
        ("失败原因统计", lambda s: ", ".join(f'{k}: {v}' for k, v in sorted(eff[s]["failure_kinds"].items())) if eff[s]["failure_kinds"] else "无失败 (0)"),
    ]
    for label, fn in eff_specs:
        eff_rows_html.append(
            f'<tr><th>{label}</th>' + ''.join(f'<td>{fn(s)}</td>' for s, _, _ in SYSTEM_DISPLAY) + '</tr>'
        )

    # The checked-in snapshot has visual refinements absent from its old generator.
    # Preserve its stylesheet and architecture; adapt chart labels to six systems.
    template_path = ROOT / "docs/project-progress-20261129/index.html"
    page = template_path.read_text(encoding="utf-8")
    original_style = re.search(r"<style>.*?</style>", page, re.S).group()
    page = page.replace(original_style, "__PRESERVED_STYLE__")
    for before, after in [
        ("test16-round2-20261129", "test18-round3-20261130"),
        ("2026-11-29", "2026-11-30"),
        ("benchmark_v2_20261116_pos10_v1", "benchmark_v2_20261130_enc_v1"),
        ("tasks_16", "tasks_18"), ("16 任务", "18 任务"), ("16任务", "18任务"),
        ("16 项", "18 项"), ("16 活跃", "18 活跃"),
        ("16-Task", "18-Task"), ("1,600", "1,800"), ("6,400", "7,200"),
        ("800 道", "900 道"),
        ("4 项低区分度任务替换中", "2 项低区分度任务替换中"),
        ("替换建设中（4 项）", "替换建设中（2 项）"),
        ("（16 已评测 + 4 替换中）", "（18 已评测 + 2 替换中）"),
        ("英文 EN (8)", "英文 EN (10)"),
    ]:
        page = page.replace(before, after)

    page = re.sub(r"(?<![\d,])800 次", "900 次", page)
    # Keep the existing table wrappers; add systems to the diagnostic header.
    page = page.replace('<th>Qwen3.6-35B-A3B</th><th>BM25 基线</th>',
                        f'<th>Qwen3.6-35B-A3B</th><th>{EMBEDDING}</th><th>{RERANKER}</th><th>BM25 基线</th>')
    bodies = [
        "".join(matrix_rows_html), "".join(list_rows_html),
        make_leaderboard_rows("overall"), make_leaderboard_rows("lite"), make_leaderboard_rows("full"),
        "", "".join(pair_rows), "".join(lang_rows), "".join(eff_rows_html), lv_rows_html,
    ]
    if len(re.findall(r"<tbody(?:\s[^>]*)?>", page)) != len(bodies):
        raise ValueError("Historical template table inventory changed")
    body_iter = iter(bodies)
    page = re.sub(r"(<tbody(?:\s[^>]*)?>).*?(</tbody>)",
                  lambda match: match[1] + next(body_iter) + match[2], page, flags=re.S)
    page = re.sub(r"const DATA = .*?;\n", lambda _: f"const DATA = {payload_json};\n", page, count=1, flags=re.S)

    stat_values = [
        (pct(g4_ov["f1_at_10"]),
         f'<b>Gemma-4-31B-it</b>（均值提交 {g4_ov["mean_pred_valid_macro"]:.2f} 篇）；'
         f'Qwen3.8-27B 为 {pct(q38_ov["f1_at_10"])}，总体差值 CI 跨零，Lite 上 Gemma 显著领先'),
        (f'{pct(reranker_ov["ndcg_at_10"])} / {pct(reranker_ov["recall_at_10"])}',
         f'<b>{RERANKER}</b>（有效率 100%）；'
         f'nDCG 领先 Qwen3.8 +{(reranker_ov["ndcg_at_10"]-q38_ov["ndcg_at_10"])*100:.2f} pp，'
         f'Recall 领先 +{(reranker_ov["recall_at_10"]-q38_ov["recall_at_10"])*100:.2f} pp'),
        (f'+{(reranker_ov["f1_at_10"]-bm_ov["f1_at_10"])*100:.1f} pp',
         f'KaLM F1@10 对比 BM25（{pct(reranker_ov["f1_at_10"])} vs {pct(bm_ov["f1_at_10"])}）；'
         f'nDCG@10 增益 +{(reranker_ov["ndcg_at_10"]-bm_ov["ndcg_at_10"])*100:.1f} pp'),
    ]
    stat_index = 0
    def update_stat(match: re.Match) -> str:
        nonlocal stat_index
        if stat_index >= len(stat_values):
            return match[0]  # The fourth card is the unchanged historical XML comparison.
        value, description = stat_values[stat_index]
        stat_index += 1
        return match[1] + value + match[2] + description + match[3]
    page = re.sub(r'(<div class="stat">.*?<strong[^>]*>).*?(</strong>\s*<span>).*?(</span>\s*</div>)',
                  update_stat, page, flags=re.S)

    # Mean gold occurs only as rendered text; exclude the already replaced DATA.
    old_mean = json.loads((ROOT / "results/analysis/test16-round2-20261129/comparison.json").read_text())["overall_mean_gold_positives"]
    page = page.replace(f"{old_mean:.2f} 篇", f"{mean_gold:.2f} 篇")
    page = page.replace("4 项待替换任务（低区分度排查与替代数据建设最新进展）",
                        "百科已合入与剩余 2 项替换任务的建设进展")
    page = re.sub(r'<p class="muted">在先期 BM25 Dev 基线校验中.*?</p>',
        '<p class="muted">原先因关键词召回饱和而排除的 4 项任务中，中英文百科已完成源替换、冻结套件构建及六系统正式 Test 评测。当前正式口径为 18 项；剩余 <code>scientific_zh</code> 与 <code>enterprise_zh</code> 继续推进人工复核与补标：</p>', page, count=1, flags=re.S)
    page = page.replace("READY TO INTEGRATE · 2026-11-28 验收通过", "COMPLETED · 2026-11-30 已正式合入")
    encyclopedia_text = (
        '<strong>正式 Test 结果</strong>：<strong>MuSiQue</strong>（2/3/4-hop）与 <strong>MIRACL-zh</strong> 已合入新冻结套件，每系统 200 次执行、选题哈希一致。'
        f'Gemma-4 的两项百科 F1@10 双冠为 <strong>{pct(enc_tasks["encyclopedia_en"]["Gemma-4-31B-it"]["overall"]["f1_at_10"])}</strong>（en）/'
        f'<strong>{pct(enc_tasks["encyclopedia_zh"]["Gemma-4-31B-it"]["overall"]["f1_at_10"])}</strong>（zh）。'
        f'BM25 正式 Test Recall（L/F）为 <strong>{pct(enc_tasks["encyclopedia_en"]["BM25"]["lite"]["recall_at_10"])}/{pct(enc_tasks["encyclopedia_en"]["BM25"]["full"]["recall_at_10"])}</strong>（en）、'
        f'<strong>{pct(enc_tasks["encyclopedia_zh"]["BM25"]["lite"]["recall_at_10"])}/{pct(enc_tasks["encyclopedia_zh"]["BM25"]["full"]["recall_at_10"])}</strong>（zh）。'
    )
    page = re.sub(r'<strong>最新进展</strong>：已完成 <strong>MIRACL-zh</strong>.*?(?=</p>)',
                  lambda _: encyclopedia_text, page, count=1, flags=re.S)
    insight = (
        f'<strong>核心权衡洞察：</strong>900 道正式题篇均正例 <strong>{mean_gold:.2f} 篇</strong>。'
        f'Gemma-4 平均提交 <strong>{g4_ov["mean_pred_valid_macro"]:.2f} 篇</strong>，F1@10 <strong>{pct(g4_ov["f1_at_10"])}</strong>；'
        f'Qwen3.8 平均提交 <strong>{q38_ov["mean_pred_valid_macro"]:.2f} 篇</strong>，F1@10 为 {pct(q38_ov["f1_at_10"])}。'
        '总体和 Full 的差值区间跨零，Lite 上 Gemma−Qwen3.8 为 +1.85 pp [95% CI +0.11, +3.65]。'
        f'新增 KaLM 的 nDCG@10 / Recall@10 为 <strong>{pct(reranker_ov["ndcg_at_10"])} / {pct(reranker_ov["recall_at_10"])}</strong>，均居六系统首位；'
        f'Qwen Embedding 为 {pct(embedding_ov["ndcg_at_10"])} / {pct(embedding_ov["recall_at_10"])}。'
        f'两者固定返回 10 篇，F1@10 分别为 <strong>{pct(reranker_ov["f1_at_10"])} / {pct(embedding_ov["f1_at_10"])}</strong>。'
        f'在这批 qrels 上，即使 top 10 包含全部正例，固定返回 10 篇的宏均 F1 上限也只有 <strong>{pct(data["fixed_top10_f1_ceiling"])}</strong>；'
        '可变返回篇数的 LLM 与固定 top 10 基线需结合 nDCG、Recall 一起看。'
    )
    page = re.sub(r'(<div class="note info">\s*)<strong>核心权衡洞察：.*?(</div>)',
                  lambda match: match[1] + insight + match[2], page, count=1, flags=re.S)
    page = page.replace("（Lite / Full 分别检验，2,000 次重抽样）", "（总体 / Lite / Full，2,000 次题组重抽样）")
    diagnostics_text = (
        f'18 任务总体从 Lite 200 扩至 Full 1,000，Qwen3.8 的 ΔF1 为 <strong>{q38_ov["full_minus_lite"]["f1_at_10"]*100:+.2f} pp</strong>，'
        f'Gemma-4 为 {g4_fl["f1_at_10"]*100:+.2f} pp；当前 EN 10 / ZH 8 项任务，待替换的两项均为中文。'
        f'Qwen Embedding / KaLM 的 ΔF1 分别为 {embedding_ov["full_minus_lite"]["f1_at_10"]*100:+.2f} / {reranker_ov["full_minus_lite"]["f1_at_10"]*100:+.2f} pp。'
        '三款 LLM 的新百科双档均值上，Gemma-4 两项 F1@10 均为第一，Qwen3.6 两项 nDCG/Recall 均高于 Qwen3.8，'
        f'有 <strong>{enc_q36["xml_recovered_samples"]} 题 / {enc_q36["xml_recovered_calls"]} 次</strong> XML 工具调用实况恢复。'
        '百科没有修复关闭对照，不能把全部领先幅度归因于修复。'
        f'Qwen3.8 两项百科 Full F1 均未下降，本次百科吞吐为 <strong>{enc["systems"]["Qwen3.8-27B"]["queries_per_hour"]:.1f} 次执行/h</strong>。'
        '总体 Bootstrap 对同题 Lite/Full 共用题组权重，2,000 次，seed=42。'
    )
    page = re.sub(r'(<p class="muted">)从 Lite 200 扩大 5 倍.*?(</p>)',
                  lambda match: match[1] + diagnostics_text + match[2], page, count=1, flags=re.S)
    page = page.replace("实测验证（2026-11-30）", "实测验证（历史对照：2026-11-29）")
    page = page.replace('合入已验收的 <code>encyclopedia_en</code>（MuSiQue）与 <code>encyclopedia_zh</code>（MIRACL-zh）新候选池，并推进',
                        '中英文百科已合入 18 项正式评测，下一步集中推进剩余两项中文任务：')
    page = re.sub(r'(<p>)当前实证表明各模型提交篇数习惯差异显著.*?(</p>)',
        lambda match: match[1] + f'当前各模型平均提交篇数为 Gemma-4 {g4_ov["mean_pred_valid_macro"]:.2f}、Qwen3.8 {q38_ov["mean_pred_valid_macro"]:.2f}、Qwen3.6 {q36_ov["mean_pred_valid_macro"]:.2f} 篇，篇均正例 {mean_gold:.2f} 篇。后续继续并列追踪 F1@10、nDCG@10、Recall@10 与提交校准。' + match[2], page, count=1, flags=re.S)
    page = re.sub(r'Qwen3.6 全量仍有 .*?。下一步',
                  lambda _: f'Qwen3.6 全量仍有 {q36_fail_total} 次失败（{q36_fail_desc}）。下一步', page, count=1)
    page = page.replace("全部 7,200 条评测轨迹", "全部 7,200 条评测记录与模型轨迹")
    page = update_neural_sections(page, data)
    page = page.replace("__PRESERVED_STYLE__", original_style)
    if re.search(r"<style>.*?</style>", page, re.S).group() != original_style:
        raise ValueError("Historical stylesheet changed")
    return page


def main() -> None:
    data = add_neural_baselines(json.loads(COMPARISON_PATH.read_text(encoding="utf-8")))
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(build_html(data), encoding="utf-8")
    print(f"Wrote standalone HTML progress page to {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
