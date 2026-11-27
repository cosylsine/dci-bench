#!/usr/bin/env python3
"""Publish completed, matched lexical/LLM dev results without rerunning evaluation."""
from collections import Counter
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'docs/project-progress-20261028'
BM25 = ROOT / 'results/BM25/benchmark-v2-dev-runs/20261118-pos10-default-cpu8'
QWEN = ROOT / 'results/Qwen3.8-27B/benchmark-v2-full-runs/20261116T084745Z-m3OzZS'
MINICPM = ROOT / 'results/MiniCPM5-2B/benchmark-v2-dev-64k-runs/dev64k-pos10-20261118/dev'
METRICS = ('recall_at_10', 'f1_at_10', 'ndcg_at_10')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows):
    return {'count': len(rows), 'valid': sum(row['valid'] for row in rows),
            **{key: sum(row['metrics'][key] if row['valid'] else 0 for row in rows) / len(rows)
               for key in METRICS}}


def main():
    inputs = {}
    bm_launch = json.loads((BM25 / 'launch.json').read_text())
    marker = json.loads((BM25 / '_COMPLETE').read_text())
    for name, expected in marker['artifacts_sha256'].items():
        assert digest(BM25 / name) == expected, name
    rows = [json.loads(line) for line in (BM25 / 'predictions.jsonl').read_text().splitlines()]
    for row in rows:
        row['valid'] = row['metrics']['valid_output']
    expected_ids = {(r['task_id'], r['tier'], r['query_id']) for r in rows}
    assert len(expected_ids) == len(rows) == 400
    jobs = {(j['task_id'], j['tier']): j for j in bm_launch['jobs']}
    tasks = sorted({r['task_id'] for r in rows})
    selection = json.loads((QWEN / 'budget-selection.json').read_text())
    assert selection['selected_budget'] is None
    variants = []
    for key, label, budget, run in [('bm25', 'BM25', None, BM25),
                                   *[(f'qwen-{n}', 'Qwen3.8-27B', n, QWEN / f'dev-{n}')
                                     for n in (32000, 64000, 96000)],
                                   ('minicpm-64000', 'MiniCPM5-2B', 64000, MINICPM)]:
        launch = json.loads((run / 'launch.json').read_text())
        summary = json.loads((run / 'summary.json').read_text())
        assert launch['split'] == summary['split'] == 'dev'
        assert launch['selection_sha256'] == summary['selection_sha256'] == bm_launch['selection_sha256']
        if budget is not None:
            complete = json.loads((run / '_COMPLETE').read_text())
            assert complete['summary_sha256'] == digest(run / 'summary.json')
            if key.startswith('qwen-'):
                assert complete['summary_sha256'] == selection['reports'][str(budget)]['sha256']
            assert complete['launch_fingerprint'] == launch['fingerprint']
            assert summary['completed'] == 400 and summary['complete_scope']
            assert summary['token_budget'] == budget
            rows = summary['samples']
            assert len(rows) == 400 and {(r['task_id'], r['tier'], r['query_id']) for r in rows} == expected_ids
            for job in launch['jobs']:
                bm_job = jobs[job['task_id'], job['tier']]
                assert job['query_ids'] == bm_job['query_ids'] and job['suite'] == bm_job['pool']
                metadata = Path(job['suite']) / 'metadata' / job['task_id']
                assert digest(metadata / 'manifest.json') == job['pool_manifest_sha256']
                assert digest(metadata / '_COMPLETE.json') == bm_job['pool_completion_sha256']
        tiers = {tier: aggregate([r for r in rows if r['tier'] == tier]) for tier in ('lite', 'full')}
        by_task = {task: {tier: aggregate([r for r in rows if r['task_id'] == task and r['tier'] == tier])
                          for tier in ('lite', 'full')} for task in tasks}
        assert all(value['count'] == 10 for task in by_task.values() for value in task.values())
        for tier, values in tiers.items():
            for metric in ('recall_at_10', 'ndcg_at_10'):
                recorded = summary['tiers'][tier][metric] if budget is None else summary['tiers'][tier]['macro'][metric]['estimate']
                assert math.isclose(values[metric], recorded, abs_tol=1e-12)
        variants.append({'key': key, 'label': label, 'token_budget': budget, 'tiers': tiers, 'tasks': by_task,
                         'elapsed_seconds': summary['elapsed_seconds'], 'run': str(run.relative_to(ROOT)),
                         'execution_kind': 'CPU lexical baseline' if budget is None else 'Frozen LLM DCI',
                         'budget_gate_passed': False if key.startswith('qwen-') else None,
                         'budget_policy': 'fixed-dev; no budget selection' if key.startswith('minicpm-') else
                                          ('calibration arm' if budget else 'not applicable')})
        for name in ('summary.json', 'launch.json', '_COMPLETE'):
            inputs[str((run / name).relative_to(ROOT))] = digest(run / name)
    inputs[str((QWEN / 'budget-selection.json').relative_to(ROOT))] = digest(QWEN / 'budget-selection.json')
    mini = variants[-1]
    qwen = next(v for v in variants if v['key'] == 'qwen-64000')
    mini_summary = json.loads((MINICPM / 'summary.json').read_text())
    qwen_summary = json.loads((QWEN / 'dev-64000/summary.json').read_text())
    mini_rows = mini_summary['samples']
    paired = {}
    for row in mini_rows:
        paired.setdefault((row['task_id'], row['query_id']), {})[row['tier']] = row
    both_valid = [pair for pair in paired.values() if pair['lite']['valid'] and pair['full']['valid']]
    usage = {key: sum(row['usage'][key] for row in mini_rows)
             for key in ('input_tokens', 'output_tokens', 'total_tokens')}
    failures = Counter((row['failure']['kind'], row['failure']['message']) for row in mini_rows if not row['valid'])
    analysis = {
        'schema_version': 'dci-minicpm-dev-analysis-v1', 'run': str(MINICPM.relative_to(ROOT)),
        'summary_sha256': digest(MINICPM / 'summary.json'), 'completed': len(mini_rows),
        'valid': sum(row['valid'] for row in mini_rows), 'tiers': mini['tiers'],
        'valid_only': {tier: aggregate([row for row in mini_rows if row['tier'] == tier and row['valid']])
                       for tier in ('lite', 'full')},
        'languages': {lang: {tier: aggregate([row for row in mini_rows if row['tier'] == tier and row['task_id'].endswith('_' + lang)])
                             for tier in ('lite', 'full')} for lang in ('en', 'zh')},
        'paired_validity': dict(Counter(f"{pair['lite']['valid']}/{pair['full']['valid']}" for pair in paired.values())),
        'both_valid': {tier: aggregate([pair[tier] for pair in both_valid]) for tier in ('lite', 'full')},
        'failures': [{'kind': kind, 'message': message, 'count': count} for (kind, message), count in failures.items()],
        'delta_vs_qwen64': {tier: {m: mini['tiers'][tier][m] - qwen['tiers'][tier][m] for m in METRICS} for tier in ('lite', 'full')},
        'usage': usage, 'mean_total_tokens': usage['total_tokens'] / len(mini_rows),
        'elapsed_seconds': mini_summary['elapsed_seconds'], 'p50_seconds': mini_summary['p50_seconds'],
        'p95_seconds': mini_summary['p95_seconds'], 'gpu_utilization': mini_summary['gpu_utilization'],
        'queries_per_hour': mini_summary['queries_per_hour'],
        'hardware_sessions': mini_summary['hardware_sessions'],
        'runtime_identity_matches_qwen64': mini_summary['agent_runtime'] == qwen_summary['agent_runtime'],
        'source_fingerprints': {'minicpm': mini_summary['source_fingerprint'], 'qwen64': qwen_summary['source_fingerprint']},
        'comparison_limit': 'Matched data, budget and Frozen identity; different source fingerprints, adapters, serving stacks and concurrency. Not a controlled model-only or efficiency comparison.',
    }
    examples = []
    for tier in ('lite', 'full'):
        row = next(row for row in mini_rows if row['tier'] == tier and not row['valid']
                   and row['failure']['message'] == 'final answer did not match DCI ranked_doc_ids JSON schema')
        path = Path(row['result_path']).parent / 'final.json'
        final = json.loads(path.read_text())
        examples.append({'task': row['task_id'], 'tier': tier, 'query_id': row['query_id'],
                         'path': str(path.relative_to(ROOT)), 'sha256': digest(path),
                         'raw_final_excerpt': final['raw_final_text'][:160],
                         'repair_attempts': final['repair_attempts'],
                         'finalize_events': [event for event in final['control_events'] if event['action'] == 'finalize']})
        inputs[str(path.relative_to(ROOT))] = digest(path)
    analysis['failure_examples'] = examples
    data = {'schema_version': 'dci-dev-comparison-v1', 'as_of': '2026-11-18', 'split': 'dev',
            'suite': bm_launch['suite'], 'selection_sha256': bm_launch['selection_sha256'],
            'queries_per_task': 10, 'unique_queries': 200, 'executions_per_variant': 400,
            'metrics': list(METRICS), 'aggregation': 'all-query macro; invalid LLM samples score zero',
            'f1_policy': 'actual returned prefix (BM25 10; LLM 1..10); per-query F1 then macro mean',
            'bm25_algorithm': bm_launch['algorithm'], 'selected_budget': None,
            'variants': variants, 'inputs_sha256': inputs}
    parts = ['<!-- DEV-RESULTS:START -->',
             '<section id="dev-results" tabindex="-1" aria-labelledby="dev-title"><h2 id="dev-title">Dev 对比 · BM25 / Qwen / MiniCPM5-2B</h2>',
             '<p>同一 pos10 冻结开发集：20任务 × 每任务10题，Lite200 / Full1000各200次执行。包含BM25、Qwen 32k/64k/96k和MiniCPM5-2B固定64k；共2,000次执行均已结束。抽样摘要、查询ID与候选池身份一致；执行完成与有效输出分别统计。</p>',
             '<div class="table-wrap" tabindex="0" aria-label="BM25、Qwen与MiniCPM开发集汇总"><table id="dev-summary"><thead><tr><th>方法 / 累计预算</th><th>候选池</th><th>Recall@10</th><th>F1@10</th><th>nDCG@10</th><th>有效 / 总数</th><th>Recall较BM25</th></tr></thead><tbody>']
    for variant in variants:
        label = variant['label'] + (f" · {variant['token_budget'] // 1000}k" if variant['token_budget'] else ' · CPU')
        for tier in ('lite', 'full'):
            values = variant['tiers'][tier]
            delta = (values['recall_at_10'] - variants[0]['tiers'][tier]['recall_at_10']) * 100
            parts.append(f'<tr data-variant="{variant["key"]}" data-tier="{tier}"><th scope="row">{label}</th><td>{tier.title()} · {200 if tier == "lite" else 1000}</td>'
                         + ''.join(f'<td>{values[m] * 100:.2f}%</td>' for m in METRICS)
                         + f'<td>{values["valid"]} / {values["count"]}</td><td>{delta:+.2f} pp</td></tr>')
    parts.extend(['</tbody></table></div>',
                  '<p>按全部200题计算每档均值，失败样本记零。F1沿用实际返回长度：BM25固定返回10篇，两个LLM允许1–10篇；均先逐题计分再平均。nDCG使用原始qrel分值作为线性增益。</p>',
                  '<div class="note"><b>标定结果：</b>Qwen三档均未通过自动选档门槛，selected_budget为空。32k有效398/400；64k与96k均为395/400（98.75%，低于99%要求），64k的Lite / Full Recall相对96k还分别低4.13 / 4.96 pp。后续test使用用户指定64k；本区dev分数与下方test分数分别展示。</div>',
                  '<p class="muted">BM25：k1=1.2、b=0.75，Unicode词与CJK单字/双字组合，未调参；在每题候选池内索引完整文档。Qwen：4×RTX 5090、TP=4、并发16、上下文65,536、Frozen Debian13。BM25不适用LLM工具回执和token预算门槛；这里比较相同候选池上的检索指标。</p>',
                  '<h3 id="minicpm-analysis" tabindex="-1">MiniCPM5-2B · 64k开发集分析</h3>',
                  f'<div class="note"><b>完成400次，有效{analysis["valid"]}/400（{analysis["valid"] / 4:.2f}%）。</b>Lite有效116/200（58.00%），Full有效45/200（22.50%）。这轮最明显的问题是输出协议失败，当前成绩反映部署链路的端到端表现，不能仅归因为检索能力。未进行32k/96k标定或test，不能据此宣称自动预算选择通过。</div>',
                  f'<p>相同64k预算下，MiniCPM的Lite / Full Recall较Qwen分别低{-analysis["delta_vs_qwen64"]["lite"]["recall_at_10"] * 100:.2f} / {-analysis["delta_vs_qwen64"]["full"]["recall_at_10"] * 100:.2f} pp；扩池后自身Recall下降{(mini["tiers"]["lite"]["recall_at_10"] - mini["tiers"]["full"]["recall_at_10"]) * 100:.2f} pp，有效输出减少71条。</p>',
                  '<p><b>失败构成：</b>235条最终排名JSON不符合schema，2条使用未知文档ID，2条缺少非空read回执。Full的schema失败154条，Lite为81条；优先核查模型最终输出、工具解析与最终答案修复环节，再判断是否需要增加预算。</p>',
                  '<p><b>轨迹抽查：</b>英文论证题 <code>test-international-ghbunhf-con01a</code> 在工具已禁用的最终阶段仍输出工具调用样式文本：Lite为 <code>name="read"&gt; name="path"&gt;/workspace/corpus/d001304.md</code>，Full为bash命令样式；各经过一次修复仍未形成排名JSON。这定位到最终回答/工具调用模式切换的症状，尚不足以区分模型遵循、聊天模板或服务端解析的具体责任。</p>',
                  f'<p><b>有效样本诊断：</b>仅有效样本Recall为Lite {analysis["valid_only"]["lite"]["recall_at_10"] * 100:.2f}% / Full {analysis["valid_only"]["full"]["recall_at_10"] * 100:.2f}%，但两档有效样本集合不同，Full更高不能解释为扩池改善。仅31对查询两档都有效，其Recall为{analysis["both_valid"]["lite"]["recall_at_10"] * 100:.2f}% / {analysis["both_valid"]["full"]["recall_at_10"] * 100:.2f}%；另有85对仅Lite有效、14对仅Full有效、70对两档均无效。</p>',
                  '<p><b>领域与语言：</b>中文百科相对最好（Lite / Full Recall 90% / 80%），中文科学为50% / 40%。英文网页两档均0/10有效；英文科学Lite为0/10有效，Full为2/10。中文整体Recall为30.39% / 15.36%，英文为15.17% / 9.00%；这些差异同时受输出有效率影响。</p>',
                  f'<p><b>运行与消耗：</b>评测阶段耗时{analysis["elapsed_seconds"] / 3600:.2f}小时；累计{usage["total_tokens"]:,} token（输入{usage["input_tokens"]:,}，输出{usage["output_tokens"]:,}），每题平均{analysis["mean_total_tokens"]:,.0f}。单题P50 / P95为{analysis["p50_seconds"]:.2f} / {analysis["p95_seconds"]:.2f}秒，GPU采样平均利用率{analysis["gpu_utilization"]:.2f}%。硬件和时间仅作运行参考。</p>',
                  '<p class="muted">MiniCPM使用SGLang、4×RTX 5090、TP=4、并发4；Qwen使用vLLM、并发16。两者上下文65,536、累计预算64k与Frozen身份一致，但源代码指纹和服务/适配器不同。因此本表是相同数据上的实测配置对比，不是仅替换模型的受控实验，也不据此下速度优劣结论。</p>',
                  '<div class="links"><a href="minicpm-dev-analysis.json">MiniCPM诊断与运行统计 JSON</a>'
                  f'<a href="../../{MINICPM.relative_to(ROOT)}/summary.json">MiniCPM原始summary（本地）</a>'
                  f'<a href="../../{examples[0]["path"]}">Lite失败样本（本地）</a><a href="../../{examples[1]["path"]}">Full失败样本（本地）</a></div>',
                  '<h3>20任务明细</h3><p class="muted">展开查看各方法的完整分项；每行每档10题，数值均为百分比。</p>'])
    for variant in variants:
        label = variant['label'] + (f" · {variant['token_budget'] // 1000}k" if variant['token_budget'] else ' · CPU')
        parts.append(f'<details><summary>{label} · 20任务</summary><div class="table-wrap" tabindex="0" aria-label="{label}开发集任务明细"><table id="dev-{variant["key"]}"><thead><tr><th>任务</th><th>Lite R@10</th><th>Full R@10</th><th>Lite F1@10</th><th>Full F1@10</th><th>Lite nDCG@10</th><th>Full nDCG@10</th><th>有效 L / F（各10题）</th></tr></thead><tbody>')
        for task, tiers in variant['tasks'].items():
            parts.append(f'<tr data-task="{task}"><th scope="row">{html.escape(task)}</th>'
                         + ''.join(f'<td>{tiers[tier][metric] * 100:.2f}%</td>' for metric in METRICS for tier in ('lite', 'full'))
                         + f'<td>{tiers["lite"]["valid"]} / {tiers["full"]["valid"]}</td></tr>')
        parts.append('</tbody></table></div></details>')
    parts.append(f'<div class="links"><a href="dev-results.json">Dev汇总与来源哈希 JSON</a><a href="dev-results.csv" download>下载{len(variants) * 40}行任务指标 CSV</a>'
                 f'<a href="../../{BM25.relative_to(ROOT)}/report.md">BM25原始报告（本地）</a>'
                 f'<a href="../../{QWEN.relative_to(ROOT)}/budget-selection.json">Qwen标定记录（本地）</a></div>'
                 '</section>\n<!-- DEV-RESULTS:END -->')
    page = (REPORT / 'index.html').read_text()
    history = REPORT / 'history/before-minicpm-dev-20261118'
    if not history.exists():
        history.mkdir()
        for name in ('index.html', 'manifest.json', 'dev-results.json', 'dev-results.csv', 'browser-validation-dev-results.json'):
            shutil.copy2(REPORT / name, history / name)
    section = '\n'.join(parts)
    if '<!-- DEV-RESULTS:START -->' in page:
        start = page.index('<!-- DEV-RESULTS:START -->')
        end = page.index('<!-- DEV-RESULTS:END -->') + len('<!-- DEV-RESULTS:END -->')
        page = page[:start] + section + page[end:]
    else:
        page = page.replace('<section id="results"', section + '\n<section id="results"', 1)
        page = page.replace('<a href="#results">全量成绩</a>', '<a href="#dev-results">Dev对比</a><a href="#results">Test成绩</a>', 1)
        page = page.replace('<a href="#analysis">阅读结果分析</a>', '<a href="#dev-results">BM25 / Qwen Dev对比</a><a href="#analysis">阅读结果分析</a>', 1)
    page = page.replace('<title>DCI-Bench · Qwen3.8-27B全量结果与分析</title>', '<title>DCI-Bench · BM25与Qwen Dev对比及Test结果</title>')
    page = page.replace('BM25与Qwen Dev对比及Test结果', 'BM25、Qwen与MiniCPM Dev对比及Test结果')
    page = page.replace('BM25 / Qwen Dev对比</a>', 'BM25 / Qwen / MiniCPM Dev对比</a>')
    (REPORT / 'index.html').write_text(page)
    (REPORT / 'dev-results.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    (REPORT / 'minicpm-dev-analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + '\n')
    with (REPORT / 'dev-results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'token_budget', 'split', 'task', 'tier', 'count', 'valid', *METRICS])
        for variant in variants:
            for task, tiers in variant['tasks'].items():
                for tier, values in tiers.items():
                    writer.writerow([variant['label'], variant['token_budget'], 'dev', task, tier,
                                     values['count'], values['valid'], *(values[m] for m in METRICS)])
    manifest = json.loads((REPORT / 'manifest.json').read_text())
    for name in ('index.html', 'dev-results.json', 'dev-results.csv', 'minicpm-dev-analysis.json'):
        manifest['outputs'][name] = digest(REPORT / name)
    manifest['inputs'].update(inputs)
    manifest['checks']['browser_validation_current'] = False
    manifest['dev_results_update'] = {'date': '2026-11-18', 'results': 'dev-results.json',
                                     'historical_report': 'history/before-minicpm-dev-20261118/',
                                     'method': 'Read-only completed dev aggregation; no evaluation rerun.',
                                     'matched_selection_and_pools': True, 'executions': len(variants) * 400}
    (REPORT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({v['key']: v['tiers'] for v in variants}, indent=2))


if __name__ == '__main__':
    main()
