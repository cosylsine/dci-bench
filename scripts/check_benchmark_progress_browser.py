"""Run with Playwright available on PYTHONPATH; no model or external network calls."""
from pathlib import Path
import argparse
import hashlib
import html
import json

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--report', type=Path, default=root / 'docs/project-progress-20261028')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
report = args.report.resolve()
artifact = args.output.resolve()
artifact.mkdir(parents=True, exist_ok=False)
source = (report / 'index.html').read_text()
coverage = json.loads((report / 'benchmark-v2-coverage.json').read_text())
examples_path = report / 'source-examples.json'
examples = json.loads(examples_path.read_text())['examples'] if examples_path.exists() else []
results_path = report / 'qwen-full-results.json'
results = json.loads(results_path.read_text()) if results_path.exists() else None
dev_path = report / 'dev-results.json'
dev = json.loads(dev_path.read_text()) if dev_path.exists() else None
gemma_path = report / 'gemma4-test16-results.json'
gemma = json.loads(gemma_path.read_text()) if gemma_path.exists() else None
ready = coverage['ready_tasks']
blocked = coverage['blocked_tasks']
zh_ready = sum(row['status'] == 'ready' and row['language'] == 'zh' for row in coverage['tasks'])
blocked_task = next((row['task'] for row in coverage['tasks'] if row['status'] == 'blocked'), None)
checks = []
errors = []


def check(name, condition):
    checks.append({'name': name, 'passed': bool(condition)})
    assert condition, name


def navigation(page_or_frame, name):
    targets = ['workflow', 'data', 'results', 'evidence', 'benchmark-v2']
    targets += ['gemma-results'] if gemma else []
    targets += ['dev-results'] if dev else []
    for target in targets:
        old_url = page_or_frame.url
        page_or_frame.locator(f'.navlinks a[href="#{target}"]').click()
        page_or_frame.wait_for_function("""id => {
            const node = document.getElementById(id);
            return document.activeElement === node &&
              node.getBoundingClientRect().top >= 0 &&
              node.getBoundingClientRect().top < innerHeight;
        }""", arg=target)
        check(f'{name}_{target}', page_or_frame.url == old_url)
    page_or_frame.locator('.brand span').click()
    page_or_frame.wait_for_function('scrollY < 2')
    check(f'{name}_top', page_or_frame.evaluate('document.activeElement.id') == 'top')


with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True, args=['--no-sandbox'])
    context = browser.new_context(viewport={'width': 1440, 'height': 1000}, reduced_motion='reduce')
    page = context.new_page()
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto((report / 'index.html').as_uri())
    check('default_10_domains_20_cells', page.locator('#matrix tbody tr').count() == 10 and page.locator('#matrix button').count() == 20)
    check('prepared_and_blocked_match_audit', page.locator('#matrix button.ready').count() == ready and page.locator('#matrix button.blocked').count() == blocked)
    check('languages_only_en_zh', page.locator('#matrix thead th').all_text_contents() == ['领域 / 语言', '英文 en', '中文 zh'])
    check('prepared_query_totals', f"开发{coverage['prepared']['dev']} / 正式{coverage['prepared']['test']}题" in page.locator('#filter-count').inner_text())
    check('no_old_inventory_controls', page.locator('#stage').inner_text().find('三档') == -1 and page.locator('#domain option').count() == 11)
    check('unique_ids', page.evaluate('new Set([...document.querySelectorAll("[id]")].map(n=>n.id)).size === document.querySelectorAll("[id]").length'))
    if gemma:
        check('gemma_current_title', 'Gemma4' in page.title() and '16任务' in page.title())
        check('gemma_selected_scope', len(gemma['scope']['selected_tasks']) == 16
              and len(gemma['scope']['excluded_tasks']) == 4
              and gemma['scope']['complete_scope'] is False)
        overview = page.locator('#benchmark-v2').inner_text()
        check('gemma_overview_validity', '1,368 / 1,600' in overview and '85.50%' in overview)
        check('gemma_exclusions_visible', all(name in overview for name in
              ['英文百科', '中文百科', '中文科研', '中文企业知识']))
        check('gemma_summary_four_rows', page.locator('#gemma-summary tbody tr').count() == 4)
        for tier in ('lite', 'full'):
            comparison = gemma['qwen_comparison']['tiers'][tier]
            for model in ('gemma', 'qwen'):
                values = comparison[model]
                expected = [f'{tier.title()} · {200 if tier == "lite" else 1000:,}']
                expected += [f'{values["equal_task_macro"][metric] * 100:.2f}%'
                             for metric in ('f1_at_10', 'recall_at_10', 'ndcg_at_10')]
                expected += [f'{values["valid"]} / {values["count"]}',
                             f'{comparison["return_lists"][model + "_mean_returned_count_valid"]:.2f}']
                cells = page.locator(f'#gemma-summary tr[data-model="{model}"][data-tier="{tier}"] td').all_text_contents()
                check(f'gemma_matched_summary_{model}_{tier}', cells == expected)
        check('gemma_task_details_collapsed', page.locator('#gemma-task-details').get_attribute('open') is None)
        page.locator('#gemma-task-details > summary').click()
        check('gemma_sixteen_task_rows', page.locator('#gemma-tasks tbody tr').count() == 16)
        for task, tiers in gemma['tasks'].items():
            other = gemma['qwen_comparison']['tasks'][task]
            expected = [f'{tiers[tier]["equal_task_macro"]["f1_at_10"] * 100:.2f}%'
                        for tier in ('lite', 'full')]
            expected += [f'{other[tier]["qwen"]["equal_task_macro"]["f1_at_10"] * 100:.2f}%'
                         for tier in ('lite', 'full')]
            expected += [f'{other["lite"]["gemma_minus_qwen"]["f1_at_10"] * 100:+.2f} / '
                         f'{other["full"]["gemma_minus_qwen"]["f1_at_10"] * 100:+.2f} pp',
                         f'{tiers["lite"]["valid"]} / {tiers["full"]["valid"]}',
                         f'{other["lite"]["qwen"]["valid"]} / {other["full"]["qwen"]["valid"]}']
            check(f'gemma_task_{task}', page.locator(f'#gemma-tasks tr[data-task="{task}"] td').all_text_contents() == expected)
        page.locator('#gemma-task-details > summary').click()
        for metric in ('f1_at_10', 'recall_at_10', 'ndcg_at_10'):
            expected = []
            for tier in ('lite', 'full'):
                delta = gemma['qwen_comparison']['tiers'][tier]['gemma_minus_qwen'][metric]
                low, high = delta['interval_95']
                expected.append(f'{delta["estimate"] * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]')
            check(f'gemma_paired_{metric}', page.locator(f'#gemma-paired tr[data-metric="{metric}"] td').all_text_contents() == expected)
        for kind, count in [('timeout', 94), ('context_overflow', 87), ('length', 29), ('empty_list', 13), ('connection', 9)]:
            check(f'gemma_failure_{kind}', page.locator(f'#gemma-failures tr[data-failure="{kind}"] td').first.text_content() == str(count))
        usage = page.locator('#gemma-usage').text_content()
        check('gemma_usage_not_trajectory', f'{gemma["usage"]["all"]["total_tokens"]:,}' in usage
              and '1,410 / 1,600' in usage and '1,420 / 1,600' in usage
              and '190条缺失' in usage and '180条缺失' in usage)
        check('gemma_missing_usage_not_free', '缺失usage不按零处理' in usage and '硬件运行成本未计量' in usage)
        limits = page.locator('#gemma-comparison-limits').inner_text()
        check('gemma_comparison_budget_and_scope_limits', all(text in limits for text in
              ['无累计token预算', '64,000', '16任务', '20任务', '开发集']))
        check('gemma_workflow_policy_current', 'Gemma4不设累计token预算' in page.locator('#workflow').text_content())
        check('gemma_f1_display_label', 'F1@10' not in source)
        for history_id in ('qwen-result-details', 'dev-history', 'analysis-history', 'runtime-history', 'kalm-details'):
            check(f'{history_id}_collapsed_initial', page.locator('#' + history_id).get_attribute('open') is None)
        page.locator('.navlinks a[href="#gemma-results"]').click()
        page.screenshot(path=str(artifact / 'desktop-gemma-results.png'))
    if dev:
        if gemma:
            page.locator('#dev-history > summary').click()
        check('dev_summary_all_variant_rows', page.locator('#dev-summary tbody tr').count() == 2 * len(dev['variants']))
        for variant in dev['variants']:
            for tier, values in variant['tiers'].items():
                cells = page.locator(f'#dev-summary tr[data-variant="{variant["key"]}"][data-tier="{tier}"] td').all_text_contents()
                expected = [f'{tier.title()} · {200 if tier == "lite" else 1000}']
                expected += [f'{values[m] * 100:.2f}%' for m in dev['metrics']]
                expected += [f'{values["valid"]} / {values["count"]}',
                             f'{100 * (values["recall_at_10"] - dev["variants"][0]["tiers"][tier]["recall_at_10"]):+.2f} pp']
                check(f'dev_summary_{variant["key"]}_{tier}', cells == expected)
            table = page.locator('#dev-' + variant['key'])
            check(f'dev_twenty_tasks_{variant["key"]}', table.locator('tbody tr').count() == 20)
            for task, tiers in variant['tasks'].items():
                expected = [f'{tiers[tier][metric] * 100:.2f}%' for metric in dev['metrics'] for tier in ('lite', 'full')]
                expected.append(f'{tiers["lite"]["valid"]} / {tiers["full"]["valid"]}')
                check(f'dev_task_{variant["key"]}_{task}', table.locator(f'tr[data-task="{task}"] td').all_text_contents() == expected)
        page.locator('.navlinks a[href="#dev-results"]').click()
        page.screenshot(path=str(artifact / 'desktop-dev-results.png'))
        mini_path = report / 'minicpm-dev-analysis.json'
        if mini_path.exists():
            mini = json.loads(mini_path.read_text())
            text = page.locator('#dev-results').inner_text()
            check('minicpm_validity_analysis', f'{mini["valid"]}/400' in text and '235条' in text)
            check('minicpm_usage_analysis', f'{mini["usage"]["total_tokens"]:,}' in text)
            check('minicpm_comparison_limits', '源代码指纹' in text and '仅31对查询两档都有效' in text)
            page.locator('#minicpm-analysis').evaluate('(el) => el.scrollIntoView()')
            page.screenshot(path=str(artifact / 'desktop-minicpm-analysis.png'))
    if results:
        if gemma:
            page.locator('#qwen-result-details > summary').click()
        check('full_run_20_task_rows', page.locator('#qwen-tasks tbody tr').count() == 20)
        for row in results['tasks']:
            cells = page.locator(f'#qwen-tasks tr[data-task="{row["task"]}"] td').all_text_contents()
            expected = [f'{row["tiers"][tier][metric] * 100:.2f}%'
                        for metric in ('recall_at_10', 'ndcg_at_10', 'f1_at_10')
                        for tier in ('lite', 'full')]
            expected.append(f'{row["tiers"]["lite"]["valid"]} / {row["tiers"]["full"]["valid"]}')
            check(f'full_run_metrics_{row["task"]}', cells == expected)
        for i, metric in enumerate(('recall_at_10', 'ndcg_at_10', 'f1_at_10')):
            cells = page.locator('#qwen-summary tbody tr').nth(i).locator('td').all_text_contents()
            expected = [f'{results["tiers"][tier][metric] * 100:.2f}%' for tier in ('lite', 'full')]
            expected.append(f'{results["paired_full_minus_lite"][metric]["estimate"] * 100:+.2f} pp')
            check(f'full_run_summary_{metric}', cells == expected)
        check('full_run_limits_last_paragraph', page.locator('main p').last.get_attribute('id') == 'limitations')
        check('full_run_no_obsolete_status', '不认定新版Qwen实验完成' not in page.locator('main').inner_text()
              and '真实模型 smoke、等预算 Host' not in page.locator('main').inner_text())
        page.locator('.navlinks a[href="#results"]').click()
        page.screenshot(path=str(artifact / 'desktop-results.png'))
    navigation(page, 'standalone')
    page.emulate_media(reduced_motion='no-preference')
    page.locator('.navlinks a[href="#data"]').click()
    page.wait_for_function('Math.abs(document.getElementById("data").getBoundingClientRect().top - 115) < 2')
    check('smooth_navigation', page.evaluate('document.activeElement.id') == 'data')
    page.emulate_media(reduced_motion='reduce')
    page.locator('a.primary-link').click()
    page.locator('#stage').select_option('blocked')
    check('blocked_filter_keeps_coordinates', page.locator('#matrix tbody tr').count() == 10 and page.locator('#matrix button').count() == blocked)
    if blocked_task is not None:
        page.locator(f'#matrix button[data-task="{blocked_task}"]').click()
        check('blocked_drilldown', page.locator('#sources tbody tr').count() == 1 and '0 / 0 / 0' in page.locator('#sources tbody').inner_text())
    else:
        check('blocked_filter_empty_state', page.locator('#matrix tbody td').count() == 20 and '没有匹配任务' in page.locator('#sources tbody').inner_text())
    page.locator('#reset').click()
    check('reset_20_tasks', page.locator('#sources tbody tr').count() == 20)
    if examples:
        check('all_source_examples_present', page.locator('.source-example').count() == len(examples) == 20)
        page.locator('#domain').select_option('legal')
        check('samples_follow_domain_filter', page.locator('.source-example:not([hidden])').count() == 2)
        page.locator('#table-view').click()
        page.locator('#sources a[href="#sample-legal_en"]').click()
        sample = page.locator('#sample-legal_en')
        check('sample_link_opens_details', sample.get_attribute('open') is not None)
        expected = next(row for row in examples if row['task'] == 'legal_en')
        check('sample_query_and_body_match_export',
              sample.locator('pre').text_content() == expected['query_text']
              and sample.locator('blockquote').text_content() == expected['document_excerpt'])
        check('sample_identity_visible', expected['document_sha256'] in sample.inner_text())
        page.locator('#reset').click()
        page.locator('#matrix-view').click()
    page.locator('#stage').select_option('ready')
    check('all_ready_filter', page.locator('#sources tbody tr').count() == ready)
    page.locator('#reset').click()
    page.locator('#language').select_option('zh')
    check('zh_filter', page.locator('#sources tbody tr').count() == 10)
    page.locator('#stage').select_option('ready')
    check('zh_ready_filter', page.locator('#sources tbody tr').count() == zh_ready)
    page.locator('#reset').click()
    page.locator('#search').fill('不存在的来源')
    check('empty_filter', page.locator('#sources tbody tr.empty-state').count() == 0 and '没有匹配任务' in page.locator('#sources tbody').inner_text() and page.locator('#matrix tbody td').count() == 20)
    page.locator('#search').fill('科研')
    check('chinese_domain_search', page.locator('#sources tbody tr').count() == 2)
    page.locator('#reset').click()
    page.locator('#matrix-view').click()
    page.locator('#matrix button[data-task="finance_en"]').click()
    check('ready_drilldown', page.locator('#sources tbody tr').count() == 1 and '10 / 50 / 1' in page.locator('#sources tbody').inner_text())
    page.locator('#reset').click()
    page.locator('#matrix-view').click()
    if any(row['task'] == 'web_en' and row['status'] == 'ready' for row in coverage['tasks']):
        page.locator('#matrix button[data-task="web_en"]').click()
        check('bcp_ready_drilldown', '10 / 50 / 1' in page.locator('#sources tbody').inner_text() and 'gapfill_browsecomp_plus_en' in page.locator('#sources tbody').inner_text())
        page.locator('#reset').click()
        page.locator('#matrix-view').click()
    page.locator('.navlinks a[href="#data"]').click()
    check('desktop_no_page_overflow', page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
    page.screenshot(path=str(artifact / 'desktop-coverage.png'))
    page.locator('.navlinks a[href="#workflow"]').focus()
    page.keyboard.press('Enter')
    page.wait_for_function('document.activeElement.id === "workflow"')
    check('keyboard_navigation', page.evaluate('document.activeElement.id') == 'workflow')
    page.locator('#workflow summary').click()
    check('budget_details', page.locator('#workflow details').get_attribute('open') is not None)
    page.locator('#workflow summary').click()
    page.set_viewport_size({'width': 390, 'height': 844})
    navigation(page, 'mobile')
    if gemma:
        page.locator('.navlinks a[href="#gemma-results"]').click()
        check('gemma_mobile_no_page_overflow', page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
        page.screenshot(path=str(artifact / 'mobile-gemma-results.png'))
    page.locator('.navlinks a[href="#data"]').click()
    check('mobile_no_page_overflow', page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
    page.screenshot(path=str(artifact / 'mobile-coverage.png'))

    # Simulate an embedded HTML preview: srcdoc, opaque sandbox origin, inherited
    # or injected host base URL. Route any attempted navigation locally.
    embedded = context.new_page()
    embedded.on('pageerror', lambda error: errors.append(str(error)))
    embedded.route('**/*', lambda route: route.fulfill(status=200, content_type='text/html', body='<p id="host-route">Host document, not report</p>'))
    host_url = 'https://report-preview.invalid/document'
    def embed(markup):
        markup = markup.replace('<head>', '<head><base href="' + host_url + '">', 1)
        embedded.set_content('<iframe id="preview" sandbox="allow-scripts" style="width:100%;height:850px;border:0" srcdoc="' + html.escape(markup, quote=True) + '"></iframe>')
        frame = embedded.frame_locator('#preview')
        frame.locator('.navlinks').wait_for()
        return embedded.frames[1]
    old = embed((report / 'history/20261028/index.html').read_text())
    old.locator('.navlinks a[href="#data"]').click()
    old.wait_for_url(host_url + '#data')
    check('reproduced_native_fragment_failure_with_host_base', old.locator('#host-route').count() == 1)
    frame = embed(source)
    navigation(frame, 'sandbox_srcdoc_host_base')
    frame.locator('.navlinks a[href="#data"]').click()
    frame.locator('#stage').select_option('blocked')
    check('embedded_filters', frame.locator('#matrix button').count() == blocked)
    check('embedded_document_preserved', frame.url == 'about:srcdoc')
    embedded.screenshot(path=str(artifact / 'embedded-coverage.png'))

    nojs = browser.new_context(java_script_enabled=False, viewport={'width': 390, 'height': 844})
    fallback = nojs.new_page()
    fallback.goto((report / 'index.html').as_uri())
    check('no_script_all_tasks_readable', fallback.locator('#sources tbody tr').count() == 20 and fallback.locator('#table-panel').is_visible())
    if gemma:
        check('no_script_gemma_summary', fallback.locator('#gemma-summary tbody tr').count() == 4)
        fallback.locator('#gemma-task-details > summary').click()
        check('no_script_gemma_tasks_readable', fallback.locator('#gemma-tasks tbody tr').count() == 16
              and fallback.locator('#gemma-tasks').is_visible())
        fallback.locator('#gemma-runtime-details > summary').click()
        check('no_script_gemma_usage_readable', fallback.locator('#gemma-usage').is_visible()
              and '706,895,267' in fallback.locator('#gemma-usage').inner_text())
    if results:
        if gemma:
            fallback.locator('#qwen-result-details > summary').click()
        check('no_script_full_results_readable', fallback.locator('#qwen-tasks tbody tr').count() == 20)
    if dev:
        check('no_script_dev_summary', fallback.locator('#dev-summary tbody tr').count() == 2 * len(dev['variants']))
        if gemma:
            fallback.locator('#dev-history > summary').click()
            fallback.locator('#dev-bm25-details > summary').click()
        else:
            fallback.locator('#dev-results details summary').first.click()
        check('no_script_dev_detail', fallback.locator('#dev-bm25').is_visible())
    if examples:
        check('no_script_all_examples_readable', fallback.locator('.source-example:not([hidden])').count() == 20)
        fallback.locator('#sample-legal_zh summary').click()
        expected = next(row for row in examples if row['task'] == 'legal_zh')
        check('no_script_sample_body_matches_export',
              fallback.locator('#sample-legal_zh blockquote').text_content() == expected['document_excerpt'])
    check('no_script_dead_controls_hidden', not fallback.locator('#coverage-controls').is_visible())
    check('no_script_no_page_overflow', fallback.evaluate('document.documentElement.scrollWidth <= innerWidth'))
    check('no_javascript_errors', not errors)
    result = {'passed': all(c['passed'] for c in checks), 'checks': checks, 'errors': errors,
              'browser': browser.version, 'html_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'scope': 'Standalone desktop/mobile, sandboxed srcdoc with a host base URL, no-script fallback.',
              'yuque_host_verified': False, 'historical_html_sha256': hashlib.sha256((report / 'history/20261028/index.html').read_bytes()).hexdigest()}
    (artifact / 'browser-validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'passed': result['passed'], 'checks': len(checks), 'errors': errors}, ensure_ascii=False))
    browser.close()
