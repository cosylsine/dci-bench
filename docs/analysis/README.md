# DCI-Bench 离线实验分析

[最新榜单](../latest/index.html)与下方三份分析使用同一批[正式 test 结果](../../results/analysis/test24-20261219-r2/aggregate/report.md)。[四页离线包](../../results/analysis/test24-20261219-r2/exports/showcase.zip)

[单文件交互门户](../../results/analysis/test24-20261219-r2/reports/latest/index.html) · [无脚本阅读版](../../results/analysis/test24-20261219-r2/reports/latest/reader.html) · [中文报告](../../results/analysis/test24-20261219-r2/reports/latest/report.md) · [批次与历史轮次](../../results/analysis/README.md)

这套命令只读已有评测结果、冻结题库和封存标注。分析不会发起模型请求、启动或恢复评测，也不会回写题库。分析批次 `test24-20261219-r2` 覆盖 24 个系统、20 项 test 任务、两档候选池与 48,000 次执行。17 个 LLM 的 34,000 次回答中抽取了 3,400 条轨迹，覆盖 100,633 步。每项抽 5 题，保留 17 个模型和两档的配对。

| 读者 | 从哪里看 | 建议一起核对 |
|---|---|---|
| 项目负责人 | [总览](../../results/analysis/test24-20261219-r2/reports/latest/index.html#overview) 与 [分组榜单](../../results/analysis/test24-20261219-r2/reports/latest/index.html#leaderboard) | 比较 F1@10、F1@Avg-K、Oracle-K F1 和 nDCG@10，留意平均返回篇数 |
| 模型与 Agent 研发 | [返回窗口和规模变化](../../results/analysis/test24-20261219-r2/reports/latest/index.html#window) 与 [轨迹](../../results/analysis/test24-20261219-r2/reports/latest/index.html#trajectories) | 对照截断损失、意图信度、失败与成本 |
| 评测维护 | [题库复查台](../../results/analysis/test24-20261219-r2/reports/latest/index.html#review) | 并排核对题干、首选正文和计分正文，再决定是否需要人工复审 |

[项目总体进展](../latest/index.html) · [工具与意图](../../results/analysis/test24-20261219-r2/reports/latest/reader.html) · [轨迹对比与回放](../../results/analysis/test24-20261219-r2/trajectory-styles/report.html) · [轨迹与得分](../../results/analysis/test24-20261219-r2/trajectory-outcomes/report.html)

按原有题单分析四个本地模型的 8,000 次执行。抽样的 800 条轨迹共 20,000 步，采用脚本辅助初标、独立规则复核和分歧裁定。另 2,600 条抽样轨迹逐一核对脱敏包哈希后复用。详见[复算说明](../../results/analysis/test24-20261219-r2/reproduce/README.md)。

两版 DeepSeek High 可查[同题同档比较](../../results/analysis/test24-20261219-r2/delta/comparison.json)与[截短前后的逐题得分](../../results/analysis/test24-20261219-r2/delta/pairs.jsonl)。GLM High 保留 WX 的 1,963 份有效清单，用 TokenPlus 补齐 31 份缺失，替换 6 份无效回答，详见[逐题来源](../../results/runs/glm-5.3-flash/provenance.json)。

DeepSeek 1017 High 原有 [23 条无效执行](../../results/analysis/test18-20261214-r2/delta/deepseek-failures.csv)，只补跑日志证实磁盘写满的 [4 条 Lite 执行](../../results/analysis/test18-20261214-r2/delta/disk4.json)。4 条均有效，其余 19 条按零分计。原始记录留在 `results/runs`，本批统计读取 `results/runs/_releases/test24-20261219-r2`，每题每档只计一次。

## 单文件阅读与语雀内嵌

只需复制 `index.html` 一个文件。样式、脚本、图表、评分、轨迹和复查正文均内嵌。浏览器可离线直接打开，也可通过静态 HTTP 阅读。语雀的 HTML 渲染器如接受完整 HTML，可载入该文件或粘贴整个文件的源码。

- 支持 JavaScript 与 `DecompressionStream` 时，五个视图均可交互。页面按需解压内嵌数据，打开总览时无需解压轨迹。单独打开支持 `#leaderboard` 等直达链接和下载文件。
- 在内嵌框中，导航只切换当前报告的内容。导出 CSV 或选择页脚文件时，可直接复制已选中的文本，无需宿主授予下载或剪贴板权限。
- 禁用脚本时，页面仍保留导读、主榜、主要发现与八张可展开的图表。若宿主限制文件大小，可改用同内容的轻量阅读版 `reader.html`，其中不含逐条执行数据和交互控件。

仓库软链 `results/analysis` 指向已有分析归档。Markdown 报告的证据链接仍需保留批次目录和原文件。对外分享前，按原数据授权检查文档摘要与工具输出的使用范围。

## 查看和复算当前批次

在仓库根目录用项目 Python 环境运行，依赖 `jsonschema`、`pyarrow` 和 `numpy`。八张 SVG 由 Python 直接写出，浏览器无需联网。以下命令只处理离线分析。

```bash
analysis=results/analysis
batch="$analysis/test24-20261219-r2"
python -m dci_bench.analysis status --analysis-dir "$batch"
python -m dci_bench.analysis run --analysis-dir "$batch" --workers 4
python -m dci_bench.analysis merge --analysis-dir "$batch" --previous "$analysis/test24-20261217"
python -m dci_bench.analysis validate --analysis-dir "$batch"
python -m dci_bench.analysis export-portal --analysis-dir "$batch" --previous "$analysis/test24-20261217"
```

`status` 核对快照内部、工作计划、标注链和作业，`run`、`merge`、`validate` 还会复核原始输入。已有作业按依赖哈希复用。中断后将 `run` 换成 `resume`，可用 `--work-id analysis-H` 只补一个模块。完整合并会发布带清单的独立报告并更新相对链接 `reports/latest`。相同依赖再次合并会校验已发布内容。`export-portal` 使用同一合并过程，返回门户路径。标注未齐会阻塞 C，只有显式指定 `merge --allow-partial` 才导出带缺口说明的报告，不能取代完整入口。

## 验收当前发布

下列检查在仓库根目录运行。`verify_release.py` 专用于本批次，从封存的执行记录独立复算主榜，再检查两份入口、报告、门户、证据与数据表。最后两条浏览器测试需要 Node.js、可解析的 `playwright-core` 包和 Chromium（用 `CHROMIUM_PATH` 指定可执行文件）。检查会把门户单独放到空目录，另测仅提供该文件的 HTTP 服务、带异域基址的沙箱 `iframe srcdoc` 和禁用脚本的阅读模式。内嵌测试在本机模拟，不会向语雀上传数据。

```bash
batch=results/analysis/test24-20261219-r2
pytest tests/analysis -q
PYTHONPATH=. python "$batch/reproduce/verify_release.py" "$batch"
(cd "$batch/exports" && sha256sum --check SHA256SUMS)
node tests/analysis/check_charts.cjs "$batch/reports/latest"
node "$batch/reproduce/check_portal.cjs" "$batch/reports/latest"
```

## 导入勘误与发现

[历史勘误](../../results/analysis/test24-20261217/amendments/)只适用于对应的原轨迹。本批次没有待应用的勘误。新勘误须按[协议](protocol.md)准备并导入。

```bash
python -m dci_bench.analysis import-amendment --analysis-dir "$batch" --file amendment.json
python -m dci_bench.analysis import-finding --analysis-dir "$batch" --file finding.json
```

## 增加结果与复用旧标注

新研究用空目录。先查[本批选择](../../results/analysis/test24-20261219-r2/snapshot-request.json)，再定模型、任务和 split。下面以已完成评测的三项英文任务为例。

```bash
analysis=results/analysis
next="$analysis/example-three-tasks"
python -m dci_bench.analysis snapshot \
  --models gpt-6-luna gpt-6.1-terra BM25 Qwen3-Embedding-8B \
  --tasks argumentation_en enterprise_en web_en --split test \
  --out "$next" --cache-dir "$analysis/_cache"
python -m dci_bench.analysis plan --analysis-dir "$next" --workers 3 --sample-queries 5 --seed 42
python -m dci_bench.analysis reuse-annotations --analysis-dir "$next" --previous "$analysis/test24-20261219-r2"
python -m dci_bench.analysis status --analysis-dir "$next"
```

`snapshot` 可指定 `--results-root` 与 `--data-root`，显式选择有助于识别缺失单元。先核对接纳清单与配对范围。仅当 `sample_id`、完整 `packet_sha256`（含解析器与标签体系）一致时，才复用标注、复核、裁定和勘误。复用凭据保存在 `reuse/`。新抽中的复核与未匹配记录按[分工模板](agent-task.md)分派。只在有合规记录时执行相应的导入命令。

```bash
python -m dci_bench.analysis import-annotation --analysis-dir "$next" --file primary.json
python -m dci_bench.analysis import-annotation --analysis-dir "$next" --kind review --file review.json
python -m dci_bench.analysis import-annotation --analysis-dir "$next" --kind adjudication --file adjudication.json
python -m dci_bench.analysis resume --analysis-dir "$next" --workers 3
python -m dci_bench.analysis merge --analysis-dir "$next" --previous "$analysis/test24-20261219-r2"
python -m dci_bench.analysis validate --analysis-dir "$next"
```

## 实现与归档

| [任务书](optimization-prompt.md)阶段 | 入口 | 交付 |
|---|---|---|
| 一 · 设计 | [模块目录](catalog.md) · [统计协议](protocol.md) · [标注手册](intents.md) · [分工模板](agent-task.md) | A–H 范围、配对与标注契约 |
| 二 · 计算 | `workflow.py`、`statistics.py`、`enrichment.py` | `snapshot.json` 与输入清单、`samples.jsonl`、只读 `features/`、工作计划及 `jobs/<work-id>/<依赖哈希>/` |
| 三 · 图表 | `charts.py` | 八张带中文图例的 SVG |
| 四 · 阅读 | `report.py`、`portal.py` | `reports/<版本>/` 下的报告、门户、CSV、JSON、证据卡和增量记录 |
| 五 · 发布 | `run`、`merge --previous`、`validate` | 当前入口与[试点](../../results/analysis/pilot-20261211/README.md)对照，保留旧报告与原始轮次 |

新增问题先在 `workflow.CATALOG` 登记边界，沿用同一份输入和评分函数，在 `statistics.analyze` 注册实现并加回归样例。由 `effective_jobs` 补齐兼容的纯定量作业。不要为修改报告重生成 `packets/` 或改变 `behavior.py`。新标签版本需要新计划，不能把 v2 草案倒套到 v1 历史记录。
