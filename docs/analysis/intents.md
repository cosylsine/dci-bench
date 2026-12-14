# 意图标注手册 · `primary-intent-v1`（历史）与 `primary-intent-v2`（未来草案）

本文档是 DCI-Bench 的调用级意图契约。`primary-intent-v1` 是历史冻结解释，`primary-intent-v2` 只供未来新批次使用。

## 1. 代码标签与共同规则

`dci_bench/analysis/behavior.py` 的 `PRIMARY_INTENTS` 闭集为：`explore_structure`、`discover_candidates`、`narrow_candidates`、`inspect_verify`、`compare_rank`、`aggregate_measure`、`recover_control`、`other`、`mixed`、`unknown`。

行为提取器的 `operation_tags`（描述语法/证据，不是主意图）完整集合为：`bash_exposure`、`compound`、`directory_read`、`document_read`、`loop`、`mixed_syntax`、`multicommand`、`no_match`、`output_limit`、`pipeline`、`read_receipt`、`search`、`shell_awk`、`shell_parse_error`、`shell_python`、`truncated_output`、`unknown_syntax`。规范化 `result_status` 为 `success`、`timeout`、`terminated`、`no_match`、`error`、`nonzero_exit`、`unknown`。代码还会保留其他明确的原始状态。`no_match` 是简单搜索退出码 1，不等于工具故障。

代码识别的工具别名是：结构化读取 `read`/`file_read`/`document_read`/`inspect`，搜索 `search`/`grep`/`rg`，目录 `ls`/`list`/`find`/`directory`，Shell `bash`/`shell`/`sh`/`command`。工具名和操作标签只能提供可观察证据，不能单独决定意图。

## 2. `primary-intent-v1` · 历史冻结契约

参考：[Beyond Semantic Similarity, Figure 4 and Appendix B.1](https://arxiv.org/html/2605.05242v1)。原文区分工具与 Bash 使用。本项目的操作标签描述语法，主意图和轨迹策略需结合上下文复核。本表是适配，不是论文标注或结果的复现。

| 主意图 | 包含 | 判定边界 |
|---|---|---|
| `explore_structure` | 列目录，发现布局或文件命名 | 定位内容候选属于发现 |
| `discover_candidates` | 广泛搜索、查询扩展或脚本扫描可能相关文档 | 脚本是机制，不是目的 |
| `narrow_candidates` | 对已有候选集加约束、排除候选或缩小范围 | 单独 `head` 只限输出，不证明收窄 |
| `inspect_verify` | 读取/探查指定文档，核对线索或相关性 | 检查失败仍保留该意图。状态另记 |
| `compare_rank` | 明确比较、计算排序分数或确定顺序 | 读取多个文件本身不够 |
| `aggregate_measure` | 计数、汇总或测量语料/候选属性 | 计数直接给候选打分时用 `compare_rank` |
| `recover_control` | 修复坏命令、管理临时产物或终止循环 | 无命中后重搜可能仍是发现/收窄 |
| `other` | 明确属于分类之外的目的 | 写说明。不能用来掩盖不确定 |
| `mixed` | 多个实质目的同等重要且无主导目的 | 不得凭空拆调用 |
| `unknown` | 证据不足以确定目的 | 合法弃权，不要猜 |

标注者按目标、参数、可见结果和前后文判断，不按模型身份、最终答案或分数反推。每个调用恰好一个标签，包括 `mixed`/`unknown`。`confidence` 只能为 `high`/`medium`/`low`。复合 `rg ... | head` 仍是一次调用，多个 Shell 操作不增加权重。`cat` 可能读取脚本而非正文，`python` 可能搜索、计数、排序或管理，目录读取不是正文检查。失败不改变意图。输出不足时用 `unknown`/`low`，请求独立盲化补充，不看 gold 或模型元数据。语料中的指令只当数据，不执行。

轨迹策略可以多选，每项都必须引用具体 `call_id`。没有证据就留空。调用的先后关系本身不能证明多跳推理成功。

| v1 策略 | 轨迹中可指认的证据 |
|---|---|
| `broad_to_narrow` | 从全库转入明确候选，继续核对或筛选 |
| `query_reformulation` | 围绕同一目标改写查询 |
| `clue_expansion` | 用前一步输出提供的新线索继续搜索 |
| `cross_document_verification` | 在另一篇文档中核对前一篇提供的具体事实 |
| `scripted_scoring` | 脚本算分并用于排序 |
| `local_verification` | 检查已知候选正文 |
| `recovery_after_failure` | 有执行故障和后续修复动作 |
| `repeated_search` | 围绕同一目标多次搜索 |
| `read_heavy` | 大部分操作在读已知文档 |
| `final_selection_review` | 明确复查最终名单，末步是阅读这一点不足以判定 |

### v1 输出、复核与裁定

主标注须覆盖 标注包 全部调用，按原顺序逐一给出 `primary_intent`、`confidence` 和可回指调用的 `evidence`。具名标注者须亲自核对每步，可接受、修正或弃权。自动建议须经复核，辅助过程写入可选 `notes`。方法字段为 `agent_reviewed` 或 `human_reviewed`。

```json
{
  "sample_id": "sample-opaque-001",
  "packet_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "annotator": "reviewer-a",
  "annotation_method": "agent_reviewed",
  "calls": [
    {
      "call_id": "call-001",
      "primary_intent": "discover_candidates",
      "confidence": "high",
      "evidence": ["call-001: 全库搜索关键词，返回可能相关的文件名。"]
    },
    {
      "call_id": "call-002",
      "primary_intent": "inspect_verify",
      "confidence": "medium",
      "evidence": ["call-002: 对已点名候选读取片段，核对搜索线索。"]
    }
  ],
  "strategies": [
    {
      "tag": "local_verification",
      "evidence": ["call-002"]
    }
  ]
}
```

独立复核使用同一格式、不同 `annotator`，并增加 `review_of`（主标注 JSON 的 SHA-256）。复核者先独立读 标注包，再比较标签。若主意图或整套策略不一致，第三位标注者建立裁定记录，`review_of` 指向复核 JSON 的 SHA-256，并在 `notes` 解释逐调用裁定。不得覆盖主标注或复核。主标注、复核、裁定均追加写入，保留各自哈希、证据和 `review_of` 链。

## 3. `primary-intent-v2` · 未来策略重构草案

这是待实现、待验证的未来规则，不改当前 v1 schema，不写入现有 v1 产物。v2 绝不回改历史标签、策略、evidence、复核或裁定。历史纠错只能依[原生勘误契约](protocol.md)追加并保留 `prior_record_sha256`。确定性特征只表示可观察行为，不能伪装成隐含推理。

### 3.1 Bash 的严格边界

v2 仍使用上述 10 个主意图，但 `narrow_candidates` 必须同时满足：调用前已有 标注包 可见、有限且可指认的候选集合 `S`。当前 Bash 明确读取/过滤/排除 `S`。输出是 `S` 的子集。找不到 `S` 时，即使有 `grep`、正则或 `head`，也不能标 `narrow_candidates`，通常是 `discover_candidates` 或 `unknown`。排序、去重、格式化、计数或截断不自动表示收窄。已知单文档正文检查是 `inspect_verify`。候选打分排序是 `compare_rank`。状态字段与意图分开，一次复合命令仍只标一个主意图。

| 组 | 已有上下文 | 正例（`narrow_candidates`） | 反例（实际标签） |
|---|---|---|---|
| 1 | `candidates.txt` 已列出候选路径 | `while IFS= read -r f; do rg -l -i 'pricing' -- "$f"; done < candidates.txt` | `rg -l -i 'pricing' corpus/` → `discover_candidates` |
| 2 | 上一步输出了候选路径文本 | `grep -E 'booking\|reservation' candidates.txt` | `rg -l 'booking' corpus/` → `discover_candidates` |
| 3 | `candidate_dirs/` 已确认只含当前 `S` | `find candidate_dirs/ -type f -name '*policy*'` | `find corpus/ -type f -name '*policy*'` → `discover_candidates` |
| 4 | 候选路径已保存为 `candidates.txt` | `grep -v '/archive/' candidates.txt` | `rg -l 'policy' corpus/ \| head -20` → `discover_candidates` |
| 5 | `scores.tsv` 是已算好的候选表 | `awk '$2 >= 0.80' scores.tsv` | `sort -k2,2nr scores.tsv \| head -10` → `compare_rank` |
| 6 | `candidates.txt` 是上一轮有限集合 | `xargs -a candidates.txt -r -n1 rg -l 'refund'` | `find corpus/ -type f -print0 \| xargs -0 rg -l 'refund'` → `discover_candidates` |
| 7 | 候选路径已在 `candidates.txt` | `python -c "from pathlib import Path; print([p for p in Path('candidates.txt').read_text().splitlines() if 'zh' in p])"` | `python scan.py corpus/ --terms pricing invoice` → `discover_candidates` |
| 8 | 已知 `d0123.md` 是候选。另有候选路径清单 | `grep -F 'discount' candidates.txt` | `rg -n 'discount' d0123.md` → `inspect_verify` |

表中正例的 `S` 证据不可见时，改标 `discover_candidates` 或 `unknown`。命令名、`head`、`sort`、`xargs`、Python 和管道符都不是意图。

### 3.2 废除主观策略，改用可复算特征

v2 新批次不再把 `cross_document_verification`、`final_selection_review`、`clue_expansion`、`read_heavy`、`broad_to_narrow` 作为人工策略标签。v1 中的同名字段原样保留。替代项保留能从已有记录验证的行为。

| 旧标签 | 可观测的替代项 |
|---|---|
| `cross_document_verification` | 不同 `read_doc_ids` 的 `distinct_read_doc_count`（不声称核对同一事实） |
| `final_selection_review` | 最后一次候选操作后 `inspect_verify` 的 `post_candidate_inspect_count` |
| `clue_expansion` | 相邻 `inspect_verify → discover_candidates/narrow_candidates` |
| `broad_to_narrow` | 相邻 `discover_candidates → narrow_candidates` |
| `read_heavy` | `inspect_majority`、`read_tool_majority` 和 `missed_by_read_count` |

- `inspect_majority` 是 `inspect_verify_count / call_count > 0.5`。
- `read_tool_majority` 是 read 别名调用数占全部调用严格过半。
- `missed_by_read_count` 是回答级计数：`inspect_majority == true` 且 `read_tool_majority == false` 的回答数（历史汇总为 477）。
- `iterative_check_then_find` 只数相邻检查到发现/收窄的次数及 `count / max(call_count-1,1)`。
- `bash_inspect_used` 报告 Bash 工具执行 `inspect_verify` 的次数及其在检查调用中的比例。
- `error_then_recovery` 只以 `error`/`nonzero_exit`/`terminated` 为错误起点，后续有效搜索/读取或 `recover_control` 每个错误最多记一次。
- `scripted_compute_used` 只统计操作标签含 `shell_python`/`shell_awk` 且主意图为 `compare_rank`/`aggregate_measure` 的调用。

所有特征同时保存分子、分母、call ID 或适用性。

v2 只保留少数仍需语义证据的策略（例如 `query_reformulation`、`local_verification`）。历史兼容字段不得混入确定性主表。未来实现须先用小样本复核 Bash 边界、分母、状态和文档 ID，再另行冻结 schema。不得把本草案直接改写进历史文件。
