# A–H 分析目录与责任边界

[使用说明](README.md) · [统计与证据契约](protocol.md) · [意图标注手册](intents.md)

八个模块在同一份封存快照上回答不同问题。执行由 `sample_id` 标识，调用再加 `call_id`，题目用 `task + query_id`，配对保留 `tier` 与冻结的 `group_id`。按模型、任务、语言或档位切片时沿用这些键。报告中的 CSV 文件名为模块字母、连字符和表名，例如 `A-capped_prefix_metrics.csv`。

## A · 返回窗口与选择

**模型交了多少篇，排序好坏与停止位置各起什么作用？** `k_distribution` 只统计有效输出，`invalids` 单列无效输出。按任务与 gold 数量查看 K=1、K=10 的比例和 `rank_hits`。结合 `fixed_metrics`、`truncation_regret` 解释后续位置的收益和代价。

- `prefix_metrics` 仅含实际交足对应长度的清单，各名次分母可能不同。`capped_prefix_metrics` 对同一批执行分别最多保留 1、3、5、10 篇，原本更短的保持原样。按模型、任务、档位及汇总层报告 F1、Precision、Recall、相对原清单的 F1 差值、丢失命中总篇数 `lost_hits`、命中归零次数 `lost_all_count` 和 `better_count / worse_count / unchanged_count`。无效回答得零且计入分母。
- `baseline_fair_comparison` 按 LLM Agent、Reranker、Embedding、Lexical 分组，采用[统一评分](../metrics.md)。并列 F1@10、F1@Avg-K、Oracle-K F1、R-Precision、Precision、Recall@10、nDCG@10、Avg. K 和 Avg. Gold K。短清单的 Oracle-K F1 与 R-Precision 可以不同。按正确答案事后选最佳已有前缀，只估计现有排序中的可改进空间。

## B · 工具与操作

**做了什么操作？** 从 `availability` 查轨迹缺失和截断，结合 `tool_by_model`、`operation_by_model`、`query_by_model` 查看调用次数、状态、重复与工具组合。按调用汇总（micro）让每一步权重相同，按回答平均（macro）先求每份有调用的回答中各工具占比，再给每份回答相同权重。模型×任务等权先在各单元算占比，再平均各单元。标出各自分母，零调用轨迹另计。

一条 Bash 可带多项操作标签，合计可超过 100%。`grep` 无匹配、工具出错、命令终止和最终输出无效分别记录。一条成功结束的轨迹也可能有工具错误。语义目的由 C 判断。

## C · 意图与策略

**每一步在做什么，结论有多可靠？** 报告 `coverage`、`intent_by_model`、`intent_by_tool_model`、`transitions_by_model` 与 `strategy`。每步主意图互斥，保留 `mixed` 和 `unknown`。Bash 内部占比只用 Bash 步作分母。对照全局微平均、按回答平均、模型等权和任务等权，并用题组聚簇计算区间。相邻转移以轨迹为界。

1. `reliability` 和 `intent_confusion_matrix` 使用裁定前原始双人标签，随机复核与额外定向复核分开。针对 `all / read / bash / other` 同报原始一致率、Cohen's κ、Krippendorff's α 和按初判、复核标签展开的混淆计数。无可辨变异时机会校正值可为空。
2. `strategy_reliability` 按随机复核计算任一方打标签的次数、双方都打的次数、Jaccard 与二元 κ。先判一级，再判二级，其余放附录。

| 准入级别 | 条件 | 使用范围 |
|---|---|---|
| `tier1_primary` 一级 | Jaccard ≥ 0.70 或 κ ≥ 0.60 | 可主报，普遍出现的标签仍需提示天花板效应 |
| `tier2_secondary` 二级 | 0.40 ≤ Jaccard < 0.70 且未达一级 | 作为补充说明 |
| `tier3_exploratory_only` 三级 | Jaccard < 0.40 或无共同判别依据，且未达一级 | 仅作探索，禁止进入主结论排名 |

3. `deterministic_behaviors` 优先报告可复算行为。核对占比过半为 `inspect_majority`，与 `read_tool_majority` 对照。统计核对后立即回搜 `iterative_check_then_find`、Bash 核对 `bash_inspect_used`、出错后仍恢复操作 `error_then_recovery`，以及 Python/awk 用于比较或计量的 `scripted_compute_used`。没有意图标注的回答仅统计可观察子集，语义字段留空。
4. `sampling_representativeness` 对照各任务抽样 5 题与全量 50 题，保留同题 18 次回答。报告 F1、Recall、有效 Avg. K、平均调用和抽样减全量的差值。F1 或 Recall 偏移超过 5 个百分点时标出，不能据样本直接推断任务全量。

## D · 证据到输出

**检索过程中能看见什么，最后又选了什么？** `sample_evidence` 记录 gold 首次可见步、已见未选与已选未见等计数，`evidence_profile` 按模型等维度汇总。区分结构化读取凭据 `structured_read_receipt`、Bash 全文 `bash_full_text_exposure`、Bash 片段 `bash_snippet_exposure` 与仅编号 `id_only_exposure`。单篇可以多次暴露，合计正文覆盖取结构化凭据与 Bash 全文的并集。

分模型核查 `selected_without_observed_exposure`，同时看补查后的 `selected_without_any_exposure_count`，标记输出截断、轨迹缺失等可观察性限制。文件名只在调用参数里出现不构成输出证据。读到正文也不能证明模型据此作了选择。

## E · 任务与规模差异

**结果是否集中在某些题型、语言或候选规模？**

- `profiles` 按任务、语言、文档长度等分层。包括 `gold_mean_bytes_band` 在内，各层保留六个质量指标的 `all_mean_*`、`valid_mean_*` 与对应的 `all_observed_*`、`valid_observed_*`。旧 `mean_*` 仅兼容历史有效回答口径，正文只读显式字段。
- `gold_k_strata` 分为 1、2–3、4–5、6+ 篇，列出全样本质量与有效 Avg. K。比较同题模型差值及各桶对总差的贡献，桶内均值不能直接相加。
- `pairing`、`paired_lite_full`、`lite_full_decomposition` 核验原有 200 篇包含在 1,000 篇中，比较 Full 减 Lite。按有效性变化、命中增减、命中相同但长度改变依序互斥分类，三项贡献之和严格还原平均 F1 变化。记录从零到有、命中归零，以及归零后是否选了新候选。按任务与总体给配对区间。
- `translation_pairs` 仅配对冻结题组能证明的同源译题，当前为 `enterprise_en` 与 `enterprise_zh`。按模型和档位比较译文减原文的 F1、Recall、nDCG 及配对区间。其他同领域任务只作描述性切片。

## F · 效率与失败

**花了哪些成本，哪些过程与得分同时变化？** 联结 `tokens`、`wall`、`repeats_errors` 和 `sample_efficiency`，区分最终请求与累计用量。报告缓存读取、写入、非缓存输入的总数和均值与 `cache_hit_rate`。缺失用量保留为空。

- `failure_breakdown` 区分 `format_error / agent_error / context_limit / other`，保留失败次数、比例、步数均值、中位数及达到步数上限的线索。没有明确错误证据时不能把步骤较长归为超限。
- `process_outcome_links` 在模型×任务×档位内按调用数、read 占比、首次看见 gold 的步数分组，对照 F1、零命中率和相关系数。另在有标注的回答中按核对占比、核对后回搜、显式比较分组，列出 F1、Recall 和 K。同题对照保留题目边界。题目难度会同时影响工具使用和质量，这些都属于描述性关联。
- `pareto_frontier` 比较平均墙钟时间对 F1 或 nDCG，以及输出 token、非缓存输入 token、平均调用对 F1。质量越高越好，成本越低越好。一项严格更优且另一项不差才构成支配。无观测成本不参加竞争，读图时区分计时边界。

## G · 模型互补性

**同一题上谁能补回另一方的遗漏？** 先读 `pairing`，再看 `performance_delta`、`errors`、`overlap` 和 `per_query_outcomes`。对齐 query、qrels 与同档候选池，给出排除数、任务等权配对差值和区间，以及输出 Jaccard、独有命中、F1 胜负与零命中情况。

`mean_union_recall` 允许并集超过 10 篇，仅衡量理论互补性。合规融合采用 RRF，文档在每份清单的得分为 `1/(60+名次)`，缺席贡献为零。两份得分相加后排序去重，分别最多保留 10 篇和 `min(10, round((k_A+k_B)/2))` 篇，报告 F1、Recall、nDCG。两档的理想 DCG 均按各自的截断位置计算，主榜仍使用固定的 nDCG@10。融合使用现有输出，不推断另一次评测的运行成本。

## H · 基准与标注质量诊断

**哪些题应优先人工复查？** 这些线索不更改原始 qrels、分数或模型名次。

- `shared_uncredited_first` 对每道题合并两档有效 LLM 回答，每份回答只投首位一票。过半票指向同一篇未计分文档才入表，另列两档各自过半、全体有效回答一致、涉及模型数、后续补中与仍未命中。附原题、首选与所有计分文档摘要、字符重合度，以及疑似重复、缺上下文或漏标线索。
- `all_model_zero_hits` 按题和档位列出全模型零命中、仅 LLM 或仅基线命中，另看有效回答数。接入 D 的编号、读取、Bash 全文和截断信息。按题去重数与题×档位数分开读。
- `task_diagnostic_summary` 按任务报告单篇题占比、平均 gold 篇数、多数首选未计分和全员零命中题数。复核人员应根据原文区分重复语料、题意不完整、可能遗漏的计分依据与真实检索错误。

各模块还应交付无结果、反例、证据边界与[发现卡](protocol.md#findings)。协调者核对相同问题是否重复、证据是否可定位，跨模块解释沿用既有表。
