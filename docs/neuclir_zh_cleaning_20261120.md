# NeuCLIR 中文生成需求清洗与 1 smoke / 10 dev / 50 test 可行性

日期：2026-11-20。输入为 `pilot120_promptv2_seed43_20261119_continue/responses` 的全部 120 条响应。

**内容清洗后保留 105 条候选，数量足够；已用现有采样函数、seed=42 验证本批候选可划分为 dev10/test50，smoke1 属于 dev，另有 45 条备用。当前交付是清洗候选与标注准备包，正式题集尚不能冻结：新问题没有独立人工核验的 qrels，每题 1–10 正例及 Lite200/Full1000 均未验收。**

## 清洗结果

| 阶段或去向 | 数量 | 说明 |
|---|---:|---|
| 原始响应 | 120 | 全部正常结束；与 2026-11-19 审计哈希一致 |
| 原始格式合格 | 109 | 不等于内容和相关性合格 |
| 原始模型主动 skip | 8 | 保留原原因，单列，不与内容剔除混合 |
| 原始长度拒收 | 3 | 第 53、87、97 条；本次有依据地修订并重新校验 |
| 原文保留 | 95 | 重新阅读摘要及需求，适合进入下一步复核/相关性标注 |
| 修订后保留 | 10 | 第 8、12、35、43、53、66、87、93、97、114 条 |
| 内容暂缓/剔除出本批候选 | 7 | 第 27、32、33、37、38、70、118 条；原输出仍保留 |
| 清洗候选总数 | **105** | `109 - 7 + 3`；其中 95 条原文、10 条修订 |
| 规范化重复 query | 0 | NFKC、casefold、空白合并；保留标点和数学运算符 |
| 当前候选等价组 | 105 | 同种子/内容别名及逐条语义复核未发现需要合并的候选组 |

保留问题长度为 **41–96 字符**，每题 2–3 个条件；condition 均为 query 连续片段，evidence_quote 均为摘要连续原文，纳入/排除标准各 1–2 条。分发标签覆盖 65 个学科，题型为方法需求 60、条件关系 36、机制证据 9。学科标签覆盖不替代领域专家验收。

复核按编号 1–60、61–120 分成两个独立只读任务，主线程整合并复核全部修订。所有 `keep/edit` 均为助手内容检查，继续标记 `pending_independent_human_review`；没有标成人工专家审核或 gold。

## 修订与暂缓的依据

| 编号 | 处理 |
|---|---|
| 8 | 删除摘要未直接说明的线索“冲突”，保留线索一致程度与任务重要性的交互关系 |
| 12 | query 不变，将证据引用换成明确的分阶段受力和破坏顺序原文 |
| 35 | 去掉“如何处理统计资料不足”这一未被摘要证明已解决的要求，聚焦可靠度分析与不确定性 |
| 43 | 去掉摘要未明确的“田间观察”限制，聚焦避雨栽培与病害危害变化 |
| 53 | 补入“统计”，39 字符变为 41 字符，不改变关联研究目标或预设结果 |
| 66 | 去掉低浓度给药监测的附加要求，保留定量测定、定量下限及吸收评价用途 |
| 87 | 自然改写田间药剂防效比较需求，38 字符变为 41 字符，不新增药剂或结果方向 |
| 93 | 开放社会认可的原因解释，去掉必须采用“声望竞争”这一作者解释的限制，并同步修改纳排标准 |
| 97 | 补充摘要支持的实船性能评估用途，35 字符变为 48 字符，不指定作者相似律或参数 |
| 114 | 仅删除缺乏固定年份依据的“现行”，保留其余问题与纳排标准 |

暂缓的 7 条：27 只有疾病背景、缺少所需病例观察；32 是海流计产品简讯；33 缺乏实际法理论证；37 是商品配方性能说明；38 只有比较目标和指标、没有足够的比较观察依据；70 是建筑用途沿革、未展开所需空间设计；118 是品牌设计倡议、未给出具体设计方法。尤其第 38 条没有通过降低“比较结果”要求来恢复数量。

逐字段 before/after 保存在 `edits.jsonl`；120 条原始去向保存在 `reviews.jsonl` 和 [冻结内容审核文件](neuclir_zh_cleaning_review_20261120.json)。

## 临时划分与隔离检查

| 划分 | 数量 | 范围 |
|---|---:|---|
| dev | 10 | 原始编号 18、48、53、56、58、65、77、79、100、106 |
| test | 50 | 与 dev 无 query ID 或候选等价组交集 |
| smoke | 1 | 原始编号 **65**，取自 dev；不额外占一道题 |
| reserve | 45 | 与 dev/test 均无交集 |

使用 `dci_bench.data.benchmark_v2.sample_query_splits(..., seed=42, task_id="scientific_zh", group_key="equivalence_group")`，没有按模型结果挑题。反转输入顺序后，dev/test/smoke 完全一致；三个主去向合计覆盖全部 105 条候选。

临时划分仅验证本批候选的数量与分组可行性。先完成相关性标注，整体排除正例数不在 1–10 的问题，再用相同 seed 和最终全局等价组约束重新划分；当前 dev/test 不代表正式冻结。

与现有冻结 suite 的 20 个任务共 1,200 道问题、旧 pilot20 v2 的 17 条候选、官方 110 条中文翻译 topic 共 **1,327** 条文本进行规范化精确匹配，query 交集为 0，种子题名命中历史问题为 0。与 prompt 调试用 pilot20 文档 ID 交集为 0。没有宣称完成所有历史版本或全语料语义去污染。

## 语料与来源

固定 CSL 压缩文件 SHA-256：`749c758e11b7e4d14f3e0d0a1e2cde4ac876fb155e8cdb8f72d2861398b0814e`。

本次重新读取全部语料：395,927 条父文档/摘要检索单元，文档 ID 无重复，题名和摘要无空值；题名+摘要精确唯一 395,927 条，NFKC/casefold/去空白后唯一 395,876 条，共 51 个规范化重复组。规范化只用于检查，原科学文本未改写。120 个种子记录的全部请求字段均与固定分发语料一致，未发现种子内容别名。

这证明原始规模充足；领域过滤后的合格语料量、每题可用困难候选数和池构造质量仍未核实。没有重写完整语料、删除别名或继承官方旧 topic 的 qrels。

## 交付位置与复现

新目录：

```text
/mnt/afs2/202611/embedding_models/dci-bench/working/neuclirtech_zh/cleaned_pilot120_promptv2_seed43_20261120_v1
```

| 文件 | 用途 |
|---|---|
| `queries.jsonl` | 105 条清洗问题；仅 `_id/text` |
| `candidates.jsonl` | 私有审核、条件证据、种子和来源信息；不作为模型可见问题文件 |
| `provisional_splits/{smoke,dev,test,reserve}.jsonl` | 临时划分；每行仅 `_id/text` |
| `provisional_splits.json` | seed、候选 ID 与待标注状态 |
| `edits.jsonl` | 10 条逐字段修订和原值 |
| `excluded.jsonl`、`reviews.jsonl` | 15 条排除/skip 及全部 120 条去向 |
| `seed_documents.jsonl` | 请求中的 120 条原始中文种子记录；不是正例集或候选池 |
| `readiness.json` | 数量、阶段与正式构集缺口 |
| `corpus_audit.json`、`overlap_audit.json` | 语料计数、别名、重叠与检查范围 |
| `source_manifest.json`、`manifest.json`、`_COMPLETE.json` | 来源回执、代码/输入/输出哈希与候选包完成标记；`ready_for_formal=false` |

[清洗脚本](../scripts/clean_neuclir_zh_queries.py) 只读输入，要求新输出目录；复现时选取尚不存在的目录。例如从仓库根目录执行：

```bash
python scripts/clean_neuclir_zh_queries.py \
  --run-dir /mnt/afs2/202611/embedding_models/dci-bench/working/neuclirtech_zh/pilot120_promptv2_seed43_20261119_continue \
  --review docs/neuclir_zh_cleaning_review_20261120.json \
  --output-dir /mnt/afs2/202611/embedding_models/dci-bench/working/neuclirtech_zh/cleaned_pilot120_promptv2_seed43_20261120_reproduce01
```

验证：`python -m pytest -q tests/test_neuclir_zh_cleaning.py tests/test_neuclir_zh_authoring.py`：**16 passed，5 subtests passed**。另对真实产物独立检查了 124 个生成输入、7 个来源输入、23 个重叠参考输入和 17 个输出文件哈希，检查全部记录闭合、证据连续性、修订精确重建、划分隔离、顺序不变性及展示文件字段隔离。见 [结构化验收记录](neuclir_zh_cleaning_audit_20261120.json)。

剩余工作是检索候选发现、独立人工相关性判断与争议裁决、1–10 正例筛选、最终全局分组以及 Lite200/Full1000 构池验收。105 条仍保留 `llm_authored_zh_from_native_zh_corpus` 来源，按现有要求属于 LLM 编写补充候选；当前原生人工主集政策与论文作者/机构、年份、DOI 缺失尚未解决。本轮没有生成 API 调用、GPU 推理或模型难度验证；原始响应、原始数据和已有结果均保持不变。
