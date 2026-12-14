# DCI-Bench 离线实验分析框架与产出结果全链路优化任务书

## 0. 任务背景与核心目标

本任务旨在对 DCI-Bench 仓库中的离线分析设计与实现（`docs/analysis/`、`dci_bench/analysis/`），以及实际产出的 16 模型 × 20 任务分析结果（`/mnt/afs2/202611/embedding_models/dci-bench/analysis/`，通过仓库软链 `results/analysis` 访问）进行**全链路同步优化**。

现有体系在**工程严谨性底座**上已经很扎实（不可变快照、SHA-256 证据封存、盲标/独立复核/第三方裁定三段式流程），但在经过系统性审阅后，暴露出以下四大类核心问题，需要你按本任务书逐项重构与补齐：

1. **框架与轮次脚本“双轨漂移”及统计口径冲突**：
   - `test16-20261212/README.md` 与 `explore.html` 报告的“有效输出平均 K”为全局微平均（如 `MiniCPM5` 为 `7.96`、`Qwen3.6` 为 `7.12`、`Qwen4` 为 `7.12`），而框架生成的 `reports/b34902fdb0dd1909348d/report.md` 使用任务等权 `_task_mean`（对应为 `7.91`、`7.09`、`7.14`），同一批数据的两份主表数值相互矛盾且未加说明。
   - Bootstrap 区间方法不统一：`protocol.md` 与 `statistics.py` 采用冻结 `query_groups` 聚簇指数加权 bootstrap（2,000 次、seed=42），而 `rounds/04-.../methods.md` 手工脚本改为每任务内按题有放回重抽 5,000 次。
   - 框架代码存在实质性漏洞与缺口：`statistics.py` 中 `gold_mean_bytes_band` 分层（`_profile_rows` L1352–1366）漏算了全部质量指标（F1/Precision/Recall/nDCG）；`E-profiles.csv` 将 `mean_<metric>` 悄悄映射为 `valid_mean` 而主表用 `all_mean`，极易误用；`F-tokens.csv` 的 `cache_read_tokens` / `cache_write_tokens` 仅有 `_sum` 无 `_mean`，且缺失 `non_cached_input_tokens` 与 `cache_hit_rate`；单步标注勘误（`enterprise_en` `expertwritten/165` step 15）竟通过 `corrected_batch.py` 在运行时对 `workflow.annotation_state` 进行 monkey-patch 维系。
2. **关键科学分析维度缺失或游离在框架之外**：
   - 主比较表未对齐 `docs/metrics.md` 定义的公平参照体系，遗漏 `Oracle-K F1`、`R-Precision`、`F1@Avg-K` 和 `Avg. Gold K`，导致固定交 10 篇的 Embedding/Reranker 基线在主表按 F1 排序时被严重低估（例如 `Nemotron-3.5-Rerank-8B` 的 nDCG 为 66.56% 高于 `gpt-6-luna` 的 63.47%，但 F1@10 仅 25.58%）。
   - 轮次脚本中极有价值的分析能力——“保留最多 K 篇（不足 K 篇保持原样）的截断对照（`K ∈ {1, 3, 5, 10}`）”、“按 gold 数量分层（`1` / `2–3` / `4–5` / `6+`）”、“141 道多数模型首选同一未计分文档的基准/标注质量诊断”、“Bash 输出中完整正文暴露补查（`bash_documents`）”——全部游离在 `dci_bench/analysis/` 核心框架之外。
   - 模块 A–G 彼此孤立，缺少**过程行为（B/C/D）→ 结果质量与效率（A/F）**的跨模块定量联动分析，以及**质量–成本 Pareto 前沿分析**。
3. **模块 C（语义意图与策略）信度度量不足与低信度策略污染**：
   - `annotation_quality` 仅报告原始一致率（raw agreement 87.0%），在 `inspect_verify` 占 60.8% 且 `read` 工具几乎恒为 `inspect_verify` 的高度不平衡分布下，原始一致率严重虚高；缺少机会校正信度指标（Cohen's κ / Krippendorff's α）与分工具（`read` vs `bash`）一致率及混淆矩阵摘要。
   - 轨迹级多选策略标签在 360 条随机复核中整套完全一致率仅 **25.3%**，单项中 `cross_document_verification` 为 **0/49（0.0%）**、`final_selection_review` 为 **6/44（13.6%）**、`clue_expansion` 为 **3/20（15.0%）**、`recovery_after_failure` 为 **45/128（35.2%）**、`read_heavy` 为 **111/237（46.8%）**，而 `broad_to_narrow`（97.6%）与 `local_verification`（98.7%）存在严重天花板效应。
   - 意图汇总缺少按模型/任务等权加权（微平均被 `MiniCPM5` 10,718 步与 `Qwen3.6` 10,588 步两个长轨迹模型主导了 **47.6%** 的总步数），也未在模块 C 主表中标明每任务仅 5 题抽样的代表性偏移（如 `scientific_zh` 抽样 F1 47.9% vs 全量 33.4%，`software_en` 抽样 16.3% vs 全量 29.0%）及不确定性区间。
4. **产物阅读友好度、可视化与信息架构严重碎片化**：
   - `test16-20261212/README.md` 内容已过期（仍宣称标注仅完成 `78 / 1,800` 条并链接旧报告 `3f8a00db...`）；`reports/` 下多个哈希目录并存且无 `latest` 入口；证据链接混用 `/mnt/afs/.../results/analysis/...` 与 `/mnt/afs2/...` 两套绝对路径。
   - 框架生成的 `report.md` 极度不适合人类阅读：主表按模型名称字母排序且未分组；24 张涵盖不同轮次/范围的 finding 卡片按 ID 字母序平铺且未去重/分级，还直接 `json.dumps` 输出数千字符的原始嵌套 JSON 与 64 位哈希数组；中英文严重混排（中文报告直接拼接英文 `limitations`）；且因缺少 `matplotlib`，最终报告仅有 1 张 `pr.svg` 图表。
   - 现有 4 个手写 HTML 交互页分散在不同目录，且顶层 `explore.html` 与 `rounds/04/explore.html` 重名冲突；`review.html`（141 道首选未计分题）缺少“模型首选文档正文 vs 计分文档正文”的并排预览，无法直接支撑人工复审。

---

## 1. 核心约束与工程兼容性红线（执行前必读）

在编写任何代码或改动任何文件前，必须严格遵守以下红线：

1. **严格不可变归档原则（零破坏历史证据链）**：
   - **严禁**修改、删除或覆盖 `/mnt/afs2/202611/embedding_models/dci-bench/analysis/` 下已封存的原始快照文件（`snapshot.json`、`inputs.json`、`samples.jsonl`、`admission.jsonl`、`_COMPLETE`、`work-plan.json` 及 `.seal`、`packets/`、`annotations/`、`reviews/`、`adjudications/`）、旧 `reports/<old-hash>/`、旧 `jobs/<work-id>/<old-hash>/`、历史 `rounds/01~04/` 与 `pilot-20261211/`。
   - **保留**仓库中的符号链接 `results/analysis -> /mnt/afs2/202611/embedding_models/dci-bench/analysis` 不动。
   - 不启动任何模型推理、不恢复或重跑 benchmark 评测、不修改冻结数据集（`eval_data/dci_bench_v1`），所有计算严格在现有已封存的 `test` 结果与现有 1,800 条已审核语义标注上离线完成（**零 LLM 重标成本**）。
2. **两大代码向后兼容陷阱（必须通过架构解耦规避）**：
   - **陷阱 A — `behavior.py` 哈希锁死**：`workflow.py` 中 `load_plan()` 校验 `plan["parser_version"] == implementation_hash("behavior.py")`，且 `packets/*.json` 的 `packet_sha256` 绑定了 `parser_version`。因此**严禁修改 `dci_bench/analysis/behavior.py` 导致哈希变化**（否则无法直接读取 `test16-20261212/work-plan.json`，且会破坏 1,800 条标注的复用校验）。新增的 Bash 正文暴露补查、文档片段提取等能力，必须放在独立只读增强模块（如 `dci_bench/analysis/enrichment.py`）中，由 `statistics.py` / `workflow.py` 消费并将其哈希纳入 job 依赖键。
   - **陷阱 B — `work-plan.json` 作业清单校验**：`workflow.py` 的 `load_plan()` 目前强校验 `len(plan["jobs"]) == len(CATALOG)`。向 `CATALOG` 新增模块 `H`（数据与标注质量诊断）时，必须改造 `load_plan()` / `run()` / `status()`：对历史已封存 `work-plan.json`（只登记了 A–G）保持兼容，运行时自动为缺失的纯定量扩展模块补充虚拟作业项（`plan_extended: true`），而不改动原 `work-plan.json` 文件及其 `.seal`；新快照调用 `prepare()` 时则原生写入完整 A–H。
3. **语言规范**：
   - 实行**全中文主叙事 + 保留标准英文技术术语与代码标识符**。
   - `docs/analysis/` 全部文档、代码生成的 `report.md`、`limitations`、`findings` 展示文本、SVG 图表标题/图例及交互式 HTML 门户统一使用简体中文；保留指标名（`F1@10`、`F1@Avg-K`、`Oracle-K F1`、`R-Precision`、`nDCG@10`、`Recall@10`、`Avg. K`、`Avg. Gold K`、`Cohen's κ`、`Krippendorff's α`）、意图/策略/操作标签名（`inspect_verify`、`discover_candidates` 等）、字段名与 CLI 命令为英文原名。
4. **路径与可视化零依赖**：
   - 所有新生成的报告、finding 卡片与交互页内的证据链接，统一使用**相对路径**（相对于 `report` 目录或 `analysis-dir` 根目录，并配合 `root` 声明），杜绝硬编码 `/mnt/afs/...` 与 `/mnt/afs2/...` 混用。
   - 所有静态图表采用**纯 Python 零依赖生成 SVG**（参考 `dci_bench/scoring/plots.py`），不再依赖 `matplotlib`，保证任意环境均可确定性输出全套矢量图表。
   - 交互式 Web 门户必须是**离线可直接打开（兼容 `file://` 与静态 HTTP）、零外部 CDN 依赖**的单页或自包含静态文件，视觉风格严格对标仓库现有的 `docs/latest/index.html`（“温润纸感 · 克制配色 · 编辑排版”设计 token）。

---

## 2. 分阶段详细实施方案

请严格按以下五个阶段推进，每阶段完成后运行对应单元测试与校验脚本再进入下一阶段。

### 阶段一：升级设计规范与文档体系（`docs/analysis/`）

将 `docs/analysis/` 全部 5 份文档统一修订为简体中文主叙事，并同步升级方法学规范（保留英文术语/字段/命令）：

1. **`docs/analysis/catalog.md`**：
   - 正式升级为 **8 模块体系（A–H）**：
     - **A（返回窗口与选择）**：新增原生表 `capped_prefix_metrics`（保留最多 $K \in \{1, 3, 5, 10\}$ 篇、不足 $K$ 篇保持原样，含 `lost_hits`、`lost_all_count`、`better/worse/unchanged` 计数）、`baseline_fair_comparison`（对齐 `docs/metrics.md`，同时给出 `F1@10`、`F1@Avg-K`、`Oracle-K F1`、`R-Precision`、`nDCG@10`、`Avg. K`、`Avg. Gold K`）。
     - **B（工具与操作）**：明确按调用汇总（micro）、按回答平均（macro）、按模型×任务等权（task-equal macro）三种口径；明确工具错误与最终样本有效性的边界。
     - **C（意图与策略）**：新增信度治理条款——必须同时报告原始一致率、**Cohen's κ**、**Krippendorff's α**，以及按工具（`read` vs `bash`）拆分的独立一致率与混淆矩阵；定义策略标签**信度分级准入标准**：
       - **一级（高信度主报）**：随机复核中 `both_among_either`（Jaccard）$\ge 0.70$ 或 $\kappa \ge 0.60$；
       - **二级（中信度附注）**：$0.40 \le \text{Jaccard} < 0.70$；
       - **三级（低信度探索性附录，禁止进入主结论排名）**：$\text{Jaccard} < 0.40$（如当前 `cross_document_verification` 0.0%、`final_selection_review` 13.6%、`clue_expansion` 15.0%、`recovery_after_failure` 35.2%）；
       - 引入**确定性行为代理指标**（Deterministic Behavioral Proxies）替代高歧义主观策略标签（见阶段二详述）；
       - 要求同时报告“全局微平均 / 模型等权 / 任务等权”以及**抽样代表性对照表**（抽样 5 题 vs 全量 50 题 F1/Recall/Avg.K 偏移）。
     - **D（证据到输出）**：正式纳入**Bash 正文暴露补查**（区分 `structured_read_receipt`、`bash_full_text_exposure`、`bash_snippet_exposure`、`id_only_exposure` 四层证据），并对 `selected_without_observed_exposure` 按模型拆解归因。
     - **E（任务与规模差异）**：正式收编 **按 gold 数量分层**（`1`、`2-3`、`4-5`、`6+`）、**文档长度分层（修复 `gold_mean_bytes_band` 质量指标）**、**Lite→Full 逐对变化归因拆分**（命中增减 / 命中不变但长度变化 / 有效性变化三项对平均 F1 变化的精确贡献度）、以及**跨语言翻译配对**（仅限同源翻译任务如 `enterprise_en`/`enterprise_zh`）。
     - **F（效率与失败）**：新增 **Cache 效率分析**（`cache_read_tokens_mean`、`cache_write_tokens_mean`、`non_cached_input_tokens_mean`、`cache_hit_rate`）、**失败原因深度拆解**（format / agent_limit / context_limit / other 分布与触发步数）、以及 **过程→结果关联与质量-成本 Pareto 前沿表**（将 B/C/D 行为指标与 A/F 质量/成本在模型内、同题内联动）。
     - **G（模型互补性）**：保留 `union_recall` 的同时，新增**合规 Top-10 融合诊断**（如两模型 RRF / 交替合并并截断至 $\le 10$ 篇的 `compliant_fusion_f1` / `compliant_fusion_recall`）。
     - **H（基准与标注质量诊断 · 新增）**：系统化诊断“多数有效模型首选同一未计分文档”的现象（区分两档分别过半、全员一致、后续补中 vs 全员零命中），并提供语料重复文档/缺上下文问题/疑似 `qrels` 漏标的自动化筛选与人工复审清单，明确分离“数据集标注噪音”与“模型真实检索错误”。
2. **`docs/analysis/protocol.md`**：
   - 全中文化并统一统计契约：
     - **主表口径唯一声明**：主汇总表全部指标（含 `valid_mean_k`）统一采用**任务等权宏平均（task-equal macro）**，同时在明细 CSV 中保留全局微平均字段（`micro_mean_k`）并明确命名区分，禁止混用。
     - **统一 Bootstrap 契约**：所有跨任务与单任务配对区间统一使用 `paired_cluster_multiplier_bootstrap`（冻结 `query_groups` 聚簇，同题两档及跨语言同源组绑定权重，正指数乘子，默认 `replicates=2000`、`seed=42`，并在报告中显式声明是否经过多重比较校正）。
     - **原生勘误契约（Amendments / Errata）**：定义不可变勘误文件格式（`amendments/<id>.json` + `.seal`）、校验字段（`target_sample_id`、`target_call_id`、`prior_record_sha256`、`old_primary_intent`、`new_primary_intent`、`rationale`、`reviewer`）及审计规则，替代任何内存 patch 脚本。
     - **Finding 卡片分级与取代契约**：为 finding schema 增加可选字段 `scope_level`（`cohort_final` / `round_intermediate` / `case_study`）与 `superseded_by`（指向被全量结论取代的新 finding_id），避免主报告混排过期中间卡片。
3. **`docs/analysis/intents.md`**：
   - 全中文化，保留 `primary-intent-v1` 完整说明（确保历史复现可追溯），并新增 **`primary-intent-v2`（策略重构草案，供未来新批次使用）**：
     - 收紧 `discover_candidates` 与 `narrow_candidates` 在 Bash 命令中的边界判定（附至少 6 组正反例对照）；
     - 废除低信度主观策略标签（`cross_document_verification`、`final_selection_review`、`clue_expansion`、`read_heavy`、`broad_to_narrow`），改为由逐调用意图与工具状态自动派生的确定性行为特征，仅保留少数真正需要语义判断的轨迹标签。
4. **`docs/analysis/README.md` 与 `docs/analysis/agent-task.md`**：
   - 全中文化，更新指向新版 `test16-20261212/reports/latest/` 与统一交互门户的入口，更新 CLI 命令（新增 `import-amendment`、`export-portal` 等子命令），明确 `optimization-prompt.md` 与新架构的映射关系。

---

### 阶段二：核心框架代码重构与科学性补强（`dci_bench/analysis/`）

在**不改动 `dci_bench/analysis/behavior.py` 哈希**的前提下，对以下模块进行升级并补齐单元测试（`tests/analysis/`）：

#### 2.1 原生勘误机制与旧 `work-plan.json` 兼容（`workflow.py` & `__main__.py`）
- **勘误导入与加载**：
  - 在 `workflow.py` 新增 `import_amendment(directory: Path, source: Path) -> dict` 与 `load_amendments(directory: Path) -> list[dict]`，并暴露 CLI 子命令 `python -m dci_bench.analysis import-amendment --analysis-dir <dir> --file <json>`。
  - 校验逻辑：检查 `sample_id` 存在、`call_id` 存在、`prior_record_sha256` 匹配当前生效的 `adjudications/`（或 `reviews/` / `annotations/`）文件 SHA-256、`new_primary_intent` 合法、`rationale` 与 `reviewer` 非空，校验通过后以 `write_sealed_json` 写入 `directory / "amendments" / f"{amendment_id}.json"`。
  - 在 `annotation_state(directory, plan)` 末尾原生加载并按确定性顺序应用 `amendments/*.json`，记录 `amended: True` 与 `amendment_id`，并将 `amendments` 哈希纳入 C 模块 `job_path` 依赖键。
  - 更新 `reuse_annotations()`：当旧批次存在针对匹配 `sample_id` 的封存勘误时，一并校验并复制导入新批次（写入 reuse receipt），彻底消除人工提醒检查 step 15 的风险。
- **模块 H 兼容旧 `work-plan.json`**：
  - 在 `CATALOG` 中注册 `"H": ("diagnostics", "基准与标注质量诊断", "多数模型首选未计分文档、疑似重复/漏标与残缺题筛查，不修改原 qrels 评分。")`。
  - 修改 `load_plan()`：允许旧 `work-plan.json` 的 `jobs` 为 `CATALOG` 的合法非空子集（只要无未知 `analysis_id` 且无重复 `work_id`）；新增辅助函数 `effective_jobs(plan, directory, samples)`，若 `plan["jobs"]` 缺少已注册的纯定量新模块（如 `H`），自动在内存中补齐其作业元数据（标记 `"plan_extended": True`），让 `run()`、`status()`、`merge()` 无缝计算并封存 `jobs/analysis-H/<dep-hash>/result.json`，绝不改动原 `work-plan.json`。

#### 2.2 独立只读增强模块（新增 `dci_bench/analysis/enrichment.py`）
不碰 `behavior.py`，新建 `enrichment.py` 提供两项可缓存的只读增强分析（缓存于 `<cache-dir>/enrichment/`，其 `implementation_hash("enrichment.py")` 纳入 `job_context()` 的 `dependency`）：
1. **Bash 正文暴露补查（供模块 D）**：
   - 对每个有 `trace_path` 的 LLM 样本，读取原始 trace 中 Bash 调用的输出文本，并结合 `data_root` 中该任务的冻结文档正文（仅匹配 `gold` 或候选池中出现在工具输出里的 `doc_id`），区分：
     - `bash_full_text_doc_ids`：文档编号后出现完整正文（去除首尾空白后完整匹配，兼容截断前的全文展示）；
     - `bash_snippet_doc_ids`：文档编号旁出现足够长正文连续子串（如 $\ge 80$ 个非空白字符或 $\ge 30$ 个汉字且与该文档正文匹配），用于量化“片段核对但非全文”的真实暴露。
2. **文档正文与题目文本索引（供模块 H 与交互门户）**：
   - 为模块 H 筛出的重点题目（如多数有效回答首选同一未计分文档的题目、全员零命中题目、各任务抽样题目）提取：题目全文、候选首选文档的标题/前 400 字正文摘要、所有 `gold` 文档的标题/前 400 字正文摘要，以及与首选文档之间的字符级重复度（如 5-gram Jaccard / 最长公共子串比例），以便自动标记“疑似近重复文档（如 `bin()` 定义逐字一致）”。

#### 2.3 统计核心修复与扩展（`dci_bench/analysis/statistics.py`）
将全部 `limitations` 字符串改为简体中文，并逐模块实现以下修复与扩展：

- **通用工具修复**：
  - 修复 `_bootstrap_interval` 精度细节（使用线性插值或明确分位点公式，与 `protocol.md` 一致），支持任意按 `task` 切片调用同一聚簇乘子 bootstrap 函数（统一消除 2,000 vs 5,000 双轨分裂）。
- **模块 A（返回窗口与选择）**：
  - 新增表 `capped_prefix_metrics`：按 `(model, task, tier)` 及汇总层，对 $K \in \{1, 3, 5, 10\}$ 计算“最多保留前 $K$ 篇、原清单不足 $K$ 篇保持原样”的 `f1`、`recall`、`precision`、`delta_f1_vs_actual`、`lost_hits`、`lost_all_count`、`better_count`、`worse_count`、`unchanged_count`（含无效回答计零的全样本口径）。
  - 新增表 `baseline_fair_comparison`：为全部 16 个模型（按 `model_kind` 分类为 `llm_agent` / `reranker` / `embedding` / `lexical`）统一计算任务等权的 `f1_at_10`、`f1_at_avg_k`（调用 `dci_bench.scoring.retrieval.f1_at_avg_k` 或按各任务/全局平均 `gold_k` 截断）、`oracle_k_f1`、`r_precision`、`ndcg_at_10`、`recall_at_10`、`precision_at_10`、`valid_mean_k`（任务等权）、`valid_micro_mean_k`（全量微平均）、`avg_gold_k`。
- **模块 C（意图与策略）**：
  - **新增表 `reliability`**：接入原始 `annotations/`、`reviews/`、`adjudications/` 汇总（由 `workflow.py` 传入或由 `annotation_quality` 统一计算后输出为 CSV/JSON）：
    - 分别针对 `random` 复核（无偏估计）与 `additional` 定向复核计算：逐调用 `raw_agreement`、**`cohen_kappa`**、**`krippendorff_alpha`**（名义变量）；
    - 按工具类型拆分（`all` / `read` / `bash` / `other`）分别报告上述三项指标；
    - 输出 `intent_confusion_matrix`（按 `selection × tool × primary × review`）；
    - 输出 `strategy_reliability`：每个策略标签在随机复核中的 `either`、`both`、`jaccard (both/either)`、`cohen_kappa`、以及自动判定的 `reliability_tier`（`tier1_primary` / `tier2_secondary` / `tier3_exploratory_only`）。
  - **新增表 `deterministic_behaviors`**：对 1,800 条标注轨迹（及全量 18,000 条 LLM 轨迹的可观察子集）用确定性规则派生以下零歧义轨迹特征，直接替代低信度主观策略标签：
    - `inspect_majority`：`inspect_verify` 步数占比 $> 50\%$（精确替代主观 `read_heavy`），同时对比 `read_tool_majority` 计算 `missed_by_read_count`；
    - `iterative_check_then_find`：轨迹中存在 `inspect_verify -> discover_candidates/narrow_candidates` 回搜转移的次数与占比；
    - `bash_inspect_used`：使用 Bash 进行 `inspect_verify` 的步数与占比；
    - `error_then_recovery`：存在工具错误状态（`error`/`nonzero_exit`/`terminated`）且后续仍有有效搜索/读取或 `recover_control` 的次数；
    - `scripted_compute_used`：调用 `shell_python`/`shell_awk` 且意图为 `compare_rank`/`aggregate_measure` 的轨迹占比。
  - **增强 `intent_by_model` / `intent_by_tool_model`**：补充**任务等权占比（`task_equal_fraction`）**、**每模型等权占比（`model_equal_fraction`）**及基于 `query_groups` 的 95% bootstrap 置信区间（防止 `MiniCPM5`/`Qwen3.6` 两个长轨迹模型扭曲总体比例）。
  - **新增表 `sampling_representativeness`**：逐任务与总体对比抽样 5 题（18 次回答/题）vs 全量 50 题的 `f1_at_10`、`recall_at_10`、`valid_mean_k`、`mean_calls` 及差值（`sample_minus_full`），并高亮偏移超过 $\pm 5$ 个百分点的任务（如 `scientific_zh`、`software_en`）。
- **模块 D（证据到输出）**：
  - 集成 `enrichment.py` 的 Bash 正文补查，在 `sample_evidence` 与 `evidence_profile` 中新增：`bash_full_text_doc_count`、`bash_snippet_doc_count`、`gold_bash_full_text_without_read_count`、`gold_any_body_evidence_count`（结构化 `read` $\cup$ Bash 全文）、`selected_without_any_exposure_count`（按模型拆解归因）。
- **模块 E（任务与规模差异）**：
  - **修复 Bug**：在 `_profile_rows()` 的 `gold_mean_bytes_band` 分组循环中补齐全部 6 项质量指标的 `all_mean_*`、`valid_mean_*`、`all_observed_*`、`valid_observed_*`。
  - **消除字段歧义**：在 `E-profiles.csv` 中显式保留 `all_mean_*` 与 `valid_mean_*`，将旧 `mean_*` 标记为兼容别名并在文档与报告中严格只读取 `all_mean_*`（或明确标注“仅有效样本”）。
  - **新增表 `gold_k_strata`**：按 `gold_k` 桶（`1`、`2-3`、`4-5`、`6+`）计算各模型的全样本 F1、Precision、Recall、nDCG、有效平均 K，以及关键模型对（如 `gpt-6.1-terra - gpt-6-luna`）的分组分差与总分差贡献度。
  - **新增表 `lite_full_decomposition`**：按任务与总体将 Lite→Full 的 F1 变化精确分解为三项加性贡献：① `hit_count_changed`（命中数增减）、② `same_hits_length_changed`（命中不变但清单变长/变短）、③ `validity_changed`（一档有效一档无效），并记录 `lost_all_count`（其中 `selected_new_candidate_count` vs `only_old_200_count`）与 `gained_from_zero_count`；每项任务的 F1 差值区间统一用 `_bootstrap_interval`（2,000 次聚簇重抽）计算。
  - **新增表 `translation_pairs`**：自动识别跨语言同源 `query_groups`（当前为 `enterprise_en` ↔ `enterprise_zh`），输出配对 F1/Recall/nDCG 差值与聚簇 bootstrap 区间。
- **模块 F（效率与失败）**：
  - 在 `F-tokens.csv` 中补齐 `cache_read_tokens_mean`、`cache_write_tokens_mean`、`non_cached_input_tokens_sum`、`non_cached_input_tokens_mean`（定义为 `max(0, input_tokens - cache_read_tokens)`，并注明若提供方 `input_tokens` 不含缓存时的边界检查）、`cache_hit_rate`（`cache_read / input`）。
  - **新增表 `failure_breakdown`**：按模型与失败类别（`format_error` / `agent_error` / `context_limit` / `other`）统计次数、占比、以及失败轨迹的平均/中位步数（揭示是否撞上 120 步上限）。
  - **新增表 `pareto_frontier`**：汇总 16 个模型（按类别区分）在 `(wall_seconds_mean, f1_at_10)`、`(wall_seconds_mean, ndcg_at_10)`、`(request_output_tokens_mean, f1_at_10)`、`(non_cached_input_tokens_mean, f1_at_10)`、`(mean_calls, f1_at_10)` 空间中的 Pareto 最优标记（`is_pareto_optimal`）。
  - **新增表 `process_outcome_links`**（跨模块 B/C/D → A/F 联动）：
    - 在全量 18,000 次 LLM 回答内（固定 `model × task × tier` 分层内），计算调用步数高/低（按中位数切分）、`read` 占比高/低、`first_gold_exposure_call` 早/晚与最终 F1 / 零命中率的相关性及分层差值（附显式声明：受题目难度混杂，仅作描述性关联）；
    - 在 1,800 条已标注回答内，计算不同主导意图结构（`inspect_share`、`check_then_find`、`compare_rank` 存在与否）对应的平均 F1、Recall 与返回 K，检验“核对更多 / 显式排序是否对应更准或更短的清单”。
- **模块 G（模型互补性）**：
  - 在 `G-overlap.csv` 中保留原 `mean_union_recall`（显式标注“集合并集可超 10 篇，仅作理论互补诊断”），并新增**合规 Top-10 融合诊断**：`mean_rrf_top10_f1`、`mean_rrf_top10_recall`、`mean_rrf_top10_ndcg`（采用无参 Reciprocal Rank Fusion，$score(d)=\frac{1}{60+r_A(d)}+\frac{1}{60+r_B(d)}$，截断至 $\min(10, \text{round}((k_A+k_B)/2))$ 与固定 Top-10 两档），使互补性结论具有工程可落地参考价值。
- **模块 H（基准与标注质量诊断 · 新增）**：
  - **表 `shared_uncredited_first`**：统计每道题在全部 9 个 LLM × 2 档有效回答中，首选文档（Rank 1）的众数及其得票数；筛出“过半有效回答首选同一篇未计分文档”的题目清单，附字段：`both_tiers_majority`、`all_valid_agree`、`first_then_later_hit`、`no_hit_with_first`、`models_agreeing`、`top_doc_snippet`、`gold_doc_snippets`、`max_ngram_overlap_with_gold`（自动标注 `likely_duplicate_doc`、`likely_ambiguous_or_underspecified_query`、`likely_qrels_gap` 三类复审线索标签）。
  - **表 `all_model_zero_hits`**：汇总 16 模型全员零命中（及仅 LLM 命中 / 仅 Baseline 命中）题目清单，并关联模块 D 的证据可见性（未见编号 / 见编号未读 / 有读记录或 Bash 全文 / 存在输出截断）。
  - **表 `task_diagnostic_summary`**：按 20 个任务汇总单篇题占比、平均 gold 篇数、多数首选未计分题数、全员零命中题数，供 benchmark 维护者一目了然定位问题高发任务。

---

### 阶段三：零依赖纯 SVG 可视化套件（新增 `dci_bench/analysis/charts.py`）

彻底解决缺失 `matplotlib` 导致报告“几乎无图”的问题。新建 `dci_bench/analysis/charts.py`，沿用 `docs/latest/index.html` 的克制编辑配色体系（纸感底色 `#fffefb` / `#f6f4ee`、墨绿 `#1f6f5c`、琥珀 `#b0631a`、靛蓝 `#3d5aa8`、砖红 `#a4472d`、灰蓝 `#6e7973`、淡网格 `#e2ded2`），纯 Python 生成以下 **8 张确定性中文标注 SVG 图表**（内置 `<title>` 悬浮提示、完整中文图例与坐标单位、无文字重叠）：

1. `pr.svg`：增强版 Precision–Recall + Iso-F1 等高线图（Baseline 曲线 + Agent 菱形散点，优化标签避让，注明等高线为均值 P/R 调和均值）。
2. `leaderboard-fair.svg`：16 模型多指标分组横向条形对照图（按类别分组，同列并排展示 `F1@10`、`F1@Avg-K`、`Oracle-K F1 / R-Precision`、`nDCG@10`，直观破除定长 Baseline 吃亏的错觉）。
3. `task-heatmap.svg`：16 模型 × 20 任务（分 EN/ZH 两组）F1 热力图（单元格标注数值，右侧附模型均值、底部附任务均值）。
4. `returned-k.svg`：9 个 LLM 返回篇数 $K \in [1, 10]$ 的分布对比图（并叠加虚线标注数据集 `Avg. Gold K` 分布）。
5. `lite-full-forest.svg`：16 模型从 200 篇到 1,000 篇的 F1 变化森林图（点估计 + 95% 聚簇 bootstrap 误差棒 + 零参考线，高亮区间完全低于零的模型）。
6. `pareto-efficiency.svg`：质量（F1 / nDCG）vs 成本（平均墙钟时间、输出 Token、工具调用数）双面板 Pareto 前沿散点图（连出 Pareto 前沿折线）。
7. `intents-compare.svg`：双面板水平堆叠条形图——左面板为 9 模型“全部调用意图构成（任务等权）”，右面板为“仅 Bash 内部意图构成”，清晰呈现工具表象与真实意图的差异。
8. `intent-transitions.svg`：核心意图相邻转移概率热力图（高亮 `inspect_verify → discover_candidates` 等回搜循环路径）。

---

### 阶段四：重构人类友好型 Markdown 报告与一体化静态交互门户（`report.py` & `portal.py`）

#### 4.1 升级 Markdown 主报告（`dci_bench/analysis/report.py`）
重构 `merge()` 生成的 `report.md`，使其成为一份**可直接发给模型研发、评测维护与项目负责人的专业技术报告**（机器完整明细仍完整保存在同目录 `*.json` / `*.csv` 中）：

1. **顶部元信息与阅读导航**：
   - 快照 ID、覆盖范围（16 模型 / 20 任务 / 32,000 执行）、统计口径总声明（任务等权宏平均、2,000 次冻结 `query_groups` 聚簇 bootstrap、已应用原生勘误清单），以及直达交互式门户 `[打开交互式分析门户](index.html)` 的显著链接。
2. **一页式执行摘要（Executive Summary）**：
   - 自动提炼 5–7 条跨模块核心结论（含关键数字与 95% 区间），并按读者角色给出导读路径（**模型/Agent 研发**看窗口截断、意图与失败归因、Pareto 效率；**评测与数据维护**看模块 H 的 141 题与全员零命中诊断；**项目总览**看分组榜单与热力图）。
3. **分组排序主榜单**：
   - 按 `LLM Agent`、`Reranker`、`Embedding`、`Lexical (BM25)` 四类分组，组内按 `F1@10` 降序排列，加粗每列最优值；
   - 列齐全：`模型 | 有效/执行 | F1@10 | F1@Avg-K | Oracle-K F1 (R-Prec) | Precision | Recall | nDCG@10 | 平均 K (任务等权) | 平均调用 | 平均耗时`。
4. **分层去重的已复核发现（彻底消灭原始 JSON 堆砌）**：
   - 按 `scope_level` 分层展示：主节仅呈现 `cohort_final`（20 任务全量结论，按模块 A–H 有序归组）；历史单轮中间卡片（如仅 1 题、3 任务、6 任务的阶段性卡片）自动归入折叠区 `<details><summary>历史分轮阶段性发现（已被全量结论覆盖）</summary>`。
   - **禁止**在 `report.md` 正文里 `json.dumps` 输出原始大字典或 `sample_id` 哈希数组！每张卡片渲染为干净紧凑的 Markdown 结构：结论陈述 + 关键指标小表/要点 + 局限与反例 + **相对路径**证据链接（可折叠查看完整 JSON Pointer 与 SHA-256，原始完整卡片仍保留在 `findings.jsonl`）。
5. **内嵌全套 SVG 图表与核心数据摘要**：
   - 在各模块章节直接用 `![标题](chart.svg)` 嵌入对应 SVG 图表，并附精炼的 5–10 行核心摘要表（不再只列冷冰冰的 `xxx.csv: 94374 行`），同时提供折叠的数据字典（Data Dictionary）说明主要 CSV 文件的列含义与连接键。
6. **信度与统计边界专节（全中文）**：
   - 呈现模块 C 的原始一致率、Cohen's κ、Krippendorff's α、分工具一致率（`read` vs `bash`）、策略信度分级表（明确标出三级低信度标签不参与主结论）与抽样代表性偏差表。

#### 4.2 框架原生生成一体化交互式静态 Web 门户（新增 `dci_bench/analysis/portal.py`）
由 `merge()` 原生调用 `build_portal(output, ...)`，在 `reports/<report-id>/index.html`（及按需拆分的同目录轻量 JSON/JS 数据块，确保 `file://` 协议零 CORS 报错，可用 `<script src="data/xxx.js">` 挂载全局数据避免单 HTML 膨胀且完美兼容 `file://` 打开）生成一体化交互门户：

- **视觉与排版严格对标 `docs/latest/index.html`**：
  - 复用 `docs/latest/index.html` 的 CSS Design Tokens（`--bg: #f6f4ee`、`--surface: #fffefb`、`--ink: #1c2a26`、`--accent: #1f6f5c`、`--amber: #b0631a`、`--blue: #3d5aa8`、`--danger: #a4472d`、`--serif`/`--sans`/`--mono` 字体栈、顶部阅读进度条、毛玻璃粘性导航栏、克制卡片阴影与圆角）。
- **五大统一标签页 / 模块视图（顶部粘性导航一键切换，URL hash 可直达）**：
  1. **总览与核心图表（Overview）**：KPI 概览卡片、执行摘要、内嵌可交互/可缩放的全套 SVG 图表（PR+Iso-F1、公平对照图、20 任务热力图、Lite→Full 森林图、Pareto 效率图），支持切换 Lite / Full / 全部 / EN / ZH。
  2. **16 模型全维度排行榜（Leaderboard）**：整合原顶层 `explore.html` 的全部切片与排序功能，新增模型类别筛选（Agent / Reranker / Embedding / Lexical）、公平参照指标切换（`F1@10` / `F1@Avg-K` / `Oracle-K F1` / `nDCG@10`）、效率与 Cache 视图、以及 `gold_k` 分层对比。
  3. **窗口截断与规模变化（Window & Scale）**：整合原 `window.html` 的前 1/3/5/10 篇截断模拟（支持按模型、档位、任务和 `gold_k` 桶切换），并新增 **200 → 1,000 篇分差归因拆解视图**（命中变化 / 长度变化 / 有效性变化三段条形图）。
  4. **轨迹与意图浏览器（Trajectory Explorer）**：升级原 `rounds/04/explore.html`（消除重名，采用独立 `data/trajectories.js` 按需/分片加载减小首屏解析负担），支持按任务/题目/档位/模型筛选与按 F1 排序，可视化步骤色块条，点击步骤显示命令、输出、意图标签、**是否经过复核/裁定/勘误标记**，并高亮标注 Gold 文档首次出现步、Read 凭据步、Bash 正文暴露步与确定性行为标签；侧边展示模块 C 信度面板（κ / α / 策略信度分级）。
  5. **基准与标注复查台（Benchmark & Qrels Review）**：升级原 `review.html`，覆盖全部 141 道“多数模型首选未计分文档”题目 + 全员零命中题目；**核心增强：每道题直接并排展示“问题全文”、“模型最高票首选未计分文档正文摘要”与“题库计分 Gold 文档正文摘要”**，标出近重复重合度、线索分类标签（`疑似重复文档` / `疑似残缺问句` / `疑似漏标`），支持关键词搜索、按任务/线索类型筛选及一键导出待人工复审 CSV。

---

### 阶段五：在 `test16-20261212` 上端到端落地与全量验收

1. **导入原生勘误**：
   - 读取 `results/analysis/test16-20261212/rounds/01-english/corrected/correction.json`，将其转换为符合新契约的勘误 JSON 并运行 `python -m dci_bench.analysis import-amendment --analysis-dir results/analysis/test16-20261212 --file ...` 正式封存至 `test16-20261212/amendments/`。
2. **补全整理 Finding 卡片元数据（不覆盖旧卡片内容，仅新增或发布整理后的汇总卡片）**：
   - 核查 `test16-20261212/findings/` 下的现有卡片：保留历史卡片 SHA-256 不变，在 `report.py` 的渲染层或通过新增的 `cohort_final` 卡片元数据规则清晰区分“20 任务全量最终发现”与“历史分轮阶段性发现”，并新增覆盖本轮新增科学维度（公平基线对照、模块 C κ/α 信度与确定性行为、Pareto 效率、模块 H 141 题诊断）的标准 finding 卡片（全部使用相对路径证据）。
3. **使用升级后的标准 CLI 重跑分析并发布新版本报告**：
   - 运行：
     ```bash
     python -m dci_bench.analysis run --analysis-dir results/analysis/test16-20261212 --workers 4
     python -m dci_bench.analysis merge --analysis-dir results/analysis/test16-20261212 --previous results/analysis/pilot-20261211
     python -m dci_bench.analysis validate --analysis-dir results/analysis/test16-20261212
     ```
   - 在 `results/analysis/test16-20261212/reports/` 下创建/更新相对软链 `latest -> <new-report-id>`（保留全部旧 `<old-report-id>` 目录完好不动）。
4. **重写并同步顶层与批次入口文档**：
   - 更新 `/mnt/afs2/202611/embedding_models/dci-bench/analysis/README.md` 与 `/mnt/afs2/202611/embedding_models/dci-bench/analysis/test16-20261212/README.md`：
     - 彻底移除 `test16-20261212/README.md` 中“还在进行的是 C / 78 of 1,800”的过期内容和旧报告链接；
     - 统一指向 `reports/latest/index.html`（交互门户）与 `reports/latest/report.md`（完整中文报告）；
     - 核对 README 与 `reports/latest/report.md` 主表中的**每一个数字完全一致**（包括 `valid_mean_k` 任务等权口径）。
     - 保留指向历史 `rounds/01~04/` 与旧 `reports/` 的折叠归档说明，便于追溯。

---

## 3. 验收标准与自动化检查清单

完成所有工作后，必须逐项执行并通过以下检查，并将完整结果写入最终汇报：

1. **历史不可变性与完整性校验**：
   - `sha256sum --check` 校验原 `rounds/04-encyclopedia-finance-science-software/checks/retained.sha256` 全部通过（确保未误伤历史产物）；
   - `python -m dci_bench.analysis validate --analysis-dir results/analysis/test16-20261212` 返回通过且无哈希漂移；
   - `behavior.py` 的 `implementation_hash("behavior.py")` 与 `test16-20261212/work-plan.json` 中的 `parser_version` 逐字一致；
   - 全部 1,800 条标注、715 条复核、674 条裁定与 1 条原生勘误均被 `status` 正确识别，总核对步数为 **27,195 / 44,738（60.8%）**（不再需要 `corrected_batch.py` monkey-patch）。
2. **单元测试与回归测试**：
   - 为所有新增/修复能力补齐 pytest 用例（`tests/analysis/`）：`gold_mean_bytes_band` 质量指标计算、原生 `import-amendment` 与 `reuse_annotations` 传递、`CATALOG` 扩展模块 `H` 对旧 `work-plan.json` 的兼容性、`Cohen's κ / Krippendorff's α` 数值精度、确定性行为代理指标、`capped_prefix_metrics`、`baseline_fair_comparison`、合规 Top-10 RRF 融合、纯 SVG 渲染合法性、门户构建与相对路径链接有效性；
   - 运行 `pytest tests/analysis -q` 100% 通过。
3. **产物科学性与一致性校验**：
   - 核验 `test16-20261212/README.md`、`reports/latest/report.md`、`reports/latest/overview.json` 与交互门户主榜中的 16 模型全部核心指标（`F1@10`、`F1@Avg-K`、`Oracle-K F1`、`nDCG@10`、`Recall@10`、`valid_mean_k`）逐项完全一致；
   - 核验 `reports/latest/` 包含全部 8 张非空合法 SVG 图表且均被 `report.md` 正确引用；
   - 核验 `reports/latest/report.md` 不存在原始 JSON 字典堆砌、不存在硬编码 `/mnt/afs/` 或 `/mnt/afs2/` 绝对路径、不存在英文未翻译 `limitations`；
   - 核验所有相对路径 Markdown 链接与 SVG/CSV 引用在磁盘上 100% 可解析。
4. **交互式静态门户端到端功能验证**：
   - 编写并运行 Node.js / 无头浏览器校验脚本（如 `tests/analysis/check_portal.cjs`）：
     - 验证 `reports/latest/index.html` 在无网络、静态加载下零控制台错误（zero console/page errors）；
     - 验证五大视图切换、排行榜分组筛选与列排序、窗口截断切换、轨迹浏览器步骤点击与勘误高亮、141 题复查台正文并排预览与搜索筛选均正常工作；
     - 验证首屏 HTML 与分片数据文件体积合理、桌面端（1280px）与窄屏端（768px）无布局溢出。

---

## 4. 最终交付物清单

完成后请汇报以下改动与产物路径：
1. 更新后的中文设计文档：`docs/analysis/{README,catalog,protocol,intents,agent-task}.md`。
2. 升级后的框架源码与测试：`dci_bench/analysis/{workflow,statistics,report,enrichment,charts,portal,__main__}.py` 及 `tests/analysis/`。
3. 新封存的原生勘误、新版完整报告与一体化交互门户：`results/analysis/test16-20261212/amendments/`、`results/analysis/test16-20261212/reports/latest/{report.md,index.html,*.svg,*.csv,*.json}`。
4. 刷新后的顶层与批次入口文档：`results/analysis/README.md` 与 `results/analysis/test16-20261212/README.md`。
5. 完整的回归测试与验收校验输出摘要。
