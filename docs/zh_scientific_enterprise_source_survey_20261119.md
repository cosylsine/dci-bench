# 中文科研与中文企业知识：替换数据源调研

日期：2026-11-19  
适用任务：`scientific_zh`、`enterprise_zh`  
依据：[替换数据要求](zh_scientific_enterprise_data_requirements_20261119.md)  
阶段：**数据源发现**。尚未进入数据合格判定、构池、CPU 预检或模型验证。本文没有修改配置、采样、评分或已有冻结数据。

## 一、结论

- 两批都**没有**可直接定为「可进入接入验证」的公开数据源。真实中文来源、原生中文问题、可审计的人工 `query → doc → relevance` 标签，这三项同时满足的公开数据集本轮没有找到。
- 科研批的最佳候选是 **NeuCLIRTech**，状态为有条件候选。阻塞点有两个：一是中文查询由 topic 作者从英文原版自译；二是正例映射规则需要裁定。
- 企业批的最佳候选是 **2024 CCF AIOps 中兴产品文档问答**，状态为有条件候选。阻塞点：公开数据没有答案和证据页，需要人工补标 qrels；许可需要核实。备选是 DomainRAG。
- 两批分别验收，不能互相弥补数量。

## 二、核实口径

| 标记 | 含义 |
|---|---|
| 本地复核 | 下载小文件后本地统计，或直接读取官方仓库文件确认 |
| 官方来源 | 来自论文、官方仓库、数据卡或赛事页面，未下载原始数据复核 |
| 未核实 | 只有检索摘要、第三方镜像或页面无法访问；不得作为验收依据 |

本地复核用到的文件放在临时目录 `/tmp/research_nct/`，包括 NeuCLIRTech 的 `qrels.gains.txt`、`zho.tsv`、`eng.tsv`，都小于 1 MB。这些文件没有进入正式数据目录，也没有记录哈希。正式接入时需要按要求第五节重新下载，并记录 revision 和哈希。

## 三、中文科研（`scientific_zh`）

### 3.1 排序总表

| 排名 | 数据源 | 建议状态 | 主要理由 |
|---|---|---|---|
| 1 | NeuCLIRTech | 有条件候选 | 人工分级深池 qrels，查询表达真实科研需求，文档为原生中文；查询属于作者自译，正例映射待定 |
| 2 | CMIRB：CSLCite / CSLRel | 不适合本轮替换 | 属于 CSL 标题配对的变体；仅限医疗领域；标签来自引用关系或平台推荐 |
| 3 | ScholarSearch（v1 名为 AcademicBrowse） | 不适合本轮替换，可借鉴题目写法 | 原生中文题目，但没有语料，也没有 qrels |
| 4 | AIR-Bench 中文部分 | 不适合本轮替换 | 没有中文学术子集，标签由 LLM 生成 |
| 5 | ChiMDQA 学术子集 | 不适合本轮替换 | 问答由 LLM 生成，没有 qrels，文档少 |
| 6 | Chinese_Paper_QA（知网） | 不适合本轮替换 | 只有问答对，再分发受限 |
| 7 | 英文科研检索集 | 仅补充使用 | 查询和文档都是英文 |
| 8 | 中文通用检索集、CSL 本体 | 不适合本轮替换 | 领域不符，或本身就是要替换的配对任务 |

### 3.2 NeuCLIRTech：有条件候选

- **入口**：[HF neuclir/tech](https://huggingface.co/datasets/neuclir/tech)；[论文 arXiv 2602.05334](https://arxiv.org/abs/2602.05334)（2026-02）。
- **发布者**：JHU HLTCOE、Glasgow、Waterloo、USC ISI、AI2 等。来源是 TREC NeuCLIR 2023 和 2024 技术文档任务的合集。
- **语料**（官方来源）：
  - 共 396,209 篇中文期刊摘要，取自 CSL，原始来源为国家科技资源共享服务工程技术研究中心。
  - 覆盖 1,980 种期刊、67 个学科，发表于 2010–2020 年。
  - 字段有题名、摘要、关键词、类别、学科，另附机器翻译的英文版。
  - 没有作者和 DOI 字段，按要求 2.3.2 需要显式标记这一缺失。
- **查询**：
  - 110 题，`zho.tsv` 和 `eng.tsv` 各 110 行（本地复核）。
  - 编写者是 22 名 JHU 和 UMD 研究生（12 名博士）加 1 名博士后，按本人研究领域编写。原始 topic 146 个，筛选后剩 110 个（官方来源）。
  - 采用 TREC 式 title / description / narrative 结构。
- **标注**：
  - topic 作者本人在参评系统的结果池上判断：2023 年取每个 run 的 top20，2024 年取 top35。判断共 35,962 条（本地复核）。
  - 分级为 0 / 1（有些价值）/ 3（很有价值），标准是「写相关工作时是否会阅读或引用」。
  - 官方已剔除三类 topic：正例少于 3 个、池中相关比例超过 20%、有技术故障。
- **每题正例分布**（本地复核）：

| 正例映射 | 每题正例范围 | 落在 1–10 的题数 | 备注 |
|---|---|---:|---|
| `score > 0` | 3–66，中位数 15.5 | 38 | 低于 60 题下限 |
| `score = 3` | 中位数 5 | 78 | 8 题为 0 个正例，24 题超过 10 个 |

- **许可**（官方来源）：文档为 Apache-2.0（沿用 CSL）；查询和 qrels 为 CC-BY。
- **符合点**：
  - 查询表达真实科研需求，narrative 写明了相关与不相关的边界。
  - 有大量已判负例，包括同主题困难候选，符合要求 4.7–4.8。
  - 多学科，语料远超 5,000。
  - 官方附有基线 run，可用于构造候选池。
- **缺口与待决事项**：
  1. **查询语言来源**：英文 topic 是原始版本，中文是作者本人翻译，官方注明没有经过外部质量控制。按要求 2.4.2，严格说属于翻译查询设置。如果负责人不接受，降为「仅补充使用」。
  2. **正例映射**：只有采用 `score = 3` 才能接近 60 题，这条规则必须在抽样前固定并写明理由。不能按样本或模型结果调整阈值（要求 1.5、4.3）。0 正例和超限的题整体排除。
  3. **与现有 CSL 任务共享语料**：需要报告文档重叠，并做泄漏隔离（要求 5.3）。任务形式是需求驱动检索，不属于标题→摘要配对，因此不算 CSL 的直接变体。
  4. 只有摘要级证据；需要人工确认摘要足以判断相关性（要求 2.2.3）。
  5. 部分 topic 过宽，例如「人类生殖系统」「恒星的金属丰度」，需要人工筛题。
  6. 学科分布没有逐题统计。

### 3.3 其他候选

| 数据源 | 入口 | 关键事实（官方来源） | 不选原因 |
|---|---|---|---|
| CMIRB：CSLCite / CSLRel | [arXiv 2410.20050](https://arxiv.org/abs/2410.20050)；[HF CMIRB](https://huggingface.co/CMIRB) | 人大、智源发布；CSLCite 有 573 个查询、36,703 篇文档，CSLRel 有 439 个查询、36,758 篇文档 | 以标题作查询；正例来自万方医学的参考文献或「相似文献推荐」；只有医疗，与已占用的医疗任务重叠；不是人工相关性判断。每题正例数未核实 |
| ScholarSearch | [HF PKU-DS-LAB/ScholarSearch](https://huggingface.co/datasets/PKU-DS-LAB/ScholarSearch)；[arXiv 2506.13784](https://arxiv.org/abs/2506.13784) | 北大发布，223 道原生中文题，覆盖 12 个以上学科，Apache-2.0 | 只有答案和出处说明，没有语料和 qrels；属于浏览找唯一答案的题型，证据多半不是中文论文 |
| AIR-Bench 中文 | [GitHub](https://github.com/AIR-Bench/AIR-Bench) | 中文只有 wiki、web、news、healthcare、finance 五个领域 | 没有学术子集；查询和标签都由 GPT-4 生成 |
| ChiMDQA | [arXiv 2511.03656](https://arxiv.org/abs/2511.03656) | 共 6,068 对问答，学术子集 922 对，文档为长篇论文 | 问答由 LLM 生成后人工审核；没有 qrels；父文档数推测远低于 1,000（未核实） |
| Chinese_Paper_QA | [HF](https://huggingface.co/datasets/yuyijiong/Chinese_Paper_QA) | 基于知网，CC-BY-NC-4.0（未核实，需申请访问） | 只有问答对；有不得转传的限制；标注方式未核实 |
| 英文科研集：LitSearch、DORIS-MAE、SPARBench、SciRerankBench 等 | [LitSearch](https://arxiv.org/abs/2407.18940)、[DORIS-MAE](https://arxiv.org/abs/2310.04678)、[SPARBench](https://huggingface.co/datasets/XiaofengAlg/SPARBench)、[SciRerankBench](https://arxiv.org/abs/2508.08742) | 英文科研检索集 | 只能翻译后使用，属于「仅补充使用」；多条件查询的构造方式可以借鉴 |
| T2Ranking、DuReader-Retrieval、CSL 本体、C-MTEB 的 CLS 聚类任务 | [T2Ranking](https://arxiv.org/abs/2304.03679)、[CSL](https://github.com/ydli-ai/CSL) | 人工标注的网页检索集；CSL 本身没有检索 qrels | 领域不是科研文献，或者本身就是要替换的配对任务 |

**检索过但没有找到合格资源的方向**：
- NLPCC、CCKS：相关评测都是 KBQA 或信息抽取，没有学术文献检索。
- 知网、万方：没有公开的检索基准。
- 中文学位论文检索 QA、OpenScholar 中文版、BRIGHT 中文版：没有找到。
- SciNet、AutoResearchBench、ScholarQuest：都是英文。

## 四、中文企业知识（`enterprise_zh`）

### 4.1 排序总表

| 排名 | 数据源 | 建议状态 | 主要理由 |
|---|---|---|---|
| 1 | 2024 CCF AIOps：中兴产品文档问答 | 有条件候选（首选） | 真实业务问题加原生中文产品文档，语料约 4.2 万页；没有公开证据页 |
| 2 | DomainRAG（人大招生网站） | 有条件候选 | 有现成的问题到段落标签和年份干扰项；对象是高校而非企业，问题多由 LLM 生成，切片有重叠 |
| 3 | AFAC2024 保险条款问答 | 有条件候选（偏弱） | 多家保险公司的产品条款；正例只到产品级，存在捷径 |
| 4 | CCF BDCI 2024 运营商知识库检索 | 有条件候选（取决于能否拿到 gold） | 官方称有人工句级证据，但 gold 不公开；内容偏年报 |
| 5 | 政务公开信息数据集 | 仅补充使用 | 政府组织；部分问答由 LLM 生成 |
| 6 | CovidRetrieval（C-MTEB） | 不适合本轮替换 | 偏政策法规，污染风险高 |
| 7 | 2023 天池汽车手册问答 | 不适合本轮替换 | 只有一本手册，gold 不是官方发布 |
| 8 | 博金杯 2023 招股书问答 | 不适合本轮替换 | 金融方向，没有证据页 |

### 4.2 2024 CCF AIOps 中兴产品文档问答：有条件候选（首选）

- **入口**：
  - [GitHub CSTCloudOps/2024CCFAiopsDatasets](https://github.com/CSTCloudOps/2024CCFAiopsDatasets)
  - [Zenodo 14286275](https://zenodo.org/records/14286275)（2024-12-06）
  - [ModelScope](https://www.modelscope.cn/datasets/issaccv/aiops2024-challenge-dataset)
  - [鲸智镜像](https://aihub.caict.ac.cn/datasets/ModelScope/aiops2024-challenge-dataset)
- **发布者**：CCF 国际 AIOps 挑战赛（中科院网络中心 CSTCloudOps 维护），文档由中兴提供。
- **语料**（本地复核，读取官方 README）：
  - 4 个 ZEDX 文档，共 645 MB；解析后 42,139 个 txt 页面，共 175 MB。
  - `nodetree.xml` 记录了每个页面的路径和标题，可以恢复父文档和章节层级。
  - 覆盖 4 个产品模块：Director、UMAC、RCP、EMS。内容为部署、配置、扩容、排障和概念说明。
- **查询**：`question.jsonl` 共 103 条，字段为 `id`、`query`、`document`（模块名）。据官方说法，问题来自中兴的售前、实施和客服，属于原生中文真实业务问题。
- **标注**：
  - 赛事方称有 100 道专家标注的问答，并按中兴专家编写的标准答案评分（官方来源）。
  - 公开文件里没有答案，也没有证据页。
- **许可**：Zenodo 标 CC-BY-4.0，ModelScope 标 Apache-2.0，两者不一致。中兴文档原文的权利没有单独声明，按要求 3.3.7 需要单独核实。
- **符合点**：
  - 属于组织特定的产品文档和操作规程，与 CFQA 的年报方向不重叠。
  - 原生中文问题和材料。
  - 语料远超 5,000 个单元；有页面结构和版本信息。
- **缺口与待办**：
  1. 需要人工为每题标注 1–10 个证据页：以 txt 页面为单元，双人标注加争议裁决。BM25 或稠密检索只用于产出候选，不能直接当 gold。
  2. 103 题过滤后可能接近 60 题的下限，需要实测。
  3. 只覆盖单一企业，需要标明案例范围（要求 3.1.8）。
  4. 依赖图片或表格的页面需要筛除或单列。
  5. 可以向主办方或中兴申请专家答案，并确认文档能否再分发。

### 4.3 DomainRAG：有条件候选

- **入口**：
  - [GitHub ShootingWong/DomainRAG](https://github.com/ShootingWong/DomainRAG)
  - [arXiv 2406.05654](https://arxiv.org/abs/2406.05654)
  - [FlashRAG 镜像](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/tree/main/domainrag)
  - 语料在 README 给出的 Google Drive 链接中，本轮未下载。
- **发布者**：人大高瓴与百川，2024 年。
- **规模**：
  - 1,686 个网页，按 256 窗口、128 重叠的滑窗切出 14,406 个 passage（官方来源）。
  - 本地复核的题数：`basic_qa` 90 行，每题正好 1 个正例；`time_sensitive` 64 行；`multidoc_qa` 19 行，与论文所称的 48 不一致。
- **标注**：问题先由 ChatGPT / GPT-4 生成，再人工修正；时间敏感子集由人工设计问题、人工定位 passage。
- **许可**：论文称爬取时获得了官方许可；仓库没有 license 文件。
- **符合点**：可以直接恢复问题到段落的相关性；带日期，有同组织不同年份的干扰项。
- **缺口**：
  - 对象是高校招生，不是企业，需要明确标注适用范围。
  - 重叠切片违反要求 1.4，需要改为页面级或不重叠段落，并把正例重新映射、人工核验。
  - 正例几乎都只有 1 个。
  - 问题以 LLM 生成为主。
  - 语料低于 5,000 的建议值。
  - 已被 FlashRAG 广泛使用，有污染风险。

### 4.4 其他候选

| 数据源 | 入口 | 关键事实 | 状态与原因 |
|---|---|---|---|
| AFAC2024 保险条款问答 | [天池 532194](https://tianchi.aliyun.com/competition/entrance/532194/introduction)；[Kaggle 镜像](https://www.kaggle.com/datasets/marquis03/afac2024-insurance-clause-based-q-and-a)；[阿里云评测集页](https://help.aliyun.com/zh/open-search/llm-intelligent-q-a-version/evaluation-dataset-management/) | 阿里云子集本地复核：154 个产品、5,242 个条款段，dev 样例 50 条。Kaggle 卡片称 train 5k、dev 1k、test 1k（未核实） | 有条件（偏弱）。正例只到产品级，问题常直接带产品名；问答构造方式未核实；部分题偏通用医学释义；镜像的许可不能替代原文权利 |
| CCF BDCI 2024 运营商知识库检索 | [DataFountain 1045](https://www.datafountain.cn/competitions/1045)；[第三方课程项目](https://github.com/Jiadong001/DS2024-Course-Project) | 镜像中 A 榜有 100 题、120 个 PDF；官方称人工标注了句级答案文本块 | 有条件。gold 不公开，需要注册获取；抽样题多指向联通的定期报告，与 CFQA 同质，并含财务问题 |
| 政务公开信息数据集 | [ScienceDB 10.57760/sciencedb.24847](https://doi.org/10.57760/sciencedb.24847) | 据检索摘要：1,900 份文件、10,503 条问答（未核实） | 仅补充使用。政府组织而非企业；部分问答由 ChatGPT 生成；映射和许可未核实 |
| CovidRetrieval | [HF C-MTEB/CovidRetrieval](https://huggingface.co/datasets/C-MTEB/CovidRetrieval) | 疫情政务问答，约 949 个查询、约 10 万 passage（推算） | 不适合。偏政策法规，污染风险高 |
| 2023 天池汽车手册问答 | [第三方仓库](https://github.com/dawoshi/Tianchi-LLM-QA) | 一本手册，103 道测试题 | 不适合。语料不够；gold 出处不明，没有页码证据 |
| 博金杯 2023 招股书问答 | [ModelScope](https://www.modelscope.cn/datasets/BJQW14B/bs_challenge_financial_14b_dataset)；[FinQwen](https://github.com/Tongyi-EconML/FinQwen) | 招股书 RAG 加 NL2SQL | 不适合。金融方向，没有证据页 |
| RAGEval / DragonBall | [GitHub](https://github.com/OpenBMB/RAGEval) | 文档由 GPT-4o 合成 | 仅补充使用（合成企业数据） |
| OmniEval | [GitHub](https://github.com/RUC-NLPIR/OmniEval/) | 通用金融知识，问题由 GPT-4 生成 | 不适合 |
| CRUD-RAG | [GitHub](https://github.com/IAAR-Shanghai/CRUD_RAG) | 新闻语料；部分问题的源文档不在语料中 | 不适合 |
| ChineseEcomQA、Multi-CPR、EcomRetrieval、THU-StarLab/CustomerService、IMDR | 见第六节来源 | 电商概念题、商品搜索、客服问答、工业图像 PDF | 不适合。不是组织知识，或没有检索标注 |

## 五、待决事项与下一步

需要负责人裁定：

1. NeuCLIRTech 中作者自译的中文查询，能否进入原生中文正式主集。
2. NeuCLIRTech 的正例映射是否采用 `score = 3`。需要在抽样前写定，并说明理由。
3. 是否接受 AIOps-中兴的人工补标方案，包括人力和复核流程。

建议的下一步：

| 批次 | 动作 | 进入下一阶段的条件 |
|---|---|---|
| 科研 | 正式下载 NeuCLIRTech 并记录 revision 和哈希；人工筛掉过宽的 topic；统计学科分布和与现有 CSL 任务的文档重叠；用官方基线 run 加已判负例试构 Lite200 / Full1000 | 第 1、2 项裁定完成，过滤后合格题 ≥ 60 |
| 科研（备选） | 如果第 1 项被否决：参照 NeuCLIRTech 的流程自建，由研究生编写原生中文需求，在中文摘要上做池化人工判定 | — |
| 企业 | 向主办方或中兴申请专家答案并确认许可；以页面为单元双人标注证据页，并记录争议 | 每题 1–10 个人工证据页，合格题 ≥ 60，许可明确 |
| 企业（备选） | 把 DomainRAG 改为不重叠的页级单元，重新映射正例并人工核验，标明适用范围为「高校招生制度」 | 与 AIOps 分开统计，不得混算数量 |
| 企业（兜底） | 以云厂商的官方中文帮助中心为语料，由熟悉业务的人员编写问题并标注证据 | 成本最高，但来源和许可最清晰 |

## 六、来源

科研：
[NeuCLIRTech 论文](https://arxiv.org/abs/2602.05334) ·
[neuclir/tech](https://huggingface.co/datasets/neuclir/tech) ·
[CSL 论文](https://arxiv.org/abs/2209.05034) ·
[CMIRB 论文](https://arxiv.org/abs/2410.20050) ·
[CMIRB HF](https://huggingface.co/CMIRB) ·
[ScholarSearch 论文](https://arxiv.org/abs/2506.13784) ·
[ScholarSearch HF](https://huggingface.co/datasets/PKU-DS-LAB/ScholarSearch) ·
[AIR-Bench](https://github.com/AIR-Bench/AIR-Bench) ·
[ChiMDQA](https://arxiv.org/abs/2511.03656) ·
[Chinese_Paper_QA](https://huggingface.co/datasets/yuyijiong/Chinese_Paper_QA) ·
[SPAR](https://arxiv.org/abs/2507.15245) ·
[SciRerankBench](https://arxiv.org/abs/2508.08742) ·
[LitSearch](https://arxiv.org/abs/2407.18940) ·
[DORIS-MAE](https://arxiv.org/abs/2310.04678) ·
[T2Ranking](https://arxiv.org/abs/2304.03679) ·
[ScholarQuest](https://arxiv.org/abs/2606.20235) ·
[AutoResearchBench](https://arxiv.org/abs/2604.25256) ·
[wfdata-open-skills](https://github.com/wanfangdata/wfdata-open-skills)

企业：
[AIOps Zenodo](https://zenodo.org/records/14286275) ·
[AIOps GitHub](https://github.com/CSTCloudOps/2024CCFAiopsDatasets) ·
[AIOps 鲸智镜像](https://aihub.caict.ac.cn/datasets/ModelScope/aiops2024-challenge-dataset) ·
[CFCA 新闻](https://www.cfca.com.cn/20241115/200000658.html) ·
[EasyRAG](https://arxiv.org/html/2410.10315v2) ·
[DomainRAG](https://github.com/ShootingWong/DomainRAG) ·
[FlashRAG domainrag](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/tree/main/domainrag) ·
[阿里云 OpenSearch 评测集](https://help.aliyun.com/zh/open-search/llm-intelligent-q-a-version/evaluation-dataset-management/) ·
[AFAC2024 Kaggle](https://www.kaggle.com/datasets/marquis03/afac2024-insurance-clause-based-q-and-a) ·
[AFAC2024 专题](https://tianchi.aliyun.com/specials/promotion/afac2024) ·
[DataFountain 1045](https://www.datafountain.cn/competitions/1045/datasets) ·
[DS2024-Course-Project](https://github.com/Jiadong001/DS2024-Course-Project) ·
[政务公开信息数据集](https://doi.org/10.57760/sciencedb.24847) ·
[CovidRetrieval](https://huggingface.co/datasets/C-MTEB/CovidRetrieval) ·
[Tianchi-LLM-QA](https://github.com/dawoshi/Tianchi-LLM-QA) ·
[FinQwen](https://github.com/Tongyi-EconML/FinQwen) ·
[RAGEval](https://github.com/OpenBMB/RAGEval) ·
[OmniEval](https://github.com/RUC-NLPIR/OmniEval/) ·
[CRUD_RAG](https://github.com/IAAR-Shanghai/CRUD_RAG) ·
[ChineseEcomQA](https://huggingface.co/datasets/OpenStellarTeam/Chinese-EcomQA) ·
[Multi-CPR](https://arxiv.org/abs/2203.03367) ·
[THU-StarLab/CustomerService](https://huggingface.co/datasets/THU-StarLab/CustomerService) ·
[IMDR](https://github.com/HIT-ICES/IMDR)
