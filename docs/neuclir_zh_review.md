# 中文科研 query：召回、预审、人工确认

把链路想成找书：BM25按关键词找100篇，KaLM按意思找100篇，合并去重，补上生成query时的种子文献。DeepSeek给每篇写一张“是否符合条件”的建议卡，最后由人确认。

## 先跑通小样本

在仓库根目录运行：

```bash
bash scripts/neuclir_zh_review.sh smoke
```

这条命令使用1条query、128篇真实摘要，每路召回top100，最多预审3对query/文献。默认用CPU，避免依赖当前机器的CUDA环境。正常完成后重复运行会复用召回和这3份响应，新增API请求为0。

结果目录：

```text
/mnt/afs2/202611/embedding_models/dci-bench/working/neuclirtech_zh/review_smoke_20261120_v1
```

打开其中的`review.csv`看预审建议，`review_status.json`看请求返回的token用量。小样本只证明链路可运行，不能用于判断全库有没有遗漏正例。

## 完整数据的用法

下面是之后处理dev的命令；本次只执行上面的小样本。

**1. 召回。** 第一次会编码约39.6万篇摘要，需要可用GPU和时间；编码有缓存，后续扩召回复用缓存。

```bash
REVIEW_RUN=/mnt/afs2/202611/embedding_models/dci-bench/working/neuclirtech_zh/review_dev_20261120_v1
bash scripts/neuclir_zh_review.sh retrieve --split dev --run-dir "$REVIEW_RUN"
```

默认BM25、KaLM各top100。保留每路top1000作为后续补查和构池的储备。处理test时改为`--split test`，并换一个结果目录；`--split all`处理全部清洗后的候选题。

**2. LLM预审。** 先看20个新请求，满意后可重复执行，已经拿到的响应会跳过。

```bash
bash scripts/neuclir_zh_review.sh judge --run-dir "$REVIEW_RUN" --limit 20
```

不传`--limit`时只新增最多3个请求。`--limit 0`才表示预审全部剩余候选。响应会先保存再解析；格式异常不会自动重试扣费。

**3. 人工确认。** 打开`$REVIEW_RUN/review.csv`，填写三列：

| 列 | 填什么 |
| --- | --- |
| `human_label` | `1`=相关，`0`=不相关，`?`=还不确定，留空=未看 |
| `human_note` | 可选，写判断依据或待查事项 |
| `reviewer` | 确认`1`或`0`时填写复核人 |

LLM建议在`llm_label`、`llm_reason`、`llm_evidence`三列。种子文献也需要人工确认。摘要不够判断时保留`?`，查全文后再决定。重新导出表格会保留已填写的人工列。

**4. 构造草案并补查。**

```bash
bash scripts/neuclir_zh_review.sh pools --run-dir "$REVIEW_RUN"
```

生成`human_qrels.json`和`draft_pools.json`。只把人工确认结果写入qrels；没有标注的文献仍然是未知。每题须有1–10个已确认正例，超过10个就整题排除。Lite200包含在Full1000中，两个池都保留全部已确认正例。

Full1000里可能有前200篇召回以外的文献，可继续预审这些新增文献，再人工确认、重跑`pools`：

```bash
bash scripts/neuclir_zh_review.sh judge --run-dir "$REVIEW_RUN" --pool --limit 20
```

这些文件始终标为草案。正式入集还需要完成候选池标注、遗漏正例抽查，以及最终的dev/test去重与数量验收。

## 觉得可能漏了正例时

扩大到每路top300，写到新目录，并复用原有预审响应：

```bash
REVIEW_EXPANDED=/mnt/afs2/202611/embedding_models/dci-bench/working/neuclirtech_zh/review_dev_top300_20261120_v1
bash scripts/neuclir_zh_review.sh retrieve --split dev --top-k 300 --run-dir "$REVIEW_EXPANDED"
bash scripts/neuclir_zh_review.sh judge --run-dir "$REVIEW_EXPANDED" --reuse-from "$REVIEW_RUN" --limit 20
```

新目录要重新填写/迁移人工确认结果；`--reuse-from`只复用相同请求的LLM响应。检查新增召回及LLM判为不相关的抽样文献，持续发现正例就继续补查或排除过宽的题。没有新发现只能降低遗漏风险，不能证明全库正例已经找全。

## 配置

配置集中在`configs/neuclir_zh_review.json`：

- KaLM：本地v2.5，`trust_remote_code=True`；query加`Instruct: Given a query, retrieve documents that answer the query\nQuery: `，文档不加指令。
- DeepSeek：`deepseek-v4-1-flash`，地址`https://api.sudocode.chat/v1`，请求关闭thinking。
- 密钥：只读取`configs/neuclir_zh_authoring.env.example`中的`LLM_API_KEY`，不修改原生成配置，也不写入结果。
- Python环境默认使用现有`lychee_reranker_5090_kalm451`；如需切换，设置`NEUCLIR_REVIEW_PYTHON=/path/to/python`。

实际返回模型名、token用量会记录在结果中。转发商价格未知，费用字段保留为空，不拿官方价格推算实际账单。

## 本次验证：2026-11-20

实际执行`smoke --limit 2`，在CPU上完成128篇文档和1条query的真实KaLM编码，向量维度896，无截断。两路各top100，合并121对候选。DeepSeek返回2份有效预审：种子文献相关，另一篇不相关；人工标签仍全部留空。

正常返回的用量为输入1,004、输出295，共1,299 tokens，reasoning tokens为0。另有1次中断、1次120秒超时，未收到usage，可能计费；总共发起4次小样本推理尝试。之后将单次超时设为300秒。

同一条`smoke --limit 2`命令复跑，新增API请求为0。`pools`正确输出“等待人工正例”，没有把LLM建议转成人工qrels。新链路9项离线检查、原生成与清洗16项检查通过。当前CUDA报Error 803，因此本次不包含GPU验证；未进行全语料编码或批量预审。

验证记录在结果目录的`smoke_receipt.json`，人工表为`review.csv`。这次测试不代表已完成最终的1 smoke + 10 dev + 50 test入集。
