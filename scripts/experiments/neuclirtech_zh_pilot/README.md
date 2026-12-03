# NeuCLIRTech 中文翻译 query / 全部正例试点

当前构池方案：KaLM-embedding-multilingual-mini-instruct-v2_5 全库召回。
原 BM25 构池已按用户要求停止，未发布正式试点套件；其不完整中间文件保留在
`source_inputs/full/`，KaLM 不读取这些排序或文档。

## 集群启动

选择一张确实空闲的 GPU，将下面的 `0` 改为其索引。在共享仓库执行：

```bash
cd /mnt/afs/250010100/zxp/dci-bench
PILOT_GPU=0 bash scripts/experiments/neuclirtech_zh_pilot/launch_kalm_pool.sh
```

建议在集群作业或 tmux 中执行。中断后重复同一命令；保持模型、batch size、最大长度、
分片大小和脚本不变，已完成的向量分片会复用。一次只允许运行一个构池实例。

脚本启动前运行 `nvidia-smi`、`ps aux`、`ss -tlnp`。指定卡有计算进程，或显存占用
达到 1 GiB，立即退出；不会终止其他进程。构池不启动 HTTP 服务，不占用 bridge 端口。

使用现有 Python：
`/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090_kalm451/bin/python`。
该环境为 torch 2.8.0+cu129、Transformers 4.51.0、sentence-transformers 5.3.0。
原 `lychee_reranker_5090` 的 Transformers 5.3 不再提供旧模型需要的 `rope_theta` 属性。
没有修改任何既有 Python 环境或模型代码。

## 固定参数和产物

- 数据：原始快照中 110 道人工翻译 `zho.tsv`；直接保留已拼接的 title + description，
  不附加 narrative。语料为 395,927 篇中文标题与摘要，并非论文全文。
- 抽样：原 DCI 全局等价组抽样器，seed=42，dev=10、test=50、smoke=1 且属于 dev。
- 编码：原仓库 `SentenceTransformerEncoder`，原模型 query prompt、空 document prompt、
  mean pooling、L2 normalization、最大 512 tokens、batch size=32、缓存分片=4096 文档。
  截断统计、模型权重/配置/代码身份及包版本均写入元数据。
- 检索：对全部语料编码；仅检索抽中的 60 道题。原仓库 `dense_search` 在 CPU 上执行
  分块精确点积，保留 top1000 和全部正例的真实分数。CPU 点积不再占用 GPU 检索显存。
- 构池：调用原仓库选择器注入每题全部 score>0 文档，保留 gain=1/3，按 seed=42
  移除相同数量的非正例，再派生 Lite200 ⊂ Full1000。不会截断正例。
- 冻结：20 个任务键，其中 scientific_zh ready、其余 19 个 blocked；translated provenance。
  自动完成选定任务审计、两种池的文档 SHA-256 校验和原始 graded qrels 一致性检查。
  全套 `ready_for_formal=false` 是单任务隔离试点的预期状态。

数据与套件根目录：
`/mnt/afs2/202611/embedding_models/dci-bench/eval_data/neuclirtech_zh_pilot_20261201/`

KaLM 独立中间目录：`kalm_embedding_cache/`、`source_inputs/kalm-full/`、
`source_inputs/kalm-lite/`。标签只在宿主 metadata 中，候选 corpus 只有 Markdown 正文。

日志：`results/neuclirtech_zh_pilot_20261201/kalm-build-*.log`。
完成回执：同目录 `suite_audit.json`、`content_verification.json`、`data_audit_kalm.json`。
本命令只构池与审计，不启动 Neural Baselines 或 LLM 评测。

## 已完成的本地验证

- shell 语法和无模型 plan 检查通过。
- 8 个既有 dense/shard 检索单元测试通过。
- KaLM 自定义架构的小型随机 CPU 前向检查通过，未加载真实权重。
- 使用 CPU 合成向量构建 110 query / 1005 document 的隔离验证套件；每题 16 个正例，
  核验正例、分级、严格嵌套池、内容哈希，以及完整续跑和最终发布中断后的续跑。
- 上述合成数据都在 `validation/` 与 `synthetic-check/` 下，不能作为真实模型结果。
- 尚未运行真实 KaLM 全库编码，也未完成实际 GPU 推理或 Frozen 沙箱验收。
