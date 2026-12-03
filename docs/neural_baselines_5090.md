# Embedding / reranker 基线

`scripts/run_neural_baselines.py` 当前默认使用 `benchmark_v2_20261203_20tasks_v1` 的全部 20 任务（EN10/ZH10），新结果默认写入 `results/neural-baselines/test20-20261203-v1`。不带 `--execute` 只检查配置和数据；增加 `--execute` 才加载模型。

```bash
/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090/bin/python \
  scripts/run_neural_baselines.py
```

下列带 `18` 名称的入口显式保留历史数据、18 任务列表和历史结果目录，便于复现。已有 18 任务结果不自动变为 20 任务结果。

## 历史 18 任务入口

入口默认运行当前发布的 EN10/ZH8：18 个任务、test split，每任务 50 条 query，
Lite200 / Full1000 两档。每个模型产生 1,800 条 top10 排名，两个模型共 3,600 条。
冻结 suite：`/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261130_enc_v1`。

```bash
cd /mnt/afs/250010100/zxp/dci-bench
bash scripts/launch_benchmark18_5090.sh neural-baselines --execute
```

同目录续跑：

```bash
bash scripts/launch_benchmark18_5090.sh neural-baselines --execute --resume
```

不加 `--execute` 只做配置、tokenizer 和冻结数据元数据预检，不加载权重、不做 GPU 推理。
默认结果根目录为 `results/neural-baselines/test18-20261201-v1`，可用 `--output` 指定新目录。
Qwen 和 KaLM 依次使用全部 4 张 GPU；每卡一个模型副本，任务 × 档位分配给不同 worker。
已有结果目录必须显式 `--resume`，模型、代码、数据和推理设置变化时拒绝混用。

也可以单独启动：

```bash
bash scripts/launch_benchmark18_5090.sh Qwen3-Embedding-8B --execute
bash scripts/launch_benchmark18_5090.sh KaLM-Reranker-V1-Large-R2 --execute
```

直接入口 `scripts/launch_benchmark18_baselines_5090.sh` 支持相同 Python 参数。
`--tasks argumentation_en --tiers lite --split smoke --output <新目录>` 可以缩小首次验证范围。
`CUDA_VISIBLE_DEVICES` 沿用调度器配置，未设置时为 `0,1,2,3`；可用 `--gpus` 显式指定。

## 模型与推理设置

| 项目 | Qwen3-Embedding-8B | KaLM-Reranker-V1-Large-R2 |
| --- | --- | --- |
| 本地路径 | `/mnt/afs/share/embedding_models/Qwen3-Embedding-8B` | `/mnt/afs2/202611/embedding_models/lychee_reranker/hf/KaLM-Reranker-V1-Large-R2` |
| dtype / attention | BF16 / PyTorch SDPA | BF16 / PyTorch SDPA |
| 默认文档长度上限 | 8192 tokens | 1024 tokens |
| query 长度 | query 与指令合计最多 8192 tokens | query 正文最多 512 tokens，再构造 decoder prompt |
| 文档编码 batch | 1 | 8 |
| query 评分 batch | 每条 query 一次 cosine 检索 | 每批 8 篇候选文档 |
| 输出分数 | 归一化向量的 cosine | yes/no 两类 softmax 的 P(yes) |
| 文档缓存 | 4096 维 float32 向量 | chunk4 压缩后的 BF16 encoder hidden states |

长度与 batch 可用 `--embedding-max-length`、`--embedding-batch-size`、
`--reranker-max-length`、`--query-max-length`、`--reranker-batch-size`、
`--score-batch-size`、`--chunk-size` 调整。默认长度沿用已保存的历史推理配置；
这两个模型并不会编码超出上述长度的文档尾部。每次索引记录原始 token 数与截断文档数，
每条结果也记录 query 截断情况。

两个模型都优先使用冻结 pool manifest 的 `task_instruction`，例如反驳论点、重复问题等。
任务指令为空时，使用模型默认检索指令。`--embedding-instruction` 和
`--reranker-instruction` 可显式覆盖；实际指令会保存到每条 query 的记录中。
输入文档是与 DCI/BM25 相同的完整 UTF-8 Markdown（包含标题），不读原始数据中的其他字段。
Qwen 文档无 prompt；query 使用 `Instruct: ...\nQuery:`，左 padding、末 token 池化、L2 归一化。
KaLM 文档加 `<Document>: `，query 使用权重目录附带的 prompt 构造函数，右 padding。
decoder 只对最后一个有效位置计算词表 logits，保留同样的 yes/no 分数，避免生成其余位置的无用 logits。
浮点参数使用 BF16，保留 RoPE 等浮点 buffer 的 dtype，不对整个模型调用 `.bfloat16()`。

默认环境为 `/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090/bin/python`，
已核对 torch 2.8.0+cu129 / Transformers 5.3.0，已补齐仓库需要的 jsonschema。
该环境的两个 tokenizer 均通过本地 CPU 加载检查，不需要额外安装 protobuf。
`lychee_reranker_5090_kalm451` 的 Transformers 4.51 无法识别 T5Gemma2，不适用于 Large-R2。
`BASELINE_PYTHON` 可覆盖解释器；脚本使用离线加载，不下载权重。

## 预编码、排名与计分

每个任务 × 档位只编码各 query 候选文档的并集一次。每个 query 的候选范围严格限制在
它自己的 200 / 1000 篇文档；共享预编码不会扩大排名池。
KaLM 独立给池内每篇文档打分，不读取 Qwen 结果，也没有 embedding 第一阶段召回。
它用缓存的文档 encoder states 与当前 query 运行 decoder cross-attention，
不是向量点积或 late interaction。所有分数必须有限，分数相同按文档 alias 升序打破平局。

Qwen 向量与 KaLM encoder states 放在各 worker 独立的临时磁盘索引中，
逐批使用，任务结束或普通 Python 异常后关闭映射并删除索引。
续跑会验证并跳过已完成 query，为剩余 query 的候选池并集重新建立临时索引。
强制 SIGKILL 不会执行 Python 清理；该进程遗留的临时目录可由用户在确认进程结束后移除。

两者返回恰好 10 个 alias，复用 `dci_bench.scoring.retrieval.score_query(k=10)`，
计算 Recall/F1/nDCG@10。nDCG 使用线性 qrel gain；precision 使用实际返回条数作为分母。
汇总按任务 × 档位等权，另外输出 Lite/Full、任务、语言诊断。

每个模型子目录包含：

- `launch.json`：模型与本地权重文件身份、代码/配置/数据哈希、版本、启动命令和分卡计划。
- `samples/`：逐 query top10、分数、全池评分数量、指标及输入哈希；续跑不重写已验证样本。
- `index-audits/`：预编码时间、文档数、缓存大小与截断统计；不保留大体积编码缓存。
- `pools/`、`predictions.jsonl`、`summary.json`、`report.md`：池级记录和最终汇总。
- `logs/worker-N.log`：各卡进度；`_COMPLETE`：完成产物的 SHA256 seal。

`query_seconds` 只计算 query 编码/评分，不含共享文档编码；共享编码时间在 `index-audits/`。
权重身份记录 shard 文件名、大小、mtime 和模型配置/代码哈希，不把它表述成完整权重内容哈希。

设置参考：[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-8B)、
[KaLM 官方模型卡](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2)；
本地历史 KaLM 配置位于
`/mnt/afs/250010100/zxp/lychee_reranker/temp_test_results/beir/eval_results/bge-m3/KaLM-Reranker-V1-Large-R2-chunk4/audit/run_manifest.json`，
Qwen 历史入口位于
`/mnt/afs/250010100/zxp/lychee_reranker_long-doc/Qwen3-Embedding/evaluation/run_mteb.sh`。
