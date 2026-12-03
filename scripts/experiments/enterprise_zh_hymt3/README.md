# WixQA 英文企业任务 → 中文翻译

本目录为 `enterprise_zh` 准备独立翻译数据。使用本地 **Hy-MT3-30B-A3B BF16**，由用户在 **4 张 RTX 5090** 上启动。现有英文任务、中文旧任务、默认配置和历史结果均不改动。

## 已固定的输入

- 来源：当前默认 `benchmark_v2_20261130_enc_v1` 的 `enterprise_en`，即 WixQA `expertwritten`。
- 范围：dev10/test50，共 60 道题；smoke1 是 dev 的子集。
- 翻译 60 道题和 Full1000 候选池并集的 **6,083 篇文档**，包含全部 Lite200 候选。总计 77 条正例关系。
- 保留 query ID、文档 alias、原始文档 ID、候选顺序、qrels 分数、split 和英文对应的 `parallel_group_id`，避免后续中英等价题跨 dev/test。
- 不重新检索中文候选；本产物是英文固定候选池的中文翻译版本。
- 输出目录：`/mnt/afs2/202611/embedding_models/dci-bench/eval_data/enterprise_zh_hymt3_20261202`。

## 官方提示词和参数

依据 [Tencent 官方模型卡](https://huggingface.co/tencent/Hy-MT3-30B-A3B) 的 Default Translation 中文模板，将目标语言填为“中文”：

```text
将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：

{source_text}
```

只传一条 `user` 消息，无 system prompt。使用模型自己的 chat template，模板默认 `no_think`。30B-A3B 的官方参数为：

```json
{"temperature": 0.7, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "max_tokens": 4096}
```

服务上下文按模型卡使用 8,192 token；不把 config 中的 262,144 上限当成翻译推荐长度。原文超过 1,536 token 时优先按段落、换行、句子切分，再逐段翻译。分块不重叠，拼接原文必须逐字一致。该分块阈值是本任务的工程设置，并非官方推荐值。

每个请求按其 ID 固定 seed，保存原始响应；固定 seed 不保证不同硬件或服务版本上的逐字复现。空输出、输出截断等请求不计完成。译文语义、长文衔接和数字保真仍需要翻译后复核。

模型目录：`/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Hy-MT3-30B-A3B`。ModelScope 下载记录绑定 revision `48ec0c44fdea06359631240f5d7256789b70ad4e`，已有 13 个权重分片的校验回执。本轮核对文件存在、大小和配置／tokenizer 哈希，未重新读取 60 GB 权重做全量哈希。

## 在 4 卡 5090 上运行

先进入仓库。默认沿用调度器提供的 `CUDA_VISIBLE_DEVICES`；未设置时用 `0,1,2,3`。

```bash
cd /mnt/afs/250010100/zxp/dci-bench
bash scripts/experiments/enterprise_zh_hymt3/launch_5090.sh --smoke
```

smoke 翻译最前 8 个尚未完成的请求，验证服务、提示词和输出链路。通过后执行全量；这 8 个结果会复用：

```bash
bash scripts/experiments/enterprise_zh_hymt3/launch_5090.sh
```

默认配置：TP=4、BF16、8 并发、8,192 上下文、显存比例 0.80。使用现有 `dci-sglang-minicpm5` 环境中的 SGLang HYV3 实现；本地旧 vLLM 0.17/0.19.1 没有该架构，不能直接复用。为先保证可运行，默认使用 Triton attention/MoE、PyTorch sampling，并关闭 CUDA graph/custom all-reduce。用户可在真实运行验证后再考虑性能调优。

脚本检查模型与 prepared 身份、4 张可见 5090、可用显存和端口，然后启动本地 `127.0.0.1:8020` 服务，等待就绪并执行翻译。结束／中断时只清理本次启动的服务进程组。不会自动安装依赖或下载模型。

首次启动包含共享盘读取、加载权重和 Triton 内核编译，默认最多等待 30 分钟，每 30 秒报告等待进度。需要更长时间时可设置 `STARTUP_TIMEOUT_SECONDS=3600 bash scripts/experiments/enterprise_zh_hymt3/launch_5090.sh --smoke`。预热期间 `/health` 返回 503 时继续等待；服务退出或等待超时则停止并显示日志末尾，不会跳过预热开始翻译。

中断后重新执行同一条全量命令，即从已完成请求继续；不要删除 `responses/`。如 8020 已占用，可使用 `PORT=8021 bash .../launch_5090.sh`。改变模型、提示词、采样参数或翻译脚本版本须使用独立输出目录，不能混入旧结果。

只查看命令、不访问 GPU：

```bash
bash scripts/experiments/enterprise_zh_hymt3/launch_5090.sh --dry-run
```

如需在新目录重新准备不同分块版本（CPU 操作）：

```bash
/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python \
  scripts/experiments/enterprise_zh_hymt3/prepare.py \
  --output /你的新输出目录 --chunk-tokens 1536
```

随后设置相同的 `OUTPUT=/你的新输出目录` 启动 launcher。默认输入已准备好，无须重复运行 prepare。

## 产物与验收边界

- `prepared/`：英文分块、原文哈希、元数据、模型及生成参数；不需要推理即可检查。
- `responses/`：逐请求成功结果和原始响应，支持续跑；失败尝试保留为 `*.attempt-*.json`。
- `logs/`：本次 launcher、SGLang 服务日志；启动失败时先看 `server-*.log`。
- `translated/`：只有全部请求成功才导出中文文档、查询、qrels／候选池等元数据和 QA 报告。
- `translated_revised_v1_20261203/`：首轮 12 条修订的完整副本，保留为历史版本。
- `translated_revised_v2_20261203/`：完成全部数字／URL 告警审查后再修订 4 篇文档的完整副本，当前最新版本。

所有中文产物均标为 `translated`，继承的 qrels 标为待翻译复核，`ready_for_formal=false`。翻译完成不会自动覆盖现有 suite，也不代表第 20 个任务已经完成正式验收或模型评测。

2026-12-03 已核对全量翻译完成：6,547 个分块请求均成功，导出 6,083 篇文档和 60 道查询。首轮质量审计覆盖全部查询、48 篇抽样文档以及定向排查，记录见仓库 `results/analysis/enterprise-zh-translation-quality-20261203/`。这是 LLM 辅助复核，尚未完成全库语义验收。

首次 4×5090 smoke 曾因 Triton 内核编译超过旧版 10 分钟等待上限而退出；原始日志仍保留在 `logs/run-20261202-123918-1.log` 和 `logs/server-20261202-123918-1.log`。当前 launcher 默认等待 30 分钟。

## 已确认问题的修订版

`translated_revised_v1_20261203/` 修订了首轮审计确认的 4 条实质性问题和 8 条术语／表达问题，涉及 1 道查询和 11 篇文档。包括将 collection 从“收款”改为“商品集合”、修正两处 2,000 美元阈值、恢复两处链接路径、区分 gallery／album，以及统一术语和恢复代码示例的引号。其余 6,072 篇文档和 59 道查询保持原样；ID、qrels、split 和候选顺序均保留。

修订使用 `revision_patches_v1.json` 中的精确替换，不调用模型。原始 `translated/`、`responses/` 和既有审计报告保持不变。修订目录包含 `revision_manifest.json`（原文证据、修改前后文本与哈希）、`validation.json` 和 `SHA256SUMS`；仍保留 `provenance=translated`、`ready_for_formal=false`。

同级的 `translated_revised_v1_20261203_review_draft/` 是补齐人称一致性前的审阅快照；v1 最终版与此快照都保留，当前最新版本为下面的 v2。

如需在另一个尚不存在的目录复现同一修订：

```bash
python scripts/experiments/enterprise_zh_hymt3/revise_translations.py \
  --destination /你的新输出目录/translated_revised_v1_20261203
```

构建器会核对原始导出与审计哈希、英文证据、替换次数、改动范围和元数据，并拒绝覆盖已有目录。修订版重新生成的 `qa_report.json` 使用首轮审计的 Unicode 数字／URL 筛查规则；其提示包含日期、格式转换等情况，不能当作已确认错误数量。修订与独立校验记录保存在仓库 `results/analysis/enterprise-zh-translation-revision-20261203/`。

## 全部告警审查与 v2

最新译文位于输出根目录下的 `translated_revised_v2_20261203/`。本轮在 v1 上新增 7 处修订，涉及 4 篇文档：折扣的中文数字表达（`95折→9.5折` 等）、电影记录的多项目引用字段归属、原文未指定的“前 10 名”、首次客户说明和服务提供方的表达。累计相对原始译文修订 **15 篇文档和 1 道查询**。

旧规则的 967 条告警中，394 条经改进规则验证为数字／URL 计数完全一致；其余 573 条与新发现的 51 条一起，完成 624 条逐项上下文审查（1,168 个告警组件）。624 条的结论为：564 条正常表达或格式差异、56 条英文源文链接／表格粘连、4 条需要修订。旧、新告警合计 1,018 个唯一 ID 均有处理记录，待处理数为 0。

本轮还补齐此前未完整审查的 51 篇正例，其中 1 篇与告警集合重合，因此共审查 674 篇文档。结合首轮记录，60 道查询和全部 75 篇正例文档已有语义复核记录。该结果仍是 LLM 辅助审查，不是 6,083 篇全文逐句审校，也未自动进入正式 benchmark。

v2 的数字／URL 筛查仍提示 623 条差异，均已有审查结论；不能把这个数字当作剩余错误数。`ready_for_formal=false`、`provenance=translated` 保留，qrels、split、候选顺序不变。本轮没有重新调用模型或 GPU。

详细记录在 [`results/analysis/enterprise-zh-full-alert-review-20261203/review_report.md`](../../../results/analysis/enterprise-zh-full-alert-review-20261203/review_report.md)，包含逐条 CSV／JSONL、英文证据、精确补丁、修改前后哈希和独立校验。v2 自带 `review_coverage.json`、`alert_review_decisions.jsonl`、`legacy_screening_resolutions.jsonl`、`revision_manifest.json`、`validation.json` 和 `SHA256SUMS`。

只校验审查记录和补丁，不写新译文：

```bash
python scripts/experiments/enterprise_zh_hymt3/finalize_alert_review.py --validate-only
```

在另一个尚不存在、且位于 v1 源目录外的目录复现 v2：

```bash
python scripts/experiments/enterprise_zh_hymt3/finalize_alert_review.py \
  --destination /你的新输出目录/translated_revised_v2_20261203
```

`audit_export.py` 是针对默认 v2 路径的独立校验脚本，不会跟随自定义导出路径。
