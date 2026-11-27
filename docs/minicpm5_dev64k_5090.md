# MiniCPM5-2B：4×RTX 5090、64k dev

> 历史说明：本文记录预算移除前的 64k 配置和验证产物。当前入口已改用无累计预算协议，旧目录不能用新版续跑；请使用 [当前执行说明](benchmark_v2.md)，并创建新的运行目录。以下历史记录保持原样。

入口：`scripts/launch_benchmark20_minicpm5_5090.sh`。

- 使用 `benchmark_v2_20261116_pos10_v1` 的冻结 seed-42 dev 选择；20 个任务 × 10 query × Lite/Full = 400 次执行。
- 每条执行累计输入+输出预算为 **64000**，单次上下文上限 **65536**。
- BF16、TP=4（一个模型横跨四张卡），默认模型并发 4，CPU preflight 并发 4。
- 默认使用 Frozen Debian 13/open Bash；不启动 32k/96k 标定或 test。
- 模型：`/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/MiniCPM5-2B`。
- serving 环境：`/mnt/afs/250010100/miniconda/envs/dci-sglang-minicpm5`；benchmark 环境为同级 `dci-bench`。
- 复用 `scripts/serve_sglang_minicpm5.sh`，使用 SGLang 原生 `minicpm5` 工具解析器和 `pytorch` sampler；协议保持 `enable_thinking=false`。保留原有 C++20/nvcc 检查，以及 TP>1 时的内部端口冲突修复。

首次运行（在四张 5090 节点上）：

```bash
cd /mnt/afs/250010100/zxp/dci-bench
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
  bash scripts/launch_benchmark20_minicpm5_5090.sh \
  --run-dir results/MiniCPM5-2B/benchmark-v2-dev-64k-runs/dev64k-pos10-20261118
```

同一轮中断后续跑，保持代码、模型、数据、并发和服务端口一致：

```bash
cd /mnt/afs/250010100/zxp/dci-bench
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
  bash scripts/launch_benchmark20_minicpm5_5090.sh \
  --resume-run results/MiniCPM5-2B/benchmark-v2-dev-64k-runs/dev64k-pos10-20261118
```

`--run-dir` 拒绝覆盖已有目录。续跑保留 `backend.json`、`dev/launch.json` 和已封存结果，新诊断写入 `resume-attempts/`。代码、Frozen、后端或数据身份不符会拒绝续跑。若平台强杀后进程仍留在原节点，需先结束该轮残留服务，否则端口检查会拒绝新服务启动。

独立检查：

```bash
# CPU 数据和 Frozen/Inspect 沙箱检查；不启动模型。
bash scripts/launch_benchmark20_minicpm5_5090.sh --preflight-only

# GPU 服务检查；只发送合成协议请求，不执行 dev。
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash scripts/launch_benchmark20_minicpm5_5090.sh --serving-smoke-only

# 默认仅打印 dev 计划；需要本节点已经准备好 Frozen cache。
bash scripts/launch_benchmark20_minicpm5_5090.sh
```

首次运行会自动做 CPU 数据/Frozen/Inspect preflight、四卡 CUDA kernel 检查、服务热身，以及 search/read/final/repair 四种请求的 `/tokenize` 与实际 usage 一致性检查；任一步失败均不进入 dev。准备代码时不执行 GPU 检查或模型评测。

主结果为 `<run-dir>/dev/summary.json`，需同时检查 `dev/_COMPLETE`、completed/valid 数和各任务结果。`launcher.log`、`runtime.json`、`server.log`、`warmup.json`、`tokenizer-preflight.json` 记录运行阶段。CPU 检查和模拟进程的续跑测试不代表真实 GPU serving 或真实 GPU kill/resume 已通过。

默认服务/bridge 端口为 29299/29331；可用 `SGLANG_PORT`、`BRIDGE_PORT` 覆盖。`MODEL_PATH`、`SERVING_ENV`、`BENCH_ENV` 可显式覆盖，实际 backend manifest 会记录模型和服务身份。SGLang 默认 `--max-running-requests 4 --mem-fraction-static 0.80 --disable-cuda-graph`，可通过 `CONCURRENCY` 和 `SGLANG_MEM_FRACTION_STATIC` 调整前两项。同一轮续跑应保留首次设置。

2026-11-18 准备验证：77 项定向 Python 测试通过；`pi-dci/npm run check` 通过。实际 pos10 dev 的 40 个任务/tier 数据批次预检通过；Frozen/Inspect 4 进程、8 个合成样本通过，外部模型调用为 0。CPU 预检产物保留于 `results/MiniCPM5-2B/benchmark-v2-dev-64k-runs/20261118T035149Z-TaHRxp/`；该目录仅为预检，不是 dev 成绩。SGLang 四卡服务、线上 token usage 一致性及真实模型成绩仍由上述启动门禁验证。
