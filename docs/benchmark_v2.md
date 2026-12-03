# DCI-Bench Lite / Full 执行说明

当前默认数据为 `benchmark_v2_20261203_20tasks_v1`，20 任务（EN10/ZH10）已组成完整 suite。
原 18 项选择保持不变；中文科研采用 NeuCLIRTech cap5/gain3-priority，中文企业采用 Hy-MT3 v2 修订译文，均标记为 `translated`。
数据接入与清理记录见 [2026-12-03 验收说明](benchmark20_20261203.md)。已有榜单仍为历史 18 任务成绩。

2026-11-18 起，文档评测采用 `dci-document-pool-v3-unbudgeted` 运行协议。
候选数据仍使用已有的 `document-pool-v2-lite` / `document-pool-v2-full` 清单：
Lite 每题 200 篇，Full 每题 1,000 篇；20 个任务、每任务 50 道正式题，合计 2,000 次执行。
本次不重新抽样、检索、生成数据池或改写历史评测结果。代码轨保留独立契约。

## 新运行策略

- 移除累计输入＋输出 token 预算、32k/64k/96k 标定与预算选择。
- 移除动态预留、低预算收尾、重复调用触发收尾、强制阅读调度，以及 12 轮搜索 / 24 次工具调用限制。
- 模型自行搜索、阅读并提交答案。仍要求至少一次非空 `read` 凭据、存在的文档 ID 和合法 JSON；自然提交失败后最多一次修复，修复时关闭工具。
- 单题保护上限为 **1,000,000 个轨迹 token、3,600 秒**。触及保护上限直接失败并保留轨迹，不再提示模型提前收尾。计时包含样本执行链的等待和初始化。
- 取消统一的单次 1,024 token 输出限制，不向模型服务发送统一 `max_tokens`。服务自身的输出和上下文容量仍然有效；Qwen 当前部署上下文仍为 65,536，100 万轨迹保护上限不会扩展其上下文。上下文溢出如实报告，不压缩、截断或偷偷删除历史。
- 工具输出仍限制为 8 KiB，Bash 调用保留默认 10 秒、最多 60 秒的执行限制；语料只读、禁网、每题独立工作目录及评分标签隔离均保留。

`execution_policy` 进入协议、启动计划和结果身份。旧预算运行不能作为新协议续跑，也不能将旧成绩改标为新协议成绩。旧冻结配置与结果中的预算字段是历史记录。

## 轨迹长度与 API 花费

`trajectory_tokens` 采用最后一次完整模型请求的 `input + output`，方法标记为
`final_request_input_plus_output`。当前协议不压缩历史，所以历史消息只在这次完整请求中计一次；计数采用模型服务的原生 usage，包含它计入的提示模板和输出开销。

若运行在工具执行后或模型请求中途失败，最后一次已完成请求未必覆盖完整轨迹；这时完整轨迹长度记为未知，原始消息与逐次用量仍保留用于审计。

`usage` / `usage_summary` 另外保留每次 API 请求的输入、输出、缓存用量，供账单核算和审计。它们会重复包含重新发送的历史，**不再用于控制搜索或终止样本**，也不能当成完整轨迹长度。缺少可靠用量时相应指标为未知，不能假定为零。

轨迹保护在每次模型响应后检查原生用量，不预留“收尾预算”。若服务没有返回可靠用量，该次轨迹长度及 token 保护检查标为不可用，1 小时时间保护仍有效；不会因此把本来合法的检索答案判错。

报告以 F1 为主要检索效果指标，并保留 Recall、nDCG、有效率、失败原因、轨迹长度、费用和执行时间。F1 沿用实际返回窗口口径：`2 × 命中数 / (返回数 + 正例数)`；失败样本按零计入主指标。不同模型的 tokenizer 不同，token 长度是模型原生的描述性指标。

API 费用依据实际 provider usage 与明确记录的报价核算，缓存拆分未知时使用注明口径的估算；缺失 usage 或报价时不能声称已得到确切费用。费用统计与轨迹保护上限是两套独立概念，不能用“100 万轨迹 token”推算累计 API 用量的上界。

## 按模型和任务列表评测

统一入口为 `python -m dci_bench`；在仓库中 `pip install -e .` 后也可使用
`dci-bench`。默认只输出计划，默认 split 为 `smoke`。显式添加 `--execute`
才执行模型评测，`--preflight-only` 只做 CPU 预检。

```bash
PY=/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python

# 查看当前 20 个任务 ID，以及可自动启动的本地模型。
$PY -m dci_bench --list-tasks --list-models

# 两个任务的 dev 计划：2 × 10 × Lite/Full = 40 次执行。
$PY -m dci_bench --model Qwen3.8-27B \
  --tasks scientific_zh enterprise_zh --split dev

# 预检；按需要设置下文的 Frozen runtime 环境变量。
$PY -m dci_bench --model Qwen3.8-27B \
  --tasks scientific_zh enterprise_zh --split dev --preflight-only

# 首次执行，目录必须尚不存在。MiniCPM 可将模型参数改为 MiniCPM5-2B。
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY -m dci_bench --model Qwen3.8-27B \
  --tasks scientific_zh enterprise_zh --split dev --execute \
  --output results/Qwen3.8-27B/selected-dev-v1

# 同目录恢复，保留相同任务、模型、split、源码和 runtime。
CUDA_VISIBLE_DEVICES=0,1,2,3 $PY -m dci_bench --model Qwen3.8-27B \
  --tasks scientific_zh enterprise_zh --split dev --execute \
  --output results/Qwen3.8-27B/selected-dev-v1 --resume

# 任意已有服务：model 必须与 backend manifest 的 model_key 相同。
# 本地服务可不传 prices；remote_api 仍需明确报价。
$PY -m dci_bench --model MyModel --tasks medical_en,medical_zh \
  --split test --backend-manifest /path/to/new-backend.json \
  --prices /path/to/prices.json --execute --output results/MyModel/medical-test
```

`--tasks` / `--task` 支持单任务、空格列表、逗号列表和重复传参；同名任务只执行一次，
拼写错误、空任务会报错。省略任务列表仍选择全部 20 个任务。`--full` 等价于
`--split test`，二者不能同时传；它也可与 `--tasks` 组合。`smoke` / `dev` / `test`
分别保持每任务 1 / 10 / 50 道冻结题目，每个任务均运行 Lite/Full。

任务子集只预检、执行所选任务的数据池；整个冻结清单的哈希、采样与跨任务题组隔离仍校验。
子集 test 要求所选任务全部 ready；其他任务未就绪不阻止明确选择的子集 test。
整套正式 test 的 20 任务完整性要求保持不变。结果中的 `selected_tasks`、`excluded_tasks`
明确记录范围；子集的 `complete_scope` 为 false，宏平均仅覆盖所选任务，不能当成整套成绩。
改变任务列表后不能在同一目录续跑；列表顺序、逗号写法和同名重复不改变规范化后的任务身份。

Python 接口与相同入口共享执行、结果及恢复逻辑，`run()` 会开始真实评测并返回 summary：

```python
from dci_bench import DCIBench, get_tasks

print(get_tasks())
evaluation = DCIBench(
    tasks=["scientific_zh", "enterprise_zh"],
    # 可省略 suite，默认使用 BENCHMARK_SUITE 或 20261130 百科替换冻结套件。
    suite="/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1",
)
summary = evaluation.run(
    model="Qwen3.8-27B",
    split="dev",
    output_folder="results/Qwen3.8-27B/python-selected-dev-v1",
    # 续跑添加 resume=True；其他已有模型添加 backend_manifest 和按需 prices。
)
```

本地 preset 使用各自启动器，Qwen 和 Gemma 4 使用 vLLM、MiniCPM 使用 SGLang；不会自动下载模型。
统一入口默认选用 `benchmark_v2_20261203_20tasks_v1`，可通过 `--suite` / `BENCHMARK_SUITE`
覆盖。各 20 任务模型启动脚本也接受 `--tasks` 和 `--split`。历史 18 任务入口显式保留 `benchmark_v2_20261130_enc_v1`；旧结果不会改标为 20 任务结果。
本地 preset 的 summary 位于 `<output>/<split>/summary.json`；传入 backend manifest
直接使用服务时位于 `<output>/summary.json`。Python 接口自动读取对应路径。

## Qwen3.8 27B / Qwen3.6 35B-A3B：4×RTX 5090、16任务

两个 preset 分别使用 `/mnt/afs2/202610/Qwen3.8-27B` 和
`/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Qwen3.6-35B-A3B`。
均使用已有 `dci-vllm-qwen38` 环境和 GDN warmup：TP=4、BF16、65,536 上下文、
并发4；默认启用 `--enable-prefix-caching --mamba-cache-mode align`，无累计 token 预算。
缓存参数写入 `backend.json` 并参与续跑校验。任务、数据集和 Frozen runtime 与下文 Gemma 的16任务保持一致，
每个模型执行1,600条，两个模型使用不同结果目录。同一组4张卡上分开运行两个模型。

```bash
cd /mnt/afs/250010100/zxp/dci-bench
PY=/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python
export BENCHMARK_SUITE=/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261130_enc_v1
export DCI_RUNTIME_CONFIG="$PWD/configs/runtime/frozen-debian13.json"
export DCI_RUNTIME_BUNDLE="$PWD/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export VLLM_GPU_MEMORY_UTILIZATION=0.80
TASKS=(argumentation_en argumentation_zh enterprise_en finance_en finance_zh
       general_qa_en general_qa_zh legal_en legal_zh medical_en medical_zh
       scientific_en software_en software_zh web_en web_zh)

# 每次选择一个模型；两行不能作为两个并行作业同时占用同一组卡。
MODEL=Qwen3.8-27B
# MODEL=Qwen3.6-35B-A3B
RUN="results/$MODEL/test16-unbudgeted-20261123-v2-prefixcache"

# 首次启动；RUN 必须尚不存在。去掉 --execute 可只看计划。
"$PY" -m dci_bench --model "$MODEL" --tasks "${TASKS[@]}" \
  --split test --concurrency 4 --execute --output "$RUN"

# 中断后：在相同代码、数据、模型和环境下恢复相同目录。
"$PY" -m dci_bench --model "$MODEL" --tasks "${TASKS[@]}" \
  --split test --concurrency 4 --execute --output "$RUN" --resume
```

恢复时保留原 `backend.json` 和 `test/launch.json`，启动日志写入 `resume-attempts/`。
已封存的样本会复用，未封存的样本重新执行。旧的64k/96k累计预算结果不能接到本轮。
缓存关闭的 `test16-unbudgeted-20261123-v1` 目录保留原样；配置及源码身份发生变化，不能用
`--resume` 把它们接到开启缓存的 v2。后续恢复 v2 时仍使用相同 v2 目录及 `--resume`。
vLLM 0.17 的 Qwen GDN 前缀缓存使用 `align` 模式；官方仍标为实验性，实际缓存命中率、
稳定性和提速需在重启后的四卡服务上验证，CPU 检查不能替代GPU验证。
参考：[vLLM 0.17 参数](https://docs.vllm.ai/en/v0.17.0/configuration/engine_args/#--mamba-cache-mode)、
[Qwen 部署说明](https://github.com/vllm-project/recipes/blob/main/Qwen/Qwen3.5.md#configuration-tips)。
启动器先做数据与沙箱预检，再检查GPU、GDN、模型服务及真实工具调用链路；门禁失败时停止。
本轮的命令准备和模拟续跑检查没有启动GPU推理。

## Gemma 4 31B IT：4×RTX 5090

`gemma-4-31B-it` preset 使用本地 `/mnt/afs/share/gemma-4-31B-it`，复用已有
`dci-vllm-minicpm5` 环境中的 vLLM 0.19.1；该环境已包含 Gemma 4 模型及解析器。
部署为 TP=4、BF16、65,536 上下文、默认并发4，工具和推理解析器均为 `gemma4`。
启动前执行数据与沙箱预检；服务加载后先通过 HTTP 预热，再用真实 Pi→Inspect→模型→Bash/read→最终排名链路验收才开始评测。
2026-11-19 的 v1 已实际运行，但发现了下文的 harness 缺陷；该轮不能作为可靠的模型能力成绩。

下面排除 BM25 高分的 `encyclopedia_en`、`encyclopedia_zh`、`scientific_zh`、
`enterprise_zh`，执行其余16任务的 test：每任务50题、Lite/Full，共1,600次。
这是16任务子集，宏平均不代表20任务整套结果。
先停止平台上仍占用 GPU 的旧 v1 作业，再启动新目录；修改源码不会修复旧进程中已经泄漏的端口池。

```bash
export DCI_RUNTIME_CONFIG="$PWD/configs/runtime/frozen-debian13.json"
export DCI_RUNTIME_BUNDLE="$PWD/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar"
PY=/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python
TASKS=(argumentation_en argumentation_zh enterprise_en finance_en finance_zh
       general_qa_en general_qa_zh legal_en legal_zh medical_en medical_zh
       scientific_en software_en software_zh web_en web_zh)
RUN=results/gemma-4-31B-it/test16-unbudgeted-20261119-v2-harnessfix

# 首次启动；RUN 必须尚不存在。去掉 --execute 可仅查看计划。
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" VLLM_GPU_MEMORY_UTILIZATION=0.85 \
  "$PY" -m dci_bench --model gemma-4-31B-it --tasks "${TASKS[@]}" \
  --split test --concurrency 4 --execute --output "$RUN"

# 仅恢复本轮 v2；旧 v1 保留用于诊断，源码变化后不能接着续跑。
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" VLLM_GPU_MEMORY_UTILIZATION=0.85 \
  "$PY" -m dci_bench --model gemma-4-31B-it --tasks "${TASKS[@]}" \
  --split test --concurrency 4 --execute --output "$RUN" --resume
```

2026-11-19 harness 审计确认了三个独立问题：

- 英文已执行的 100 题中，97 题的完整 JSON 排名被包在单层 ` ```json ` 代码块内，旧解析器全部判为 `invalid_json`。仅解包后，97 题均通过严格 schema、对应 Lite/Full 候选池和 read 凭据校验。这是旧产物的反事实诊断，不是重算后的正式成绩。新解析器只接受完整的单层 JSON 代码块，记录 `final_output_adapter=json_code_fence` 并保留原始文本；多余字段、正文、多个代码块及无效 ID 仍拒绝。
- 四条中文长链真实耗尽单题时间后，取消作用域再次中断 bridge 端口的清理。四个槽位陆续泄漏，后续题目没有请求模型却持续等待，GPU 因此空闲。现在端口归还在取消屏蔽区完成；取消回归要求四次超时后仍可同时获取全部四个槽位。
- Inspect 0.3.260 将内部 `max_tokens` 错写为普通 `stop`。实际一条轨迹在 65,536 上下文边界输出了被截断的 Gemma 工具前缀，Pi 却尝试解析并修复它。版本受限的内存适配保留 `length` 语义，截断直接报告失败并保留输出，不再修复截断文本。

Bash 反馈现在明确保留 stdout、stderr、退出码及状态；空输出会明确标注，退出码 1 保留为非致命非零状态，避免把 grep 无匹配混同于执行故障。没有新增重复次数限制、累计预算或强制收尾。四条中文重复搜索长链是否仍出现，需要修复后的真实模型运行验证；不能用 CPU 回归证明其已消失。

启动器现在把 `model-harness-smoke/result.json` 保存到本次 attempt 目录。验收使用合成单文档、随机正文标记、实际并发及相同 Frozen runtime，确认 Bash 输出与 read 正文进入后续模型请求、最终排名合法；Pi/Inspect 原生 usage 双方可用时核对一致性，缺失时记为未知，不影响合法答案有效性。链路或答案验收失败即停止正式批次。它不加载测试问题或 qrels，也不测检索能力。`--serving-smoke-only` 仍只检查模型服务。

正式批次每 30 秒输出一次 `batch_progress`，包含已封存题数、有效/无效数、失败分类、批次耗时及距最近完成的时间；`completed` 代表执行完成，不能当成有效答案数。修复后的运行必须使用新目录；旧 v1 结果、轨迹与失败证据保持原样。

本轮修复的 CPU 验证包含 85 项 Python 定向回归、54 项通过的 Pi 定向测试、4/4 Frozen 并行链路样本和实际启动门禁的 HTTP 往返；2 项需历史本地 tokenizer 的 Pi 用例未运行。`npm run check:dci` 通过；全仓库 `npm run check` 仍被未修改的上游 model catalog 类型错误阻断。详见[诊断与验收记录](gemma4_harness_audit_20261119.json)。这些检查没有启动 GPU，不能替代修复后的 Gemma 质量评测。

## Qwen3.8-27B：4×RTX 5090

在仓库根目录、具备已有模型和冻结数据的 GPU 节点执行。下列命令使用完整 20 任务数据套件：

```bash
export BENCHMARK_SUITE=/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1
export DCI_RUNTIME_CONFIG="$PWD/configs/runtime/frozen-debian13.json"
export DCI_RUNTIME_BUNDLE="$PWD/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar"

# 仅查看计划，不加载模型。
DRY_RUN=1 bash scripts/launch_benchmark20_qwen38_5090.sh --full

# CPU 数据和沙箱预检，不加载模型。
bash scripts/launch_benchmark20_qwen38_5090.sh --full --preflight-only

# 首次正式执行：指定一个尚不存在的新目录。
CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 PREFLIGHT_CONCURRENCY=4 \
VLLM_GPU_MEMORY_UTILIZATION=0.80 DRY_RUN=0 \
bash scripts/launch_benchmark20_qwen38_5090.sh --full \
  --run-dir results/Qwen3.8-27B/benchmark-v2-full-runs/unbudgeted-v1

# 中断后恢复：保持同一环境、代码、模型和运行目录。
CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 PREFLIGHT_CONCURRENCY=4 \
VLLM_GPU_MEMORY_UTILIZATION=0.80 DRY_RUN=0 \
bash scripts/launch_benchmark20_qwen38_5090.sh --full \
  --resume-run results/Qwen3.8-27B/benchmark-v2-full-runs/unbudgeted-v1
```

启动器先做数据、Frozen runtime 和 Inspect 沙箱检查，再加载一次模型并预热、完成真实模型 harness 验收；通过后直接运行 test，不再执行三档预算标定或 `/tokenize` 预算预检。去掉 `--full` 可运行 40 次 smoke。预检成功不等于真实模型 smoke 或正式评测成功。

`CONCURRENCY=4|8|16` 控制题目并发及服务接纳的并发序列；TP=4 仍是一份模型跨四张卡。40 个 task/tier 批次依次执行，每批内部并发。`PREFLIGHT_CONCURRENCY=1|2|4|8|16` 仅控制 CPU 数据预检。

新目录保存启动记录、后端配置、服务日志及 `test/summary.json`。恢复时校验源码、模型、数据和运行策略身份，跳过已封存完成的样本，保留中断记录。新版不能恢复旧的 64k/96k 预算实验。

<a id="small-model-test18"></a>

## 当前 18 任务：MiniCPM5-2B / Gemma 4 E4B IT，4×RTX 5090

这两个入口固定使用 `benchmark_v2_20261130_enc_v1` 的已发布 18 任务（EN10/ZH8），
不包含待替换的 `enterprise_zh`、`scientific_zh`。每个模型执行 test 的
18 任务 × 50 个冻结 query × Lite200/Full1000 = **1,800 条执行**，query 选择 seed=42；
使用 `dci-document-pool-v3-unbudgeted`、Frozen Debian 13/open Bash 和现有评分规则。

| 模型 / CLI key | 18 任务入口 | 服务 / 解析器 | 默认 thinking |
| --- | --- | --- | --- |
| `MiniCPM5-2B` | `scripts/launch_benchmark18_minicpm5_5090.sh` | SGLang / 工具 `minicpm5`、思考解析 `qwen3` | `true`，与官方模型卡示例一致 |
| `gemma-4-E4B-it` | `scripts/launch_benchmark18_gemma4_e4b_5090.sh` | vLLM / 工具和推理均为 `gemma4` | `true` |

两者均为 BF16、TP=4、65,536 上下文、默认并发4。生成默认值按各自官方模型卡设置：

| 参数 | MiniCPM5-2B | Gemma 4 E4B IT |
| --- | --- | --- |
| `temperature` | `1.0` | `1.0` |
| `top_p` | `0.95` | `0.95` |
| `top_k` | 官方未指定；沿用 SGLang 默认 | 显式 `64` |
| `min_p` | 显式 `0.0` | 官方未指定；沿用服务默认 |
| `enable_thinking` | `true` | `true` |
| `reasoning_effort` | 模板不支持，不发送 | 模板不支持，不发送 |

推荐采样值见 [MiniCPM 官方模型卡](https://huggingface.co/openbmb/MiniCPM5-2B)
和 [Gemma 官方 Best Practices](https://huggingface.co/google/gemma-4-E4B-it#best-practices)。
两个模板均通过 `enable_thinking` 控制思考，不提供 `low/medium/high` 档位；
固定 18 任务入口会拒绝 `DCI_REASONING_EFFORT`，避免记录一个模板未使用的强度值。
MiniCPM 官方额外建议仅在出现重复输出时尝试 `repetition_penalty=1.05`；本入口采用基础推荐配置，
使用默认的中性惩罚值，不在运行中动态切换采样策略。
官方文档中的短输出示例不作为 benchmark 的输出预算，仍使用 `max_tokens: null`；
65,536 上下文和现有无累计预算协议保持一致。

生成参数写入各自的 `backend.json`。复用现有 Chat Completions adapter 和真实模型 harness smoke，
E4B 在 CLI、manifest、结果和续跑检查中使用独立模型身份。
服务配置依据 [MiniCPM 官方工具调用说明](https://huggingface.co/openbmb/MiniCPM5-2B#tool-calling)
和 [vLLM Gemma 4 部署说明](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)。
MiniCPM 的 `qwen3` 思考解析器是 DCI 的格式兼容设置：按同样的 `<think>...</think>` 标签拆分
`reasoning_content` 和工具/最终正文，保留思考开关与工具轮次历史；OpenBMB 官方部署示例只指定工具解析器。

本地权重均位于 `/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/` 下，
目录分别为 `MiniCPM5-2B`、`gemma-4-E4B-it`。默认 serving 环境分别为
`/mnt/afs/250010100/miniconda/envs/dci-sglang-minicpm5` 和同级 `dci-vllm-minicpm5`（vLLM 0.19.1）；
benchmark 环境为同级 `dci-bench`。脚本不会下载权重。

在四卡 5090 节点上分别执行；两个入口均占用全部四张卡，服务/bridge 默认端口为 29299/29331：

```bash
cd /mnt/afs/250010100/zxp/dci-bench

# MiniCPM5-2B：首次启动，目录必须尚不存在。
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
  bash scripts/launch_benchmark18_minicpm5_5090.sh \
  --run-dir results/MiniCPM5-2B/test18-official-20261201

# Gemma 4 E4B IT：首次启动，目录必须尚不存在。
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
  bash scripts/launch_benchmark18_gemma4_e4b_5090.sh \
  --run-dir results/gemma-4-E4B-it/test18-official-20261201
```

中断后使用同一入口和原目录，将 `--run-dir` 改为 `--resume-run`：

```bash
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
  bash scripts/launch_benchmark18_minicpm5_5090.sh \
  --resume-run results/MiniCPM5-2B/test18-official-20261201

DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
  bash scripts/launch_benchmark18_gemma4_e4b_5090.sh \
  --resume-run results/gemma-4-E4B-it/test18-official-20261201
```

续跑校验模型、服务版本、任务选择、代码、数据及 Frozen runtime 身份，保留原 `backend.json`、
`test/launch.json` 和已封存结果；仅执行尚未完成的样本，新诊断写入 `resume-attempts/`。
本次开启 MiniCPM thinking 并显式固定 E4B 的 top_k，使用上面的新目录；已有不同配置的运行保持原样，
不会被改写为官方配置。不能用旧预算协议结果续跑本轮，也不能在中途变更上述身份。
若被平台强杀后原服务仍运行，先清理该轮残留进程；
入口会检查端口占用。完成后检查 `<run-dir>/test/summary.json` 和 `test/_COMPLETE`，
计划完成数为 1,800，valid 数需单独查看。
`complete_scope=false` 表示未覆盖 suite 的全部 20 项定义；这两个入口的目标范围是所记录的 18 项。

默认 `DRY_RUN=1` 只读取冻结数据元信息并打印计划，不要求本节点已准备 Frozen cache，
也不验证沙箱或模型服务。独立预检可执行
`bash scripts/launch_benchmark18_minicpm5_5090.sh --preflight-only`，或将文件名替换为 E4B 入口；
`DRY_RUN=0 ... --serving-smoke-only` 只启动模型并运行合成协议预热。
正式启动自动依次进行 CPU 数据/Frozen/Inspect 检查、四卡设备检查、模型服务预热和 harness smoke，
任一步失败不会进入正式评测。固定 18 任务入口不接受 `--tasks`、`--split` 或 `--full`；
自选任务或 dev/smoke 请使用 `python -m dci_bench --model MiniCPM5-2B` 或
`--model gemma-4-E4B-it`，并显式指定 `--tasks`、`--split` 和 runtime。

`BENCH_ENV`、`SERVING_ENV` 可覆盖 Python 环境；MiniCPM 的 `MODEL_PATH` 可覆盖权重路径，
Gemma 入口按所选模型固定上文的权重路径。`BENCHMARK_SUITE`、
`DCI_RUNTIME_CONFIG`、`DCI_RUNTIME_BUNDLE` 可覆盖 suite/runtime。
首次启动可用 `DCI_TEMPERATURE`、`DCI_TOP_P`、`DCI_TOP_K`、`DCI_MIN_P`、`DCI_ENABLE_THINKING` 显式覆盖生成默认值；
覆盖后属于自定义配置，启动日志会打印实际值。续跑逐项核对本次显式参数与原 `backend.json`，
不一致会拒绝并要求新目录，不会静默保留不同的旧值。MiniCPM 内存比例用 `SGLANG_MEM_FRACTION_STATIC`，
E4B 用 `VLLM_GPU_MEMORY_UTILIZATION`；同一轮续跑保留首次并发、内存和端口设置。

## MiniCPM5-2B：SGLang（通用 20 任务入口）

`scripts/launch_benchmark20_minicpm5_5090.sh` 继续使用现有 SGLang 服务、BF16、TP=4 和 65,536 上下文。默认运行 400 次 dev，添加 `--full` 运行 2,000 次 test；二者均无累计预算、预算标定或 tokenizer 预检。

```bash
# 首次 dev；先按上文设置 Frozen runtime 环境。
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
bash scripts/launch_benchmark20_minicpm5_5090.sh \
  --run-dir results/MiniCPM5-2B/benchmark-v2-dev-runs/unbudgeted-v1

# 同一轮恢复。
DRY_RUN=0 CUDA_VISIBLE_DEVICES=0,1,2,3 CONCURRENCY=4 \
bash scripts/launch_benchmark20_minicpm5_5090.sh \
  --resume-run results/MiniCPM5-2B/benchmark-v2-dev-runs/unbudgeted-v1
```

`--preflight-only` 仅检查数据和沙箱；`--serving-smoke-only` 加载模型并发送合成请求。当前修改不代表已完成真实 GPU 模型评测。

## 已有模型服务的直接入口

准备与当前协议一致的新 backend manifest：生成时设置 `DCI_PROTOCOL_PROFILE=document-pool-v2-lite`，使生成配置记录 `max_tokens: null`。Lite/Full 共享生成配置。旧 manifest 若仍声明统一 1,024 输出限制，会因生成配置不一致被拒绝。

```bash
PY=/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python
SUITE=/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1

# 已有服务先验收完整链路。目录必须不存在；Frozen 部署应添加相同 --runtime-config。
DCI_PROTOCOL_PROFILE=document-pool-v2-lite $PY scripts/check_model_harness.py \
  --backend-manifest /path/to/new-backend.json --concurrency 4 \
  --output results/benchmark-v2/model-harness-smoke

$PY scripts/run_benchmark_v2.py --suite "$SUITE" --split smoke \
  --backend-manifest /path/to/new-backend.json --concurrency 4 \
  --execute --output results/benchmark-v2/unbudgeted-smoke

$PY scripts/run_benchmark_v2.py --suite "$SUITE" --split test \
  --backend-manifest /path/to/new-backend.json --concurrency 4 \
  --execute --output results/benchmark-v2/unbudgeted-test
```

新入口不再接受 `--token-budget`、`--fixed-budget-reason`、`--budget-selection` 等旧预算启动参数。`select-budget` 分析子命令仅用于阅读历史预算实验。

## 数据、隔离与比较

冻结采样仍为 seed 42。新版正例数量修订在采样前排除正例多于 10 篇的题目，不能截断正例。Lite/Full 使用相同问题、嵌套候选池；每题候选正文复制到独立目录并校验哈希，标签仅由宿主评分程序读取。

Frozen Debian 13 提供固定 Bash 工具和系统库；Pi、Inspect、模型服务、受限 `read` 与评分在其外部。每次 Bash 调用启动 Bubblewrap，挂载同一份只读 RootFS 和本题文档，复用题内 scratch。此架构没有因预算修订而改变。

模型对比必须使用同一冻结测试集、源码、并发及执行策略。历史预算成绩与新成绩分开报告。保存硬件配置、单题和整轮耗时；并发样本耗时不能相加充当整轮耗时。整轮 `--wall-time-limit-hours` 是可选作业保护，与每题 1 小时保护不同。

本次设计借鉴为任务留出充分运行资源的思路；并不声称复制 Terminal-Bench 的某个固定限额。Terminal-Bench 也强调资源条件改变需要重新运行和标记版本，见其[资源调整说明](https://www.tbench.ai/news/terminal-bench-4-0)和[超时与可比性说明](https://www.tbench.ai/news/leaderboard-integrity-and-timeouts)。
