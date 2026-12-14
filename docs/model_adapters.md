# 模型适配边界

文档和代码评测共用 provider 适配入口，各自保留独立的协议、预算与评分规则。内置适配实现包括 `openai-chat-completions`、`openai-responses` 和 `google-chat-completions`；真实端点验收只覆盖已记录的模型与配置。

## Python：provider 与服务协议

`dci_bench/backends/adapters/` 负责模型路由、认证、provider 参数和预热通信。`document_runner`、`run_task` 和 `code_runner` 通过 `inspect_model_kwargs` 获取调用接线，不再拼接 `openai-api/...` 或设置 `responses_api`。

`backend.adapter` 选择适配实现；省略时使用现有 Chat Completions 实现。模型身份、服务端版本、生成配置仍由 backend manifest 记录并校验摘要。`build_api_manifest` 支持 `adapter` 和 `transport_version`；本地 manifest 构造器也支持 `adapter` 和显式 `thinking_policy`，非推理模型可声明 `not_supported` 而不发送 chat-template 参数。

新增模型按以下顺序处理：

1. 若通信及参数语义相同，复用现有适配器，只新增 manifest 和模型启动配置。
2. 若通信不同，在 `adapters/` 添加实现，并在同目录的 `ADAPTERS` 中注册名称。manifest 只能选择已注册实现。
3. 实现 `inspect_kwargs`：选择 Inspect provider，映射认证与 SDK 重试设置。需要新 Inspect `ModelAPI` 时，将其实现和注册也放在适配目录中；由它将原始响应转换成 Inspect 的标准消息、工具调用、终止状态及 usage。
4. 实现 `thinking_body` 和 `generation_kwargs`：翻译冻结生成配置。不要静默丢弃 provider 不支持的 seed、工具控制或禁用 thinking 语义。
5. 实现 `warmup_request` 和 `normalize_warmup_response`：转换 URL、认证、请求和响应。预热使用内部统一的 chat-shaped 探针表示；适配器可以转换成其他 wire 格式，最终仍必须通过相同的工具、终止状态及 usage 检查。

`BackendAdapter` 定义上述接口和 `validate` 版本检查。现有 OpenAI 实现可供仅有少量参数差异的适配器继承。协议生成值在 manifest 层先校验，provider 的字段转换由适配代码负责；适配代码本身仍需要审阅和真实端点验收。

远程 API 配置中，智谱 GLM 使用 `provider: "zhipu"`，`thinking_effort: "on"` 映射为 `thinking.type=enabled`；GLM-5.3 可在 `extra_body` 中指定 `reasoning_effort: "high"`。这与 endpoint 分开，微信网关仍保留原有 URL 和数字模型 ID。智谱只使用 `tool_choice="auto"`。

DeepSeek 在 Inspect 调用中显式使用 `strict_tools=False`，与预热的普通工具 schema 保持一致。[官方工具调用文档](https://api-docs.deepseek.com/guides/tool_calls/)将 strict 模式限定在 Beta 接口；微信网关上的 `deepseek-v4-1-flash-1017-wx` 对 harness 请求中的 `strict: true` 返回 HTTP 503 空响应，而只移除该字段即可成功。thinking、reasoning effort 和工具参数保持原配置，最终输出仍由 harness 校验。

该微信网关 DeepSeek 配置还启用 `stream: true`。实际 smoke 后段的同一份对话历史，非流式请求约 15 秒后返回 HTTP 503 空响应；流式请求约 1.3 秒开始接收数据，17.4 秒正常结束。这符合网关等待非流式响应超时的表现，但未验证服务端超时设置。只在此模型条目启用流式，不改变其他模型或 provider 的默认值。

DeepSeek 的非 strict 流式请求通过适配目录中的 `dci-deepseek` Inspect provider：使用 SDK 的普通流式请求和流合并器，不调用要求所有工具 `strict: true` 的自动解析入口。微信网关逐行返回完整的 `data:` JSON，省略标准 SSE 的空行分隔；适配器直接读取这些记录，再交给 SDK 合并。工具参数仍由 Inspect 解析，reasoning、工具调用和 usage 原样合并；非流式 DeepSeek 继续复用通用 Inspect provider。

Gemini 使用 `provider: "google"` 和官方 OpenAI 兼容 base URL `https://generativelanguage.googleapis.com/v1beta/openai`。`thinking_effort: "high"` 会发送 `reasoning_effort="high"`，无需重复配置 `extra_body`。`google-chat-completions` 继承现有 Chat Completions 传输，通过独立的 Inspect provider 保存并回传工具调用中的 `extra_content`（含 `google.thought_signature`），避免下一轮 HTTP 400。消息 metadata 支持序列化后的回放；同一 provider 实例还按工具调用 ID 保存原始字段，以支持 Inspect bridge 重建的消息。该实现位于适配目录，不修改已安装的 Inspect。

参数依据：[智谱深度思考](https://docs.bigmodel.cn/cn/guide/capabilities/thinking)、[智谱工具调用](https://docs.bigmodel.cn/cn/guide/capabilities/function-calling)、[Google OpenAI 兼容接口](https://ai.google.dev/gemini-api/docs/openai)。网络代理由 endpoint 的 `proxy` 单独控制。

Google 兼容接口不接受 `seed`。manifest 应保持 `seed: null`；显式配置 seed 会在适配校验时报错。Pi 发送给 Inspect bridge 的协议默认 `seed=0` 会在 Google provider 请求构造处移除，避免 bridge 合并配置后将默认值透传到远端；其他 provider 的 seed 行为不变。

## Pi：内部 bridge 与规范结果

`pi-dci/scripts/adapters/` 集中处理 Inspect bridge 的 wire 格式、usage 归一化和文本兼容处理。Pi 的执行循环通过规范消息/流接口使用结果；预算、工具授权、read 凭据、最终 schema 校验与评分要求留在 harness 中。

实际模型不直接连接 Pi。新 provider 应在 Python 适配层转换为 Inspect 标准输出，再经现有 bridge 进入 Pi。不要在主循环中新增模型名分支，也不要让适配器代替模型补造 read 凭据、有效最终答案或 token 用量。

## 验证与来源记录

- 先验证适配单测和本地 HTTP wire：auto/named/disabled tools、JSON 参数、截断、thinking、缓存 token 和累计 usage。
- 再运行真实端点预热与 smoke；CPU fixture 只验证扩展接口，不证明新 provider 已兼容。
- API 预检重试保留原目录中的只读 Inspect 工具包和日志，新输出写入 `api-preflight/attempt-*`。通过标记仍在 `api-preflight/_PASSED.json`，其中的路径指向实际成功的 attempt；强制重试会先将旧标记保存为本次 attempt 的 `_PREVIOUS_PASSED.json`，失败时不会沿用旧的通过状态。
- 所有 Python 适配源码及 `pi-dci/scripts/adapters/**/*.ts` 纳入执行源码指纹；pilot 源码归档和 code track 源码副本也包含适配文件。改动适配实现会改变运行身份。
- 评测协议约束无法满足时，报告不兼容；若研究目标确需改变协议，另建明确 profile，不能以适配名义更改现有对照条件。
