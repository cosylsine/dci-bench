# DCI-Bench Benchmark Guide (20-Task Suite & Cell-by-Cell Evaluation)

## 1. Consolidated Self-Contained Dataset (`dci_bench_v1`)

All 20 tasks (10 domains × English/Chinese) live in a single self-contained root directory:

```text
eval_data/dci_bench_v1/
├── manifest.json
├── benchmark-manifest.json
└── tasks/
    └── <task_id>/
        ├── corpus/         # Verified UTF-8 Markdown corpus files for this task
        ├── splits.json     # Lightweight task metadata, splits (smoke/dev/test), query_groups
        ├── lite/           # 200-candidate pools & metadata
        └── full/           # 1,000-candidate pools & metadata
```

Set the dataset root via `DCI_DATA_ROOT` or `--data-root`.

Each task contains 60 sampled queries (`dev=10`, `test=50`, `smoke=1` subset of `dev`) with 1–10 gold positives per query and strictly nested pools (`Lite 200 ⊂ Full 1,000`). `enterprise_zh` and `scientific_zh` are marked `translated=True`.

## 2. MTEB-Style Task & Model Registries

- **Tasks (`dci_bench.tasks`)**: Call `get_task("scientific_zh")` or `resolve_tasks(["en"])` / `resolve_tasks(["scientific_zh", "enterprise_zh"])`.
- **Models (`dci_bench.models`)**: Built-in `ModelSpec` entries cover:
  - Lexical: `BM25`
  - Embeddings: `Qwen3-Embedding-8B`, `jina-embeddings-v5-text-small`, `Nemotron-3.5-Embed-8B`
  - Rerankers: `KaLM-Reranker-V1-Large-R2` (alias `lychee-reranker-V1-large-r2`), `Qwen3-Reranker-8B`, `Nemotron-3.5-Rerank-8B`
  - Local LLMs: `gemma-4-E4B-it`, `gemma-4-31B-it`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`
  - Custom / API LLMs: pass `--backend-manifest` or call `register_model(ModelSpec(...))`.

## 3. Cell-by-Cell Evaluation (`results/runs/<model>/<split>/<task>/<tier>/`)

`dci_bench` supports three selection shapes and explicitly rejects `N × M` matrix sweeps:

- **1 × 1**: `--models Qwen3-Embedding-8B --tasks scientific_zh`
- **1 × N**: `--models gemma-4-31B-it --tasks enterprise_zh scientific_zh`
- **N × 1**: `--models BM25 Qwen3-Embedding-8B jina-embeddings-v5-text-small --tasks scientific_zh`

Existing sealed cells (`_COMPLETE`) are skipped automatically unless `--force` is passed.
Without `--execute`, `python -m dci_bench` only validates the selection and prints the execution plan JSON.

## 4. Qwen4 and MiniCPM5 MoE

Place both checkpoints under your local pretrained models directory (e.g., `<MODELS_DIR>/Qwen4-35B-A3B` and `<MODELS_DIR>/MiniCPM5-15B-A2.5B`) in directories matching their registered names. Lowercase model names work as aliases. They use the existing local LLM launcher, frozen sandbox, and cell result layout.

The launcher reads sampling defaults from `dci_bench/models/registry.py`. For document retrieval, local Qwen3.x/Qwen4/MiniCPM5 models use the official general-task **Thinking** settings:

| Model | Temperature | Top-p | Top-k | Min-p | Presence penalty | Repetition penalty | Parallel tool calls | Thinking controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.8-27B | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 | `false` | enabled, `reasoning_effort=xhigh`, `preserve_thinking=true` |
| Qwen3.6-35B-A3B | 1.0 | 0.95 | 20 | 0.0 | 1.5 | 1.0 | `false` | enabled, `preserve_thinking=true` |
| Qwen4-35B-A3B | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 | `false` | enabled, `reasoning_effort=high`, `preserve_thinking=true` |
| MiniCPM5-15B-A2.5B | 1.0 | 0.95 | disabled (`-1`) | 0.0 | 0.0 | 1.0 | `false` | enabled |

Sources: [Qwen3.8 model card](https://huggingface.co/Qwen/Qwen3.8-27B#api-usage), [Qwen3.6 model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#using-qwen36-via-the-chat-completions-api), [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#api-usage), [MiniCPM5 model card](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B#quickstart). `Qwen3.8-27B` uses its official default `reasoning_effort=xhigh` (sent inside `chat_template_kwargs`, since vLLM 0.19.1 top-level `reasoning_effort` only accepts `none`/`low`/`medium`/`high`). `Qwen3.6-35B-A3B` uses its general-task thinking `presence_penalty=1.5` and `preserve_thinking=true` as recommended for agentic multi-turn trajectories. For local `vllm` services, `scripts/eval/inspect_local_runtime.py` also mirrors assistant `reasoning_content` to `reasoning` on outgoing multi-turn requests so vLLM 0.19.1 (`chat_utils.py`) preserves prior thinking blocks instead of dropping them. MiniCPM's general-task recommendation does not impose top-k filtering or a penalty; the table pins neutral server defaults. Its suggested `repetition_penalty=1.05` is an optional response to observed repetition, so it is not enabled automatically.

The settings travel through `backend.json` into both warmup and actual Inspect requests. Explicit `DCI_*` sampling overrides are recorded and checked on resume. The existing benchmark keeps its 65,536-token serving context and unbudgeted per-call output policy; model-card example output caps are not benchmark defaults.

Plan a run without inference:

```bash
conda activate dci-bench
python -m dci_bench --models qwen4-35b-a3b --tasks scientific_zh --split smoke
python -m dci_bench --models minicpm5-15b-a2.5b --tasks scientific_zh --split smoke
```

The registry selects separate Python 3.12 serving environments for these models. Existing model environments remain unchanged. `SERVING_ENV=/path/to/env` overrides the launcher selection; `DCI_SERVING_ENV` overrides registry defaults.

| Model | Conda environment | Pinned vLLM build |
| --- | --- | --- |
| Qwen4-35B-A3B | `dci-vllm-qwen4-20261204` | Qwen4 support source commit `90d317c06a31765c1ab8326ac1afe60533be01a4`, local version `0.35.0rc1.dev0+qwen4.g90d317c06` |
| MiniCPM5-15B-A2.5B | `dci-vllm-minicpm5-moe-20261204` | Official nightly `0.35.0rc1.dev242+gc7ba23444`, commit `c7ba23444762997be2fd4566a8aac1d764f6815e` |

Both use PyTorch 2.14.0, Transformers 5.25.0, FlashInfer 0.7.6, CUDA 13.0 packages, and GCC 13.4 for C++20 JIT compilation. Qwen4 also requires its matching Rust frontend and native CUDA extensions; main/nightly's Qwen4-Exp implementation cannot replace Qwen4-MoE support. Its source build targets SM120 and uses Rust 1.95. The launcher selects each environment's `cuda/` toolkit and Conda GCC/G++ for JIT compilation. It records those paths in the runtime manifest and checks them on resume. CUDA 13 requires a compatible R580-or-newer NVIDIA driver ([NVIDIA compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)); the runtime probe checks a real CUDA kernel on every GPU before starting the server.

The launcher checks architecture support before starting a model or creating run artifacts. The older `dci-vllm-minicpm5` environment (vLLM 0.19.1) remains the default for older models and does not support these new architectures.

The RTX 5090 presets include two compatibility settings from the December 5 startup failures. Qwen4 uses `--no-numa-bind` because its pinned wheel omits `numa_wrapper.sh`; this keeps EngineCore on the normal Python spawn path. MiniCPM5 uses `--attention-backend TRITON_ATTN` because the nightly's FlashAttention2 `varlen_fwd` kernel failed with `cudaErrorUnsupportedPtxVersion` on driver 580.95.05. The launcher prepends these model defaults to `VLLM_EXTRA_ARGS`, so adding other flags retains the fixes; an explicit conflicting option later in `VLLM_EXTRA_ARGS` overrides the default. The resolved arguments are printed in `launcher.log` and recorded in `runtime.json` and `backend.json`.

Both presets now default to CUDA graphs (`VLLM_ENFORCE_EAGER=0`), with `--max-cudagraph-capture-size 32` covering the launcher's supported decode concurrency of 4, 8, or 16. MiniCPM's pinned implementation supports breakable CUDA graphs and its Triton attention backend declares full graph support. The graph limit bounds capture overhead; longer prefill batches can still run outside a graph. Prefix caching and chunked prefill remain enabled by the pinned vLLM defaults. For diagnosis, `VLLM_ENFORCE_EAGER=1` explicitly disables graphs; a custom `VLLM_EXTRA_ARGS` replaces the default graph arguments. On the cluster, check `server.log` for `enforce_eager=False`, a non-`NONE` CUDA graph mode, and completed graph capture before assessing inference performance. CPU checks establish configuration and request correctness; they do not establish GPU stability or throughput.

Qwen's Rust frontend defaults to a 600-second engine readiness timeout. The preset sets `VLLM_ENGINE_READY_TIMEOUT_S=1800` to match the launcher's roughly 30-minute startup wait, allowing more time for first-use loading and kernel/graph preparation. An explicit environment value is preserved and printed in `launcher.log`.

MiniCPM's model card requires Transformers >=5.25.0 and a main/nightly vLLM build containing [model support PR #69127](https://github.com/vllm-project/vllm/pull/69127) and [tool parser PR #69128](https://github.com/vllm-project/vllm/pull/69128). The [official Qwen4 vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) uses the dedicated `vllm/vllm-openai:qwen4` build ([support PR #71659](https://github.com/vllm-project/vllm/pull/71659)), `qwen4` tool/reasoning parsers, `--trust-remote-code`, and `VLLM_USE_RUST_FRONTEND=1`. The launcher uses the CLI serving entrypoint for Qwen4 so frontend selection follows the official command. Its FP8/MTP/KV-cache performance example is separate from this local BF16 checkpoint, so those optional optimizations are not copied into this benchmark preset.

On an allocated 4 x RTX 5090 node, run the serving checks first:

```bash
cd /path/to/dci-bench
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*'
DRY_RUN=0 bash scripts/serving/launch_llm_5090.sh --model qwen4-35b-a3b --serving-smoke-only
DRY_RUN=0 bash scripts/serving/launch_llm_5090.sh --model minicpm5-15b-a2.5b --serving-smoke-only
```

Each command creates a new run directory and checks all four GPUs, server startup, automatic/named tool calls, and a response with tools disabled. For full Test evaluation, replace `--serving-smoke-only` with `--test-split` (or `--split test`); that mode also runs the existing data, sandbox, and model-harness checks before evaluation.

The launcher prints a message before building `backend.json`: when source LFS digests are unavailable, it reads every local weight shard to calculate SHA-256. The failed December 5 runs spent about 14.5 minutes here for Qwen4 and 3.9 minutes for MiniCPM5, before vLLM started. First-use kernel compilation can also take several minutes. Follow the printed `server.log` path after the server-start message, and require `Serving smoke passed; benchmark not executed.` before treating a serving check as successful.

CPU validation passed for both environments: model configuration, local tokenizer/chat template, tool/reasoning parsers, native extension imports, and C++20 JIT compilation. The 23 targeted registry/backend/launcher tests passed. Qwen4's source wheel also passed archive integrity, dependency compatibility, and matching Rust frontend version checks. These checks did not load model weights or execute GPU inference.

Environment setup evidence, package locks, source hashes, and CPU checks are under `results/environment-validation/qwen4-minicpm5-20261204-84rbc_u8/`; `summary.json` records the final validation status. GPU serving on 4 x RTX 5090 is a separate validation step performed with the commands above.

The December 5 compatibility repair additionally checks the actual launcher-to-server argument flow without loading weights, including explicit overrides and unchanged Gemma4/Qwen3 defaults. Its CPU validation evidence is under `results/environment-validation/serving-fix-20261205-5bf13li2/`. The repaired presets still require GPU serving validation on the allocated 4 x RTX 5090 node.

---

## 5. Remote API Models (OpenAI / Qwen / DeepSeek)

Remote vendor APIs (and OpenAI-compatible relays) are registered in a gitignored local configuration file `configs/api/local.json` (override path via `DCI_API_CONFIG`), modeled after `configs/api/local.example.json`:

1. **Create and lock down `configs/api/local.json`**:

   ```bash
   cp configs/api/local.example.json configs/api/local.json
   chmod 600 configs/api/local.json
   ```

   Edit `endpoints` (`base_url`, `api_key`, optional `proxy`: `null` to inherit env, `"none"` for direct connection, or a proxy URL) and `models` (`endpoint`, `provider` in `openai`/`dashscope`/`deepseek`, `model_name`, `thinking_effort`, `context_length` defaulting to `131072`, optional `api_mode` `"responses"` or `"chat"` for OpenAI—auto-selecting `"responses"` on `api.openai.com` with reasoning enabled). API keys remain strictly inside `configs/api/local.json` and are never written into `backend.json`, `run-manifest.json`, or `results/runs/`.

2. **Verify a newly configured API model** (lightweight 1-round warmup + 1-sample Frozen sandbox harness probe):

   ```bash
   conda activate dci-bench
   python scripts/serving/check_api_model.py --model deepseek-reasoner --dry-run
   python scripts/serving/check_api_model.py --model deepseek-reasoner
   ```

3. **Run cell-by-cell evaluation and aggregate reports** (`--concurrency` supports `1`, `2`, `4`, `8`, `16`; `--prices` is optional):

   ```bash
   export DCI_DATA_ROOT=/path/to/dci_bench_v1
   python -m dci_bench --list-models
   python -m dci_bench --model deepseek-reasoner --tasks scientific_zh --split smoke --concurrency 1 --execute
   python -m dci_bench --model gpt-6-luna --tasks scientific_zh --split test --tiers lite --max-queries 5 --concurrency 4 --execute
   python -m dci_bench --model gpt-5 --split test --concurrency 4 --execute
   python -m dci_bench --status --split test
   python -m dci_bench --report --split test --output-root results/runs/_releases/test24-20261219-r2 --report-dir results/reports/recomputed
   ```

   Passing `--max-queries N` (or `--limit N`) for `api_llm` models isolates output under `results/runs/_debug/<model>/...` without writing official cells, prints per-query output/token stats plus extrapolated `test` token/cost projections, and accepts optional `--prices <price_quote.json>` for CNY cost calculation.
