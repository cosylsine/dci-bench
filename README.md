# DCI-Bench

Benchmark for evaluating LLM **Direct Corpus Interaction (DCI)** capabilities — measuring how language models autonomously search, read, and rank evidence across raw document workspaces and code repositories without opaque vector-RAG abstractions.

- **Interactive Progress Showcase (2026-12-10 · 16-System Standalone HTML)**: [docs/latest/index.html](docs/latest/index.html)
- **20-Task Suite & Cell-by-Cell Guide**: [docs/benchmark.md](docs/benchmark.md)
- **Evaluation Metrics & PR/Iso-F1 Scheme**: [docs/metrics.md](docs/metrics.md)
- **Neural & Lexical Baselines**: [docs/neural_baselines.md](docs/neural_baselines.md)
- **Model Adapters & Remote API Boundaries**: [docs/model_adapters.md](docs/model_adapters.md)
- **Protocol & Frozen Runtime**: [docs/protocol.md](docs/protocol.md) · [docs/frozen_runtime.md](docs/frozen_runtime.md)
- **Aggregated Current Report**: [results/reports/current/report.md](results/reports/current/report.md)
- **Reproducible Experiment Analysis (Modules A–H & Portal)**: [docs/analysis/README.md](docs/analysis/README.md)

---

## Latest Evaluation Results (20-Task Full Suite · 16 Systems)

All **16 systems** below (3 remote API agents, 6 local open-weight LLM agents, 3 rerankers, 3 embeddings, and BM25) were evaluated on the complete `dci_bench_v1` suite (**20 tasks**, 10 domains × EN/ZH) over the exact same **1,000 unique `test` queries** (20 tasks × 50 queries × 2 nested candidate tiers = **2,000 executions per system**, **32,000 executions total**, mean **2.52** gold positives per query). Invalid/failed executions are scored `0.0` in macro averages, while `Avg. K` is computed over valid outputs.

| System | Kind | F1@10 ★ | F1@Avg-K | Oracle-K F1 | nDCG@10 | Recall@10 | Avg. K | Valid Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **gpt-6-luna** | `api_llm` | **48.40%** | 53.57% | 56.30% | 63.47% | 66.35% | 4.41 | 100.00% |
| **gpt-6.1-terra** | `api_llm` | 44.14% | **57.92%** | **61.53%** | **71.03%** | 76.79% | 6.69 | 100.00% |
| **gemma-4-31B-it** | `local_llm` | 41.52% | 45.08% | 46.92% | 51.63% | 51.97% | 3.44 | 96.50% |
| **Qwen3.8-27B** | `local_llm` | 39.89% | 49.86% | 53.04% | 61.61% | 65.40% | 5.81 | 98.25% |
| **qwen3.8-flash** | `api_llm` | 38.79% | 54.37% | 58.88% | 69.86% | **77.07%** | 7.68 | 98.15% |
| **Qwen4-35B-A3B** | `local_llm` | 38.68% | 52.72% | 56.14% | 66.47% | 72.54% | 7.14 | 97.90% |
| **Qwen3.6-35B-A3B** | `local_llm` | 34.58% | 45.71% | 48.64% | 58.42% | 64.30% | 7.09 | 94.20% |
| **MiniCPM5-15B-A2.5B** | `local_llm` | 29.87% | 40.61% | 43.21% | 53.03% | 59.38% | 7.91 | 89.85% |
| **Nemotron-3.5-Rerank-8B** | `reranker` | 25.58% | 48.43% | 52.26% | 66.56% | 75.54% | 10.00 | 100.00% |
| **Qwen3-Reranker-8B** | `reranker` | 25.27% | 46.01% | 49.89% | 64.35% | 73.79% | 10.00 | 100.00% |
| **KaLM-Reranker-V1-Large-R2** | `reranker` | 24.69% | 44.24% | 48.71% | 63.56% | 73.28% | 10.00 | 100.00% |
| **Nemotron-3.5-Embed-8B** | `embedding` | 23.34% | 42.67% | 47.51% | 60.76% | 70.32% | 10.00 | 100.00% |
| **gemma-4-E4B-it** | `local_llm` | 23.33% | 24.67% | 25.74% | 28.86% | 28.47% | 2.97 | 98.05% |
| **Qwen3-Embedding-8B** | `embedding` | 22.58% | 42.02% | 46.10% | 59.05% | 68.64% | 10.00 | 100.00% |
| **jina-embeddings-v5-text-small** | `embedding` | 21.35% | 37.11% | 40.96% | 54.71% | 64.97% | 10.00 | 100.00% |
| **BM25** (`k1=1.2, b=0.75`) | `bm25` | 13.99% | 22.12% | 23.40% | 35.07% | 45.34% | 10.00 | 100.00% |

See [docs/metrics.md](docs/metrics.md) for the complete evaluation scheme (`F1@10`, `F1@Avg-K`, `Oracle-K F1 / R-Precision`, `nDCG@10`, `Recall@10`, `Avg. K` vs `Avg. Gold K`, and PR curves with Iso-F1 contours), [docs/latest/index.html](docs/latest/index.html) for the standalone visual showcase, and [docs/analysis/README.md](docs/analysis/README.md) for the reproducible offline analysis batch (`test16-20261212`, covering all 32,000 executions and 1,800 annotated trajectories / 44,738 steps).

---

## Consolidated Self-Contained Dataset (`dci_bench_v1`)

All **20 tasks (10 domains × EN/ZH)** are consolidated under a self-contained suite directory (e.g., `eval_data/dci_bench_v1/`). Point the CLI or Python API to your local dataset directory via `DCI_DATA_ROOT` or `--data-root`:

```bash
export DCI_DATA_ROOT=/path/to/dci_bench_v1
```

| Split | Queries / Task | Total Executions (20 Tasks × Lite/Full) |
| :--- | ---: | ---: |
| `smoke` (subset of `dev`) | 1 | 40 |
| `dev` | 10 | 400 |
| `test` | 50 | 2,000 |

---

## Environment Setup

### Tested Core Package Versions

| Component | Package / Runtime | Tested Version | Notes |
| :--- | :--- | :--- | :--- |
| Core runtime | `python` | `3.11.16` | Requires `>=3.10` |
| Sandbox bridge | `nodejs` | `24.19.0` | Required for LLM agent sandbox runtime |
| Harness & scoring | `inspect-ai` / `openai` / `pydantic` / `anyio` | `0.3.260` / `3.6.0` / `2.13.5` / `4.14.2` | Agent execution & API client |
| Data & utilities | `jsonschema` / `pyarrow` / `numpy` / `pytest` | `4.26.0` / `25.0.1` / `2.4.6` / `9.2.0` | Core schemas, tables, offline analysis, and tests |
| Neural baselines (optional) | `torch` / `transformers` / `sentence-transformers` / `datasets` | `2.13.0` / `5.16.1` / `6.0.0` / `5.0.1` | Embedding & reranker baselines |
| Local LLM serving (optional) | `vllm` | `0.19.1` (Gemma-4 / Qwen3.x) or `0.35.0rc1` (`torch 2.14.0`, `transformers 5.25.0`, `flashinfer-python 0.7.6` for Qwen4 / MiniCPM5 MoE) | Separate serving env if needed |

### Create & Activate Environment

```bash
# 1. Create and activate the Conda environment
conda create -n dci-bench python=3.11 -y
conda activate dci-bench

# Optional: Node.js 24 is required for the LLM agent sandbox runtime bridge
conda install -c conda-forge "nodejs>=24,<25" -y

# 2. Install dci-bench and core evaluation/analysis/test dependencies
pip install -e ".[analysis,test]"
pip install inspect-ai==0.3.260 openai==3.6.0 pydantic==2.13.5 anyio==4.14.2 numpy==2.4.6

# Optional: dependencies for neural embedding & reranker baselines
pip install torch==2.13.0 transformers==5.16.1 sentence-transformers==6.0.0 datasets==5.0.1
```

> [!NOTE]
> Set `DCI_DATA_ROOT` to your local `dci_bench_v1` directory before running commands. If neural baselines or local vLLM servers live in separate Conda environments, override them with `DCI_NEURAL_PYTHON=/path/to/env/bin/python` or `DCI_SERVING_ENV=/path/to/serving-env`.

---

## Quickstart (Cell-by-Cell MTEB-Style CLI & Python API)

### 1. Inspect Registry & Completion Matrix

```bash
conda activate dci-bench
export DCI_DATA_ROOT=/path/to/dci_bench_v1

# List all 20 tasks, 13 built-in models, and any configured remote API models
python -m dci_bench --list-tasks --list-models

# View the model x task test completion matrix under results/runs/
python -m dci_bench --status --split test
```

### 2. Run Cell-by-Cell (1×1, 1×N, or N×1; Existing Sealed Cells Auto-Skip)

```bash
# Single model, selected tasks (1 x N)
python -m dci_bench --models Qwen3-Embedding-8B --tasks enterprise_zh scientific_zh --split test --execute

# Multiple baseline models on one task (N x 1)
python -m dci_bench --models BM25 Qwen3-Embedding-8B jina-embeddings-v5-text-small --tasks scientific_zh --split test --execute

# Local LLM on 4 x RTX 5090 (Frozen RootFS sandbox enabled automatically)
python -m dci_bench --models gemma-4-31B-it --tasks enterprise_zh scientific_zh --split test --concurrency 8 --execute

# Aggregate all completed cells into Markdown, JSON, and PR+Iso-F1 SVGs
python -m dci_bench --report --split test --report-dir results/reports/current
```

Python interface:

```python
from dci_bench import DCIBench, get_task, get_model

evaluation = DCIBench(tasks=["enterprise_zh", "scientific_zh"])
summary = evaluation.run("Qwen3-Embedding-8B", split="test")
```

### 3. Remote API Models (`openai` / `dashscope` / `deepseek` / `zhipu` / `google`)

Remote vendor APIs and OpenAI-compatible relays are configured in the gitignored `configs/api/local.json` (or override via `DCI_API_CONFIG`), modeled after [configs/api/local.example.json](configs/api/local.example.json). Built-in adapters include `openai-chat-completions`, `openai-responses`, and `google-chat-completions` (with thought-signature replay and seed stripping for Gemini, `thinking.type` controls for Zhipu, and non-strict streaming support for DeepSeek); see [docs/model_adapters.md](docs/model_adapters.md) and [docs/benchmark.md](docs/benchmark.md) for provider details.

```bash
# 1. Create and lock down local API config (API keys never leak into run manifests)
cp configs/api/local.example.json configs/api/local.json
chmod 600 configs/api/local.json

# 2. Verify endpoint connectivity, warmup, and synthetic sandbox harness probe
python scripts/serving/check_api_model.py --model deepseek-reasoner --dry-run
python scripts/serving/check_api_model.py --model deepseek-reasoner

# 3. Debug slice (--max-queries writes isolated output under results/runs/_debug/<model>/)
python -m dci_bench --model gpt-6-luna --tasks scientific_zh --split test --tiers lite --max-queries 5 --concurrency 4 --execute

# 4. Run full test split cell-by-cell
python -m dci_bench --model gpt-5 --test-split --concurrency 4 --execute
```

---

## Offline Experiment Analysis & Interactive Portal (`dci_bench.analysis`)

The read-only offline analysis suite (`python -m dci_bench.analysis`) consumes sealed run cells, frozen task data, and archived step annotations without issuing model requests or mutating datasets. Across **modules A–H** (return-window truncation, tool/operation usage, step intents & inter-annotator reliability, evidence exposure, task/scale/translation strata, efficiency/failures/Pareto frontier, model complementarity/RRF fusion, and benchmark/annotation diagnostics), it produces **8 static SVG charts**, Markdown/CSV/JSON tables, a self-contained single-file interactive HTML portal (`index.html`), and a scriptless `reader.html` view:

```bash
analysis=results/analysis
batch="$analysis/test16-20261212"

# Inspect, recompute, merge against a prior batch, validate, and export the portal
python -m dci_bench.analysis status --analysis-dir "$batch"
python -m dci_bench.analysis run --analysis-dir "$batch" --workers 4
python -m dci_bench.analysis merge --analysis-dir "$batch" --previous "$analysis/pilot-20261211"
python -m dci_bench.analysis validate --analysis-dir "$batch"
python -m dci_bench.analysis export-portal --analysis-dir "$batch" --previous "$analysis/pilot-20261211"

# Initialize a new study batch and reuse matching sealed annotations
python -m dci_bench.analysis snapshot --models gpt-6-luna gpt-6.1-terra BM25 Qwen3-Embedding-8B \
  --tasks argumentation_en enterprise_en web_en --split test \
  --out "$analysis/example-three-tasks" --cache-dir "$analysis/_cache"
python -m dci_bench.analysis plan --analysis-dir "$analysis/example-three-tasks" --workers 3 --sample-queries 5 --seed 42
python -m dci_bench.analysis reuse-annotations --analysis-dir "$analysis/example-three-tasks" --previous "$batch"
```

See [docs/analysis/README.md](docs/analysis/README.md) for the full CLI workflow, annotation/amendment import steps, and Playwright/release verification commands.

---

## Repository Structure

```text
dci_bench/              # Core package (tasks/, models/, backends/, agents/, protocol/,
                        #   scoring/, results/, runtime/, data/, analysis/, runner.py, evaluation.py, cli.py)
configs/                # Benchmark config (benchmark.json), API example (api/local.example.json), runtime/
scripts/
  eval/                 # BM25, neural baselines, LLM & code evaluation entrypoints
  serving/              # Unified vLLM 5090 launcher & API/kernel/harness probes
  runtime/              # Frozen Debian 13 RootFS build & verification tools
  data/                 # Suite consolidation & pool preparation
  analysis/             # Report aggregation & legacy migration
results/
  runs/<model>/<split>/<task>/<tier>/   # Canonical sealed cell outputs
  reports/current/                      # Main comparison report & PR+Iso-F1 SVGs
  analysis/                             # Archived offline analysis batches (e.g., test16-20261212)
  frozen-runtime/                       # Frozen RootFS release-v2 bundle
tests/                  # Organized by analysis/, models/, runner/, runtime/, scoring/, tasks/
docs/                   # Active specs, metrics, model_adapters.md, analysis/, and latest/ showcase
```
