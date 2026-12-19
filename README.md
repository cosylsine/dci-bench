# DCI-Bench

Benchmark for evaluating LLM **Direct Corpus Interaction (DCI)** capabilities — measuring how language models autonomously search, read, and rank evidence across raw document workspaces and code repositories without opaque vector-RAG abstractions.

- **Interactive Progress Showcase (2026-12-19 · 24-System Standalone HTML)**: [docs/latest/index.html](docs/latest/index.html)
- **20-Task Suite & Cell-by-Cell Guide**: [docs/benchmark.md](docs/benchmark.md)
- **Evaluation Metrics & PR/Iso-F1 Scheme**: [docs/metrics.md](docs/metrics.md)
- **Neural & Lexical Baselines**: [docs/neural_baselines.md](docs/neural_baselines.md)
- **Model Adapters & Remote API Boundaries**: [docs/model_adapters.md](docs/model_adapters.md)
- **Protocol & Frozen Runtime**: [docs/protocol.md](docs/protocol.md) · [docs/frozen_runtime.md](docs/frozen_runtime.md)
- **Aggregated Current Report**: [results/analysis/test24-20261219-r2/aggregate/report.md](results/analysis/test24-20261219-r2/aggregate/report.md)
- **Reproducible Experiment Analysis (Modules A–H & Portal)**: [docs/analysis/README.md](docs/analysis/README.md)

---

## Latest Evaluation Results (20-Task Full Suite · 24 Systems)

All **24 systems** below (11 remote API agents, 6 local open-weight LLM agents, 3 rerankers, 3 embeddings, and BM25) were evaluated on the complete `dci_bench_v1` suite (**20 tasks**, 10 domains × EN/ZH) over the exact same **1,000 unique `test` queries** (20 tasks × 50 queries × 2 nested candidate tiers = **2,000 executions per system**, **48,000 executions total**, mean **2.52** gold positives per query). Invalid/failed executions are scored `0.0` in macro averages, while `Avg. K` is computed over valid outputs.

The [December 19 results](results/analysis/test24-20261219-r2/README.md) cover 47,166 valid submissions and 834 invalid submissions. Gemma 4 31B IT leads the six local models with 41.85% F1@10. The separate [dev seed comparison](results/analysis/test24-20261219-r2/delta/dev-seed.json) is excluded from the leaderboard.

| System | Kind | F1@10 ★ | F1@Avg-K | Oracle-K F1 | nDCG@10 | Recall@10 | Avg. K | Valid Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **gpt-6-luna** | `api_llm` | **48.40%** | 53.57% | 56.30% | 63.47% | 66.35% | 4.41 | 100.00% |
| **gpt-6.1-terra** | `api_llm` | 44.14% | **57.92%** | **61.53%** | **71.03%** | 76.79% | 6.69 | 100.00% |
| **qwen4-max** | `api_llm` | 43.94% | 55.72% | 59.54% | 69.28% | 75.15% | 6.37 | 99.85% |
| **deepseek-v4.1-flash-1017-max** | `api_llm` | 43.06% | 54.57% | 58.23% | 68.40% | 74.71% | 6.90 | 96.10% |
| **gemma-4-31B-it** | `local_llm` | 41.85% | 46.91% | 49.06% | 56.11% | 58.51% | 4.57 | 98.20% |
| **deepseek-v4.1-flash-1017-high** | `api_llm` | 41.54% | 54.63% | 58.69% | 69.43% | 76.06% | 7.16 | 99.05% |
| **deepseek-v4.1-flash-1017-low** | `api_llm` | 40.95% | 54.77% | 58.84% | 69.52% | 76.04% | 7.27 | 99.30% |
| **Qwen3.8-27B** | `local_llm` | 40.46% | 51.73% | 55.25% | 65.07% | 70.49% | 6.63 | 97.45% |
| **glm-5.3-flash-max** | `api_llm` | 40.25% | 53.46% | 57.64% | 67.95% | 74.22% | 7.16 | 98.90% |
| **glm-5.3-flash-high** | `api_llm` | 40.01% | 52.00% | 55.48% | 65.78% | 71.61% | 6.66 | 100.00% |
| **qwen3.8-flash** | `api_llm` | 38.79% | 54.37% | 58.88% | 69.86% | **77.07%** | 7.68 | 98.15% |
| **Qwen4-35B-A3B** | `local_llm` | 38.68% | 52.72% | 56.14% | 66.47% | 72.54% | 7.14 | 97.90% |
| **glm-5.3-flash-low** | `api_llm` | 38.25% | 48.33% | 51.77% | 60.44% | 64.73% | 6.15 | 99.00% |
| **deepseek-v4.1-flash-1214-high** | `api_llm` | 36.83% | 53.60% | 58.22% | 69.38% | 76.75% | 8.14 | 99.95% |
| **Qwen3.6-35B-A3B** | `local_llm` | 31.89% | 41.00% | 43.91% | 52.47% | 57.64% | 6.75 | 87.90% |
| **MiniCPM5-15B-A2.5B** | `local_llm` | 29.87% | 40.61% | 43.21% | 53.03% | 59.38% | 7.91 | 89.85% |
| **Nemotron-3.5-Rerank-8B** | `reranker` | 25.58% | 48.43% | 52.26% | 66.56% | 75.54% | 10.00 | 100.00% |
| **Qwen3-Reranker-8B** | `reranker` | 25.27% | 46.01% | 49.89% | 64.35% | 73.79% | 10.00 | 100.00% |
| **KaLM-Reranker-V1-Large-R2** | `reranker` | 24.69% | 44.24% | 48.71% | 63.56% | 73.28% | 10.00 | 100.00% |
| **Nemotron-3.5-Embed-8B** | `embedding` | 23.34% | 42.67% | 47.51% | 60.76% | 70.32% | 10.00 | 100.00% |
| **Qwen3-Embedding-8B** | `embedding` | 22.58% | 42.02% | 46.10% | 59.05% | 68.64% | 10.00 | 100.00% |
| **jina-embeddings-v5-text-small** | `embedding` | 21.35% | 37.11% | 40.96% | 54.71% | 64.97% | 10.00 | 100.00% |
| **gemma-4-E4B-it** | `local_llm` | 20.52% | 22.86% | 23.71% | 26.39% | 26.06% | 2.99 | 96.70% |
| **BM25** | `bm25` | 13.99% | 22.12% | 23.40% | 35.07% | 45.34% | 10.00 | 100.00% |

The [matched comparisons](results/analysis/test24-20261219-r2/delta/effort.json) cover both candidate pools. Moving from Low to Max improved F1@10 by 2.11 points for DeepSeek 1017 and 2.00 for GLM. DeepSeek gained most on questions with one reference document. GLM gained most on questions with several. Qwen4-Max ranked third, 0.20 points behind GPT-6.1 Terra.

The historical comparison of DeepSeek V4.1 Flash 1017 and 1214 uses High for both versions. The [paired comparison](results/analysis/test24-20261219-r2/delta/comparison.json) covers the same 2,000 query and pool combinations. One 1214 execution reached the context limit and scored zero. Of the [23 initially invalid 1017 runs](results/analysis/test18-20261214-r2/delta/deepseek-failures.csv), [four confirmed disk failures](results/analysis/test18-20261214-r2/delta/disk4.json) were rerun once each. All four produced valid results. The other 19 count as zero. `glm-5.3-flash-high` combines 1,963 valid WX runs and 37 TokenPlus runs covering 31 missing and six invalid WX runs. [Sample provenance](results/runs/glm-5.3-flash/provenance.json) records which result was used for each query and tier.

**December 19 trajectory analysis** · [Tool use and intent](results/analysis/test24-20261219-r2/reports/latest/reader.html) · [Trajectory comparison](results/analysis/test24-20261219-r2/trajectory-styles/report.html) · [Trajectory outcomes](results/analysis/test24-20261219-r2/trajectory-outcomes/report.html)

See [docs/metrics.md](docs/metrics.md) for the complete evaluation scheme (`F1@10`, `F1@Avg-K`, `Oracle-K F1 / R-Precision`, `nDCG@10`, `Recall@10`, `Avg. K` vs `Avg. Gold K`, and PR curves with Iso-F1 contours), [docs/latest/index.html](docs/latest/index.html) for the standalone visual showcase, and [docs/analysis/README.md](docs/analysis/README.md) for the reproducible offline analysis batch (`test24-20261219-r2`, covering all 48,000 executions and 3,400 annotated trajectories / 100,633 steps).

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

# Group completed systems by type and list missing tasks for partial results.
# Add --model NAME to check a specific model, including one with no completed cells.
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

# Reproduce the 24-system comparison using the published selection
python -m dci_bench --report --split test --output-root results/runs/_releases/test24-20261219-r2 --report-dir results/reports/recomputed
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
batch="$analysis/test24-20261219-r2"

# Inspect, recompute, merge against a prior batch, validate, and export the portal
python -m dci_bench.analysis status --analysis-dir "$batch"
python -m dci_bench.analysis run --analysis-dir "$batch" --workers 4
python -m dci_bench.analysis merge --analysis-dir "$batch" --previous "$analysis/test24-20261217"
python -m dci_bench.analysis validate --analysis-dir "$batch"
python -m dci_bench.analysis export-portal --analysis-dir "$batch" --previous "$analysis/test24-20261217"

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
  analysis/                             # Archived offline analysis batches (e.g., test24-20261219-r2)
  frozen-runtime/                       # Frozen RootFS release-v2 bundle
tests/                  # Organized by analysis/, models/, runner/, runtime/, scoring/, tasks/
docs/                   # Active specs, metrics, model_adapters.md, analysis/, and latest/ showcase
```
