# DCI-Bench

Benchmark for evaluating LLM **Direct Corpus Interaction (DCI)** capabilities — measuring how language models autonomously search, read, and rank evidence across raw document workspaces and code repositories without opaque vector-RAG abstractions.

- **Interactive Progress Showcase (standalone HTML)**: [docs/project-progress-20261130/index.html](docs/project-progress-20261130/index.html)
- **20-Task Suite & Cell-by-Cell Guide**: [docs/benchmark.md](docs/benchmark.md)
- **Evaluation Metrics & PR/Iso-F1 Scheme**: [docs/metrics.md](docs/metrics.md)
- **Neural & Lexical Baselines**: [docs/neural_baselines.md](docs/neural_baselines.md)
- **Aggregated Current Report**: [results/reports/current/report.md](results/reports/current/report.md)
- **Reproducible Experiment Analysis**: [docs/analysis/README.md](docs/analysis/README.md)

---

## Latest Evaluation Results (18 Published Test Tasks · Historical EN10/ZH8 Scope)

All models below were evaluated on the exact same **900 unique `test` queries** (18 tasks × 50 queries × 2 nested candidate tiers = **1,800 executions per system**, average 2.45 gold positives per query). Invalid/failed runs are scored `0.0` in macro averages. Two newly accepted Chinese tasks (`enterprise_zh`, `scientific_zh`) complete the 20-task suite (`eval_data/dci_bench_v1`) and are being backfilled cell-by-cell.

| System | Mean F1@10 ★ | Lite / Full F1@10 | Mean nDCG@10 | Mean Recall@10 | Avg. K | Valid Rate |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **Gemma-4-31B-it** | **42.19%** | 42.75% / 41.63% | 52.27% | 52.91% | 3.50 | 96.78% (1,742/1,800) |
| **Qwen3.8-27B** | 40.76% | 40.90% / 40.63% | **61.81%** | **65.70%** | 5.68 | 98.11% (1,766/1,800) |
| **Qwen3.6-35B-A3B** | 35.24% | 35.90% / 34.57% | 58.55% | 64.68% | 6.99 | 93.83% (1,689/1,800) |
| **BM25** (`k1=1.2, b=0.75`) | 14.03% | 14.58% / 13.49% | 35.77% | 46.25% | 10.00 | 100.00% (1,800/1,800) |

See [docs/metrics.md](docs/metrics.md) for the complete evaluation system (`F1@10`, `F1@Avg-K`, `Oracle-K F1 / R-Precision`, `nDCG@10`, `Recall@10`, `Avg. K` vs `Avg. Gold K`, and PR curves with Iso-F1 contours).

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
| Data & utilities | `jsonschema` / `pyarrow` / `numpy` / `pytest` | `4.26.0` / `25.0.1` / `2.4.6` / `9.2.0` | Core schemas, tables, and tests |
| Neural baselines (optional) | `torch` / `transformers` / `sentence-transformers` / `datasets` | `2.13.0` / `5.16.1` / `6.0.0` / `5.0.1` | Embedding & reranker baselines |
| Local LLM serving (optional) | `vllm` | `0.19.1` (Gemma-4 / Qwen3.x) or `0.35.0rc1` (`torch 2.14.0`, `transformers 5.25.0`, `flashinfer-python 0.7.6` for Qwen4 / MiniCPM5 MoE) | Separate serving env if needed |

### Create & Activate Environment

```bash
# 1. Create and activate the Conda environment
conda create -n dci-bench python=3.11 -y
conda activate dci-bench

# Optional: Node.js 24 is required for the LLM agent sandbox runtime bridge
conda install -c conda-forge "nodejs>=24,<25" -y

# 2. Install dci-bench and core evaluation dependencies
pip install -e ".[test]"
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

# List all 20 tasks and 13 built-in models
python -m dci_bench --list-tasks --list-models

# View the 13 x 20 test completion matrix under results/runs/
python -m dci_bench --status --split test
```

### 2. Run Cell-by-Cell (1×1, 1×N, or N×1; Existing Sealed Cells Auto-Skip)

```bash
# Single model, missing tasks (1 x N)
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

---

## Repository Structure

```text
dci_bench/              # Core package (tasks/, models/, scoring/, results/, runtime/, runner.py, cli.py)
scripts/
  eval/                 # BM25, neural baselines, LLM & code evaluation entrypoints
  serving/              # Unified vLLM 5090 launcher & kernel/harness probes
  runtime/              # Frozen Debian 13 RootFS build & verification tools
  data/                 # Suite consolidation & pool preparation
  analysis/             # Report aggregation & legacy migration
results/
  runs/<model>/<split>/<task>/<tier>/   # Canonical sealed cell outputs
  reports/current/                      # Main comparison report & PR+Iso-F1 SVGs
  frozen-runtime/                       # Frozen RootFS release-v2 bundle
tests/                  # Organized by scoring/, tasks/, models/, runner/, runtime/
docs/                   # Active specifications, metrics design, and progress showcase
```
