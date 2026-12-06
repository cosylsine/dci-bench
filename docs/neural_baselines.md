# Neural & Lexical Baselines

DCI-Bench evaluates non-agentic baselines directly on the exact same per-query frozen candidate pools (`Lite 200` and `Full 1,000`) used by LLM agents.

## Registered Baseline Models

| Name | Kind | Weights / Implementation | Conda Python Env |
| :--- | :--- | :--- | :--- |
| `BM25` | `bm25` | CPU BM25 (`k1=1.2, b=0.75`, Unicode + CJK bigrams) | `dci-bench` (`DCI_BENCH_PYTHON`) |
| `Qwen3-Embedding-8B` | `embedding` | Local checkpoint (`<MODELS_DIR>/Qwen3-Embedding-8B`) | Neural env (`DCI_NEURAL_PYTHON`) |
| `jina-embeddings-v5-text-small` | `embedding` | Local checkpoint (`<MODELS_DIR>/jina-embeddings-v5-text-small`) | Neural env (`DCI_NEURAL_PYTHON`) |
| `Nemotron-3.5-Embed-8B` | `embedding` | Local checkpoint (`<MODELS_DIR>/Nemotron-3.5-Embed-8B-BF16`) | Neural env (`DCI_NEURAL_PYTHON`) |
| `KaLM-Reranker-V1-Large-R2` | `reranker` | Local checkpoint (`<MODELS_DIR>/KaLM-Reranker-V1-Large-R2`) | KaLM reranker env (`DCI_KALM_PYTHON`) |
| `Qwen3-Reranker-8B` | `reranker` | Local checkpoint (`<MODELS_DIR>/Qwen3-Reranker-8B`) | Neural env (`DCI_NEURAL_PYTHON`) |
| `Nemotron-3.5-Rerank-8B` | `reranker` | Local checkpoint (`<MODELS_DIR>/Nemotron-3.5-Rerank-8B-BF16`) | Neural env (`DCI_NEURAL_PYTHON`) |

> Local checkpoint paths can be configured in `dci_bench/models/registry.py` (or via `register_model(ModelSpec(...))`), and separate GPU Python environments can be set with `DCI_NEURAL_PYTHON` / `DCI_KALM_PYTHON`.

## Running Cell-by-Cell

```bash
conda activate dci-bench
export DCI_DATA_ROOT=/path/to/dci_bench_v1

# Complete missing 2 tasks for Qwen3-Embedding-8B
python -m dci_bench --models Qwen3-Embedding-8B --tasks enterprise_zh scientific_zh --split test --execute

# Run all 20 tasks for a new neural baseline across 4 GPUs with custom per-GPU batch sizes
python -m dci_bench --models jina-embeddings-v5-text-small --tasks all --split test --gpus 0,1,2,3 --doc-batch-size 16 --query-batch-size 32 --execute

# Run multiple baselines on a single task
python -m dci_bench --models BM25 Qwen3-Embedding-8B Nemotron-3.5-Embed-8B --tasks scientific_zh --split test --execute
```

## Per-GPU Batch Size Options

Both `python -m dci_bench` (and `DCIBench.run(...)`) and `scripts/eval/run_neural_baselines.py` accept optional positive-integer per-GPU overrides (omitting them uses each model's registry defaults):

- `--doc-batch-size` (alias `--document-batch-size`): per-GPU document batch size.
- `--query-batch-size`: per-GPU query batch size.

How these map per model family:

- **Embedding models** (`Qwen3-Embedding-8B`, `jina-embeddings-v5-text-small`, `Nemotron-3.5-Embed-8B`):
  - `--doc-batch-size` controls per-GPU document encoding batch size during indexing (registry defaults: `1` for `Qwen3-Embedding-8B` and `Nemotron-3.5-Embed-8B`, `8` for `jina-embeddings-v5-text-small`).
  - `--query-batch-size` controls per-GPU query encoding batch size during scoring (registry default: `1`).
- **Two-stage encoder-decoder reranker** (`KaLM-Reranker-V1-Large-R2`):
  - `--doc-batch-size` controls per-GPU document encoder batch size (registry default: `8`).
  - `--query-batch-size` controls per-GPU decoder `score_batch_size` per query (registry default: `8`).
- **Cross-encoder rerankers** (`Qwen3-Reranker-8B`, `Nemotron-3.5-Rerank-8B`):
  - Scoring runs a single `(query, document)` forward pass (`score_batch_size`, registry default: `4`). When `--doc-batch-size` is specified it takes precedence over `--query-batch-size` to bound 8192-token sequence memory; passing `--query-batch-size` alone also updates `score_batch_size`.
