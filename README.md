# DCI-Bench

Benchmark for evaluating LLM **Direct Corpus Interaction (DCI)** capabilities — measuring how language models autonomously search, read, and rank evidence across raw document workspaces and code repositories without opaque vector-RAG abstractions.

- **Interactive Progress Showcase (standalone HTML)**: [docs/project-progress-20261129/index.html](docs/project-progress-20261129/index.html)
- **Full 16-Task Test Analysis Report**: [results/analysis/test16-round2-20261129/report.md](results/analysis/test16-round2-20261129/report.md)
- **CPU BM25 Test Baseline**: [results/BM25/benchmark-v2-test-runs/20261129-pos10-test16-cpu8/report.md](results/BM25/benchmark-v2-test-runs/20261129-pos10-test16-cpu8/report.md)

---

## Latest Evaluation Results (16 Active Tasks · `test` Split)

All models and the CPU BM25 baseline are evaluated on the exact same **800 unique `test` queries** (16 active tasks × 50 queries × 2 nested candidate tiers = **1,600 executions per system**, average 2.46 gold positives per query). Invalid/failed runs are scored `0.0` in all macro averages.

| System | Mean F1@10 ★ | Lite / Full F1@10 | Mean nDCG@10 | Mean Recall@10 | Avg Submitted Docs | Valid Rate |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** | **39.69%** | 39.93% / 39.46% | **61.69%** | **65.75%** | 5.79 | **98.00%** (1,568/1,600) |
| **Gemma-4-31B-it** | **40.69%** | 41.34% / 40.05% | 51.32% | 52.00% | 3.54 | 96.56% (1,545/1,600) |
| **Qwen3.6-35B-A3B** | **33.75%** | 34.34% / 33.15% | 57.82% | 63.96% | 7.08 | 93.19% (1,491/1,600) |
| **BM25** (`k1=1.2, b=0.75`) | **13.87%** | 14.31% / 13.43% | 36.08% | 46.40% | 10.00 | 100.00% (1,600/1,600) |

<details>
<summary>Breakdown by candidate tier (Lite 200 vs Full 1,000) with 95% paired-cluster bootstrap CIs</summary>

| System | Tier | Valid | F1@10 ★ (95% CI) | nDCG@10 (95% CI) | Recall@10 (95% CI) | Avg Submitted |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| Qwen3.8-27B | Lite 200 | 785/800 (98.12%) | **39.93%** [38.16, 41.66] | 62.63% [60.36, 64.89] | 66.86% [64.17, 69.37] | 5.86 |
| Qwen3.8-27B | Full 1000 | 783/800 (97.88%) | **39.46%** [37.68, 41.28] | 60.76% [58.42, 63.13] | 64.65% [62.12, 67.23] | 5.73 |
| Gemma-4-31B-it | Lite 200 | 775/800 (96.88%) | **41.34%** [39.16, 43.50] | 52.06% [49.50, 54.46] | 52.75% [50.02, 55.39] | 3.52 |
| Gemma-4-31B-it | Full 1000 | 770/800 (96.25%) | **40.05%** [37.88, 42.23] | 50.58% [48.05, 53.18] | 51.26% [48.53, 54.00] | 3.56 |
| Qwen3.6-35B-A3B | Lite 200 | 748/800 (93.50%) | **34.34%** [32.66, 36.05] | 59.25% [56.77, 61.72] | 65.67% [63.18, 68.32] | 7.12 |
| Qwen3.6-35B-A3B | Full 1000 | 743/800 (92.88%) | **33.15%** [31.31, 35.04] | 56.39% [53.90, 58.84] | 62.26% [59.65, 64.95] | 7.04 |
| BM25 | Lite 200 | 800/800 (100.00%) | **14.31%** [13.49, 15.14] | 36.94% [34.66, 39.33] | 47.80% [45.15, 50.59] | 10.00 |
| BM25 | Full 1000 | 800/800 (100.00%) | **13.43%** [12.61, 14.26] | 35.23% [32.89, 37.57] | 45.00% [42.30, 47.67] | 10.00 |

</details>

**Metric definition (`dci_bench.scoring.retrieval`)**: Models may submit 1–10 unique document IDs per query. **`F1@10` (primary metric) uses the actual returned document count $|P| \in [1, 10]$ as the Precision denominator** — i.e., $P = \text{TP}/|P|$, $R = \text{TP}/|G|$, $F_1@10 = 2\,\text{TP}/(|P|+|G|)$ — and is reported alongside `nDCG@10`, `Recall@10`, and mean submitted count.

---

## Document Benchmark Suite (`benchmark_v2_20261116_pos10_v1`)

The benchmark covers **10 domains × native English/Chinese sources (20 tasks prepared)** with 1–10 labelled positives per query, seed-42 equivalence-group split isolation, and strictly nested candidate pools (**Lite 200 ⊂ Full 1,000**) containing 100% of labelled positives.

| Split | Queries / Task | Total Executions (16 Active Tasks) | Total Executions (20 Tasks) |
| :--- | ---: | ---: | ---: |
| `smoke` (subset of `dev`) | 1 | 32 | 40 |
| `dev` | 10 | 320 | 400 |
| `test` | 50 | 1,600 | 2,000 |

- **16 Active Formal Test Tasks**: `argumentation_{en,zh}`, `enterprise_en`, `finance_{en,zh}`, `general_qa_{en,zh}`, `legal_{en,zh}`, `medical_{en,zh}`, `scientific_en`, `software_{en,zh}`, `web_{en,zh}`.
- **4 Tasks Under Source Replacement**: `encyclopedia_{en,zh}` (new MuSiQue / MIRACL-zh pools built and BM25-validated, awaiting suite integration), `scientific_zh`, and `enterprise_zh` (excluded from current macro scores due to keyword saturation on the original sources).

---

## Evaluation Protocol & Frozen Runtime

Document evaluation runs under the **`dci-document-pool-v3-unbudgeted`** contract with **`neutral-guardrails-v1`** and a **Frozen Debian 13 RootFS** sandbox (`dci-bwrap-frozen-ro-v1`):

- **Unbudgeted Autonomous Search**: No cumulative token budget or forced fixed-step termination; safety guards enforce `max_turns = 120`, `1,000,000` trajectory tokens, and `3,600s` per sample, with graceful finalization at 85% context capacity and up to one tool-free JSON repair turn.
- **Anti-Loop Guardrails & Receipts**: Per-turn status footer showing remaining turns/context; soft/hard repeat detection (2/4) and ping-pong detection (2/3); at least one nonempty host `read` receipt is required before submission (`bash` reads do not count as receipts).
- **Isolated Read-Only Execution**: Host orchestrator (Inspect AI + Pi-DCI + XML `<tool_call>` bridge recovery + hidden `qrels` scorer) stays on the host while every `bash` call runs inside network-disabled `bubblewrap` mounting the Frozen Debian 13 RootFS and per-query corpus read-only with an isolated `/scratch` workspace.
- **Local Serving Setup**: `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, and `gemma-4-31B-it` run on 4× RTX 5090 (BF16, TP=4, 65,536 context, `enable_thinking=true`, `temperature=1.0`, `top_p=0.95`) via vLLM.

---

## Quickstart

### 1. Unified CLI & Python API

```bash
PY=/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python

# Inspect tasks and built-in model presets
$PY -m dci_bench --list-tasks --list-models

# Print execution plan (default split: smoke; add --execute to run)
$PY -m dci_bench --model Qwen3.8-27B --tasks web_en legal_en --split dev

# Run CPU data & Frozen sandbox preflight without loading a GPU model
export DCI_RUNTIME_CONFIG="$PWD/configs/runtime/frozen-debian13.json"
export DCI_RUNTIME_BUNDLE="$PWD/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar"
$PY -m dci_bench --model Qwen3.8-27B --tasks web_en --split test --preflight-only

# Execute on 4× RTX 5090 (or add --resume to continue an interrupted run)
$PY -m dci_bench --model Qwen3.8-27B \
  --tasks argumentation_en argumentation_zh enterprise_en finance_en finance_zh \
          general_qa_en general_qa_zh legal_en legal_zh medical_en medical_zh \
          scientific_en software_en software_zh web_en web_zh \
  --split test --concurrency 8 --execute --output results/Qwen3.8-27B/my-test16
```

Python interface (`pip install -e .` also provides the `dci-bench` CLI):

```python
from dci_bench import DCIBench, get_tasks

evaluation = DCIBench(tasks=["web_en", "legal_en"])
summary = evaluation.run(
    model="Qwen3.8-27B",
    split="dev",
    output_folder="results/Qwen3.8-27B/python-dev",
)
```

### 2. Custom Serving Endpoints & CPU BM25 Baseline

For any already running OpenAI-compatible server, supply `--backend-manifest` (and `--prices` for remote APIs). To run the deterministic CPU BM25 baseline on the frozen suite:

```bash
$PY scripts/run_bm25_eval.py --split test --workers 8 \
  --output results/BM25/benchmark-v2-test-runs/custom-run
```

---

## Code Evaluation Track

DCI-Bench provides an independent **Code Retrieval Track** (`dci_bench.scoring.code` and `scripts/run_code_task.py`) supporting repository file metrics, span/line coverage, function/functional-evidence recall, and no-gold abstention:

```bash
# Offline CPU scoring example
python -m dci_bench.scoring --track code \
  --labels examples/code_retrieval/labels.json \
  --predictions examples/code_retrieval/predictions.json

# Online Pi mock-trace smoke check
python scripts/run_code_task.py \
  --queries examples/code_retrieval/online_queries.json \
  --labels examples/code_retrieval/labels.json --query-ids demo-trace \
  --mock-script examples/code_retrieval/mock_trace.json
```

---

## Reference Documentation

- [Benchmark v2 Execution Guide](docs/benchmark_v2.md)
- [Protocol Specification](docs/protocol.md)
- [Frozen Debian RootFS Runtime](docs/frozen_runtime.md)
- [Code Track Evaluation Contract](docs/code_evaluation.md)
- [Sampling Configuration](configs/benchmark_v2.json)
