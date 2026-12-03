# DCI-Bench

Benchmark for evaluating LLM **Direct Corpus Interaction (DCI)** capabilities — measuring how language models autonomously search, read, and rank evidence across raw document workspaces and code repositories without opaque vector-RAG abstractions.

- **Interactive Progress Showcase (standalone HTML)**: [docs/project-progress-20261130/index.html](docs/project-progress-20261130/index.html)
- **Current 20-Task Data Suite**: [2026-12-03 assembly and acceptance](docs/benchmark20_20261203.md)
- **Full 18-Task Test Analysis Report**: [results/analysis/test18-round3-20261130/report.md](results/analysis/test18-round3-20261130/report.md)
- **CPU BM25 18-Task Test Baseline**: [results/analysis/test18-round3-20261130/bm25_report.md](results/analysis/test18-round3-20261130/bm25_report.md)

---

## Latest Evaluation Results (18 Active Tasks · `test` Split)

All models and the CPU BM25 baseline below were evaluated on the exact same **900 unique `test` queries** (18 tasks × 50 queries × 2 nested candidate tiers = **1,800 executions per system**, average 2.45 gold positives per query). Invalid/failed runs are scored `0.0` in all macro averages. These published results cover **10 English and 8 Chinese tasks**. The new 20-task data suite adds the two Chinese replacements; these historical scores remain 18-task results.

| System | Mean F1@10 ★ | Lite / Full F1@10 | Mean nDCG@10 | Mean Recall@10 | Avg Submitted Docs | Valid Rate |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **Gemma-4-31B-it** | **42.19%** | 42.75% / 41.63% | 52.27% | 52.91% | 3.50 | 96.78% (1,742/1,800) |
| **Qwen3.8-27B** | 40.76% | 40.90% / 40.63% | **61.81%** | **65.70%** | 5.68 | 98.11% (1,766/1,800) |
| **Qwen3.6-35B-A3B** | 35.24% | 35.90% / 34.57% | 58.55% | 64.68% | 6.99 | 93.83% (1,689/1,800) |
| **BM25** (`k1=1.2, b=0.75`) | 14.03% | 14.58% / 13.49% | 35.77% | 46.25% | 10.00 | 100.00% (1,800/1,800) |

<details>
<summary>Breakdown by candidate tier (Lite 200 vs Full 1,000) with 95% paired-cluster bootstrap CIs</summary>

| System | Tier | Valid | F1@10 ★ (95% CI) | nDCG@10 (95% CI) | Recall@10 (95% CI) | Avg Submitted |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| Gemma-4-31B-it | Lite 200 | 873/900 (97.00%) | 42.75% [40.58, 44.83] | 53.02% [50.51, 55.36] | 53.62% [51.06, 56.08] | 3.48 |
| Gemma-4-31B-it | Full 1000 | 869/900 (96.56%) | 41.63% [39.44, 43.68] | 51.51% [48.97, 53.89] | 52.20% [49.52, 54.67] | 3.51 |
| Qwen3.8-27B | Lite 200 | 883/900 (98.11%) | 40.90% [39.23, 42.65] | 62.54% [60.26, 64.70] | 66.62% [64.13, 69.06] | 5.73 |
| Qwen3.8-27B | Full 1000 | 883/900 (98.11%) | 40.63% [38.85, 42.40] | 61.09% [58.75, 63.39] | 64.77% [62.21, 67.22] | 5.63 |
| Qwen3.6-35B-A3B | Lite 200 | 847/900 (94.11%) | 35.90% [34.14, 37.62] | 60.00% [57.56, 62.34] | 66.33% [63.75, 68.85] | 7.02 |
| Qwen3.6-35B-A3B | Full 1000 | 842/900 (93.56%) | 34.57% [32.85, 36.29] | 57.10% [54.68, 59.51] | 63.02% [60.36, 65.55] | 6.96 |
| BM25 | Lite 200 | 900/900 (100.00%) | 14.58% [13.83, 15.38] | 36.73% [34.62, 38.96] | 48.01% [45.55, 50.62] | 10.00 |
| BM25 | Full 1000 | 900/900 (100.00%) | 13.49% [12.73, 14.31] | 34.80% [32.55, 37.05] | 44.48% [41.83, 47.09] | 10.00 |

</details>

CIs use 2,000 paired cluster multiplier bootstrap replicates (`seed=42`), recomputed over all 18 tasks. Overall CIs and all paired differences are in the full report; Lite and Full share query-group weights in the overall analysis. Mean submitted count averages valid samples within each task, then weights tasks and tiers equally.

**Metric definition (`dci_bench.scoring.retrieval`)**: Models may submit 1–10 unique document IDs per query. **`F1@10` (primary metric) uses the actual returned document count $|P| \in [1, 10]$ as the Precision denominator** — i.e., $P = \text{TP}/|P|$, $R = \text{TP}/|G|$, $F_1@10 = 2\,\text{TP}/(|P|+|G|)$ — and is reported alongside `nDCG@10`, `Recall@10`, and mean submitted count.

---

## Document Benchmark Suite (`benchmark_v2_20261203_20tasks_v1`)

The current data suite covers **10 domains × English/Chinese (20 tasks, EN10/ZH10)** with 1–10 retained labelled positives per query, seed-42 equivalence-group split isolation, and strictly nested candidate pools (**Lite 200 ⊂ Full 1,000**). `scientific_zh` uses the accepted NeuCLIRTech cap5/gain3-priority derivative; `enterprise_zh` uses the reviewed Hy-MT3 v2 translation of WixQA. Both retain explicit `translated` provenance. The original 18 task selections are unchanged.

| Split | Queries / Task | Total Executions (18 Active Tasks) | Total Executions (20 Tasks) |
| :--- | ---: | ---: | ---: |
| `smoke` (subset of `dev`) | 1 | 36 | 40 |
| `dev` | 10 | 360 | 400 |
| `test` | 50 | 1,800 | 2,000 |

- **18 Active Formal Test Tasks**: `encyclopedia_{en,zh}`, `argumentation_{en,zh}`, `enterprise_en`, `finance_{en,zh}`, `general_qa_{en,zh}`, `legal_{en,zh}`, `medical_{en,zh}`, `scientific_en`, `software_{en,zh}`, `web_{en,zh}`.
- **New Encyclopedia Sources**: `encyclopedia_en` uses MuSiQue (`encyclopedia_musique_ans_dev`, 2–4 positives); `encyclopedia_zh` uses MIRACL-zh (`encyclopedia_miracl_zh_dev`, 1–7 positives). Both are included in the frozen suite and formal test results.
- **Two Accepted Chinese Replacements**: `scientific_zh` preserves graded 1/3 labels and excludes unselected original positives from its cap5 pools. `enterprise_zh` preserves English candidates, qrels and parallel query groups. Their adoption completes the data suite; full 20-task model results have not yet been produced.

---

## Evaluation Protocol & Frozen Runtime

Document evaluation runs under the **`dci-document-pool-v3-unbudgeted`** contract with **`neutral-guardrails-v1`** and a **Frozen Debian 13 RootFS** sandbox (`dci-bwrap-frozen-ro-v1`):

- **Unbudgeted Autonomous Search**: No cumulative token budget or forced fixed-step termination; safety guards enforce `max_turns = 120`, `1,000,000` trajectory tokens, and `3,600s` per sample, with graceful finalization at 85% context capacity and up to one tool-free JSON repair turn.
- **Anti-Loop Guardrails & Receipts**: Per-turn status footer showing remaining turns/context; soft/hard repeat detection (2/4) and ping-pong detection (2/3); at least one nonempty host `read` receipt is required before submission (`bash` reads do not count as receipts).
- **Isolated Read-Only Execution**: Host orchestrator (Inspect AI + Pi-DCI + XML `<tool_call>` bridge recovery + hidden `qrels` scorer) stays on the host while every `bash` call runs inside network-disabled `bubblewrap` mounting the Frozen Debian 13 RootFS and per-query corpus read-only with an isolated `/scratch` workspace.
- **Local Serving Setup**: `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, and `gemma-4-31B-it` run on 4× RTX 5090 (BF16, TP=4, 65,536 context, `enable_thinking=true`, `temperature=1.0`, `top_p=0.95`) via vLLM.
- **Small-Model 18-Task Launchers**: `scripts/launch_benchmark18_minicpm5_5090.sh` (SGLang) and `scripts/launch_benchmark18_gemma4_e4b_5090.sh` (vLLM) run the published EN10/ZH8 test scope on 4× RTX 5090, with 1,800 Lite/Full executions per model and `--resume-run` recovery. See [launch commands and defaults](docs/benchmark_v2.md#small-model-test18).

---

## Quickstart

### 1. Unified CLI & Python API

```bash
PY=/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python
SUITE=/mnt/afs2/202611/embedding_models/dci-bench/eval_data/benchmark_v2_20261203_20tasks_v1

# Inspect tasks and built-in model presets
$PY -m dci_bench --list-tasks --list-models

# Print execution plan (default split: smoke; add --execute to run)
$PY -m dci_bench --model Qwen3.8-27B --suite "$SUITE" \
  --tasks encyclopedia_en encyclopedia_zh --split dev

# Run CPU data & Frozen sandbox preflight without loading a GPU model
export DCI_RUNTIME_CONFIG="$PWD/configs/runtime/frozen-debian13.json"
export DCI_RUNTIME_BUNDLE="$PWD/results/frozen-runtime/20261111-xaDmpt/release-v2/rootfs.tar"
$PY -m dci_bench --model Qwen3.8-27B --suite "$SUITE" \
  --tasks encyclopedia_en encyclopedia_zh --split test --preflight-only

# Execute on 4× RTX 5090 (or add --resume to continue an interrupted run)
$PY -m dci_bench --model Qwen3.8-27B --suite "$SUITE" \
  --tasks argumentation_en argumentation_zh encyclopedia_en encyclopedia_zh \
          enterprise_en finance_en finance_zh \
          general_qa_en general_qa_zh legal_en legal_zh medical_en medical_zh \
          scientific_en software_en software_zh web_en web_zh \
  --split test --concurrency 8 --execute --output results/Qwen3.8-27B/my-test18
```

Python interface (`pip install -e .` also provides the `dci-bench` CLI):

```python
from dci_bench import DCIBench, get_tasks

evaluation = DCIBench(tasks=["encyclopedia_en", "encyclopedia_zh"])
summary = evaluation.run(
    model="Qwen3.8-27B",
    split="dev",
    output_folder="results/Qwen3.8-27B/python-dev",
)
```

### 2. Custom Serving Endpoints & CPU BM25 Baseline

For any already running OpenAI-compatible server, supply `--backend-manifest` (and `--prices` for remote APIs). To run the deterministic CPU BM25 baseline on the frozen suite:

```bash
$PY scripts/run_bm25_eval.py --suite "$SUITE" --split test --workers 8 \
  --tasks argumentation_en argumentation_zh encyclopedia_en encyclopedia_zh \
          enterprise_en finance_en finance_zh general_qa_en general_qa_zh \
          legal_en legal_zh medical_en medical_zh scientific_en \
          software_en software_zh web_en web_zh \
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
