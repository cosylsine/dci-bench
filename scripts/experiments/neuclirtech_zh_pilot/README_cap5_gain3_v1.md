# NeuCLIRTech cap5 / gain3-priority pilot

This derivative keeps the original seed-42 dev10, test50 and smoke1 query IDs.
The original all-positive suite and its vector cache remain immutable.

- Source: the same human-translated Chinese title + description queries and CSL title + abstract documents.
- Keep `min(5, original_positive_count)` positives per query. Prefer gain 3, then gain 1; retain their original gains.
- Within a gain, order by SHA-256 of `cap5-gain3-v1|42|<query_id>|<original_doc_id>` and take the required prefix. Selection does not depend on KaLM scores.
- Exclude every unselected original positive from that query's Lite and Full pools.
- Fill remaining places with the highest KaLM similarity scores among documents outside the original positive set. These include judged-zero and unjudged documents; counts are recorded in the audit.
- Exact CPU search over the existing, validated embedding shards retains the top 1,066 documents plus original-positive scores. This is sufficient to fill both pools after exclusions. No model is loaded or encoded.
- Keep Lite200 strictly inside Full1000, preserve the original global document aliases and use the existing benchmark freeze/validation APIs.

The new frozen suite is:

```text
/mnt/afs2/202611/embedding_models/dci-bench/eval_data/neuclirtech_zh_pilot_20261201/cap5_gain3_v1/suite
```

Source metadata and document copies are in the sibling `source_inputs/` directory.
Reports, original/kept/excluded qrels, expanded rankings, input hashes and validation receipts are in:

```text
/mnt/afs/250010100/zxp/dci-bench/results/neuclirtech_zh_pilot_20261201/cap5_gain3_v1
```

CPU-only build/revalidation commands:

```bash
cd /mnt/afs/250010100/zxp/dci-bench
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090_kalm451/bin/python -B \
  scripts/experiments/neuclirtech_zh_pilot/build_cap5_pilot.py --execute
/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python -B \
  scripts/experiments/neuclirtech_zh_pilot/verify_cap5_visibility.py
```

The builder checks existing derivative artifacts before reusing them and refuses changed content. Running it without `--execute` prints the plan only. The visibility check exercises all 120 real query/tier workspaces, verifies the copied candidate files and checks that removed positives and host metadata are absent. Temporary workspaces are created and cleaned only inside the new results directory.

Pass the new suite path explicitly to evaluation runners; existing pilot runner defaults still identify the original all-positive suite. This derivative is a positive-sampled candidate-corpus experiment and its scores are not directly comparable with the all-positive version. No retrieval-model or LLM evaluation is part of these build commands.
