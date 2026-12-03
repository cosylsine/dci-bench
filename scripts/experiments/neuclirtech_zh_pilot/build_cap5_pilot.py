#!/usr/bin/env python3
"""Derive an isolated cap-five pilot using completed KaLM vectors on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from build_kalm_pilot import (
    RAW, ROOT, SCRIPTS, SUITE as PARENT, TASK, SOURCE_FAMILY,
    distribution, write_json,
)
from dci_bench.data.benchmark_v2 import (
    _manifest_sha256, _prepare_query_eligibility, audit_benchmark_v2,
    prepare_benchmark_v2, sample_global_query_splits, sha256_file, stable_json_sha256,
)
from dci_bench.data.document_pools import build_source_identity, verify_document_pool_suite
from dci_bench.data.pipeline.retrieval import _sha256, dense_search
from dci_bench.data.workspace_builder import render_doc_markdown

DESTINATION = PARENT / "cap5_gain3_v1"
FROZEN = DESTINATION / "suite"
RESULTS = ROOT / "results/neuclirtech_zh_pilot_20261201/cap5_gain3_v1"
SOURCE_ID = "neuclirtech_zho_translated_cap5_gain3_kalm_pilot_v1"
SEED = 42
CAP = 5


def cap_positives(qid: str, gold: dict[str, int]) -> dict[str, int]:
    """Prefer grade 3; seeded hash ordering samples uniformly within a grade."""
    ranked = sorted(gold, key=lambda doc: (
        -gold[doc], hashlib.sha256(f"cap5-gain3-v1|{SEED}|{qid}|{doc}".encode()).hexdigest(), doc,
    ))
    return {doc: gold[doc] for doc in ranked[:CAP]}


def read_verified_shard(path: Path, texts: list[str], kind: str, index: int, identity: dict):
    """Check the original cache contract without loading a model or writing cache."""
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata"].item()))
        vectors = np.asarray(payload["vectors"], dtype="float32")
    expected = {
        "schema_version": "dci-embedding-cache-shard-v1", "identity": identity,
        "identity_hash": _sha256(identity), "kind": kind, "shard_index": index,
        "text_hash": _sha256({"kind": kind, "texts": texts}), "count": len(texts),
    }
    for key, value in expected.items():
        if metadata[key] != value:
            raise ValueError(f"Cache mismatch: {path}: {key}")
    if (vectors.ndim != 2 or vectors.shape[0] != len(texts)
            or list(vectors.shape) != metadata["shape"] or not np.isfinite(vectors).all()
            or _sha256(vectors.tobytes()) != metadata["vector_sha256"]):
        raise ValueError(f"Corrupt cached vectors: {path}")
    return vectors, {"path": str(path), "metadata": metadata}


def expanded_rankings(doc_ids, documents, queries, original_gold, saved):
    """Scan immutable vector shards, retaining an exact global ranked prefix."""
    top_k = 1000 + max(len(original_gold[qid]) for qid in queries)
    retrieval = saved["identity"]
    config = retrieval["embedding_config"]
    cache_identity = {
        "config": config, "weight_identity": retrieval["model_weights_sha256"],
        "model_identity": {
            "model_path": str(Path(config["model_path"]).resolve()),
            "weight_identity": retrieval["model_weights_sha256"],
            "tokenizer_identity": retrieval["tokenizer_sha256"],
            "model_config_identity": retrieval["model_config_sha256"],
        },
        "shard_size": retrieval["cache_shard_size"],
    }
    namespace = PARENT / "kalm_embedding_cache/shards" / _sha256(cache_identity)
    identity = dict(parent_rankings_sha256=saved["rankings_sha256"],
                    cache_identity=cache_identity, top_k=top_k,
                    doc_ids_sha256=stable_json_sha256(doc_ids),
                    query_ids=list(queries), queries_sha256=stable_json_sha256(queries))
    path = RESULTS / "expanded_rankings.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["identity"] != identity or cached["rankings_sha256"] != stable_json_sha256(cached["queries"]):
            raise ValueError("Expanded ranking identity mismatch")
        return cached
    qvectors, qreceipt = read_verified_shard(
        namespace / "query-00000000.npz", list(queries.values()), "query", 0, cache_identity)
    position = {doc: index for index, doc in enumerate(doc_ids)}
    best = {qid: [] for qid in queries}
    gold_scores = {qid: {} for qid in queries}
    receipts = [qreceipt]
    shard_size = retrieval["cache_shard_size"]
    paths = sorted(namespace.glob("document-*.npz"))
    if len(paths) != (len(doc_ids) + shard_size - 1) // shard_size:
        raise ValueError("Incomplete document shard cache")
    for index, start in enumerate(range(0, len(doc_ids), shard_size)):
        ids = doc_ids[start:start + shard_size]
        vectors, receipt = read_verified_shard(
            namespace / f"document-{index:08d}.npz", [documents[d] for d in ids],
            "document", index, cache_identity)
        known = set(ids)
        local_gold = {q: {d: g for d, g in original_gold[q].items() if d in known} for q in queries}
        local = dense_search(qvectors, vectors, ids, query_ids=list(queries), top_k=top_k,
                             qrels=local_gold, chunk_size=shard_size, normalize=False, search_device="cpu")
        for qid, row in local.items():
            combined = best[qid] + [(d, row["scores"][d]) for d in row["ranked_doc_ids"]]
            best[qid] = sorted(combined, key=lambda pair: (-pair[1], position[pair[0]]))[:top_k]
            gold_scores[qid].update({d: row["scores"][d] for d in local_gold[qid]})
        receipts.append(receipt)
        if index % 10 == 0 or index == len(paths) - 1:
            print(f"[CPU search] shards {index + 1}/{len(paths)}", flush=True)
    rankings = {}
    largest_delta = 0.0
    matching_prefixes = 0
    for qid, pairs in best.items():
        scores = {**gold_scores[qid], **dict(pairs)}
        rankings[qid] = dict(ranked_doc_ids=[d for d, _ in pairs], scores=scores)
        old = saved["queries"][qid]
        matching_prefixes += rankings[qid]["ranked_doc_ids"][:1000] == old["ranked_doc_ids"]
        for doc, value in old["scores"].items():
            if doc in scores:
                delta = abs(value - scores[doc])
                largest_delta = max(largest_delta, delta)
                if delta > 1e-5:
                    raise ValueError(f"Original KaLM score not reproduced: {qid}/{doc}")
    result = dict(identity=identity, queries=rankings, rankings_sha256=stable_json_sha256(rankings),
                  cache_receipts=receipts, inference_executed=False, search_device="cpu",
                  parent_top1000_exact_matches=matching_prefixes, parent_max_score_delta=largest_delta)
    write_json(path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(parent=str(PARENT), output=str(FROZEN), cap=CAP,
                              positive_priority="gain descending, seeded SHA-256 within grade",
                              seed=SEED, device="CPU cached vectors only"), indent=2))
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    parent_manifest = json.loads((PARENT / "benchmark-manifest.json").read_text())
    parent_audit = audit_benchmark_v2(PARENT, task_ids=[TASK])
    parent_meta = PARENT / "source_inputs/kalm-full/metadata" / TASK
    input_paths = [PARENT / name for name in ("manifest.json", "benchmark-manifest.json", "config.json")]
    input_paths += sorted(parent_meta.glob("*.json")) + [parent_meta / "queries.jsonl"]
    input_paths += sorted((PARENT / "tasks" / TASK).glob("*/metadata/*/*.json"))
    before = {str(p): sha256_file(p) for p in input_paths}
    write_json(RESULTS / "parent_inputs.json", before)
    source_manifest = json.loads((RAW / "source_manifest.json").read_text())
    for item in source_manifest["files"]:
        if sha256_file(RAW / item["path"]) != item["sha256"]:
            raise ValueError(f"Raw input changed: {item['path']}")
    rows = [json.loads(line) for line in (parent_meta / "queries.jsonl").read_text().splitlines()]
    raw_gold = json.loads((parent_meta / "raw_all_grade_qrels.json").read_text())
    original_gold = {q: {d: g for d, g in gold.items() if g > 0} for q, gold in raw_gold.items()}
    if original_gold != json.loads((parent_meta / "original_qrels.json").read_text()):
        raise ValueError("Parent positive labels differ from original judgments")
    capped = {qid: cap_positives(qid, gold) for qid, gold in original_gold.items()}
    removed = {qid: {d: g for d, g in gold.items() if d not in capped[qid]}
               for qid, gold in original_gold.items()}
    eligible, excluded, overflow = _prepare_query_eligibility(rows, capped, max_positive_count=CAP)
    if excluded or overflow or len(eligible) != len(rows):
        raise ValueError("Capping unexpectedly changed eligible queries")
    splits = sample_global_query_splits(
        {TASK: eligible}, source_context_by_task={TASK: dict(source_id=SOURCE_ID, source_family=SOURCE_FAMILY)},
        seed=SEED)[TASK]
    if splits != parent_manifest["tasks"][TASK]["query_ids"]:
        raise ValueError("Parent query splits changed")
    selected = sorted(set(splits["dev"]) | set(splits["test"]))
    queries = {r["_id"]: r["text"] for r in rows if r["_id"] in selected}
    selection = {qid: dict(original=original_gold[qid], kept=capped[qid], excluded=removed[qid]) for qid in capped}
    write_json(RESULTS / "positive_selection.json", selection)
    saved = json.loads((parent_meta / "kalm_full_corpus_rankings.json").read_text())
    if saved["rankings_sha256"] != stable_json_sha256(saved["queries"]):
        raise ValueError("Parent ranking seal mismatch")
    reverse = json.loads((parent_meta / "source_doc_ids.json").read_text())
    mapping = {original: alias for alias, original in reverse.items()}
    doc_ids = sorted(mapping, key=lambda d: d.encode("utf-8"))
    if stable_json_sha256(doc_ids) != saved["identity"]["document_ids_sha256"]:
        raise ValueError("Original document vector order mismatch")
    if stable_json_sha256(queries) != saved["identity"]["queries_sha256"]:
        raise ValueError("Original query vectors mismatch")
    documents = {}
    with gzip.open(RAW / "csl/data/csl.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            documents[str(row["doc_id"])] = render_doc_markdown(row["title"], row["abstract"])
    if set(documents) != set(doc_ids):
        raise ValueError("Raw corpus inventory changed")
    print(f"[inputs] parent verified; {len(selected)} queries; {len(doc_ids)} cached documents", flush=True)
    expanded = expanded_rankings(doc_ids, documents, queries, original_gold, saved)
    rankings = expanded["queries"]
    position = {doc: index for index, doc in enumerate(doc_ids)}
    records, union = {}, set()
    for qid in selected:
        row, kept = rankings[qid], capped[qid]
        negative_ranking = [d for d in row["ranked_doc_ids"] if d not in original_gold[qid]]
        negatives = negative_ranking[:1000 - len(kept)]
        if len(negatives) != 1000 - len(kept):
            raise ValueError(f"Insufficient ranked negatives: {qid}")
        chosen = sorted([*kept, *negatives], key=lambda d: (-row["scores"][d], position[d]))
        union.update(chosen)
        records[qid] = dict(query_id=qid, candidate_doc_ids=[mapping[d] for d in chosen],
                            candidate_original_doc_ids=chosen, candidate_scores=[row["scores"][d] for d in chosen],
                            ordering="scored", num_docs=1000,
                            audit=dict(positive_count=len(kept), excluded_positive_count=len(removed[qid]),
                                       positive_policy="cap5-gain3-v1", negative_policy="highest KaLM scores excluding ALL original positives",
                                       seed=SEED, selected_doc_ids=chosen))
    full, lite = DESTINATION / "source_inputs/full", DESTINATION / "source_inputs/lite"
    corpus = full / "workspaces" / TASK / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)

    def write_document(doc):
        alias, body = mapping[doc], documents[doc].encode("utf-8")
        path = corpus / f"{alias}.md"
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError(f"Changed cap5 document: {path}")
        else:
            with path.open("xb") as handle:
                handle.write(body)
        return f"workspaces/{TASK}/corpus/{alias}.md", dict(
            alias=alias, original_id=doc, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())

    inventory = {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for index, (path, row) in enumerate(executor.map(write_document, sorted(union)), 1):
            inventory[path] = row
            if index % 10000 == 0:
                print(f"[materialized] {index}/{len(union)}", flush=True)
    identity = build_source_identity(
        task=TASK, corpus_ids=doc_ids, query_ids=[r["_id"] for r in eligible], source_doc_ids=reverse,
        qrels=capped, query_records=eligible,
        corpus_file_hashes={r["alias"]: r["sha256"] for r in inventory.values()})
    policy = dict(version="cap5-gain3-v1", max_positives=CAP, seed=SEED,
                  grade_priority=[3, 1], within_grade="ascending SHA256('cap5-gain3-v1|42|<qid>|<original_doc_id>'), then original_doc_id",
                  preserve_original_gain=True, exclude_unselected_positives_from_each_query=True,
                  negatives="highest KaLM full-corpus scores excluding all original positives; unjudged treated as nonrelevant",
                  parent_suite=str(PARENT), parent_manifest_sha256=before[str(PARENT / "benchmark-manifest.json")],
                  capped_qrels_sha256=stable_json_sha256(capped), selection_sha256=stable_json_sha256(selection))
    source = json.loads((parent_meta / "manifest.json").read_text())
    source.update(source_id=SOURCE_ID, source_inventory_sha256=stable_json_sha256(inventory), positive_sampling=policy)
    metadata = full / "metadata" / TASK
    values = dict(manifest=source, original_qrels=capped,
                  qrels={q: {mapping[d]: g for d, g in gold.items()} for q, gold in capped.items()},
                  source_doc_ids=reverse, doc_id_files={a: f"{a}.md" for a in reverse},
                  file_inventory=inventory, source_identity=identity,
                  candidate_pools=dict(pools=records, retriever="KaLM-embedding-multilingual-mini-instruct-v2_5",
                                       materialized_query_ids=selected))
    for name, value in values.items():
        write_json(metadata / f"{name}.json", value)
    query_path = metadata / "queries.jsonl"
    query_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in eligible)
    if query_path.exists():
        if query_path.read_text() != query_text:
            raise ValueError("Changed cap5 queries")
    else:
        with query_path.open("x") as handle:
            handle.write(query_text)
    write_json(lite / "metadata" / TASK / "manifest.json", {**source, "capacity": 200})
    write_json(lite / "metadata" / TASK / "source_identity.json", identity)
    config = json.loads((PARENT / "config.json").read_text())
    config.pop("query_eligibility", None)
    config["pilot"]["positives"] = "at most five per query, prefer gain3; exclude all unselected positives from candidate pool"
    config["pilot"]["positive_sampling"] = policy
    config["sources"][TASK]["candidates"][0]["source_id"] = SOURCE_ID
    config_path, catalog_path = SCRIPTS / "config_cap5_gain3_v1.json", SCRIPTS / "catalog_cap5_gain3_v1.json"
    write_json(config_path, config)
    write_json(catalog_path, dict(sources=[dict(source=SOURCE_ID, task=TASK, documents=len(doc_ids), queries=len(eligible),
                                               pools=[dict(capacity=1000, path=str(full)), dict(capacity=200, path=str(lite))])]))
    if not FROZEN.exists():
        manifest = prepare_benchmark_v2(output_dir=FROZEN, config_path=config_path, catalog_path=catalog_path, seed=SEED)
        if manifest["tasks"][TASK]["status"] != "ready":
            raise ValueError(manifest["tasks"][TASK])
        manifest.update(provenance="translated", pilot=config["pilot"])
        manifest["tasks"][TASK]["provenance"] = "translated"
        manifest["overall_sha256"] = _manifest_sha256(manifest)
        for name in ("manifest.json", "benchmark-manifest.json"):
            (FROZEN / name).write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    manifest = json.loads((FROZEN / "benchmark-manifest.json").read_text())
    if manifest["tasks"][TASK]["query_ids"] != splits or manifest["pilot"]["positive_sampling"] != policy:
        raise ValueError("Frozen splits or cap policy changed")
    audit = audit_benchmark_v2(FROZEN, task_ids=[TASK])
    write_json(RESULTS / "suite_audit.json", audit)
    verification, tier_ids, details = {}, {}, {}
    for tier, capacity in (("lite", 200), ("full", 1000)):
        pool = FROZEN / "tasks" / TASK / tier
        verification[tier] = verify_document_pool_suite(pool, task=TASK, verify_content_hashes=True)
        meta = pool / "metadata" / TASK
        pools = json.loads((meta / "candidate_pools.json").read_text())["pools"]
        frozen_gold = json.loads((meta / "original_qrels.json").read_text())
        if frozen_gold != {q: capped[q] for q in selected}:
            raise ValueError("Frozen qrels differ from sampled qrels")
        tier_ids[tier] = {}
        for qid in selected:
            original_ids = pools[qid]["candidate_original_doc_ids"]
            actual = set(original_ids)
            negatives = [d for d in rankings[qid]["ranked_doc_ids"] if d not in original_gold[qid]][:capacity - len(capped[qid])]
            expected = set(capped[qid]) | set(negatives)
            assert len(actual) == len(original_ids) == capacity and actual == expected
            assert not actual.intersection(removed[qid]) and 1 <= len(capped[qid]) <= CAP
            assert sum(g == 3 for g in capped[qid].values()) == min(CAP, sum(g == 3 for g in original_gold[qid].values()))
            tier_ids[tier][qid] = actual
            details.setdefault(qid, {})[tier] = dict(
                candidates=capacity, kept_positives=len(capped[qid]), excluded_positives=len(removed[qid]),
                excluded_positive_overlap=0, highest_score_negative_prefix_verified=True,
                judged_zero_negatives=sum(raw_gold[qid].get(d) == 0 for d in negatives),
                unjudged_negatives=sum(d not in raw_gold[qid] for d in negatives))
        print(f"[verified] {tier}: {len(selected)} queries, content hashes and negative ranking", flush=True)
    assert all(tier_ids["lite"][q] < tier_ids["full"][q] for q in selected)
    assert all(sha256_file(Path(p)) == digest for p, digest in before.items())
    profile = {}
    for split, ids in {**splits, "selected60": selected, "all110": list(capped)}.items():
        profile[split] = dict(distribution=distribution([len(capped[q]) for q in ids]),
                             original_positive_pairs=sum(len(original_gold[q]) for q in ids),
                             kept_positive_pairs=sum(len(capped[q]) for q in ids),
                             removed_positive_pairs=sum(len(removed[q]) for q in ids),
                             kept_gains=dict(Counter(g for q in ids for g in capped[q].values())))
    write_json(RESULTS / "content_verification.json", verification)
    write_json(RESULTS / "cap5_audit.json", dict(
        suite=str(FROZEN), policy=policy, splits=splits, parent_splits_unchanged=True,
        profile=profile, per_query=details, nested=True, retained_positive_coverage=1.0,
        parent_inputs_unchanged=True, parent_audit=parent_audit, audit=audit,
        inference_executed=False, search_device="cpu", builder_sha256=sha256_file(Path(__file__)),
        command=[sys.executable, *sys.argv]))
    print(json.dumps(dict(suite=str(FROZEN), profile=profile, audit=audit), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
