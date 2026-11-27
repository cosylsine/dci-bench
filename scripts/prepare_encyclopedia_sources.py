#!/usr/bin/env python3
"""Prepare pinned MIRACL-zh, MuSiQue-Ans and BEIR HotpotQA sources on CPU.

Raw downloads use the existing direct, resumable snapshot downloader. Clean
releases use the existing DCI bundle publisher; ranking, candidate pools and
benchmark execution are separate stages.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.response import addinfourl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dci_bench.data.benchmark_v2 import (  # noqa: E402
    _prepare_query_eligibility,
    sample_global_query_splits,
)
from dci_bench.data.pipeline.connectors import (  # noqa: E402
    _FetchState,
    _spec_fingerprint,
    _verify_snapshot,
    _write_snapshot_manifest,
)
from dci_bench.data.pipeline.download import download_url, nonblocking_file_lock  # noqa: E402
from dci_bench.data.pipeline.core import (  # noqa: E402
    file_digest,
    publish_bundle,
    read_json,
    verify_release,
    write_json,
)


CONFIG = ROOT / "configs/data_pipeline/encyclopedia_20261123.json"
DEFAULT_OUTPUT = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/encyclopedia_20261123_v1"
)
SOURCE_NAMES = {
    "miracl_zh": "encyclopedia_miracl_zh_dev",
    "musique_ans": "encyclopedia_musique_ans_dev",
    "hotpotqa": "encyclopedia_hotpotqa_beir_test",
}
POLICY = {"max_positive_per_query": 10, "exclude_review_required": True,
          "drop_near_duplicates": False}


class DirectRequestsOpener:
    """Use direct requests transport with the existing resumable downloader."""

    def __init__(self, session):
        self.session = session

    def open(self, request, timeout):
        response = self.session.get(request.full_url, headers=dict(request.header_items()),
                                    stream=True, timeout=(10, timeout))
        response.raise_for_status()
        return addinfourl(response.raw, response.headers, response.url, response.status_code)


def fetch_pinned_source(spec: dict, raw_root: Path) -> Path:
    import requests

    final = raw_root / spec["id"] / _spec_fingerprint(spec)
    with nonblocking_file_lock(final.with_name(final.name + ".lock")):
        if final.exists():
            _verify_snapshot(spec, final)
            return final
        partial = final.with_name(final.name + ".partial")
        partial.mkdir(parents=True, exist_ok=True)
        state = _FetchState(spec, partial)

        def fetch_file(resource):
            destination, relative = state._target(resource["name"])
            print(f"Fetch/verify {spec['id']}/{relative}", flush=True)
            with requests.Session() as session:
                session.trust_env = False
                session.headers["Accept-Encoding"] = "identity"
                opener = DirectRequestsOpener(session)
                download_url(resource["url"], destination, opener=opener,
                             expected_sha256=resource["sha256"], expected_bytes=resource["bytes"],
                             max_bytes=spec["options"]["max_bytes"], timeout=45, retries=2)
            return resource["url"], relative

        with ThreadPoolExecutor(max_workers=4) as executor:
            for url, relative in executor.map(fetch_file, spec["options"]["files"]):
                state.actual_urls.append(url)
                state.layout.setdefault("files", []).append(relative)
        _write_snapshot_manifest(state, spec["revision"])
        partial.rename(final)
        _verify_snapshot(spec, final)
    return final


def parquet_rows(path: Path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=16_384):
        yield from batch.to_pylist()


def write_or_verify(path: Path, value: dict) -> None:
    """Keep receipts immutable while allowing an interrupted build to resume."""
    if path.exists():
        if read_json(path) != json.loads(json.dumps(value)):
            raise ValueError(f"Existing artifact differs: {path}")
    else:
        write_json(path, value)


def build_miracl(snapshot: Path) -> tuple[dict, dict]:
    queries = []
    with (snapshot / "queries.tsv").open(encoding="utf-8") as stream:
        for line in stream:
            query_id, text = line.rstrip("\n").split("\t", 1)
            queries.append({"_id": query_id, "text": text, "language": "zh",
                            "metadata": {"raw_query_id": query_id, "split": "dev"}})
    qrels = {row["_id"]: {} for row in queries}
    judgments = []
    pairs = set()
    with (snapshot / "qrels.tsv").open(encoding="utf-8") as stream:
        for line in stream:
            query_id, _, doc_id, score = line.split()
            score = int(score)
            if query_id not in qrels or score not in (0, 1) or (query_id, doc_id) in pairs:
                raise ValueError("Unexpected MIRACL judgment or duplicate pair")
            pairs.add((query_id, doc_id))
            if score > 0:
                qrels[query_id][doc_id] = score
            judgments.append({"query_id": query_id, "doc_id": doc_id, "score": score,
                              "status": "judged", "source": "human"})
    documents = []
    for path in sorted((snapshot / "corpus").glob("docs-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                documents.append({"_id": row["docid"], "title": row["title"],
                                  "text": row["text"], "language": "zh"})
        print(f"Parsed {path.name}: {len(documents):,} passages", flush=True)
    if len(documents) != 4_934_368 or len(queries) != 393 or len(judgments) != 3_928:
        raise ValueError("MIRACL-zh source counts differ from the pinned release")
    return {
        "documents": documents, "queries": queries, "qrels": qrels,
        "evidence": [], "judgments": judgments,
        "provenance": {
            "source_family": "MIRACL", "original_split": "dev",
            "official_repository": "https://github.com/project-miracl/miracl",
            "corpus_scope": "complete MIRACL v1.0 Chinese corpus; 2022-03-01 Wikipedia snapshot",
            "document_id_policy": "Original MIRACL docid, including article and passage indices",
            "qrels_semantics": "Official native-speaker binary passage relevance; explicit zero judgments retained separately",
            "unjudged_policy": "Absence from qrels is unjudged, not an explicit negative",
            "task_instruction": "检索能够回答该中文问题的百科段落，返回相关段落的文档 ID。",
        },
    }, {"raw_documents": len(documents), "raw_queries": len(queries),
        "explicit_judgments": len(judgments),
        "explicit_negative_judgments": sum(row["score"] == 0 for row in judgments)}


def build_musique(snapshot: Path) -> tuple[dict, dict]:
    documents = {}
    queries, qrels, judgments = [], {}, []
    hops = Counter()
    title_versions = defaultdict(set)
    occurrences = 0
    with (snapshot / "musique_ans_v1.0_dev.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            query_id = row["id"]
            decomposition = row["question_decomposition"]
            if row["answerable"] is not True or len(decomposition) not in (2, 3, 4):
                raise ValueError(f"Unexpected MuSiQue-Ans answerability/hops: {query_id}")
            paragraphs = {}
            mapping = []
            positive_indices = set()
            for paragraph in row["paragraphs"]:
                index = paragraph["idx"]
                if index in paragraphs:
                    raise ValueError(f"Duplicate MuSiQue local paragraph index: {query_id}/{index}")
                identity = json.dumps([paragraph["title"], paragraph["paragraph_text"]],
                                      ensure_ascii=False, separators=(",", ":"))
                doc_id = "musique-" + hashlib.sha256(identity.encode()).hexdigest()
                document = {"_id": doc_id, "title": paragraph["title"],
                            "text": paragraph["paragraph_text"], "language": "en"}
                if doc_id in documents and documents[doc_id] != document:
                    raise ValueError("Conflicting MuSiQue content identity")
                documents[doc_id] = document
                paragraphs[index] = doc_id
                title_versions[paragraph["title"]].add(doc_id)
                if paragraph["is_supporting"]:
                    positive_indices.add(index)
                mapping.append({"idx": index, "doc_id": doc_id,
                                "is_supporting": paragraph["is_supporting"]})
                occurrences += 1
            support_indices = {part["paragraph_support_idx"] for part in decomposition}
            if support_indices != positive_indices or not support_indices.issubset(paragraphs):
                raise ValueError(f"MuSiQue support chain disagrees with paragraph labels: {query_id}")
            qrels[query_id] = {paragraphs[index]: 1 for index in sorted(support_indices)}
            composition = sorted(str(part["id"]) for part in decomposition)
            group_id = "musique-composition:" + ":".join(composition)
            queries.append({
                "_id": query_id, "text": row["question"], "language": "en",
                "group_id": group_id,
                "metadata": {"raw_query_id": query_id, "split": "dev", "hops": len(decomposition),
                             "answer": row["answer"], "answer_aliases": row["answer_aliases"],
                             "question_decomposition": decomposition, "paragraph_mapping": mapping},
            })
            # The original distractors are task candidates. A false
            # is_supporting flag is not a global relevance judgment.
            judgments.extend({"query_id": query_id, "doc_id": doc_id, "score": 1,
                              "status": "judged", "source": "human"}
                             for doc_id in qrels[query_id])
            hops[len(decomposition)] += 1
    if len(queries) != 2_417 or len(qrels) != len(queries):
        raise ValueError("MuSiQue-Ans v1.0 dev count/IDs differ from the pinned release")
    return {
        "documents": sorted(documents.values(), key=lambda row: row["_id"]),
        "queries": queries, "qrels": qrels, "evidence": [], "judgments": judgments,
        "provenance": {
            "source_family": "MuSiQue", "original_split": "MuSiQue-Ans v1.0 dev",
            "official_repository": "https://github.com/StonyBrookNLP/musique",
            "official_repository_revision": "922ac98f19a201998dbdae6d7f2887a5258dbdeb",
            "acquisition_boundary": "Pinned community mirror of the named official JSONL; LFS hash verified; not byte-compared to the unavailable official Drive ZIP",
            "official_archive": "https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view",
            "corpus_scope": "derived union of all candidate paragraphs in MuSiQue-Ans dev; not full Wikipedia retrieval",
            "document_id_policy": "SHA-256 of exact [title, paragraph_text]; per-query native idx mapping retained; different text versions remain distinct",
            "qrels_semantics": "Every supporting paragraph in the complete native 2/3/4-hop chain, deduplicated only by exact title and text identity",
            "unjudged_policy": "Original distractors and other pooled paragraphs are not global negative labels",
            "task_instruction": "Retrieve every encyclopedia paragraph needed to answer the question, including all intermediate hops. Return document IDs.",
        },
    }, {"raw_documents": len(documents), "raw_queries": len(queries),
        "paragraph_occurrences": occurrences, "hop_distribution": dict(sorted(hops.items())),
        "titles_with_multiple_text_versions": sum(len(ids) > 1 for ids in title_versions.values())}


def build_hotpot(snapshot: Path) -> tuple[dict, dict]:
    original = {row["id"]: row for row in parquet_rows(snapshot / "official_fullwiki_dev.parquet")}
    qrels = {}
    with (snapshot / "qrels.tsv").open(encoding="utf-8") as stream:
        if stream.readline().strip() != "query-id\tcorpus-id\tscore":
            raise ValueError("Unexpected BEIR qrels header")
        for line in stream:
            query_id, doc_id, score = line.rstrip("\n").split("\t")
            if score != "1" or doc_id in qrels.get(query_id, {}):
                raise ValueError("Unexpected BEIR positive label or duplicate pair")
            qrels.setdefault(query_id, {})[doc_id] = 1
    queries = []
    trimmed_questions = 0
    for row in parquet_rows(snapshot / "queries.parquet"):
        query_id = row["_id"]
        if query_id not in qrels:
            continue
        native = original[query_id]
        if row["text"].strip() != native["question"].strip():
            raise ValueError(f"BEIR and official HotpotQA question mismatch: {query_id}")
        trimmed_questions += row["text"] != native["question"]
        queries.append({
            "_id": query_id, "text": row["text"], "language": "en",
            "metadata": {"raw_query_id": query_id, "split": "BEIR test / HotpotQA official dev",
                         "type": native["type"], "level": native["level"],
                         "answer": native["answer"], "original_question": native["question"],
                         "supporting_facts": native["supporting_facts"]},
        })
    wanted = {doc_id for gold in qrels.values() for doc_id in gold}
    positive_titles = {}
    documents = []
    for row in parquet_rows(snapshot / "corpus.parquet"):
        documents.append({"_id": row["_id"], "title": row["title"],
                          "text": row["text"], "language": "en"})
        if row["_id"] in wanted:
            positive_titles[row["_id"]] = html.unescape(row["title"])
        if len(documents) % 1_000_000 == 0:
            print(f"Parsed HotpotQA: {len(documents):,} passages", flush=True)
    if wanted != set(positive_titles):
        raise ValueError("BEIR HotpotQA qrels refer to missing corpus passages")
    for query_id, gold in qrels.items():
        native_titles = {html.unescape(title) for title in original[query_id]["supporting_facts"]["title"]}
        if {positive_titles[doc_id] for doc_id in gold} != native_titles:
            raise ValueError(f"BEIR positives do not preserve all HotpotQA support titles: {query_id}")
    if len(documents) != 5_233_329 or len(queries) != 7_405 or set(qrels) != set(original):
        raise ValueError("HotpotQA counts or original-dev query identity differ")
    return {
        "documents": documents, "queries": queries, "qrels": qrels, "evidence": [],
        "judgments": [{"query_id": query_id, "doc_id": doc_id, "score": 1,
                       "status": "judged", "source": "human"}
                      for query_id, gold in qrels.items() for doc_id in gold],
        "provenance": {
            "source_family": "HotpotQA", "original_split": "BEIR test = HotpotQA official dev",
            "official_repository": "https://github.com/hotpotqa/hotpot",
            "corpus_scope": "complete fixed BEIR HotpotQA Wikipedia passage corpus; not a union of dev contexts",
            "document_id_policy": "Original BEIR corpus _id, with title and passage text unchanged",
            "qrels_semantics": "Official BEIR binary supporting-document qrels; all support-title sets cross-checked against original HotpotQA fullwiki dev",
            "unjudged_policy": "Documents absent from gold are unjudged, not explicit negatives",
            "task_instruction": "Retrieve every encyclopedia passage needed to answer the question, including both supporting documents. Return document IDs.",
        },
    }, {"raw_documents": len(documents), "raw_queries": len(queries),
        "BEIR_questions_differing_only_in_outer_whitespace": trimmed_questions,
        "official_support_title_sets_verified": len(qrels),
        "question_types": dict(Counter(row["metadata"]["type"] for row in queries))}


def prepare(spec: dict, raw_root: Path, output: Path) -> dict:
    source_id = spec["id"]
    snapshot = raw_root / source_id / _spec_fingerprint(spec)
    _verify_snapshot(spec, snapshot)
    release = output / "releases" / source_id
    evidence = output / "evidence" / source_id
    if release.exists():
        print(f"Verifying existing release {source_id}", flush=True)
        manifest = verify_release(release)
    else:
        print(f"Preparing {source_id}", flush=True)
        builder = {SOURCE_NAMES["miracl_zh"]: build_miracl,
                   SOURCE_NAMES["musique_ans"]: build_musique,
                   SOURCE_NAMES["hotpotqa"]: build_hotpot}[source_id]
        bundle, statistics = builder(snapshot)
        bundle.update({"schema_version": "dci-data-bundle-v1", "input_kind": "retrieval",
                       "source": {"dataset": spec["options"]["dataset"],
                                  "revision": spec["revision"], "connector": spec["connector"]}})
        bundle["provenance"].update({
            "source_id": source_id, "domain": "encyclopedia", "language": spec["language"],
            "translation_status": "native", "annotation_source": "human", "license": spec["license"],
            "corpus_text_policy": "Original title and text preserved separately; no rewriting, truncation or synthetic documents",
            "positive_count_policy": "Keep every positive; exclude a whole query outside 1..10 positives",
            "raw_counts": statistics, "models_called": 0,
        })
        eligible, exclusions, _ = _prepare_query_eligibility(
            bundle["queries"], bundle["qrels"], max_positive_count=10,
        )
        keep = {row["_id"] for row in eligible}
        evidence.mkdir(parents=True, exist_ok=True)
        write_or_verify(evidence / "native-qrels.json", bundle["qrels"])
        write_or_verify(evidence / "preparation.json", {**statistics, "query_exclusions": exclusions,
                        "original_positive_pairs": sum(len(gold) for gold in bundle["qrels"].values())})
        bundle["queries"] = eligible
        bundle["qrels"] = {query_id: gold for query_id, gold in bundle["qrels"].items() if query_id in keep}
        bundle["judgments"] = [row for row in bundle["judgments"] if row["query_id"] in keep]
        bundle["provenance"]["eligibility_exclusions"] = exclusions
        print(f"Publishing {source_id}: {len(bundle['documents']):,} documents / {len(eligible):,} eligible queries", flush=True)
        manifest = publish_bundle(bundle, release, specification=spec, raw_snapshot=snapshot,
                                  policy=POLICY, preserve_source_splits=True)
        del bundle
        gc.collect()
    if (manifest["specification"] != spec or manifest["raw_snapshot"] != str(snapshot)
            or manifest["raw_manifest_sha256"] != file_digest(snapshot / "source_manifest.json")):
        raise ValueError(f"Existing release belongs to a different source snapshot/specification: {source_id}")
    if manifest["state"] != "labels_ready" or manifest["num_queries"] < 60:
        raise ValueError(f"Source does not meet label/count requirements: {source_id}")
    with (release / "queries.jsonl").open(encoding="utf-8") as stream:
        queries = [json.loads(line) for line in stream]
    qrels = read_json(release / "qrels.json")
    native_qrels = read_json(evidence / "native-qrels.json")
    if set(qrels) != {row["_id"] for row in queries}:
        raise ValueError("Cleaned query/qrels coverage differs")
    if any(not 1 <= len(gold) <= 10 or gold != native_qrels[query_id]
           for query_id, gold in qrels.items()):
        raise ValueError("A retained query lost positives or violates the 1..10 rule")
    result = {
        "source_id": source_id, "release": str(release), "raw_snapshot": str(snapshot),
        "state": manifest["state"], "documents": manifest["num_documents"],
        "queries": len(queries), "positive_pairs": sum(map(len, qrels.values())),
        "positive_count_distribution": dict(sorted(Counter(map(len, qrels.values())).items())),
        "bundle_sha256": manifest["bundle_hash"],
        "completion_sha256": file_digest(release / "_COMPLETE.json"),
        "raw_manifest_sha256": file_digest(snapshot / "source_manifest.json"),
        "all_retained_native_positives_preserved": True,
        "candidate_pools_ready": False, "frozen_suite_ready": False, "model_calls": 0,
    }
    write_or_verify(evidence / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def sample_preview(config: dict, output: Path) -> dict:
    records, contexts = {}, {}
    for spec in config["sources"]:
        source_id = spec["id"]
        release = output / "releases" / source_id
        with (release / "queries.jsonl").open(encoding="utf-8") as stream:
            records[source_id] = [json.loads(line) for line in stream]
        metadata = read_json(release / "bundle_metadata.json")
        contexts[source_id] = {"source_id": source_id,
                               "source_family": metadata["provenance"]["source_family"]}
    splits = sample_global_query_splits(records, source_context_by_task=contexts,
                                       dev_size=10, test_size=50, smoke_size=1, seed=42)
    details = {}
    for source_id, source_splits in splits.items():
        query_map = {row["_id"]: row for row in records[source_id]}
        details[source_id] = {
            split: [{"query_id": query_id, "text": query_map[query_id]["text"],
                     "hops": query_map[query_id].get("metadata", {}).get("hops"),
                     "type": query_map[query_id].get("metadata", {}).get("type")}
                    for query_id in query_ids]
            for split, query_ids in source_splits.items()
        }
    result = {"seed": 42, "splits": splits, "examples": details,
              "scope": "Selected new sources only; existing frozen suite is unchanged",
              "group_policy": "Existing global query-text/native-equivalence isolation; same MuSiQue composition stays together",
              "shared_corpus_policy": "Public corpus is shared; distinct questions may share supporting documents",
              "semantic_near_duplicate_review": "not performed globally",
              "candidate_pools_ready": False, "frozen_suite_ready": False}
    names = sorted(spec["id"] for spec in config["sources"])
    suffix = "" if set(names) == set(SOURCE_NAMES.values()) else "-" + "--".join(names)
    write_or_verify(output / f"sampling-preview{suffix}.json", result)
    return result


def report(config: dict, output: Path, config_path: Path) -> dict:
    preview = sample_preview(config, output)
    sources = []
    question_surfaces = defaultdict(list)
    for spec in config["sources"]:
        source_id = spec["id"]
        source = read_json(output / "evidence" / source_id / "verification.json")
        preparation = read_json(output / "evidence" / source_id / "preparation.json")
        release = Path(source["release"])
        metadata = read_json(release / "bundle_metadata.json")
        audit = read_json(release / "audit.json")
        with (release / "queries.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                surface = " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", row["text"]).casefold()))
                selected_roles = [role for role in ("dev", "test")
                                  if row["_id"] in preview["splits"][source_id][role]]
                question_surfaces[surface].append({"source_id": source_id, "query_id": row["_id"],
                                                  "text": row["text"], "selected_roles": selected_roles})
        if file_digest(release / "_COMPLETE.json") != source["completion_sha256"]:
            raise ValueError(f"Completion identity changed: {source_id}")
        sources.append({
            **source, "preparation": preparation,
            "quality_exclusions": audit.get("exclusions", []),
            "corpus_scope": metadata["provenance"]["corpus_scope"],
            "qrels_semantics": metadata["provenance"]["qrels_semantics"],
            "source_revision": spec["revision"], "license": spec["license"],
            "selected_queries": {name: len(ids) for name, ids in preview["splits"][source_id].items()},
        })
    duplicate_surfaces = [rows for rows in question_surfaces.values() if len(rows) > 1]
    surface_leakage = [rows for rows in duplicate_surfaces
                       if {role for row in rows for role in row["selected_roles"]} == {"dev", "test"}]
    if surface_leakage:
        raise ValueError("Normalized final-question candidates cross dev/test in the sampling preview")
    result = {
        "schema_version": "dci-encyclopedia-source-preparation-v1", "status": "source_data_ready",
        "raw_root": config["raw_root"], "output": str(output), "sources": sources,
        "config_sha256": file_digest(config_path), "preparation_script_sha256": file_digest(Path(__file__)),
        "sampling_preview_sha256": file_digest(output / "sampling-preview.json"),
        "download_proxy_used": False, "download_port_17897_used": False,
        "transport": "Direct HTTPS; original urllib ProxyHandler({}) and requests trust_env=False; identical pinned files verified by size and SHA-256",
        "human_annotation_provenance": True, "retained_qrels_never_truncated": True,
        "validation": {"raw_snapshots": "all pinned input file sizes and SHA-256 verified",
                       "clean_releases": "existing pipeline publication audited and verified inventory plus bundle SHA-256",
                       "positive_counts": "every retained query has 1..10 original positives",
                       "splits": "seed42; each source dev10/test50; smoke1 is a dev subset; global native-equivalence isolation among these three sources"},
        "limitations": [
            "MuSiQue is a pinned third-party mirror; unavailable official Drive ZIP was not byte-compared",
            "MuSiQue corpus is the union of dev candidate paragraphs, not full Wikipedia",
            "HotpotQA cross-validation covers supporting titles/documents; native sentence IDs are preserved, but sentence offsets were not verified",
            "Only explicit MIRACL zero judgments are human negatives; other unlabelled candidates remain unjudged",
            "Global semantic near-duplicate review was not performed",
        ],
        "candidate_pools_ready": False, "frozen_suite_ready": False,
        "pending_stage": "Retrieve and validate nested Lite200/Full1000 pools before a new versioned frozen suite",
        "model_calls": 0,
        "query_surface_audit": {
            "method": "NFKC, casefold, Unicode word-token sequence; surface candidates only, not semantic adjudication",
            "duplicate_groups": duplicate_surfaces,
            "cross_source_duplicate_groups": sum(len({row["source_id"] for row in rows}) > 1
                                                 for rows in duplicate_surfaces),
            "cross_dev_test_groups": surface_leakage,
        },
    }
    write_or_verify(output / "audit.json", result)
    write_or_verify(ROOT / "docs/encyclopedia_sources_20261123.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "build", "verify", "sample", "report"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sources", nargs="+", choices=SOURCE_NAMES, default=list(SOURCE_NAMES))
    parser.add_argument("--download-workers", type=int, default=3)
    args = parser.parse_args()
    config = read_json(args.config)
    ids = {SOURCE_NAMES[name] for name in args.sources}
    specs = [spec for spec in config["sources"] if spec["id"] in ids]
    raw_root = Path(config["raw_root"])
    if args.command == "fetch":
        with ThreadPoolExecutor(max_workers=args.download_workers) as executor:
            for path in executor.map(lambda spec: fetch_pinned_source(spec, raw_root), specs):
                print(path, flush=True)
    elif args.command in ("build", "verify"):
        for spec in specs:
            if args.command == "verify" and not (args.output / "releases" / spec["id"]).exists():
                raise FileNotFoundError(spec["id"])
            prepare(spec, raw_root, args.output)
    elif args.command == "sample":
        result = sample_preview({**config, "sources": specs}, args.output)
        print(json.dumps(result["splits"], indent=2), flush=True)
    else:
        if ids != set(SOURCE_NAMES.values()):
            parser.error("report requires all three sources; use sample for a selected source subset")
        result = report(config, args.output, args.config)
        print(json.dumps({source["source_id"]: {"documents": source["documents"],
                          "queries": source["queries"], "positive_pairs": source["positive_pairs"]}
                          for source in result["sources"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
