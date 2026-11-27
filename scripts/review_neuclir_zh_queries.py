#!/usr/bin/env python3
"""Retrieve, pre-review and prepare human annotation for Chinese NeuCLIR.

Use the companion shell entry point. `smoke` is bounded to one query, 128
documents and three API calls. Other commands never run implicitly.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dci_bench.data.pipeline.retrieval import (
    EmbeddingConfig,
    SentenceTransformerEncoder,
    unicode_tokens,
)
from scripts.generate_neuclir_zh_queries import parse_response


JUDGE_PROMPT = """你是中文科研文献检索的预审员。根据给定query、必要条件和纳排标准，
检查候选摘要是否提供满足需求的实质研究信息。只共享关键词不算相关；不能要求文献
使用某种隐藏方法或得出特定方向的结论。只依据当前候选摘要，不补造全文或外部证据。
材料不足以判断时用uncertain，不要猜测。逐项检查全部必要条件。
只输出JSON，不输出思考过程。label为relevant、not_relevant或uncertain。
conditions与输入必要条件保持相同顺序，每项输出condition、status、evidence；
status为met、not_met或uncertain，evidence为当前摘要的连续原文或空字符串。
判为relevant时每项必须met并有原文证据。reason用一句中文说明。
格式：{"label":"uncertain","conditions":[{"condition":"条件原文",
"status":"uncertain","evidence":""}],"reason":"简短理由"}。"""

CSV_FIELDS = [
    "query_id", "doc_id", "query", "title", "abstract", "bm25_rank", "kalm_rank",
    "llm_label", "llm_reason", "llm_evidence", "human_label", "human_note", "reviewer",
]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def fingerprint(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_human_labels(run_dir: Path) -> dict[tuple[str, str], dict]:
    path = run_dir / "review.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        row["human_label"] = row["human_label"].strip()
        if row["human_label"] not in ("", "1", "0", "?"):
            raise ValueError("review.csv的human_label只填写1、0、?，或留空")
        pair = (row["query_id"], row["doc_id"])
        if pair in result:
            raise ValueError(f"review.csv包含重复query/doc行：{pair}")
        result[pair] = row
    return result


def lexical_rankings(documents: list[dict], queries: list[dict], depth: int, cache: Path):
    """Use repository tokenization/BM25 parameters with a sparse full-corpus index.

    BM25Index.search rescans/re-tokenizes every document for every query. The
    sparse form keeps the same formula while building the index only once.
    """
    import joblib
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer

    index_path = cache / "bm25.joblib"
    if index_path.is_file():
        vectorizer, matrix = joblib.load(index_path)
    else:
        vectorizer = CountVectorizer(
            tokenizer=unicode_tokens, token_pattern=None, lowercase=False, dtype=np.float32,
        )
        matrix = vectorizer.fit_transform(doc["title"] + "\n" + doc["abstract"] for doc in documents)
        lengths = np.asarray(matrix.sum(axis=1)).ravel()
        frequency = np.asarray(matrix.getnnz(axis=0)).ravel()
        inverse_frequency = np.log(1 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
        length_factor = 1.2 * (1 - 0.75 + 0.75 * lengths / lengths.mean())
        matrix.data *= 2.2 / (matrix.data + np.repeat(length_factor, np.diff(matrix.indptr)))
        matrix.data *= inverse_frequency[matrix.indices]
        joblib.dump((vectorizer, matrix), index_path)
    rankings = {}
    for query in queries:
        vector = vectorizer.transform([query["draft"]["query"]])
        vector.data[:] = 1
        scores = (matrix @ vector.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")[:depth]
        rankings[query["id"]] = [
            {"doc_id": documents[index]["doc_id"], "score": float(scores[index])}
            for index in order
        ]
    return rankings


def retrieve(config: dict, run_dir: Path, split: str, top_k: int, smoke: bool, device: str) -> None:
    import numpy as np

    cleaned = Path(config["cleaned_dir"])
    queries = read_jsonl(cleaned / "candidates.jsonl")
    if split != "all":
        splits = json.loads((cleaned / "provisional_splits.json").read_text())["query_ids"]
        selected_ids = set(splits[split])
        queries = [query for query in queries if query["id"] in selected_ids]
    if smoke:
        queries = queries[:1]
    identity = {
        "cleaned_queries_sha256": file_hash(cleaned / "candidates.jsonl"),
        "corpus_sha256": file_hash(Path(config["corpus"])),
        "query_ids": [query["id"] for query in queries],
        "split": split, "top_k": top_k, "smoke": smoke,
        "embedding_model": config["embedding_model"],
        "trust_remote_code": True, "query_instruction": config["query_instruction"],
        "max_length": config["embedding_max_length"],
    }
    manifest_path = run_dir / "retrieval.json"
    if manifest_path.is_file():
        if json.loads(manifest_path.read_text())["identity"] != identity:
            raise ValueError("该目录已属于另一批数据或参数；请使用新目录")
        print(f"复用已完成召回：{run_dir}", flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_ids = {doc_id for query in queries for doc_id in query["seed_doc_ids"]}
    documents = []
    with gzip.open(config["corpus"], "rt", encoding="utf-8") as stream:
        for line in stream:
            if smoke and len(documents) >= 128 - len(seed_ids):
                break
            documents.append(json.loads(line))
    if smoke:
        by_id = {doc["doc_id"]: doc for doc in documents}
        seed_documents = read_jsonl(cleaned / "seed_documents.jsonl")
        by_id.update({doc["doc_id"]: doc for doc in seed_documents if doc["doc_id"] in seed_ids})
        documents = list(by_id.values())
    documents.sort(key=lambda doc: doc["doc_id"])
    document_ids = [doc["doc_id"] for doc in documents]
    if not seed_ids.issubset(document_ids):
        raise ValueError("语料中缺少种子文档")
    cache_identity = {
        "corpus_sha256": identity["corpus_sha256"], "smoke": smoke,
        "document_ids_sha256": fingerprint(document_ids),
    }
    cache = Path(config["work_dir"]) / "review_cache" / fingerprint(cache_identity)[:16]
    cache.mkdir(parents=True, exist_ok=True)
    depth = min(max(top_k, 1000), len(documents))
    print(f"召回：{len(queries)}道题，{len(documents)}篇文档，每路top{top_k}", flush=True)
    bm25 = lexical_rankings(documents, queries, depth, cache)
    encoder_config = EmbeddingConfig.from_local_model(
        config["embedding_model"], trust_remote_code=True,
        query_prompt=config["query_instruction"], document_prompt="",
        max_length=config["embedding_max_length"], device=device,
        batch_size=config["embedding_batch_size"],
    )
    encoder = SentenceTransformerEncoder(encoder_config)
    print("KaLM编码：trust_remote_code=True，query使用检索指令", flush=True)
    vectors = encoder.encode_with_cache(
        [doc["title"] + "\n" + doc["abstract"] for doc in documents],
        kind="document", cache_dir=cache / "embeddings", cache_shard_size=1024,
    )
    document_encoding = dict(encoder.last_metadata)
    query_vectors = encoder.encode_with_cache(
        [query["draft"]["query"] for query in queries],
        kind="query", cache_dir=cache / "embeddings", cache_shard_size=1024,
    )
    kalm = {}
    for index, query in enumerate(queries):
        scores = vectors @ query_vectors[index]
        order = np.argsort(-scores, kind="stable")[:depth]
        kalm[query["id"]] = [
            {"doc_id": document_ids[position], "score": float(scores[position])}
            for position in order
        ]
    candidates = []
    rankings = {}
    kept_documents = set()
    for query in queries:
        query_id = query["id"]
        bm25_positions = {row["doc_id"]: rank for rank, row in enumerate(bm25[query_id], 1)}
        kalm_positions = {row["doc_id"]: rank for rank, row in enumerate(kalm[query_id], 1)}
        all_ids = set(bm25_positions) | set(kalm_positions) | set(query["seed_doc_ids"])
        fused = sorted(all_ids, key=lambda doc_id: (
            -(1 / (60 + bm25_positions.get(doc_id, 1000000)) + 1 / (60 + kalm_positions.get(doc_id, 1000000))),
            doc_id,
        ))
        rankings[query_id] = {"bm25": bm25[query_id], "kalm": kalm[query_id], "fused": fused}
        kept_documents.update(all_ids)
        first_pass = {row["doc_id"] for row in bm25[query_id][:top_k]}
        first_pass.update(row["doc_id"] for row in kalm[query_id][:top_k])
        first_pass.update(query["seed_doc_ids"])
        # Seed-first ordering exercises seed/nonseed requests in the tiny smoke.
        # This ordering is private and is never sent to the judge.
        order = sorted(first_pass, key=lambda doc_id: (doc_id not in query["seed_doc_ids"], fused.index(doc_id)))
        for doc_id in order:
            candidates.append({
                "query_id": query_id, "doc_id": doc_id,
                "bm25_rank": bm25_positions.get(doc_id), "kalm_rank": kalm_positions.get(doc_id),
            })
    write_jsonl(run_dir / "queries.jsonl", queries)
    write_jsonl(run_dir / "documents.jsonl", [doc for doc in documents if doc["doc_id"] in kept_documents])
    write_jsonl(run_dir / "candidates.jsonl", candidates)
    write_json(run_dir / "rankings.json", rankings)
    write_json(manifest_path, {
        "identity": identity, "corpus_documents": len(documents), "candidate_pairs": len(candidates),
        "document_encoding": document_encoding, "query_encoding": encoder.last_metadata,
        "ranking_reserve_depth": depth, "status": "smoke_retrieval" if smoke else "retrieved",
    })
    export_review(run_dir)


def judge_request(config: dict, query: dict, document: dict) -> dict:
    draft = query["draft"]
    return {
        "model": config["judge_model"], "temperature": 0,
        "max_tokens": config["judge_max_tokens"], "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": json.dumps({
                "query": draft["query"],
                "conditions": [item["condition"] for item in draft["requirements"]],
                "inclusion_criteria": draft["inclusion_criteria"],
                "exclusion_criteria": draft["exclusion_criteria"],
                "candidate": {"title": document["title"], "abstract": document["abstract"]},
            }, ensure_ascii=False)},
        ],
    }


def parse_judgement(response: dict, request: dict, document: dict) -> dict:
    """Check the external model output once; malformed output stays uncertain."""
    try:
        result = json.loads(response["choices"][0]["message"]["content"])
        expected = json.loads(request["messages"][1]["content"])["conditions"]
        if result["label"] not in ("relevant", "not_relevant", "uncertain"):
            raise ValueError("未知label")
        if not isinstance(result["reason"], str):
            raise ValueError("缺少简短理由")
        conditions = result["conditions"]
        if [item["condition"] for item in conditions] != expected:
            raise ValueError("必要条件缺失或发生变化")
        for item in conditions:
            if item["status"] not in ("met", "not_met", "uncertain"):
                raise ValueError("未知条件状态")
            quote = item["evidence"]
            if not isinstance(quote, str) or (quote and quote not in document["abstract"]):
                raise ValueError("证据不是当前摘要的原文")
            if item["status"] == "met" and len(quote.strip()) < 6:
                raise ValueError("满足条件但缺少原文证据")
            if result["label"] == "relevant" and item["status"] != "met":
                raise ValueError("拟正例存在缺失条件或证据不足")
        if result["label"] == "not_relevant" and not any(item["status"] == "not_met" for item in conditions):
            raise ValueError("判不相关却未指出不满足的条件")
        if response["choices"][0]["finish_reason"] != "stop":
            raise ValueError("输出被截断")
        return result
    except (ValueError, KeyError, TypeError) as error:
        return {"label": "uncertain", "conditions": [], "reason": f"输出需人工检查：{error}"}


def load_api_key(config: dict) -> str:
    path = Path(config["api_key_file"])
    if not path.is_absolute():
        path = ROOT / path
    for line in path.read_text().splitlines():
        assignment = line.strip().removeprefix("export ")
        name, separator, value = assignment.partition("=")
        if separator and name.strip() == "LLM_API_KEY":
            values = shlex.split(value, comments=True)
            if values and values[0] and values[0] != "YOUR_API_KEY":
                return values[0]
    raise ValueError("本地配置文件中未找到LLM_API_KEY")


def judge(config: dict, run_dir: Path, limit: int, reuse_from: Path | None, use_pool: bool, max_pairs: int | None = None) -> None:
    read_human_labels(run_dir)
    queries = {row["id"]: row for row in read_jsonl(run_dir / "queries.jsonl")}
    documents = {row["doc_id"]: row for row in read_jsonl(run_dir / "documents.jsonl")}
    candidate_path = run_dir / ("pool_candidates.jsonl" if use_pool else "candidates.jsonl")
    candidates = read_jsonl(candidate_path)
    if max_pairs is not None:
        candidates = candidates[:max_pairs]
    response_dir = run_dir / "responses"
    response_dir.mkdir(exist_ok=True)
    endpoint = config["api_base_url"].strip().rstrip("/") + "/chat/completions"
    judge_identity = {
        "judge_model": config["judge_model"], "api_base_url": config["api_base_url"],
        "judge_max_tokens": config["judge_max_tokens"], "prompt_sha256": fingerprint(JUDGE_PROMPT),
        "thinking": "disabled",
    }
    identity_path = run_dir / "judge_config.json"
    if identity_path.is_file() and json.loads(identity_path.read_text()) != judge_identity:
        raise ValueError("预审模型或提示词已改变，请使用新run目录")
    write_json(identity_path, judge_identity)
    new_requests = 0
    reused_responses = 0
    for candidate in candidates:
        query = queries[candidate["query_id"]]
        document = documents[candidate["doc_id"]]
        request = judge_request(config, query, document)
        request_id = fingerprint({
            "query_id": query["id"], "doc_id": document["doc_id"],
            "endpoint": endpoint, "request": request,
        })
        response_path = response_dir / f"{request_id}.json"
        raw_path = response_dir / f"{request_id}.raw"
        if response_path.is_file():
            continue
        if reuse_from is not None:
            previous = reuse_from / "responses" / response_path.name
            previous_raw = reuse_from / "responses" / raw_path.name
            if previous_raw.is_file() and not raw_path.is_file():
                raw_path.write_bytes(previous_raw.read_bytes())
            if previous.is_file():
                response_path.write_bytes(previous.read_bytes())
                reused_responses += 1
                continue
        if limit and new_requests >= limit and not raw_path.is_file():
            continue
        envelope = {
            "query_id": query["id"], "doc_id": document["doc_id"],
            "request_sha256": request_id, "requested_model": config["judge_model"],
            "api_url": endpoint, "thinking": "disabled",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if raw_path.is_file():
            body = raw_path.read_bytes()
        else:
            key = load_api_key(config)
            http_request = urllib.request.Request(
                endpoint, data=json.dumps(request, ensure_ascii=False).encode(),
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "dci-bench-neuclir-review/1.0"},
            )
            new_requests += 1
            print(f"预审 {new_requests}/{limit or '全部'}：{query['id']} / {document['doc_id']}", flush=True)
            try:
                with urllib.request.urlopen(http_request, timeout=config["timeout_seconds"]) as connection:
                    body = connection.read()
            except urllib.error.HTTPError as error:
                error_dir = run_dir / "errors"
                error_dir.mkdir(exist_ok=True)
                write_json(error_dir / f"{request_id}.json", {
                    **envelope, "status": error.code,
                    "body": error.read(16384).decode("utf-8", errors="replace").replace(key, "[REDACTED]"),
                })
                raise RuntimeError(f"预审HTTP {error.code}，错误已保存；没有自动重试") from None
            except (urllib.error.URLError, TimeoutError) as error:
                error_dir = run_dir / "errors"
                error_dir.mkdir(exist_ok=True)
                write_json(error_dir / f"{request_id}.json", {
                    **envelope, "status": "transport_error", "may_be_billed": True,
                    "error": str(error).replace(key, "[REDACTED]"),
                })
                raise RuntimeError("预审请求超时或网络失败；可能已计费，详情已保存，没有自动重试") from None
            raw_path.write_bytes(body)
        # Preserve every paid response before content validation or CSV export.
        response = parse_response(body)
        write_json(response_path, {**envelope, "response": response})
    export_review(run_dir)
    print(f"新增API请求 {new_requests}；复用响应 {reused_responses}；人工表：{run_dir / 'review.csv'}", flush=True)


def export_review(run_dir: Path) -> None:
    human = read_human_labels(run_dir)
    queries = {row["id"]: row for row in read_jsonl(run_dir / "queries.jsonl")}
    documents = {row["doc_id"]: row for row in read_jsonl(run_dir / "documents.jsonl")}
    candidates = read_jsonl(run_dir / "candidates.jsonl")
    pairs = {(row["query_id"], row["doc_id"]): row for row in candidates}
    if (run_dir / "pool_candidates.jsonl").is_file():
        for row in read_jsonl(run_dir / "pool_candidates.jsonl"):
            pairs.setdefault((row["query_id"], row["doc_id"]), row)
    # Keep earlier pool annotations even if a query is later excluded (>10 positives).
    for pair, row in human.items():
        if pair[0] in queries and pair[1] in documents:
            pairs.setdefault(pair, {
                "query_id": pair[0], "doc_id": pair[1],
                "bm25_rank": row.get("bm25_rank", ""), "kalm_rank": row.get("kalm_rank", ""),
            })
    responses = {}
    usage = Counter()
    returned_models = Counter()
    for path in sorted((run_dir / "responses").glob("*.json")):
        envelope = json.loads(path.read_text())
        responses[(envelope["query_id"], envelope["doc_id"])] = envelope
        response = envelope["response"]
        returned_models[response.get("model", "unknown")] += 1
        for name, count in response.get("usage", {}).items():
            if isinstance(count, int):
                usage[name] += count
    rows = []
    labels = Counter()
    for pair, candidate in pairs.items():
        query = queries[pair[0]]
        document = documents[pair[1]]
        judgement = {"label": "unjudged", "reason": "", "conditions": []}
        if pair in responses:
            envelope = responses[pair]
            request = judge_request({"judge_model": envelope["requested_model"], "judge_max_tokens": 512}, query, document)
            judgement = parse_judgement(envelope["response"], request, document)
        labels[judgement["label"]] += 1
        previous = human.get(pair, {})
        rows.append({
            **candidate, "query": query["draft"]["query"], "title": document["title"], "abstract": document["abstract"],
            "llm_label": judgement["label"], "llm_reason": judgement["reason"],
            "llm_evidence": json.dumps(judgement["conditions"], ensure_ascii=False),
            "human_label": previous.get("human_label", ""),
            "human_note": previous.get("human_note", ""), "reviewer": previous.get("reviewer", ""),
        })
    with (run_dir / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(run_dir / "review_status.json", {
        "candidate_pairs": len(pairs), "saved_responses": len(responses), "llm_labels": dict(labels),
        "usage": dict(usage), "returned_models": dict(returned_models),
        "human_label_counts": dict(Counter(row["human_label"] or "unreviewed" for row in rows)),
        "api_cost": None, "cost_note": "转发商价格未提供；保存实际usage，不把官方价格当成实际账单。",
        "ready_for_formal": False,
    })


def prepare_pools(run_dir: Path) -> None:
    """Create draft pools only from human-confirmed positives; never invent gold."""
    human = read_human_labels(run_dir)
    queries = read_jsonl(run_dir / "queries.jsonl")
    query_ids = {query["id"] for query in queries}
    rankings = json.loads((run_dir / "rankings.json").read_text())
    documents = {row["doc_id"]: row for row in read_jsonl(run_dir / "documents.jsonl")}
    positives = {}
    qrels = {}
    for (query_id, doc_id), row in human.items():
        if row["human_label"].strip() not in ("0", "1"):
            continue
        if not row["reviewer"].strip():
            raise ValueError("请在已确认标签的reviewer列填写复核人")
        if query_id not in query_ids:
            raise ValueError(f"人工表中的问题不属于这次召回：{query_id}")
        if doc_id not in documents:
            raise ValueError(f"人工表中的文档不属于这次召回：{doc_id}")
        value = int(row["human_label"])
        qrels.setdefault(query_id, {})[doc_id] = value
        if value:
            positives.setdefault(query_id, []).append(doc_id)
    pools = {}
    pending = {}
    pool_candidates = []
    for query in queries:
        query_id = query["id"]
        known_positives = positives.get(query_id, [])
        if not 1 <= len(known_positives) <= 10:
            pending[query_id] = "等待人工正例" if not known_positives else "已确认正例超过10，整题排除"
            continue
        order = known_positives + [doc_id for doc_id in rankings[query_id]["fused"] if doc_id not in known_positives]
        if len(order) < 1000:
            pending[query_id] = "当前语料/召回储备不足1000；smoke不能作为正式候选池"
            continue
        full = order[:1000]
        lite = full[:200]
        pools[query_id] = {"full": full, "lite": lite, "positive_doc_ids": known_positives}
        for doc_id in full:
            pool_candidates.append({"query_id": query_id, "doc_id": doc_id})
    write_json(run_dir / "human_qrels.json", qrels)
    write_json(run_dir / "draft_pools.json", {
        "status": "draft_pending_pool_relevance_review", "pools": pools, "pending": pending,
        "ready_for_formal": False,
        "note": "全部已确认正例保留；构池不等于人工标注或正式入集验收完成。",
    })
    write_jsonl(run_dir / "pool_candidates.jsonl", pool_candidates)
    export_review(run_dir)
    print(f"草案候选池 {len(pools)}题；待处理 {len(pending)}题；正式就绪=False", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "retrieve", "judge", "pools"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/neuclir_zh_review.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--device", help="smoke默认cpu；完整召回默认cuda:0")
    parser.add_argument("--limit", type=int, default=3, help="本次最多新增API请求数；0明确表示全部")
    parser.add_argument("--reuse-from", type=Path, help="从旧run复用相同请求的响应")
    parser.add_argument("--pool", action="store_true", help="预审补入Full1000的文档")
    args = parser.parse_args()
    if args.top_k < 1 or args.limit < 0:
        parser.error("top-k必须大于0，limit不能小于0")
    config = json.loads(args.config.read_text())
    if not config["query_instruction"].strip():
        parser.error("KaLM的query_instruction不能为空")
    run_dir = args.run_dir
    if run_dir is None:
        if args.command != "smoke":
            parser.error("请用--run-dir指定本次目录")
        run_dir = Path(config["work_dir"]) / "review_smoke_20261120_v1"
    if args.command in ("smoke", "retrieve"):
        top_k = 100 if args.command == "smoke" else args.top_k
        device = args.device or ("cpu" if args.command == "smoke" else "cuda:0")
        retrieve(config, run_dir, args.split, top_k, args.command == "smoke", device)
    if args.command in ("smoke", "judge"):
        limit = min(args.limit or 3, 3) if args.command == "smoke" else args.limit
        max_pairs = limit if args.command == "smoke" else None
        judge(config, run_dir, limit, args.reuse_from, args.pool, max_pairs=max_pairs)
    if args.command == "pools":
        prepare_pools(run_dir)


if __name__ == "__main__":
    main()
