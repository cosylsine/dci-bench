"""Offline checks for billing bounds, human labels and retrieval equivalence."""

import csv
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dci_bench.data.pipeline.retrieval import BM25Index
from scripts import review_neuclir_zh_queries as review


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = {
            "judge_model": "deepseek-v4-1-flash", "judge_max_tokens": 512,
            "api_base_url": "https://api.sudocode.chat/v1", "timeout_seconds": 5,
        }
        self.query = {
            "id": "q1", "seed_doc_ids": ["d0"],
            "draft": {
                "query": "查找温度对材料结构影响的研究",
                "requirements": [{"condition": "温度对材料结构的影响", "evidence_quote": "种子专属证据不发送"}],
                "inclusion_criteria": ["报告结构变化"], "exclusion_criteria": ["只讨论背景"],
            },
        }
        self.document = {"doc_id": "d0", "title": "材料实验", "abstract": "研究了温度变化对材料结构的影响。"}
        self.result = {
            "label": "relevant", "reason": "报告了温度对材料结构的影响。",
            "conditions": [{"condition": "温度对材料结构的影响", "status": "met", "evidence": "温度变化对材料结构的影响"}],
        }

    def response(self):
        return {
            "model": "fixture-model", "choices": [{"finish_reason": "stop", "message": {
                "content": json.dumps(self.result, ensure_ascii=False),
            }}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    def make_run(self, count=8):
        run = self.root / "run"
        run.mkdir()
        documents = [dict(self.document, doc_id=f"d{index}") for index in range(count)]
        review.write_jsonl(run / "queries.jsonl", [self.query])
        review.write_jsonl(run / "documents.jsonl", documents)
        review.write_jsonl(run / "candidates.jsonl", [
            {"query_id": "q1", "doc_id": doc["doc_id"], "bm25_rank": index + 1, "kalm_rank": index + 1}
            for index, doc in enumerate(documents)
        ])
        review.export_review(run)
        return run

    def read_csv(self, run):
        with (run / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def write_csv(self, run, rows):
        with (run / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=review.CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def test_sparse_bm25_matches_repository_scoring_and_cache(self):
        documents = [
            {"doc_id": "a", "title": "材料温度", "abstract": "材料结构与温度的实验研究"},
            {"doc_id": "b", "title": "材料材料结构", "abstract": "温度变化"},
            {"doc_id": "c", "title": "植物", "abstract": "植物生长观测"},
        ]
        expected = BM25Index({doc["doc_id"]: doc["title"] + "\n" + doc["abstract"] for doc in documents})
        queries = [self.query, {"id": "q2", "draft": {"query": "不存在于词表的 xyz123"}}]
        for _ in range(2):
            actual = review.lexical_rankings(documents, queries, 3, self.root)
            for query in queries:
                scores = expected.search(query["draft"]["query"], top_k=3)
                self.assertEqual([row["doc_id"] for row in actual[query["id"]]], scores["ranked_doc_ids"])
                for row in actual[query["id"]]:
                    self.assertAlmostEqual(row["score"], scores["scores"][row["doc_id"]], places=5)

    def test_judge_payload_uses_requested_model_and_hides_seed_evidence(self):
        request = review.judge_request(self.config, self.query, self.document)
        self.assertEqual(request["model"], "deepseek-v4-1-flash")
        self.assertEqual(request["thinking"], {"type": "disabled"})
        payload = json.loads(request["messages"][1]["content"])
        self.assertEqual(payload["conditions"], ["温度对材料结构的影响"])
        self.assertNotIn("种子专属证据不发送", json.dumps(payload, ensure_ascii=False))
        self.assertEqual(set(payload["candidate"]), {"title", "abstract"})

    def test_fabricated_evidence_and_truncated_output_stay_uncertain(self):
        request = review.judge_request(self.config, self.query, self.document)
        self.assertEqual(review.parse_judgement(self.response(), request, self.document)["label"], "relevant")
        self.result["conditions"][0]["evidence"] = "摘要中不存在的证据内容"
        self.assertEqual(review.parse_judgement(self.response(), request, self.document)["label"], "uncertain")
        response = self.response()
        response["choices"][0]["finish_reason"] = "length"
        self.assertEqual(review.parse_judgement(response, request, self.document)["label"], "uncertain")

    def test_smoke_rerun_adds_zero_calls_and_preserves_human_work(self):
        run = self.make_run()
        body = json.dumps(self.response()).encode()
        with patch.object(review, "load_api_key", return_value="test-only-key"), patch.object(
            review.urllib.request, "urlopen", side_effect=lambda *args, **kwargs: BytesIO(body),
        ) as http:
            review.judge(self.config, run, 3, None, False, max_pairs=3)
            self.assertEqual(http.call_count, 3)
        rows = self.read_csv(run)
        rows[0].update(human_label="1", human_note="人工确认", reviewer="fixture-reviewer")
        self.write_csv(run, rows)
        with patch.object(review.urllib.request, "urlopen") as http:
            review.judge(self.config, run, 3, None, False, max_pairs=3)
            http.assert_not_called()
        self.assertEqual(self.read_csv(run)[0]["human_note"], "人工确认")
        status = json.loads((run / "review_status.json").read_text())
        self.assertEqual(status["saved_responses"], 3)
        self.assertEqual(status["usage"]["total_tokens"], 45)
        self.assertFalse((run / "human_qrels.json").exists())

    def test_invalid_paid_response_is_saved_before_parse_and_never_rebilled(self):
        run = self.make_run()
        with patch.object(review, "load_api_key", return_value="test-only-key"), patch.object(
            review.urllib.request, "urlopen", return_value=BytesIO(b"invalid-paid-body"),
        ) as http:
            with self.assertRaisesRegex(ValueError, "not JSON"):
                review.judge(self.config, run, 1, None, False, max_pairs=1)
            self.assertEqual(http.call_count, 1)
        self.assertEqual(len(list((run / "responses").glob("*.raw"))), 1)
        with patch.object(review.urllib.request, "urlopen") as http:
            with self.assertRaisesRegex(ValueError, "not JSON"):
                review.judge(self.config, run, 1, None, False, max_pairs=1)
            http.assert_not_called()

    def test_reuse_from_recovers_paid_raw_response_without_network(self):
        source = self.make_run()
        request = review.judge_request(self.config, self.query, self.document)
        request_id = review.fingerprint({
            "query_id": "q1", "doc_id": "d0",
            "endpoint": self.config["api_base_url"] + "/chat/completions", "request": request,
        })
        (source / "responses").mkdir()
        (source / "responses" / f"{request_id}.raw").write_bytes(json.dumps(self.response()).encode())
        target = self.root / "expanded"
        target.mkdir()
        for name in ("queries.jsonl", "documents.jsonl", "candidates.jsonl"):
            (target / name).write_bytes((source / name).read_bytes())
        with patch.object(review.urllib.request, "urlopen") as http:
            review.judge(self.config, target, 1, source, False, max_pairs=1)
            http.assert_not_called()
        self.assertEqual(len(list((target / "responses").glob("*.json"))), 1)
        self.assertEqual(len(list((target / "responses").glob("*.raw"))), 1)

    def test_transport_timeout_is_recorded_without_automatic_retry(self):
        run = self.make_run()
        with patch.object(review, "load_api_key", return_value="test-only-key"), patch.object(
            review.urllib.request, "urlopen", side_effect=TimeoutError("fixture timeout"),
        ) as http:
            with self.assertRaisesRegex(RuntimeError, "可能已计费"):
                review.judge(self.config, run, 3, None, False)
            self.assertEqual(http.call_count, 1)
        errors = list((run / "errors").glob("*.json"))
        self.assertEqual(len(errors), 1)
        self.assertTrue(json.loads(errors[0].read_text())["may_be_billed"])

    def test_human_annotations_survive_removal_from_a_draft_pool(self):
        run = self.make_run()
        rows = self.read_csv(run)
        rows[-1].update(human_label="1", human_note="补查发现的正例", reviewer="fixture-reviewer")
        self.write_csv(run, rows)
        candidates = review.read_jsonl(run / "candidates.jsonl")
        review.write_jsonl(run / "candidates.jsonl", candidates[:-1])
        review.export_review(run)
        self.assertEqual(self.read_csv(run)[-1]["human_note"], "补查发现的正例")

    def test_pools_use_only_humans_keep_positives_and_exclude_overflow(self):
        run = self.make_run(count=1001)
        query2 = dict(self.query, id="q2")
        review.write_jsonl(run / "queries.jsonl", [self.query, query2])
        candidates = review.read_jsonl(run / "candidates.jsonl")
        candidates.extend({"query_id": "q2", "doc_id": f"d{index}"} for index in range(11))
        review.write_jsonl(run / "candidates.jsonl", candidates)
        fused = [f"d{index}" for index in range(1001)]
        review.write_json(run / "rankings.json", {"q1": {"fused": fused}, "q2": {"fused": fused}})
        review.export_review(run)
        rows = self.read_csv(run)
        for row in rows:
            if row["query_id"] == "q2" or row["doc_id"] in ("d999", "d1000"):
                row.update(human_label="1", reviewer="fixture-reviewer")
        self.write_csv(run, rows)
        review.prepare_pools(run)
        result = json.loads((run / "draft_pools.json").read_text())
        pool = result["pools"]["q1"]
        self.assertEqual(len(pool["lite"]), 200)
        self.assertEqual(len(pool["full"]), 1000)
        self.assertEqual(pool["lite"], pool["full"][:200])
        self.assertTrue({"d999", "d1000"} <= set(pool["lite"]))
        self.assertNotIn("q2", result["pools"])
        self.assertIn("超过10", result["pending"]["q2"])
        self.assertFalse(result["ready_for_formal"])
        qrels = json.loads((run / "human_qrels.json").read_text())
        self.assertEqual(qrels["q1"], {"d999": 1, "d1000": 1})
        self.assertEqual(self.read_csv(run)[0]["bm25_rank"], "1")


if __name__ == "__main__":
    unittest.main()
