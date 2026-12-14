from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from dci_bench.analysis.enrichment import diagnostic_tables, enrich_behaviors


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _fixture_data(root: Path) -> tuple[Path, str, str]:
    task = "toy"
    corpus = root / "tasks" / task / "corpus"
    body_full = "This is the complete body of d000001. " + ("alpha " * 24)
    body_snippet = "This second body contains a long passage. " + " ".join(
        f"segment-{index:02d}-bravo" for index in range(24)
    )
    (corpus / "d000001.md").parent.mkdir(parents=True, exist_ok=True)
    (corpus / "d000001.md").write_text(body_full, encoding="utf-8")
    (corpus / "d000002.md").write_text(body_snippet, encoding="utf-8")
    (corpus / "d000003.md").write_text("A different body.", encoding="utf-8")
    metadata = root / "tasks" / task / "lite" / "metadata" / task
    inventory = {
        f"workspaces/{task}/corpus/d000001.md": {
            "alias": "d000001",
            "sha256": hashlib.sha256(body_full.encode()).hexdigest(),
        },
        f"workspaces/{task}/corpus/d000002.md": {
            "alias": "d000002",
            "sha256": hashlib.sha256(body_snippet.encode()).hexdigest(),
        },
        f"workspaces/{task}/corpus/d000003.md": {
            "alias": "d000003",
            "sha256": hashlib.sha256(b"A different body.").hexdigest(),
        },
    }
    _write_json(metadata / "file_inventory.json", inventory)
    return root, body_full, body_snippet


def _trace(path: Path, outputs: list[tuple[str, str]]) -> str:
    events = []
    for call_id, output in outputs:
        events.extend(
            [
                {
                    "type": "tool_execution_start",
                    "toolCallId": call_id,
                    "toolName": "bash",
                    "args": {"command": "cat corpus"},
                },
                {
                    "type": "tool_execution_end",
                    "toolCallId": call_id,
                    "toolName": "bash",
                    "result": {"content": [{"type": "text", "text": output}]},
                },
            ]
        )
    raw = json.dumps({"events": events, "messages": []}, ensure_ascii=False).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _sample(sample_id: str, trace_path: Path, trace_sha: str, *, query_id: str = "q1") -> dict:
    return {
        "sample_id": sample_id,
        "task": "toy",
        "tier": "lite",
        "query_id": query_id,
        "query_text": "Which document supports alpha?",
        "trace_path": str(trace_path),
        "trace_sha256": trace_sha,
        "candidate_doc_ids": ["d000001", "d000002", "d000003"],
        "qrels": {"d000001": 1.0},
        "valid": True,
        "ranked_doc_ids": ["d000003"],
    }


def _behavior(sample_id: str, call_ids: list[str]) -> dict:
    return {
        "sample_id": sample_id,
        "availability": "available",
        "calls": [
            {
                "call_id": call_id,
                "ordinal": index,
                "tool": "bash",
                "output_text": "truncated local view",
                "output_truncated": index == 1,
            }
            for index, call_id in enumerate(call_ids, 1)
        ],
    }


def test_enriches_full_and_snippet_from_raw_trace_and_rejects_wrong_or_missing_id(tmp_path):
    data_root, body_full, body_snippet = _fixture_data(tmp_path / "data")
    trace = tmp_path / "trace.json"
    digest = _trace(
        trace,
        [
            ("full", f"d000001.md\n{body_full}"),
            ("snippet", f"d000002.md: {body_snippet[35:195]}"),
            ("no-id", body_full),
            ("wrong", f"d000003.md: {body_snippet[35:195]}"),
        ],
    )
    sample = _sample("s1", trace, digest)
    behavior = _behavior("s1", ["full", "snippet", "no-id", "wrong"])

    enrich_behaviors([sample], [behavior], data_root=data_root, cache_dir=tmp_path / "cache")

    calls = {call["call_id"]: call for call in behavior["calls"]}
    assert calls["full"]["bash_full_text_doc_ids"] == ["d000001"]
    assert calls["full"]["bash_snippet_doc_ids"] == []
    assert calls["snippet"]["bash_full_text_doc_ids"] == []
    assert calls["snippet"]["bash_snippet_doc_ids"] == ["d000002"]
    assert calls["no-id"]["bash_full_text_doc_ids"] == []
    assert calls["no-id"]["bash_snippet_doc_ids"] == []
    assert calls["wrong"]["bash_full_text_doc_ids"] == []
    assert calls["wrong"]["bash_snippet_doc_ids"] == []


def test_enrichment_uses_raw_trace_when_behavior_output_is_truncated(tmp_path):
    data_root, body_full, _ = _fixture_data(tmp_path / "data")
    trace = tmp_path / "trace.json"
    digest = _trace(trace, [("c1", f"d000001.md\n{body_full}")])
    sample = _sample("s1", trace, digest)
    behavior = _behavior("s1", ["c1"])
    behavior["calls"][0]["output_text"] = "d000001.md\nshort"
    behavior["calls"][0]["output_truncated"] = True

    enrich_behaviors([sample], [behavior], data_root=data_root, cache_dir=tmp_path / "cache")

    assert behavior["calls"][0]["bash_full_text_doc_ids"] == ["d000001"]


def test_cache_is_sealed_and_reused_without_per_call_files(tmp_path):
    data_root, body_full, _ = _fixture_data(tmp_path / "data")
    trace = tmp_path / "trace.json"
    digest = _trace(trace, [("c1", f"d000001.md\n{body_full}")])
    sample = _sample("s1", trace, digest)
    cache = tmp_path / "cache"
    first = _behavior("s1", ["c1"])
    enrich_behaviors([sample], [first], data_root=data_root, cache_dir=cache)
    artifacts = sorted((cache / "enrichment").glob("*.json"))
    assert len(artifacts) == 1
    assert Path(str(artifacts[0]) + ".seal").is_file()

    second = _behavior("s1", ["c1"])
    enrich_behaviors([sample], [second], data_root=data_root, cache_dir=cache)
    assert second["calls"][0]["bash_full_text_doc_ids"] == ["d000001"]
    assert len(list((cache / "enrichment").iterdir())) == 2


@pytest.mark.parametrize("source", ["trace", "trace_payload"])
def test_embedded_results_follow_the_packet_parser_and_invalidate_cache(tmp_path, source):
    data_root, body, _ = _fixture_data(tmp_path / "data")
    sample = _sample("s1", tmp_path / "unused", "unused")
    del sample["trace_path"], sample["trace_sha256"]
    text = f"d000001.md\n{body}"
    nested = {"tool_call_id": "c1", "type": "tool_result", "content": text}
    sample[source] = {
        "events": [{"type": "turn_end", "toolResults": [nested]}],
        "messages": [{"role": "tool_result", "call_id": "c2", "content": text}],
    }
    behavior = _behavior("s1", ["c1", "c2"])
    behavior["calls"][0]["tool"] = "sh"
    cache = tmp_path / "cache"
    enrich_behaviors([sample], [behavior], data_root=data_root, cache_dir=cache)
    assert all(call["bash_full_text_doc_ids"] == ["d000001"] for call in behavior["calls"])
    nested["content"] = "d000001.md"
    enrich_behaviors([sample], [behavior], data_root=data_root, cache_dir=cache)
    assert not behavior["calls"][0]["bash_full_text_doc_ids"]
    assert behavior["calls"][1]["bash_full_text_doc_ids"] == ["d000001"]


def _diagnostic_sample(
    sample_id: str,
    model: str,
    kind: str,
    tier: str,
    query_id: str,
    *,
    valid: bool = True,
    ranked: list[str] | None = None,
    gold: str = "d000001",
) -> dict:
    return {
        "sample_id": sample_id,
        "model": model,
        "model_kind": kind,
        "task": "toy",
        "tier": tier,
        "query_id": query_id,
        "query_text": "Which document supports alpha?",
        "qrels": {gold: 1.0},
        "valid": valid,
        "ranked_doc_ids": ranked if ranked is not None else ["d000002"],
    }


def test_diagnostics_require_complete_16_models_and_keep_invalid_count():
    samples = []
    for index in range(16):
        samples.append(
            _diagnostic_sample(
                f"z{index}",
                f"m{index}",
                "api_llm" if index < 9 else "bm25",
                "full",
                "zero",
                valid=index != 0,
            )
        )
    # A second query with only 15 models must not be promoted to an all-model finding.
    samples.extend(
        _diagnostic_sample(f"p{index}", f"m{index}", "api_llm" if index < 9 else "bm25", "full", "partial")
        for index in range(15)
    )
    tables = diagnostic_tables(samples, [], sampled_ids={"zero"})

    zero = tables["all_model_zero_hits"]
    assert len(zero) == 1
    assert zero[0]["query_id"] == "zero"
    assert zero[0]["expected_model_count"] == 16
    assert zero[0]["model_count"] == 16
    assert zero[0]["valid_model_count"] == 15
    assert zero[0]["invalid_model_count"] == 1
    assert zero[0]["all_model_zero_hit"] is True
    zero_index = next(row for row in tables["question_index"] if row["query_id"] == "zero")
    assert zero_index["sampled"] is True


def test_each_model_has_at_most_one_vote_per_tier():
    rows = [_diagnostic_sample(m + t, m, "api_llm", t, "q") for m in ("m1", "m2") for t in ("lite", "full")]
    with pytest.raises(ValueError, match="Duplicate model/tier vote"):
        diagnostic_tables([*rows, dict(rows[0], sample_id="repeat")], [])


def test_zero_table_keeps_dynamic_cohorts_and_unknown_baseline_evidence():
    samples = []
    models = (("llm-a", "api_llm"), ("llm-b", "local_llm"), ("base", "bm25"))
    for model, kind in models:
        samples.append(_diagnostic_sample(f"z-{model}", model, kind, "full", "all-zero"))
        samples.append(
            _diagnostic_sample(
                f"l-{model}", model, kind, "full", "llm-only",
                ranked=["d000001"] if kind != "bm25" else ["d000002"],
            )
        )
        samples.append(
            _diagnostic_sample(
                f"b-{model}", model, kind, "full", "baseline-only",
                ranked=["d000002"] if kind != "bm25" else ["d000001"],
            )
        )
    tables = diagnostic_tables(samples, [])
    rows = {row["query_id"]: row for row in tables["all_model_zero_hits"]}

    assert {row["cohort"] for row in rows.values()} == {"all_zero", "llm_only", "baseline_only"}
    assert rows["all-zero"]["all_model_zero_hit"] is True
    assert rows["llm-only"]["all_model_zero_hit"] is False
    assert rows["baseline-only"]["all_model_zero_hit"] is False
    assert rows["all-zero"]["expected_model_count"] == 3
    assert rows["all-zero"]["evidence_unknown_model_count"] == 3
    assert rows["all-zero"]["evidence_no_id_model_count"] == 0
    assert rows["llm-only"]["first_doc"] == "d000001"
    assert rows["baseline-only"]["first_doc"] == "d000002"
    summary = tables["task_diagnostic_summary"][0]
    assert summary["all_model_zero_hit_question_count"] == 1
    assert summary["all_model_zero_hit_tier_count"] == 1


def test_shared_uncredited_first_uses_valid_only_strict_majority():
    samples = []
    models = [f"m{index}" for index in range(9)]
    for model_index, model in enumerate(models):
        for tier in ("lite", "full"):
            first = "d000002" if model_index < 6 else "d000003"
            ranked = [first, "d000001"] if model_index == 0 else [first]
            samples.append(
                _diagnostic_sample(
                    f"{model}-{tier}", model, "api_llm", tier, "shared", ranked=ranked
                )
            )
    tables = diagnostic_tables(samples, [])
    row = tables["shared_uncredited_first"][0]
    assert row["first_doc"] == "d000002"
    assert row["first_doc_vote_count"] == 12
    assert row["valid_answer_count"] == 18
    assert row["first_then_later_hit"] == 2
    assert row["no_hit_with_first"] == 10
    assert row["both_tiers_majority"] is True



def test_contiguous_snippet_thresholds_middle_positions_and_boundary():
    from dci_bench.analysis.enrichment import _has_snippet
    text = "".join(chr(0x4E01 + i) for i in range(150))
    passage = text[13:43]
    assert _has_snippet("abc" + passage + "...", text)
    assert not _has_snippet("abc" + passage[1:] + "...", text)
    body = "".join(f"{i:04}" for i in range(200))
    assert _has_snippet("..." + body[207:287] + "title", body)
    assert not _has_snippet(body[207:247] + "*" + body[247:287], body)
    assert not _has_snippet(body[207:286], body)
    mixed = "。".join(passage)
    assert _has_snippet("123" + mixed, "before" + mixed + "after")


def test_markdown_heading_and_next_document_are_not_confused(tmp_path):
    from dci_bench.analysis.enrichment import _body_evidence
    class Corpus:
        def body(self, doc_id):
            return "# Heading\n" + "this entry " * 20 + "end"

    text = Corpus().body("d1")
    output = "d1.md\nSome words\nd2.md\n" + text
    assert _body_evidence(output, {"d1", "d2"}, Corpus()) == (["d2"], [])
    assert _body_evidence("d1.md\n" + text, {"d2"}, Corpus()) == ([], [])


def test_duplicate_sample_is_indexed_even_when_votes_do_not_reach_majority(tmp_path):
    root, _, _ = _fixture_data(tmp_path / "data")
    rows = [_diagnostic_sample("a", "first", "api_llm", "lite", "q1"),
            _diagnostic_sample("b", "second", "api_llm", "lite", "q1", ranked=["d000003"])]
    tables = diagnostic_tables(rows, [], data_root=root, cache_dir=tmp_path / "cache", sampled_ids={"a"})
    assert not tables["shared_uncredited_first"]
    case, = tables["question_index"]
    assert case["first_doc"] == "d000002"
    assert case["top_doc_snippet"] and len(case["gold_doc_snippets"]) == 1
    assert len(tables["document_index"]) == 2
    assert list((tmp_path / "cache" / "enrichment").glob("documents-*.json.seal"))
