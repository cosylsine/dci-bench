"""Regression checks for chart inputs and inert, lossless inline trajectories."""

from base64 import b64decode
import gzip
import json

import pytest

from dci_bench.analysis.chart_slices import chart_slices
from dci_bench.analysis.common import file_hash, write_json, write_sealed_json
from dci_bench.analysis.findings import import_finding, load_findings
from dci_bench.analysis.portal import _pack
from dci_bench.analysis.trajectory import build_trajectories


def test_slices_recompute_task_means_and_intent_denominators_in_packet_order():
    scores, curves, usage, pairs, annotations, tools = [], [], [], [], [], {}
    for task, values in (("qa_en", (0.2, 0.4)), ("qa_zh", (0.8,))):
        for tier in ("lite", "full"):
            curves.append({"task": task, "tier": tier, "language": task[-2:]})
            for i, value in enumerate(values):
                sid = f"{task}-{tier}-{i}"
                scores.append({
                    "sample_id": sid, "task": task, "language": task[-2:], "tier": tier,
                    "model": "m", "model_kind": "llm_agent", "gold_k": 1, "valid": True, "valid_k": 1,
                    "f1_at_10": value, "ndcg_at_10": value,
                })
                usage.append({"sample_id": sid, "task": task, "wall_seconds": value,
                              "call_count": 2, "request_output_tokens": 10, "non_cached_input_tokens": 20})
                if tier == "lite":
                    pairs.append({"model": "m", "task": task, "group_id": f"{task}-{i}", "query_id": i, "delta": value})
                for tool, intent in (("read", "inspect_verify"), ("bash", "inspect_verify" if i else "discover_candidates")):
                    annotations.append({"sample_id": sid, "call_id": tool, "primary_intent": intent})
                    tools[sid, tool] = tool
    tables = {"A": {"execution_scores": scores, "baseline_pr_curve": curves},
              "E": {"lite_full_pairs": pairs}, "F": {"sample_efficiency": usage[::-1]}}
    views = {(lang, tier): (overview, subset) for lang, tier, overview, subset
             in chart_slices(tables, annotations[::-1], tools=tools, seed=42, replicates=100)}
    assert len(views) == 8
    board, full = views["all", "full"]
    assert board[0]["f1_at_10"] == pytest.approx(.55)
    assert board[0]["wall_seconds_mean"] == pytest.approx(.55)
    assert len(full["F"]["pareto_frontier"]) == 5
    _, en = views["en", "full"]
    assert en["E"] == views["en", "lite"][1]["E"]
    assert en["E"]["lite_full_decomposition"][0]["f1_delta"] == pytest.approx(.3)
    assert en["A"]["baseline_pr_curve"] == [{"task": "qa_en", "tier": "full", "language": "en"}]
    inspect = next(r for r in en["C"]["intent_by_model"] if r["primary_intent"] == "inspect_verify")
    assert inspect["task_equal_fraction"] == .75
    bash = next(r for r in en["C"]["intent_by_tool_model"] if r["tool"] == "bash" and r["primary_intent"] == "inspect_verify")
    assert bash["task_equal_fraction"] == .5
    assert {r["from_intent"] for r in en["C"]["transitions"]} == {"inspect_verify"}
    assert list(chart_slices({}, [], tools={}, seed=42, replicates=100)) == []


def test_portal_exports_only_planned_packets_and_never_treats_tool_output_as_markup(tmp_path):
    packet = tmp_path / "packet.json"
    write_json(packet, {"calls": [
        {"ordinal": 1, "tool": "bash", "call_id": "c1", "args": {"command": "cat /docs/a /mnt/afs/sensitive"},
         "output_text": "你好\r\n</script><script>example</script>\n你好\r\n", "observed_doc_ids": ["d1"], "read_doc_ids": []},
        {"ordinal": 2, "tool": "read", "call_id": "c2", "args": {"path": "d1.md"},
         "output_text": "d1", "observed_doc_ids": ["d1"], "read_doc_ids": ["d1"], "output_excerpt_truncated": True},
    ]})
    sample = {"sample_id": "s1", "task": "qa_en", "query_id": "q1", "query_text": "1+1?", "model": "m",
              "tier": "lite", "qrels": {"d1": 1}, "ranked_doc_ids": ["d1"], "valid": True, "metrics": {"f1_at_10": 1}}
    plan = {"annotations": [{"sample_id": "s1", "packet": str(packet)}]}
    labels = [{"sample_id": "s1", "call_id": "c2", "primary_intent": "inspect_verify", "amended": True}]
    state = [{"sample_id": "s1", "reviewed": True, "adjudicated": True, "amended": True}]
    tables = {"D": {"sample_evidence": [{"sample_id": "s1", "bash_exposure_steps": [
        {"call_id": "c1", "bash_full_text_doc_ids": ["d1"], "bash_snippet_doc_ids": ["d1", "d2"]}]}]}}
    tools, index, blocks = build_trajectories(plan, [sample, {"sample_id": "unplanned"}], labels, state, tables)
    assert list(tools.values()) == ["bash", "read"]
    row, = index
    assert row["steps"] == 2 and row["amended"] and row["reviewed"] and row["adjudicated"]
    content = json.dumps(blocks[row["shard"]], ensure_ascii=False).encode()
    assert b"/docs/a" in content and b"/mnt/afs" not in content
    element = _pack(row["shard"], content)
    assert element.count("</script>") == 1 and "<script>" not in element and element == _pack(row["shard"], content)
    block = json.loads(gzip.decompress(b64decode(element.split(">", 1)[1].removesuffix("</script>"))))
    first, second = block["details"]["s1"]["calls"]
    assert "\n".join(block["lines"][i] for i in first["output"]) == "你好\r\n</script><script>example</script>\n你好\r\n"
    assert block["lines"].count("你好\r") == 1
    assert first["first_gold"] == ["d1"] and first["bash_full"] == ["d1"] and first["bash_snippet"] == ["d2"]
    assert second["read"] == ["d1"] and not second["first_gold"] and second["amended"]
    assert second["excerpt_truncated"] and not second["output_truncated"]


def test_legacy_findings_keep_their_seals_and_new_relative_pointers_are_verified(tmp_path):
    (tmp_path / "samples.jsonl").write_text("")
    write_json(tmp_path / "snapshot.json", {"snapshot_id": "snap", "artifacts": {}})
    write_json(tmp_path / "_COMPLETE", {"snapshot_sha256": file_hash(tmp_path / "snapshot.json")})
    table = tmp_path / "table.json"
    write_json(table, {"finance.jsonl#row174": [{"a/b": 1}]})
    old = tmp_path / "findings/old.json"
    common = {"analysis_id": "H", "snapshot_id": "snap", "claim_type": "observation", "scope": "同一道题",
              "statement": "多数首选未计分。", "metrics": {"count": 1}, "limitations": [], "counterexamples": [],
              "reproduction": "检查首选记录。"}
    ref = {"path": str(table), "sha256": file_hash(table), "pointer": "/finance.jsonl#row174/0/a~1b"}
    write_sealed_json(old, {**common, "finding_id": "old", "evidence": [ref]})
    before = file_hash(old)
    new = {**common, "finding_id": "new", "scope_level": "cohort_final", "supersedes": ["old"], "evidence": [ref]}
    source = tmp_path / "candidate.json"
    write_json(source, new)
    with pytest.raises(ValueError, match="relative evidence"):
        import_finding(tmp_path, source)
    ref.update(root="analysis-dir", path="table.json")
    write_json(source, new, replace=True)
    import_finding(tmp_path, source)
    fresh, past = load_findings(tmp_path, "snap")
    assert past["superseded_by"] == fresh["finding_id"] and past["scope_level"] == "case_study"
    assert past["evidence"] == [ref] and file_hash(old) == before
    ref["pointer"] = "/missing"
    write_json(source, new, replace=True)
    with pytest.raises(ValueError, match="Unresolvable"):
        import_finding(tmp_path, source)
