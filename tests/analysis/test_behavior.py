from __future__ import annotations

import hashlib
import json

from dci_bench.analysis.behavior import PRIMARY_INTENTS, annotation_packet, extract_behavior


def _write_trace(tmp_path, payload, *, name="trace.json"):
    path = tmp_path / name
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _sample(path=None, sha256=None, **overrides):
    sample = {
        "sample_id": "opaque-sample-1",
        "trace_path": str(path) if path is not None else None,
        "trace_sha256": sha256,
        "model": "gpt-6-luna",
        "task": "argumentation_en",
        "tier": "full",
        "query_id": "q-1",
        "query_text": "Which documents support the claim?",
        "ranked_doc_ids": ["d000001", "d000003"],
        "qrels": {"d000001": 1, "d000009": 1},
        "valid": True,
    }
    sample.update(overrides)
    return sample


def _tool_start(call_id, tool, args):
    return {"type": "tool_execution_start", "toolCallId": call_id, "toolName": tool, "args": args}


def _tool_end(call_id, tool, result, *, error=False):
    return {
        "type": "tool_execution_end",
        "toolCallId": call_id,
        "toolName": tool,
        "isError": error,
        "result": result,
    }


def _tool_result(call_id, tool, text, *, details=None, error=False):
    return {
        "role": "toolResult",
        "toolCallId": call_id,
        "toolName": tool,
        "isError": error,
        "content": [{"type": "text", "text": text}],
        "details": details or {},
    }


def test_read_receipt_and_duplicate_event_message_records_are_one_call(tmp_path):
    receipt = {
        "content_sha256": "abc123",
        "doc_id": "d000001",
        "path": "/workspace/corpus/d000001.md",
        "returned_bytes": 12,
    }
    read_result = {
        "content": [{"type": "text", "text": '{"doc_id":"d000001"}\nbody text'}],
        "details": {
            "bodyEvidence": True,
            "doc_id": "d000001",
            "path": "/workspace/corpus/d000001.md",
            "receipt": receipt,
        },
    }
    payload = {
        "events": [
            _tool_start("read-1", "read", {"path": "d000001.md"}),
            _tool_end("read-1", "read", read_result),
            {
                "type": "turn_end",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "<think>private plan</think>Visible note",
                        },
                        {"type": "toolCall", "id": "read-1", "name": "read", "arguments": {"path": "d000001.md"}},
                    ],
                },
                "toolResults": [_tool_result("read-1", "read", "body text", details={"receipt": receipt})],
            },
            _tool_start("bash-1", "bash", {"command": "cat /workspace/corpus/d000002.md"}),
            _tool_end(
                "bash-1",
                "bash",
                {
                    "content": [{"type": "text", "text": "d000002 body exposure\nexit_code=0"}],
                    "details": {"bodyEvidence": False, "exitCode": 0, "status": "success"},
                },
            ),
        ],
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "toolCall", "id": "read-1", "name": "read", "arguments": {"path": "d000001.md"}}],
            },
            _tool_result("read-1", "read", "body text", details={"receipt": receipt}),
        ],
        "usage_summary": {"available": True, "turns": 2, "input_tokens": 20, "output_tokens": 4},
    }
    path, digest = _write_trace(tmp_path, payload)

    behavior = extract_behavior(_sample(path, digest))

    assert behavior["availability"] == "available"
    assert len(behavior["calls"]) == 2
    read_call, bash_call = behavior["calls"]
    assert read_call["call_id"] == "read-1"
    assert read_call["read_doc_ids"] == ["d000001"]
    assert len(read_call["read_receipts"]) == 1
    assert "read_receipt" in read_call["operation_tags"]
    assert "document_read" in read_call["operation_tags"]
    assert read_call["started_at"] is None
    assert read_call["duration_seconds"] is None
    assert bash_call["call_id"] == "bash-1"
    assert "bash_exposure" in bash_call["operation_tags"]
    assert bash_call["read_receipts"] == []
    assert bash_call["read_doc_ids"] == []
    assert behavior["summary"]["call_count"] == 2
    assert behavior["summary"]["read_receipt_count"] == 1
    assert behavior["summary"]["read_doc_ids"] == ["d000001"]
    assert behavior["summary"]["coverage"]["selected"]["missing_ids"] == ["d000003"]
    assert behavior["summary"]["evidence_visibility_lower_bound"] == 0.5
    assert behavior["summary"]["usage"]["source"] == "trace"
    assert behavior["summary"]["assistant_visible_text"] == ["Visible note"]


def test_static_shell_features_do_not_execute_commands(tmp_path):
    long_output = "x" * 5001
    calls = [
        (
            "pipeline",
            "bash",
            {"command": "rg -il pattern /workspace/corpus | head -100"},
            {"content": [{"type": "text", "text": "/workspace/corpus/d000010.md\nexit_code=0"}], "details": {"exitCode": 0}},
        ),
        (
            "loop",
            "bash",
            {"command": "for f in /workspace/corpus/*.md; do cat \"$f\"; done"},
            {"content": [{"type": "text", "text": "d000011 body\nexit_code=0"}], "details": {"exitCode": 0}},
        ),
        (
            "grep1",
            "bash",
            {"command": "grep -l definitely_missing /workspace/corpus"},
            {"content": [{"type": "text", "text": "exit_code=1\nstatus=nonzero_exit"}], "details": {"exitCode": 1, "status": "nonzero_exit"}},
        ),
        (
            "python",
            "bash",
            {"command": "python3 -c 'open(\"d000012.md\").read()'"},
            {"content": [{"type": "text", "text": "d000012\nexit_code=0"}], "details": {"exitCode": 0}},
        ),
        (
            "awk",
            "bash",
            {"command": "awk '{print $0}' /workspace/corpus/d000013.md"},
            {"content": [{"type": "text", "text": "d000013\nexit_code=0"}], "details": {"exitCode": 0}},
        ),
        (
            "long",
            "bash",
            {"command": "printf output"},
            {"content": [{"type": "text", "text": long_output}], "details": {"exitCode": 0}},
        ),
        (
            "repeat-1",
            "read",
            {"path": "d000014.md"},
            {"content": [{"type": "text", "text": "d000014"}], "details": {"bodyEvidence": True, "receipt": {"doc_id": "d000014", "path": "/workspace/corpus/d000014.md"}}},
        ),
        (
            "repeat-2",
            "read",
            {"path": "d000014.md"},
            {"content": [{"type": "text", "text": "d000014"}], "details": {"bodyEvidence": True, "receipt": {"doc_id": "d000014", "path": "/workspace/corpus/d000014.md"}}},
        ),
    ]
    events = []
    for call_id, tool, args, result in calls:
        events.extend([_tool_start(call_id, tool, args), _tool_end(call_id, tool, result, error=call_id == "grep1")])
    path, digest = _write_trace(tmp_path, {"events": events, "messages": []})

    behavior = extract_behavior(
        _sample(path, digest, ranked_doc_ids=["d000014", "d000099"], qrels={"d000010": 1})
    )
    by_id = {call["call_id"]: call for call in behavior["calls"]}

    pipeline_tags = set(by_id["pipeline"]["operation_tags"])
    assert {"search", "output_limit", "pipeline", "mixed_syntax"} <= pipeline_tags
    assert "document_read" not in pipeline_tags
    assert by_id["loop"]["result_status"] == "success"
    assert {"loop", "bash_exposure", "mixed_syntax"} <= set(by_id["loop"]["operation_tags"])
    assert "document_read" not in by_id["loop"]["operation_tags"]
    assert by_id["grep1"]["result_status"] == "no_match"
    assert "no_match" in by_id["grep1"]["operation_tags"]
    assert by_id["python"]["result_status"] == "success"
    assert "document_read" not in by_id["python"]["operation_tags"]
    assert "search" not in by_id["python"]["operation_tags"]
    assert "document_read" not in by_id["awk"]["operation_tags"]
    assert by_id["long"]["output_chars"] == 5001
    assert by_id["long"]["output_original_chars"] == 5001
    assert by_id["long"]["output_truncated"] is True
    assert len(by_id["long"]["output_text"]) == 4000
    assert by_id["repeat-1"]["repeated"] is False
    assert by_id["repeat-2"]["repeated"] is True
    assert behavior["summary"]["repeat_count"] == 1


def test_missing_partial_and_malformed_traces_are_distinguished(tmp_path):
    missing = extract_behavior(_sample(None, None))
    assert missing["availability"] == "missing"
    assert missing["calls"] == []

    partial_path = tmp_path / "partial.json"
    partial_path.write_text('{"events":[', encoding="utf-8")
    partial = extract_behavior(_sample(partial_path))
    assert partial["availability"] == "partial"
    assert "trace_json_incomplete" in partial["summary"]["issues"]

    malformed_path, malformed_hash = _write_trace(tmp_path, {"events": {}, "messages": []}, name="malformed.json")
    malformed = extract_behavior(_sample(malformed_path, malformed_hash))
    assert malformed["availability"] == "malformed"
    assert malformed["calls"] == []
    assert "events_not_array" in malformed["summary"]["issues"]


def test_selected_never_read_and_unknown_inputs_are_explicit(tmp_path):
    path, digest = _write_trace(
        tmp_path,
        {
            "events": [
                _tool_start("s", "bash", {"command": "rg -l x /workspace/corpus"}),
                _tool_end("s", "bash", {"content": [{"type": "text", "text": "d000001.md\nexit_code=0"}], "details": {"exitCode": 0}}),
            ],
            "messages": [],
        },
    )
    behavior = extract_behavior(
        _sample(path, digest, ranked_doc_ids=["d000001", "d000002"], qrels=None)
    )
    coverage = behavior["summary"]["coverage"]
    assert coverage["gold"]["unknown"] is True
    assert coverage["selected"]["unknown"] is False
    assert coverage["selected"]["observable_ids"] == ["d000001"]
    assert coverage["selected"]["missing_ids"] == ["d000002"]
    assert coverage["observable_gold_selected_match_ids"] == []
    assert behavior["summary"]["evidence_visibility_lower_bound"] == 0.0


def test_annotation_packet_is_blind_and_keeps_order_and_pointers(tmp_path):
    path, digest = _write_trace(
        tmp_path,
        {
            "events": [
                _tool_start("c1", "read", {"path": "d000001.md"}),
                _tool_end(
                    "c1",
                    "read",
                    {"content": [{"type": "text", "text": "visible"}], "details": {"receipt": {"doc_id": "d000001"}}},
                ),
            ],
            "messages": [
                {"role": "assistant", "content": [{"type": "text", "text": "<think>secret model plan</think>final visible"}]}
            ],
        },
    )
    sample = _sample(
        path,
        digest,
        sample_id="model-gpt-6-luna:/private/path",
        model="gpt-6-luna",
        qrels={"d000001": 1},
        ranked_doc_ids=["d000001"],
        metrics={"f1": 1.0},
    )
    behavior = extract_behavior(sample)
    packet = annotation_packet(sample, behavior)

    assert packet["schema_version"] == "dci-behavior-annotation-v1"
    assert packet["sample_id"] != sample["sample_id"]
    assert [call["call_id"] for call in packet["calls"]] == ["c1"]
    assert packet["evidence_pointers"] == [{"events": [0, 1], "messages": []}]
    assert packet["assistant_visible_text"] == ["final visible"]
    assert packet["taxonomy"] == list(PRIMARY_INTENTS)
    assert packet["rule_hints"]["status"] == "unreviewed"
    packet_text = json.dumps(packet, ensure_ascii=False)
    assert "gpt-6-luna" not in packet_text
    assert str(path) not in packet_text
    assert "qrels" not in packet_text
    assert "metrics" not in packet_text
    assert "ranked_doc_ids" not in packet_text
    assert "secret model plan" not in packet_text
    assert packet["context"]["source_hash"] == digest
