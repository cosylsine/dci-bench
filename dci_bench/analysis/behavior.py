"""Offline extraction of observable DCI agent behaviour.

The analysis in this module is deliberately a trace reader.  It never runs a
command found in a trace and it does not attempt to infer a model's private
reasoning.  A trace contains a tool event stream and a retained message
stream; both streams are useful, but they commonly contain the same call.
The extractor therefore joins them by ``toolCallId`` before computing any
counts.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final


PRIMARY_INTENTS: Final[tuple[str, ...]] = (
    "explore_structure",
    "discover_candidates",
    "narrow_candidates",
    "inspect_verify",
    "compare_rank",
    "aggregate_measure",
    "recover_control",
    "other",
    "mixed",
    "unknown",
)

MAX_OUTPUT_CHARS: Final[int] = 4000
ANNOTATION_SCHEMA: Final[str] = "dci-behavior-annotation-v1"

_DOC_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:d\d{3,}|doc(?:[_-]?[A-Za-z0-9][A-Za-z0-9_-]*)))(?=(?:\.[A-Za-z0-9]+)?(?:\b|$))",
    re.IGNORECASE,
)
_NON_DOCUMENT_IDS = frozenset({"doc", "doc_id", "docid", "document_id", "documentid"})
_TURN_RE = re.compile(r"\bturn\s*=\s*(\d+)", re.IGNORECASE)
_EXIT_RE = re.compile(r"(?:^|\n)\s*(?:exit[_ ]code|returncode)\s*[:=]\s*(-?\d+)", re.IGNORECASE)
_THINK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)

_START_TYPES = frozenset(
    {
        "tool_execution_start",
        "tool_call",
        "toolcall",
        "tool_call_start",
        "toolcall_start",
    }
)
_END_TYPES = frozenset(
    {
        "tool_execution_end",
        "tool_result",
        "toolresult",
        "tool_call_end",
        "toolcall_end",
    }
)


def _canonical(value: Any) -> str:
    """Return a stable key for JSON-like tool arguments."""

    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr(value)


def _unique(values: Sequence[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[str] = set()
    for value in values:
        key = _canonical(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _string(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float, bool)):
        return str(value)
    return None


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        return int(value)
    return None


def _doc_ids(value: Any) -> list[str]:
    """Extract document-looking IDs from observed text or a path value.

    The pattern intentionally does not treat arbitrary words as document IDs.
    DCI corpora use ``d000123``; ``doc-1`` and ``doc_1`` are accepted for
    small synthetic traces used by tests and downstream users.
    """

    if not isinstance(value, str):
        return []
    return _unique(
        [
            match.group(1)
            for match in _DOC_ID_RE.finditer(value)
            if match.group(1).lower() not in _NON_DOCUMENT_IDS
        ]
    )


def _content_text(value: Any) -> str:
    """Collect text blocks without interpreting their contents."""

    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if isinstance(value.get("text"), str):
            return value["text"]
        pieces: list[str] = []
        for key in ("output", "stdout", "stderr", "content", "result"):
            if key in value:
                text = _content_text(value[key])
                if text:
                    pieces.append(text)
        return "\n".join(pieces)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        return "\n".join(text for item in value if (text := _content_text(item)))
    return ""


def _visible_text(value: Any) -> str:
    """Remove encrypted/private reasoning blocks from assistant text."""

    text = _content_text(value)
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    text = _THINK_OPEN_RE.sub("", text)
    return text.strip()


def _turn(value: Any) -> int | None:
    if isinstance(value, Mapping):
        for key in ("turn", "turn_id", "turnId", "turn_number", "turnNumber"):
            result = _int(value.get(key))
            if result is not None:
                return result
    result = _int(value)
    if result is not None:
        return result
    if isinstance(value, str):
        match = _TURN_RE.search(value)
        if match:
            return int(match.group(1))
    return None


def _call_id(value: Mapping[str, Any]) -> str | None:
    for key in ("toolCallId", "tool_call_id", "toolCallID", "call_id", "id"):
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _tool_name(value: Mapping[str, Any]) -> str | None:
    for key in ("toolName", "tool_name", "name", "tool"):
        candidate = value.get(key)
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _arguments(value: Mapping[str, Any]) -> Any:
    for key in ("args", "arguments", "parameters", "input"):
        if key not in value:
            continue
        arguments = value[key]
        if isinstance(arguments, str):
            try:
                return json.loads(arguments)
            except json.JSONDecodeError:
                return arguments
        return arguments
    return None


def _shell_command(args: Any) -> str | None:
    if isinstance(args, str):
        return args
    if not isinstance(args, Mapping):
        return None
    for key in ("command", "cmd", "script"):
        if isinstance(args.get(key), str):
            return args[key]
    return None


@dataclass
class _ShellInfo:
    tags: set[str] = field(default_factory=set)
    simple_search: bool = False
    explicit_read: bool = False


def _analyse_shell(command: str) -> _ShellInfo:
    """Classify shell syntax without evaluating it."""

    info = _ShellInfo()
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        info.tags.update({"shell_parse_error", "mixed_syntax"})
        return info

    if not tokens:
        return info

    lower_tokens = [token.lower() for token in tokens]
    command_names: list[str] = []
    separators = {"|", ";", "&&", "||", "&", "\n"}
    expect_command = True
    for token in lower_tokens:
        if token in separators:
            expect_command = True
            continue
        if token in {"do", "then", "else"}:
            expect_command = True
            continue
        if token == "done":
            expect_command = True
            continue
        if expect_command:
            command_names.append(Path(token).name)
            expect_command = False

    has_pipeline = bool(re.search(r"\|", command))
    has_multicommand = bool(re.search(r"(?:;|&&|\|\||\n|(?<!\|)&(?!\|))", command))
    has_loop = bool(re.search(r"\b(?:for|while|until)\b", command, re.IGNORECASE)) or bool(
        re.search(r"\bdo\b.*\bdone\b", command, re.IGNORECASE | re.DOTALL)
    )
    has_substitution = "$(" in command
    has_control_flow = bool(re.search(r"\b(?:if|case|function|select)\b", command, re.IGNORECASE))

    if has_pipeline:
        info.tags.update({"pipeline", "mixed_syntax"})
    if has_multicommand:
        info.tags.update({"multicommand", "compound", "mixed_syntax"})
    if has_loop:
        info.tags.update({"loop", "mixed_syntax"})
    if has_substitution or has_control_flow:
        info.tags.add("mixed_syntax")

    searches = {"rg", "grep", "egrep", "fgrep", "git-grep"}
    search_names = [name for name in command_names if name in searches]
    if search_names:
        info.tags.add("search")
    info.simple_search = len(command_names) == 1 and bool(search_names) and not (
        has_pipeline or has_multicommand or has_loop or has_substitution or has_control_flow
    )

    output_limiter = any(name in {"head", "tail"} for name in command_names) or bool(
        re.search(r"\bsed\s+[^\n;]*\b(?:p|q)\b", command, re.IGNORECASE)
    )
    if output_limiter:
        info.tags.add("output_limit")

    if any(name in {"ls", "find", "tree", "pwd"} for name in command_names):
        info.tags.add("directory_read")

    # Python and awk may do anything.  Record the syntax, but do not call it a
    # search or document read based on source code inside the command.
    if any(name in {"python", "python3", "pypy", "awk", "gawk"} for name in command_names):
        if any(name in {"python", "python3", "pypy"} for name in command_names):
            info.tags.add("shell_python")
        if any(name in {"awk", "gawk"} for name in command_names):
            info.tags.add("shell_awk")

    exposure_names = {"cat", "head", "tail", "sed", "less", "more", "cut", "dd"}
    listing_pipeline = (
        has_pipeline
        and output_limiter
        and (bool(search_names) or any(name in {"ls", "find", "tree", "pwd"} for name in command_names))
    )
    if any(name in exposure_names for name in command_names) and not listing_pipeline:
        info.tags.add("bash_exposure")
        # Shell output can expose body text, but it is never a structured read
        # receipt.  Keep that distinction explicit in the feature tags.

    return info


def _operation_info(tool: str | None, args: Any) -> _ShellInfo:
    name = (tool or "").lower()
    if name in {"bash", "shell", "sh", "command"}:
        command = _shell_command(args)
        return _analyse_shell(command) if command is not None else _ShellInfo(tags={"unknown_syntax"})
    info = _ShellInfo()
    if name in {"read", "file_read", "document_read", "inspect"}:
        info.tags.update({"document_read", "read_receipt"})
        info.explicit_read = True
    elif name in {"search", "grep", "rg"}:
        info.tags.add("search")
        info.simple_search = True
    elif name in {"ls", "list", "find", "directory"}:
        info.tags.add("directory_read")
    return info


def _result_parts(record: Mapping[str, Any]) -> tuple[Any, Mapping[str, Any] | None, bool | None]:
    """Return raw result, details, and isError from an end record."""

    raw_result = record.get("result")
    if raw_result is None and "output" in record:
        raw_result = record.get("output")
    details: Mapping[str, Any] | None = None
    is_error: bool | None = None
    if isinstance(raw_result, Mapping):
        candidate = raw_result.get("details")
        if isinstance(candidate, Mapping):
            details = candidate
        if isinstance(raw_result.get("isError"), bool):
            is_error = raw_result["isError"]
    if details is None:
        candidate = record.get("details")
        if isinstance(candidate, Mapping):
            details = candidate
    if isinstance(record.get("isError"), bool):
        is_error = record["isError"]
    return raw_result, details, is_error


def _receipt_from_result(
    tool: str | None,
    raw_result: Any,
    details: Mapping[str, Any] | None,
    is_error: bool | None,
) -> dict[str, Any] | None:
    if is_error is True or not isinstance(details, Mapping):
        return None
    receipt = details.get("receipt")
    if isinstance(receipt, Mapping):
        return dict(receipt)
    if not details.get("bodyEvidence") or (tool or "").lower() not in {
        "read",
        "file_read",
        "document_read",
        "inspect",
    }:
        return None
    doc_id = details.get("doc_id")
    path = details.get("path")
    if not isinstance(doc_id, str) and isinstance(path, str):
        ids = _doc_ids(path)
        doc_id = ids[0] if ids else None
    result: dict[str, Any] = {"body_evidence": True}
    if isinstance(doc_id, str):
        result["doc_id"] = doc_id
    if isinstance(path, str):
        result["path"] = path
    if isinstance(raw_result, Mapping) and isinstance(raw_result.get("details"), Mapping):
        for key in ("bytes", "returned_bytes", "returned_codepoints"):
            if key in raw_result["details"] and key not in result:
                result[key] = raw_result["details"][key]
    return result if len(result) > 1 else None


def _status(
    raw_result: Any,
    details: Mapping[str, Any] | None,
    is_error: bool | None,
    *,
    simple_search: bool,
    output_text: str,
) -> tuple[str, int | None]:
    exit_code: int | None = None
    if isinstance(details, Mapping):
        for key in ("exitCode", "exit_code", "returncode", "return_code"):
            exit_code = _int(details.get(key))
            if exit_code is not None:
                break
    if exit_code is None and isinstance(raw_result, Mapping):
        for key in ("exitCode", "exit_code", "returncode", "return_code"):
            exit_code = _int(raw_result.get(key))
            if exit_code is not None:
                break
    if exit_code is None:
        match = _EXIT_RE.search(output_text)
        if match:
            exit_code = int(match.group(1))

    raw_status: str | None = None
    if isinstance(details, Mapping):
        for key in ("status", "result_status"):
            if isinstance(details.get(key), str):
                raw_status = details[key].lower()
                break
    if raw_status is None and isinstance(raw_result, Mapping):
        candidate = raw_result.get("status")
        if isinstance(candidate, str):
            raw_status = candidate.lower()
    if raw_status in {"success", "ok", "completed", "complete"} and (exit_code in (None, 0)):
        return "success", exit_code
    if raw_status in {"timeout", "timed_out", "timed-out"}:
        return "timeout", exit_code
    if raw_status in {"terminated", "killed", "cancelled", "canceled"}:
        return "terminated", exit_code
    if simple_search and exit_code == 1:
        return "no_match", exit_code
    if exit_code == 0:
        return "success", exit_code
    if raw_status:
        return raw_status, exit_code
    if is_error is True:
        return "error", exit_code
    if exit_code is not None and exit_code != 0:
        return "nonzero_exit", exit_code
    if raw_result is None and details is None and is_error is not True:
        return "unknown", None
    return "success", exit_code


@dataclass
class _CallBuilder:
    key: str
    call_id: str | None
    ordinal: int
    tool: str | None = None
    args: Any = None
    turn: int | None = None
    output_full: str = ""
    result_status: str = "unknown"
    exit_code: int | None = None
    operation_tags: set[str] = field(default_factory=set)
    explicit_doc_ids: list[str] = field(default_factory=list)
    observed_doc_ids: list[str] = field(default_factory=list)
    read_doc_ids: list[str] = field(default_factory=list)
    read_receipts: list[dict[str, Any]] = field(default_factory=list)
    event_indexes: list[int] = field(default_factory=list)
    message_indexes: list[int] = field(default_factory=list)
    seen_start: bool = False
    seen_end: bool = False
    simple_search: bool = False

    def add_doc_ids(self, values: Sequence[str]) -> None:
        self.explicit_doc_ids = _unique([*self.explicit_doc_ids, *values])

    def add_read_ids(self, values: Sequence[str]) -> None:
        self.read_doc_ids = _unique([*self.read_doc_ids, *values])

    def add_observed_ids(self, values: Sequence[str]) -> None:
        self.observed_doc_ids = _unique([*self.observed_doc_ids, *values])

    def add_receipt(self, receipt: Mapping[str, Any]) -> None:
        if _canonical(receipt) not in {_canonical(item) for item in self.read_receipts}:
            self.read_receipts.append(dict(receipt))


class _TraceState:
    def __init__(self) -> None:
        self.calls: list[_CallBuilder] = []
        self.by_id: dict[str, _CallBuilder] = {}
        self.by_signature: dict[str, list[_CallBuilder]] = {}
        self.assistant_visible_text: list[str] = []
        self.message_usage: list[dict[str, Any]] = []
        self.turn_boundaries = 0

    def _get_call(self, call_id: str | None, tool: str | None, args: Any) -> _CallBuilder:
        signature = _canonical({"tool": tool, "args": args})
        if call_id is not None and call_id in self.by_id:
            return self.by_id[call_id]
        if call_id is None:
            for candidate in self.by_signature.get(signature, []):
                if not candidate.seen_end:
                    return candidate
        key = call_id or f"anonymous-{len(self.calls) + 1}"
        call = _CallBuilder(key=key, call_id=call_id, ordinal=len(self.calls) + 1, tool=tool, args=args)
        self.calls.append(call)
        self.by_signature.setdefault(signature, []).append(call)
        if call_id is not None:
            self.by_id[call_id] = call
        return call

    def _remember_pointer(self, call: _CallBuilder, source: str, index: int) -> None:
        target = call.event_indexes if source == "event" else call.message_indexes
        if index not in target:
            target.append(index)

    def _start(
        self,
        record: Mapping[str, Any],
        *,
        source: str,
        index: int,
        parent_event: int | None = None,
    ) -> _CallBuilder:
        tool = _tool_name(record)
        args = _arguments(record)
        call = self._get_call(_call_id(record), tool, args)
        if call.tool is None and tool is not None:
            call.tool = tool
        if call.args is None and args is not None:
            call.args = args
        call.seen_start = True
        self._remember_pointer(call, source, parent_event if parent_event is not None else index)
        if source == "message":
            self._remember_pointer(call, "message", index)
        info = _operation_info(call.tool, call.args)
        call.operation_tags.update(info.tags)
        call.simple_search = call.simple_search or info.simple_search
        for value in _doc_ids_from_arguments(call.tool, call.args):
            call.add_doc_ids([value])
        candidate_turn = _turn(record)
        if candidate_turn is not None:
            call.turn = candidate_turn
        return call

    def _end(
        self,
        record: Mapping[str, Any],
        *,
        source: str,
        index: int,
        parent_event: int | None = None,
    ) -> _CallBuilder:
        call_id = _call_id(record)
        tool = _tool_name(record)
        args = _arguments(record)
        call = self._get_call(call_id, tool, args)
        if call.tool is None and tool is not None:
            call.tool = tool
        if call.args is None and args is not None:
            call.args = args
        call.seen_end = True
        self._remember_pointer(call, source, parent_event if parent_event is not None else index)
        if source == "message":
            self._remember_pointer(call, "message", index)
        raw_result, details, is_error = _result_parts(record)
        output_text = _content_text(raw_result)
        if not output_text and isinstance(record.get("content"), (Mapping, list, tuple, str)):
            output_text = _content_text(record.get("content"))
        info = _operation_info(call.tool, call.args)
        call.operation_tags.update(info.tags)
        call.simple_search = call.simple_search or info.simple_search
        status, exit_code = _status(
            raw_result,
            details,
            is_error,
            simple_search=call.simple_search,
            output_text=output_text,
        )
        if call.result_status == "unknown" or len(output_text) > len(call.output_full):
            call.result_status = status
        if call.exit_code is None or exit_code is not None:
            call.exit_code = exit_code
        if len(output_text) > len(call.output_full):
            call.output_full = output_text
        output_ids = _doc_ids(output_text)
        call.add_doc_ids(output_ids)
        call.add_observed_ids(output_ids)
        receipt = _receipt_from_result(call.tool, raw_result, details, is_error)
        if receipt is not None:
            call.add_receipt(receipt)
            receipt_ids = []
            if isinstance(receipt.get("doc_id"), str):
                receipt_ids.append(receipt["doc_id"])
            receipt_ids.extend(_doc_ids(receipt.get("path")))
            call.add_doc_ids(receipt_ids)
            call.add_observed_ids(receipt_ids)
            call.add_read_ids(receipt_ids)
            call.operation_tags.update({"document_read", "read_receipt"})
        if status == "no_match":
            call.operation_tags.add("no_match")
        if output_text and "[output limit exceeded" in output_text.lower():
            call.operation_tags.add("output_limit")
        candidate_turn = _turn(output_text) or _turn(record) or _turn(details)
        if candidate_turn is not None:
            call.turn = candidate_turn
        return call

    def _assistant(self, message: Mapping[str, Any], *, source: str, index: int, parent_event: int | None = None) -> None:
        usage = message.get("usage")
        if isinstance(usage, Mapping):
            self.message_usage.append(dict(usage))
        content = message.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
            for item in content:
                if not isinstance(item, Mapping):
                    continue
                item_type = str(item.get("type", "")).lower()
                if item_type in {"toolcall", "tool_call", "tool-call"}:
                    self._start(
                        item,
                        source=source,
                        index=index,
                        parent_event=parent_event,
                    )
                elif item_type in {"text", "output_text"}:
                    text = _visible_text(item.get("text", item.get("content", "")))
                    if text and text not in self.assistant_visible_text:
                        self.assistant_visible_text.append(text)
        else:
            text = _visible_text(content)
            if text and text not in self.assistant_visible_text:
                self.assistant_visible_text.append(text)

    def _message(self, message: Any, *, source: str, index: int, parent_event: int | None = None) -> None:
        if not isinstance(message, Mapping):
            return
        role = str(message.get("role", "")).lower()
        item_type = str(message.get("type", "")).lower()
        if role == "assistant":
            self._assistant(message, source=source, index=index, parent_event=parent_event)
            return
        if role in {"toolresult", "tool_result", "tool"} or item_type in {"toolresult", "tool_result"}:
            self._end(message, source=source, index=index, parent_event=parent_event)
            return
        if item_type in {"toolcall", "tool_call"}:
            self._start(message, source=source, index=index, parent_event=parent_event)

    def event(self, event: Any, index: int) -> None:
        if not isinstance(event, Mapping):
            return
        event_type = str(event.get("type", "")).lower()
        if event_type == "turn_end":
            self.turn_boundaries += 1
            self._message(event.get("message"), source="event", index=index, parent_event=index)
            tool_results = event.get("toolResults")
            if isinstance(tool_results, Sequence) and not isinstance(tool_results, (str, bytes, bytearray)):
                for result in tool_results:
                    self._message(result, source="event", index=index, parent_event=index)
            return
        if event_type in _START_TYPES or "args" in event or "arguments" in event:
            self._start(event, source="event", index=index)
        if event_type in _END_TYPES or "result" in event or "isError" in event:
            self._end(event, source="event", index=index)
        nested_message = event.get("message")
        if isinstance(nested_message, Mapping):
            self._message(nested_message, source="event", index=index, parent_event=index)

    def message(self, message: Any, index: int) -> None:
        self._message(message, source="message", index=index)

    def finish(self) -> list[dict[str, Any]]:
        signatures: dict[str, int] = {}
        result: list[dict[str, Any]] = []
        for call in self.calls:
            signature = _canonical({"tool": call.tool or "unknown", "args": call.args if call.args is not None else {}})
            repeated = signature in signatures
            if not repeated:
                signatures[signature] = call.ordinal
            output_chars = len(call.output_full)
            output_truncated = output_chars > MAX_OUTPUT_CHARS
            operation_tags = set(call.operation_tags)
            if output_truncated:
                operation_tags.add("truncated_output")
            read_ids = _unique(call.read_doc_ids)
            explicit_ids = _unique(call.explicit_doc_ids)
            evidence_pointer = {
                "events": sorted(set(call.event_indexes)),
                "messages": sorted(set(call.message_indexes)),
            }
            result.append(
                {
                    "call_id": call.call_id,
                    "ordinal": call.ordinal,
                    "turn": call.turn,
                    "tool": call.tool or "unknown",
                    "args": call.args if call.args is not None else {},
                    "result_status": call.result_status,
                    "exit_code": call.exit_code,
                    "output_text": call.output_full[:MAX_OUTPUT_CHARS],
                    "output_chars": output_chars,
                    "output_text_chars": min(output_chars, MAX_OUTPUT_CHARS),
                    "output_original_chars": output_chars,
                    "output_truncated": output_truncated,
                    "truncated": output_truncated,
                    "operation_tags": sorted(operation_tags),
                    "explicit_doc_ids": explicit_ids,
                    "observed_doc_ids": _unique(call.observed_doc_ids),
                    "read_doc_ids": read_ids,
                    "read_receipts": [dict(receipt) for receipt in call.read_receipts],
                    "repeated": repeated,
                    "evidence_pointer": evidence_pointer,
                    # A trace currently has no trustworthy per-call timing.
                    "started_at": None,
                    "ended_at": None,
                    "duration_seconds": None,
                }
            )
        return result


def _doc_ids_from_arguments(tool: str | None, args: Any) -> list[str]:
    if not isinstance(args, Mapping):
        return []
    name = (tool or "").lower()
    if name not in {"read", "file_read", "document_read", "inspect"}:
        return []
    for key in ("path", "file", "filename"):
        value = args.get(key)
        if isinstance(value, str):
            return _doc_ids(value)
    return []


def _normalize_ids(value: Any, *, qrels: bool = False) -> tuple[list[str], bool]:
    if value is None:
        return [], False
    if isinstance(value, Mapping):
        ids: list[str] = []
        for key, score in value.items():
            if not isinstance(key, str):
                continue
            if qrels:
                if isinstance(score, bool):
                    if not score:
                        continue
                elif isinstance(score, (int, float)) and score <= 0:
                    continue
            ids.append(key)
        return _unique(ids), True
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return _unique([item for item in value if isinstance(item, str)]), True
    return [], False


def _coverage(sample: Mapping[str, Any], calls: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], float | None]:
    gold_ids, gold_known = _normalize_ids(sample.get("qrels"), qrels=True)
    selected_ids, selected_known = _normalize_ids(sample.get("ranked_doc_ids"))
    observed: list[str] = []
    read: list[str] = []
    for call in calls:
        observed = _unique([*observed, *call.get("observed_doc_ids", [])])
        read = _unique([*read, *call.get("read_doc_ids", [])])

    gold_observed = [doc_id for doc_id in gold_ids if doc_id in observed]
    selected_observed = [doc_id for doc_id in selected_ids if doc_id in observed]
    gold_read = [doc_id for doc_id in gold_ids if doc_id in read]
    selected_read = [doc_id for doc_id in selected_ids if doc_id in read]
    coverage = {
        "gold": {
            "known": gold_known,
            "ids": gold_ids,
            "observable_ids": gold_observed,
            "read_ids": gold_read,
            "missing_ids": [doc_id for doc_id in gold_ids if doc_id not in observed],
            "unknown": not gold_known,
        },
        "selected": {
            "known": selected_known,
            "ids": selected_ids,
            "observable_ids": selected_observed,
            "read_ids": selected_read,
            "missing_ids": [doc_id for doc_id in selected_ids if doc_id not in observed],
            "unknown": not selected_known,
        },
        "observable_gold_ids": gold_observed,
        "observable_selected_ids": selected_observed,
        "gold_selected_match_ids": [doc_id for doc_id in gold_ids if doc_id in selected_ids],
        "observable_gold_selected_match_ids": [
            doc_id for doc_id in gold_ids if doc_id in selected_ids and doc_id in observed
        ],
        "unknown": {"gold": not gold_known, "selected": not selected_known},
        "missing": {
            "gold": [doc_id for doc_id in gold_ids if doc_id not in observed],
            "selected": [doc_id for doc_id in selected_ids if doc_id not in observed],
        },
    }
    visibility = None
    if selected_known:
        visibility = 1.0 if not selected_ids else len(selected_read) / len(selected_ids)
    return coverage, visibility


def _usage(sample: Mapping[str, Any], payload: Mapping[str, Any], message_usage: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    candidates: list[tuple[str, Mapping[str, Any]]] = []
    for key in ("usage_summary", "usage"):
        value = sample.get(key)
        if isinstance(value, Mapping):
            candidates.append(("sample", value))
    for key in ("usage_summary", "usage"):
        value = payload.get(key)
        if isinstance(value, Mapping):
            candidates.append(("trace", value))

    source = candidates[0][0] if candidates else None
    merged: dict[str, Any] = {}
    aliases = {
        "input_tokens": ("input_tokens", "input", "prompt_tokens"),
        "output_tokens": ("output_tokens", "output", "completion_tokens"),
        "total_tokens": ("total_tokens", "total"),
        "turns": ("turns",),
    }
    for output_key, keys in aliases.items():
        for _, value in candidates:
            candidate = next((_int(value.get(key)) for key in keys if key in value), None)
            if candidate is not None:
                merged[output_key] = candidate
                break
        merged.setdefault(output_key, None)
    trajectory = sample.get("trajectory_tokens")
    if trajectory is None:
        trajectory = payload.get("trajectory_tokens")
    merged["trajectory_tokens"] = _int(trajectory)
    available = None
    for _, value in candidates:
        if isinstance(value.get("available"), bool):
            available = value["available"]
            break
    if available is None:
        available = any(value is not None for key, value in merged.items() if key != "trajectory_tokens") or merged[
            "trajectory_tokens"
        ] is not None
    merged["available"] = available
    merged["source"] = source or ("assistant_messages" if message_usage else None)
    if not candidates and message_usage:
        totals = []
        for value in message_usage:
            input_tokens = _int(value.get("input", value.get("input_tokens")))
            output_tokens = _int(value.get("output", value.get("output_tokens")))
            if input_tokens is not None or output_tokens is not None:
                totals.append((input_tokens or 0, output_tokens or 0))
        if totals:
            merged["input_tokens"] = sum(item[0] for item in totals)
            merged["output_tokens"] = sum(item[1] for item in totals)
            merged["total_tokens"] = merged["input_tokens"] + merged["output_tokens"]
            merged["turns"] = len(totals)
            merged["available"] = True
            merged["source"] = "assistant_messages"
    return merged


def _load_trace(sample: Mapping[str, Any]) -> tuple[Mapping[str, Any] | None, str, str | None, list[str]]:
    """Load trace bytes and classify artifact availability without execution."""

    issues: list[str] = []
    path_value = sample.get("trace_path")
    if path_value:
        path = Path(str(path_value))
        try:
            raw = path.read_bytes()
        except (OSError, ValueError):
            return None, "missing", None, ["trace_unreadable"]
        source_hash = hashlib.sha256(raw).hexdigest()
        expected = sample.get("trace_sha256")
        if isinstance(expected, str) and expected and expected.lower() != source_hash:
            issues.append("trace_sha256_mismatch")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, "partial", source_hash, [*issues, "trace_json_incomplete"]
    else:
        payload = sample.get("trace")
        if payload is None:
            payload = sample.get("trace_payload")
        if payload is None:
            return None, "missing", None, ["trace_path_missing"]
        source_hash = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()

    if not isinstance(payload, Mapping):
        return None, "malformed", source_hash, [*issues, "trace_not_object"]
    payload = dict(payload)
    events = payload.get("events", [])
    messages = payload.get("messages", [])
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
        return payload, "malformed", source_hash, [*issues, "events_not_array"]
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        return payload, "malformed", source_hash, [*issues, "messages_not_array"]
    if payload.get("partial") is True or payload.get("trace_unavailable") or payload.get("partial_trace"):
        issues.append("trace_marked_partial")
    availability = "partial" if issues and "trace_sha256_mismatch" not in issues else "available"
    if "trace_sha256_mismatch" in issues:
        availability = "malformed"
    return payload, availability, source_hash, issues


def _empty_summary(
    sample: Mapping[str, Any],
    *,
    availability: str,
    source_hash: str | None,
    issues: Sequence[str],
) -> dict[str, Any]:
    coverage, visibility = _coverage(sample, [])
    return {
        "call_count": 0,
        "tool_counts": {},
        "tool_shares": {},
        "operation_counts": {},
        "operation_shares": {},
        "status_counts": {},
        "repeat_count": 0,
        "repeated_call_count": 0,
        "truncated_call_count": 0,
        "output_chars": 0,
        "read_receipt_count": 0,
        "bash_exposure_count": 0,
        "turn_count": 0,
        "coverage": coverage,
        "evidence_visibility_lower_bound": visibility,
        "assistant_visible_text": [],
        "usage": {"available": False, "source": None},
        "source_hash": source_hash,
        "issues": list(issues),
        "availability": availability,
    }


def extract_behavior(sample: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic observable tool behaviour for one sample.

    ``sample`` is a result index record.  Trace bytes are read locally; no
    command, network request, model, or evaluation is launched.
    """

    if not isinstance(sample, Mapping):
        raise TypeError("sample must be a mapping")
    payload, availability, source_hash, issues = _load_trace(sample)
    sample_id = sample.get("sample_id")
    if sample_id is None:
        sample_id = sample.get("query_id")
    if sample_id is None:
        sample_id = "unknown"
    if payload is None:
        return {
            "sample_id": sample_id,
            "availability": availability,
            "calls": [],
            "summary": _empty_summary(
                sample,
                availability=availability,
                source_hash=source_hash,
                issues=issues,
            ),
        }

    state = _TraceState()
    for index, event in enumerate(payload.get("events", [])):
        state.event(event, index)
    for index, message in enumerate(payload.get("messages", [])):
        state.message(message, index)
    calls = state.finish()

    coverage, visibility = _coverage(sample, calls)
    tool_counts = Counter(call["tool"] for call in calls)
    operation_counts = Counter(tag for call in calls for tag in call["operation_tags"])
    status_counts = Counter(call["result_status"] for call in calls)
    denominator = len(calls)
    tool_shares = {name: count / denominator for name, count in sorted(tool_counts.items())} if denominator else {}
    operation_shares = {
        name: count / denominator for name, count in sorted(operation_counts.items())
    } if denominator else {}
    observed_ids = _unique([doc_id for call in calls for doc_id in call.get("observed_doc_ids", [])])
    read_ids = _unique([doc_id for call in calls for doc_id in call["read_doc_ids"]])
    summary = {
        "call_count": len(calls),
        "tool_counts": dict(sorted(tool_counts.items())),
        "tool_shares": tool_shares,
        "operation_counts": dict(sorted(operation_counts.items())),
        "operation_shares": operation_shares,
        "status_counts": dict(sorted(status_counts.items())),
        "repeat_count": sum(1 for call in calls if call["repeated"]),
        "repeated_call_count": sum(1 for call in calls if call["repeated"]),
        "truncated_call_count": sum(1 for call in calls if call["output_truncated"]),
        "output_chars": sum(call["output_chars"] for call in calls),
        "read_receipt_count": sum(len(call["read_receipts"]) for call in calls),
        "bash_exposure_count": sum("bash_exposure" in call["operation_tags"] for call in calls),
        "turn_count": max(
            [state.turn_boundaries]
            + [call["turn"] for call in calls if isinstance(call["turn"], int)]
            + [0]
        ),
        "observed_doc_ids": observed_ids,
        "read_doc_ids": read_ids,
        "coverage": coverage,
        "evidence_visibility_lower_bound": visibility,
        "assistant_visible_text": [text[:1000] for text in state.assistant_visible_text[-5:]],
        "usage": _usage(sample, payload, state.message_usage),
        "source_hash": source_hash,
        "issues": list(issues),
        "availability": availability,
    }
    return {
        "sample_id": sample_id,
        "availability": availability,
        "calls": calls,
        "summary": summary,
    }


def _blind_value(value: Any, forbidden: Sequence[str]) -> Any:
    """Copy a JSON-like value while removing model/path identifying strings."""

    forbidden_lower = [item.lower() for item in forbidden if item]
    if isinstance(value, str):
        if any(item in value.lower() for item in forbidden_lower):
            return "<redacted>"
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in {
                "model",
                "provider",
                "trace_path",
                "path_identifying_model",
                "qrels",
                "gold",
                "metrics",
                "scores",
                "ranked_doc_ids",
                "valid",
            }:
                continue
            result[key_text] = _blind_value(item, forbidden)
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_blind_value(item, forbidden) for item in value]
    return value


def annotation_packet(sample: dict[str, Any], behavior: Mapping[str, Any]) -> dict[str, Any]:
    """Build a blind, ordered packet for human or agent annotation.

    Intent labels are intentionally absent.  The packet carries the taxonomy
    and an explicitly unreviewed hint section so downstream annotation cannot
    mistake static rules for a semantic ground truth label.
    """

    if not isinstance(sample, Mapping):
        raise TypeError("sample must be a mapping")
    if not isinstance(behavior, Mapping):
        raise TypeError("behavior must be a mapping")
    raw_id = str(sample.get("sample_id") or behavior.get("sample_id") or sample.get("query_id") or "unknown")
    opaque_source = f"{raw_id}\x00{sample.get('query_id', '')}"
    opaque_id = "sample-" + hashlib.sha256(opaque_source.encode("utf-8")).hexdigest()[:24]
    model = sample.get("model")
    trace_path = sample.get("trace_path")
    forbidden = [str(item) for item in (model, trace_path) if item is not None]
    summary = behavior.get("summary") if isinstance(behavior.get("summary"), Mapping) else {}
    calls = behavior.get("calls") if isinstance(behavior.get("calls"), Sequence) else []
    ordered_calls: list[dict[str, Any]] = []
    evidence_pointers: list[Any] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        safe_call: dict[str, Any] = {}
        for key in (
            "call_id",
            "ordinal",
            "turn",
            "tool",
            "args",
            "result_status",
            "exit_code",
            "output_text",
            "output_chars",
            "output_text_chars",
            "output_original_chars",
            "output_truncated",
            "operation_tags",
            "explicit_doc_ids",
            "observed_doc_ids",
            "read_doc_ids",
            "read_receipts",
            "repeated",
            "evidence_pointer",
        ):
            if key in call:
                safe_call[key] = _blind_value(call[key], forbidden)
        # Annotation packets are meant for review, so keep excerpts small
        # even when the feature cache retains the 4000-character call text.
        output = safe_call.get("output_text")
        if isinstance(output, str) and len(output) > 1000:
            safe_call["output_text"] = output[:1000]
            safe_call["output_excerpt_truncated"] = True
        else:
            safe_call["output_excerpt_truncated"] = False
        ordered_calls.append(safe_call)
        if "evidence_pointer" in safe_call:
            evidence_pointers.append(safe_call["evidence_pointer"])

    source_hash = summary.get("source_hash")
    if not isinstance(source_hash, str) or not source_hash:
        source_hash = sample.get("trace_sha256")
    if not isinstance(source_hash, str) or not source_hash:
        source_hash = hashlib.sha256(_canonical(ordered_calls).encode("utf-8")).hexdigest()
    assistant_text = summary.get("assistant_visible_text", [])
    if isinstance(assistant_text, Sequence) and not isinstance(assistant_text, (str, bytes, bytearray)):
        assistant_text = [
            _blind_value(str(text)[:1000], forbidden)
            for text in assistant_text
            if isinstance(text, str)
        ]
    else:
        assistant_text = []
    context = {
        "task": _blind_value(sample.get("task"), forbidden),
        "tier": _blind_value(sample.get("tier"), forbidden),
        "query_id": _blind_value(sample.get("query_id"), forbidden),
        "availability": behavior.get("availability"),
        "source_hash": source_hash,
    }
    return {
        "schema_version": ANNOTATION_SCHEMA,
        "sample_id": opaque_id,
        "query_text": _blind_value(str(sample.get("query_text") or ""), forbidden),
        "context": context,
        # ``calls`` is the stable consumer-facing name and is ordered by
        # first observation in the trace.
        "calls": ordered_calls,
        "evidence_pointers": evidence_pointers,
        "assistant_visible_text": assistant_text,
        "taxonomy": list(PRIMARY_INTENTS),
        "rule_hints": {"status": "unreviewed", "items": []},
    }


__all__ = ["PRIMARY_INTENTS", "annotation_packet", "extract_behavior"]
