"""Group blinded trajectories by question for lossless, on-demand offline viewing."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from dci_bench.analysis.common import read_json
from dci_bench.analysis.statistics import tool_family

BEHAVIOR_FIELDS = (
    "inspect_share", "inspect_majority", "read_tool_share", "read_tool_majority",
    "missed_by_read_count", "iterative_check_then_find_count", "bash_inspect_count",
    "error_then_recovery", "compare_rank_used", "scripted_compute_used",
)
ARCHIVE_PATH = re.compile(r"/mnt/afs2?/[^\s\"'`<>]+")


def _packet_text(value):
    if isinstance(value, str):
        return ARCHIVE_PATH.sub("[本地路径]", value)
    if isinstance(value, dict):
        return {k: _packet_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_packet_text(v) for v in value]
    return value


def build_trajectories(plan: dict, samples: list[dict], annotations: list[dict],
                       annotation_coverage: list[dict], tables: dict) -> tuple[dict, list[dict], dict]:
    """Retain packet call order for both UI steps and chart transition counts."""
    packets = {r["sample_id"]: Path(r["packet"]) for r in plan["annotations"]}
    labels = {(r["sample_id"], r["call_id"]): r for r in annotations}
    states = {r["sample_id"]: r for r in annotation_coverage}
    behaviors = {r["sample_id"]: r for r in tables.get("C", {}).get("deterministic_behaviors", [])}
    evidence = {r["sample_id"]: {s["call_id"]: s for s in r.get("bash_exposure_steps", [])}
                for r in tables.get("D", {}).get("sample_evidence", []) if r["sample_id"] in packets}
    groups = defaultdict(list)
    for sample in samples:
        if sample["sample_id"] in packets:
            groups[sample["task"], sample["query_id"]].append(sample)
    index, tools, shards = [], {}, {}
    for shard_number, (_, group) in enumerate(sorted(groups.items()), 1):
        payload = {}
        shard = f"trace-{shard_number:03d}"
        for sample in sorted(group, key=lambda r: (r["model"], r["tier"])):
            sid = sample["sample_id"]
            packet = read_json(packets[sid])
            gold = {doc for doc, relevance in sample["qrels"].items() if relevance > 0}
            seen, steps = set(), []
            for call in packet["calls"]:
                cid = call["call_id"]
                tools[sid, cid] = tool_family(call["tool"])
                first_gold = [doc for doc in call["observed_doc_ids"] if doc in gold and doc not in seen]
                seen.update(first_gold)
                step = evidence.get(sid, {}).get(cid, {})
                label = labels.get((sid, cid), {})
                full = step.get("bash_full_text_doc_ids", [])
                steps.append({
                    "step": call["ordinal"], "tool": call["tool"], "call_id": cid,
                    "args": _packet_text(call["args"]), "output": _packet_text(call.get("output_text")),
                    "intent": label.get("primary_intent"), "amended": label.get("amended", False),
                    "first_gold": first_gold, "read": call["read_doc_ids"], "bash_full": full,
                    "bash_snippet": [d for d in step.get("bash_snippet_doc_ids", []) if d not in full],
                    "output_truncated": bool(call.get("output_truncated")),
                    "excerpt_truncated": bool(call.get("output_excerpt_truncated")),
                })
            info = behaviors.get(sid, {})
            payload[sid] = {"calls": steps, "gold": sorted(gold), "ranked": sample["ranked_doc_ids"],
                            "behaviors": {k: info.get(k) for k in BEHAVIOR_FIELDS}}
            state = states[sid]
            index.append({
                "sample_id": sid, "task": sample["task"], "query_id": sample["query_id"],
                "query_text": sample["query_text"], "model": sample["model"], "tier": sample["tier"],
                "f1_at_10": sample["metrics"]["f1_at_10"], "valid": sample["valid"],
                "reviewed": state.get("reviewed", False), "adjudicated": state.get("adjudicated", False),
                "amended": state.get("amended", False), "steps": len(steps), "shard": shard,
            })
        # The paired agents often read the same documents. Keep a local dictionary
        # so a question can be restored without inflating the other trajectories.
        outputs = [call for detail in payload.values() for call in detail["calls"]
                   if isinstance(call["output"], str)]
        lines = sorted({line for call in outputs for line in call["output"].split("\n")})
        positions = {line: i for i, line in enumerate(lines)}
        for call in outputs:
            call["output"] = [positions[line] for line in call["output"].split("\n")]
        shards[shard] = {"lines": lines, "details": payload}
    return tools, index, shards
