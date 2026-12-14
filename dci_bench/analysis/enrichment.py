"""Read-only, content-addressed evidence derived from sealed traces and frozen data."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html import unescape
from pathlib import Path
import re

from dci_bench.analysis.behavior import _TraceState, _load_trace
from dci_bench.analysis.common import (
    content_hash, file_hash, implementation_hash, read_json, read_sealed_json, write_sealed_json,
)
from dci_bench.analysis.efficiency import model_category
from dci_bench.analysis.statistics import _behavior_map, _calls, _evidence_row, _relevant_ids, tool_family


_DOC_ID = re.compile(r"(?<![a-zA-Z0-9])((?:d\d{1,12}|doc[-_]?\d+))(?![a-zA-Z0-9])(?:\.md)?")
_SEPARATOR = re.compile(r"[\s:#=|,\-*>()[\]]{1,48}")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_MARKUP = re.compile(r"</?(?:h[1-6]|br|p|div|span|code|strong|em|pre|li|ul|ol|a|b|i|table|td|tr)\b[^>]*>", re.I)


def _has_snippet(region: str, body: str) -> bool:
    """Find a contiguous match, counting non-space characters or Chinese characters.

    Any 80-character span contains an aligned 40-character block. Likewise
    any 30-character span contains a 15-character block. Extend each exact
    block on both sides, without allocating every substring of the document.
    """
    if len(region) < 30 or len(body) < 30:
        return False
    chinese = bool(_CJK.search(region))
    width = 15 if chinese else 40
    if len(region) < 2 * width:
        return False
    for offset in range(0, len(region) - width + 1, width):
        block = region[offset:offset + width]
        index = body.find(block)
        while index >= 0:
            before = 0
            while before < min(offset, index, width - 1) and region[offset-before-1] == body[index-before-1]:
                before += 1
            after = width
            maximum = min(len(region) - offset, len(body) - index)
            while after < maximum and region[offset+after] == body[index+after]:
                after += 1
            if before + after >= 2 * width:
                match = region[offset-before:offset+after]
                if len("".join(match.split())) >= 80 or (chinese and len(_CJK.findall(match)) >= 30):
                    return True
            index = body.find(block, index + 1)
    return False


class _Corpus:
    """One frozen task/tier inventory and its lazily read document bodies."""

    def __init__(self, data_root, task, tier):
        root = Path(data_root) / "tasks" / task
        self.corpus = root / "corpus"
        if not self.corpus.is_dir():
            self.corpus = root / tier / "corpus"
        path = root / tier / "metadata" / task / "file_inventory.json"
        self.inventory_hash = file_hash(path)
        self.inventory = {entry["alias"]: entry for entry in read_json(path).values()}
        self.texts = {}

    def body(self, doc_id):
        if doc_id not in self.texts:
            path = self.corpus / f"{doc_id}.md"
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != self.inventory[doc_id]["sha256"]:
                raise ValueError(f"Frozen corpus document hash mismatch: {path}")
            self.texts[doc_id] = raw.decode("utf-8").strip()
        return self.texts[doc_id]

    def summary(self, doc_id):
        body = self.body(doc_id)
        first = _MARKUP.sub("\n", body[:400]).strip().splitlines()
        return {"doc_id": doc_id, "title": first[0].lstrip("# ").strip()[:110] if first else "",
                "text_prefix_400": body[:400], "sha256": self.inventory[doc_id]["sha256"]}


def _bash_outputs(sample, ids):
    """Use returned output, never arguments or a private full-output log."""
    if not ids:
        return {}
    trace, availability, _, issues = _load_trace(sample)
    if "trace_sha256_mismatch" in issues:
        raise ValueError(f"Trace changed for {sample['sample_id']}")
    if trace is None or availability == "malformed":
        return {}
    # Follow the sealed parser's call matching and nested toolResults handling.
    # Read output_full before finish() shortens the behavior cache excerpts.
    state = _TraceState()
    for index, event in enumerate(trace.get("events", [])):
        if isinstance(event, dict) and "output" in event and "result" not in event:
            event = {**event, "result": event["output"]}
        state.event(event, index)
    for index, message in enumerate(trace.get("messages", [])):
        state.message(message, index)
    return {call.call_id: call.output_full for call in state.calls if call.call_id in ids}


def _body_evidence(output, candidates, corpus):
    full, snippets = set(), set()
    matches = list(_DOC_ID.finditer(output))
    for i, match in enumerate(matches):
        doc = match[1]
        if doc not in candidates or doc in full:
            continue
        start = match.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(output)
        region = output[start:end]
        # Plain ID lists and filename-only listings are not body evidence.
        if not region.strip(" \r\n\t,:#=|-*>()[]/") or not _SEPARATOR.match(region):
            continue
        body = corpus.body(doc)
        if not body:
            continue
        # Test the full body before segmenting snippets. The document can
        # itself contain other IDs and can start with '#' or punctuation.
        pos = output.find(body, start + 1, start + 48 + len(body))
        if pos >= 0 and _SEPARATOR.fullmatch(output[start:pos]):
            full.add(doc)
        elif doc not in snippets and _has_snippet(region, body):
            snippets.add(doc)
    return sorted(full), sorted(snippets - full)


def enrich_behaviors(samples, behaviors, *, data_root: Path, cache_dir: Path, workers: int = 1):
    """Attach derived Bash fields in memory. Never write through to a trace or packet."""
    by_id = _behavior_map(behaviors)
    groups = defaultdict(list)
    for row in samples:
        has_trace = row.get("trace_path") or row.get("trace") is not None or row.get("trace_payload") is not None
        if has_trace and row["sample_id"] in by_id:
            groups[row["task"], row["tier"]].append(row)
    code = implementation_hash("behavior.py", "enrichment.py", "statistics.py")

    def enrich_group(item):
        (task, tier), rows = item
        corpus = _Corpus(data_root, task, tier)
        source = []
        for row in rows:
            if row.get("trace_path"):
                digest = row["trace_sha256"]
            else:
                payload = row.get("trace") if row.get("trace") is not None else row["trace_payload"]
                digest = content_hash(payload)
            source.append((row["sample_id"], digest, row["candidate_doc_ids"], sorted(_relevant_ids(row))))
        key = content_hash([code, task, tier, corpus.inventory_hash, source])
        path = cache_dir / "enrichment" / f"bash-{key}.json"
        cache_hit = path.with_suffix(".json.seal").exists()
        records = read_sealed_json(path)["records"] if cache_hit else {}
        for sample in rows:
            sid = sample["sample_id"]
            calls = {c["call_id"]: c for c in _calls(by_id[sid]) if tool_family(c.get("tool")) == "bash"}
            if not cache_hit:
                outputs = _bash_outputs(sample, calls.keys())
                candidates = set(sample["candidate_doc_ids"]) | _relevant_ids(sample)
                for cid, output in outputs.items():
                    full, snippets = _body_evidence(output, candidates, corpus)
                    if full or snippets:
                        records.setdefault(sid, {})[cid] = [full, snippets]
            for cid, call in calls.items():
                full, snippets = records.get(sid, {}).get(cid, ([], []))
                call["bash_full_text_doc_ids"] = full
                call["bash_snippet_doc_ids"] = snippets
        if not cache_hit:
            write_sealed_json(path, {"task": task, "tier": tier, "input_dependency": key,
                                     "implementation_hash": code, "inventory_sha256": corpus.inventory_hash,
                                     "records": records})

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(enrich_group, sorted(groups.items())))


def _first_vote(rows):
    valid = [r for r in rows if r["valid"] and r.get("ranked_doc_ids")]
    votes = Counter(r["ranked_doc_ids"][0] for r in valid)
    first = min(votes, key=lambda doc: (-votes[doc], doc)) if votes else None
    return first, votes[first], valid


def _cohort_evidence(rows, behavior_by_id):
    """Use D's lower bounds for the exact same sample, including incomplete traces."""
    counts = Counter()
    for row in rows:
        evidence = _evidence_row(row, behavior_by_id.get(row["sample_id"]))
        if evidence["availability"] != "available":
            counts["evidence_unknown_model_count"] += 1
            continue
        body = evidence["gold_any_body_evidence_count"] > 0
        snippet = evidence["gold_snippet_only_count"] > 0
        seen = body or snippet or evidence["gold_exposed_count"] > 0
        if body:
            counts["evidence_body_model_count"] += 1
        elif snippet:
            counts["evidence_snippet_model_count"] += 1
        elif seen:
            counts["evidence_id_only_model_count"] += 1
        else:
            counts["evidence_no_id_model_count"] += 1
        counts["gold_id_seen_model_count"] += seen
        counts["gold_read_model_count"] += evidence["gold_read_count"] > 0
        counts["gold_bash_full_model_count"] += bool(_relevant_ids(row).intersection(evidence["bash_full_text_doc_ids"]))
        counts["truncated_model_count"] += bool(evidence["output_truncated"])
    return {key: counts[key] for key in (
        "evidence_unknown_model_count", "evidence_no_id_model_count", "evidence_id_only_model_count",
        "evidence_snippet_model_count", "evidence_body_model_count", "gold_id_seen_model_count",
        "gold_read_model_count", "gold_bash_full_model_count", "truncated_model_count",
    )}


def _document_index(questions, data_root, cache_dir):
    if not data_root:
        return {}
    by_task = defaultdict(set)
    for row in questions:
        ids = by_task[row["task"]]
        ids.update(row["gold_doc_ids"])
        if row["first_doc"]:
            ids.add(row["first_doc"])
    documents = {}
    code = implementation_hash("enrichment.py")
    for task, ids in sorted(by_task.items()):
        directory = data_root / "tasks" / task
        corpus = _Corpus(data_root, task, "full" if (directory / "full").is_dir() else "lite")
        key = content_hash([code, task, corpus.inventory_hash, sorted(ids)])
        path = cache_dir / "enrichment" / f"documents-{key}.json" if cache_dir else None
        if path and path.with_suffix(".json.seal").exists():
            records = read_sealed_json(path)["records"]
        else:
            records = [{"task": task, **corpus.summary(doc)} for doc in sorted(ids)]
            if path:
                write_sealed_json(path, {"input_dependency": key, "implementation_hash": code,
                                         "inventory_sha256": corpus.inventory_hash, "records": records})
        for doc in records:
            documents[task, doc["doc_id"]] = doc
    return documents


def _ngrams(doc):
    text = unescape(_MARKUP.sub("", doc["text_prefix_400"])).casefold()
    text = "".join(text.split())
    return {text[i:i+5] for i in range(len(text) - 4)}


def _review_clues(question, documents):
    """Heuristics on displayable excerpts, never a correction to the scoring qrels."""
    task = question["task"]
    top = documents.get((task, question["first_doc"]))
    first = _ngrams(top) if top else set()
    gold = []
    for doc_id in question["gold_doc_ids"]:
        doc = documents.get((task, doc_id))
        if doc is not None:
            other = _ngrams(doc)
            jaccard = len(first & other) / len(first | other) if first and other else None
            gold.append({**doc, "ngram_overlap": jaccard})
    overlap = max((d["ngram_overlap"] for d in gold if d["ngram_overlap"] is not None), default=None)
    uncredited = bool(question["first_doc"]) and not question["first_doc_is_relevant"]
    text = question["query_text"].strip()
    missing_context = bool(re.search(
        r"(?:下图|如图|上文|这段文字|这张图片|所示|这种绝境|这个事物|这些事物|这道题|this motion|"
        r"the (?:above|following) (?:image|table|passage|picture)|"
        r"shown (?:above|below)|\.{3}$|…$)", text, re.I))
    short = len("".join(text.split())) <= (6 if _CJK.search(text) else 12)
    later_majority = question["first_then_later_hit"] * 2 >= question["first_doc_vote_count"]
    flags = {
        "likely_duplicate_doc": uncredited and overlap is not None and overlap >= 0.5,
        "likely_ambiguous_or_underspecified_query": missing_context or short,
        "likely_qrels_gap": uncredited and (question["all_valid_agree"]
                                           or (question["both_tiers_majority"] and later_majority)
                                           or (overlap is not None and overlap >= 0.20)),
    }
    question.update(
        top_doc_summary=top, top_doc_snippet=top["text_prefix_400"] if top else None,
        gold_doc_snippets=gold, max_ngram_overlap_with_gold=overlap,
        clue_labels=[name for name, active in flags.items() if active], **flags,
    )


def diagnostic_tables(samples, behaviors, *, data_root=None, cache_dir=None, sampled_ids=()):
    """Separate pooled question votes, tier-level errors and deduplicated reader cases."""
    by_id = _behavior_map(behaviors)
    sampled = set(sampled_ids)
    questions = defaultdict(list)
    models = {r["model"] for r in samples}
    llms = {r["model"] for r in samples if model_category(r["model_kind"]) == "llm_agent"}
    tier_names = sorted({r["tier"] for r in samples})
    for row in samples:
        questions[row["task"], row["query_id"]].append(row)

    shared, zero, focus, modes = [], [], [], []
    tasks = defaultdict(Counter)
    for (task, qid), rows in sorted(questions.items()):
        if len({(r["model"], r["tier"]) for r in rows}) != len(rows):
            raise ValueError(f"Duplicate model/tier vote for {task}/{qid}")
        gold = _relevant_ids(rows[0])
        agents = [r for r in rows if r["model"] in llms]
        complete = len(agents) == len(llms) * len(tier_names)
        first, votes, voters = _first_vote(agents)
        majority = complete and votes * 2 > len(voters)
        flagged = majority and first not in gold
        same = [r for r in voters if r["ranked_doc_ids"][0] == first]
        later = sum(not gold.isdisjoint(r["ranked_doc_ids"][1:]) for r in same) if first not in gold else 0
        sampled_question = qid in sampled or any(r["sample_id"] in sampled for r in rows)
        tiers, zero_tiers = {}, []
        for tier in tier_names:
            subset = [r for r in rows if r["tier"] == tier]
            llm_rows = [r for r in subset if r["model"] in llms]
            top, count, valid = _first_vote(llm_rows)
            support = sum(r["ranked_doc_ids"][0] == first for r in valid)
            tiers[tier] = {"support": support, "valid": len(valid), "majority": support * 2 > len(valid)}
            if {r["model"] for r in subset} != models:
                continue
            hit_models = {r["model"] for r in subset if r["valid"] and not gold.isdisjoint(r["ranked_doc_ids"])}
            agent_hits, baseline_hits = len(hit_models & llms), len(hit_models - llms)
            if agent_hits and baseline_hits:
                continue
            if not hit_models:
                cohort = "all_zero"
                zero_tiers.append(tier)
            elif not llms or models == llms:
                continue
            else:
                cohort = "llm_only" if agent_hits else "baseline_only"
            valid_count = sum(r["valid"] for r in subset)
            zero.append({
                "task": task, "query_id": qid, "tier": tier, "cohort": cohort,
                "expected_model_count": len(models), "model_count": len(subset),
                "all_model_zero_hit": not hit_models, "valid_model_count": valid_count,
                "invalid_model_count": len(subset) - valid_count, "hit_model_count": len(hit_models),
                "llm_hit_model_count": agent_hits, "baseline_hit_model_count": baseline_hits,
                "llm_valid_answer_count": len(valid), "first_doc": top, "first_doc_vote_count": count,
                "gold_doc_ids": sorted(gold), **_cohort_evidence(subset, by_id),
            })
        vote = {
            "task": task, "query_id": qid, "total_answer_count": len(agents), "valid_answer_count": len(voters),
            "invalid_answer_count": len(agents) - len(voters), "coverage_complete": complete,
            "first_doc": first, "first_doc_vote_count": votes, "first_doc_is_relevant": first in gold,
            "first_doc_vote_fraction": votes / len(voters) if voters else None, "majority": majority,
            "both_tiers_majority": all(tiers.get(t, {}).get("majority") for t in ("lite", "full")),
            "tier_support": tiers, "all_valid_agree": bool(voters) and votes == len(voters),
            "models_agreeing": len({r["model"] for r in same}), "first_then_later_hit": later,
            "no_hit_with_first": votes - later if first not in gold else 0,
        }
        modes.append(vote)
        if sampled_question or flagged or zero_tiers:
            case = {
                **vote, "query_text": rows[0].get("query_text", ""), "sampled": sampled_question,
                "gold_doc_ids": sorted(gold), "gold_count": len(gold), "shared_uncredited_first": flagged,
                "all_model_zero_hit_tiers": zero_tiers, "first_sample_ids": sorted(r["sample_id"] for r in same),
            }
            focus.append(case)
            if flagged:
                shared.append(case)
        tasks[task].update(question_count=1, sampled_question_count=int(sampled_question),
                           single_gold_question_count=int(len(gold) == 1), gold_count=len(gold),
                           shared_uncredited_first_question_count=int(flagged),
                           all_model_zero_hit_question_count=int(bool(zero_tiers)),
                           all_model_zero_hit_tier_count=len(zero_tiers))

    documents = _document_index(focus, data_root, cache_dir)
    for row in focus:
        _review_clues(row, documents)
    summary = [
        {"task": task, **counts, "single_gold_fraction": counts["single_gold_question_count"] / counts["question_count"],
         "mean_gold_count": counts["gold_count"] / counts["question_count"]}
        for task, counts in sorted(tasks.items())
    ]
    return {
        "first_choice_votes": modes, "shared_uncredited_first": shared, "all_model_zero_hits": zero,
        "task_diagnostic_summary": summary, "question_index": focus, "document_index": list(documents.values()),
    }
