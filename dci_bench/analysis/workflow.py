"""Snapshot, assignment and restart logic. Only analysis outputs are writable."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

from dci_bench.analysis import SCHEMA_VERSION
from dci_bench.analysis.common import (
    content_hash, file_hash, implementation_hash, read_json, read_jsonl,
    read_sealed_json, verify_inputs, write_json, write_jsonl, write_sealed_json,
)

CATALOG = {
    "A": ("window", "返回窗口与选择", "按实际清单和封顶前缀计分，区分有效清单与全部执行。"),
    "B": ("operations", "工具与操作", "同一调用只计一次，操作标签允许重叠。"),
    "C": ("strategy", "意图与策略", "仅用复核流程通过的标注，单列抽样覆盖和原始一致性。"),
    "D": ("evidence", "证据到输出", "区分编号、正文凭据、Bash 原文与最终选择，证据有可见性边界。"),
    "E": ("heterogeneity", "任务与规模差异", "按任务、题型、同源译题及匹配的 Lite/Full 题组比较。"),
    "F": ("efficiency", "效率与失败", "仅使用有记录的用量和耗时，分层关联不推断因果或费用。"),
    "G": ("complementarity", "模型互补性", "仅配对数据一致的同题同档回答，区分集合并集与合规融合。"),
    "H": ("diagnostics", "基准与标注质量诊断", "多数模型首选未计分文档、疑似重复/漏标与残缺题筛查，不修改原 qrels 评分。"),
}

# Only newly registered quantitative modules may extend an existing selection.
QUANTITATIVE_EXTENSIONS = ("H",)


def _job_spec(key: str, directory: Path, samples: list[dict], owner: str) -> dict:
    _, name, boundary = CATALOG[key]
    work_id = f"analysis-{key}"
    dependencies = ["snapshot", "features"]
    if key in ("D", "F", "H"):
        dependencies.append("enrichment")
    if key in ("C", "F"):
        dependencies.extend(["accepted_annotations", "amendments"])
    return {
        "work_id": work_id, "analysis_id": key, "name": name,
        "boundary": boundary, "owner": owner,
        "output_directory": str((directory / "jobs" / work_id).resolve()),
        "input_sample_ids": [row["sample_id"] for row in samples],
        "dependencies": dependencies,
    }


def effective_jobs(plan: dict, directory: Path, samples: list[dict]) -> list[dict]:
    """Extend old quantitative plans in memory. Never invent an annotation cohort."""
    jobs = list(plan["jobs"])
    registered = {job["analysis_id"] for job in jobs}
    for key in QUANTITATIVE_EXTENSIONS:
        if key not in registered:
            job = _job_spec(key, directory, samples, "coordinator")
            if any(item["work_id"] == job["work_id"] for item in jobs):
                raise ValueError(f"Duplicate extended work ID: {job['work_id']}")
            jobs.append({**job, "plan_extended": True})
    return jobs


STRATEGY_TAGS = {
    "broad_to_narrow", "query_reformulation", "clue_expansion",
    "cross_document_verification", "scripted_scoring", "local_verification",
    "recovery_after_failure", "repeated_search", "read_heavy", "final_selection_review",
}


def load_snapshot(directory: Path, *, verify: bool = False) -> tuple[dict, list[dict]]:
    manifest = read_json(directory / "snapshot.json")
    seal = read_json(directory / "_COMPLETE")
    if seal["snapshot_sha256"] != file_hash(directory / "snapshot.json"):
        raise ValueError("Analysis snapshot manifest changed")
    for name, expected in manifest["artifacts"].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"Analysis snapshot artifact changed: {name}")
    if verify:
        inputs = read_json(directory / "inputs.json")
        with ThreadPoolExecutor(max_workers=6) as reader:
            chunks = [inputs[start:start+256] for start in range(0, len(inputs), 256)]
            changed = [path for group in reader.map(verify_inputs, chunks) for path in group]
        if changed:
            raise ValueError(f"Original inputs changed; create a new snapshot: {changed[:5]}")
    return manifest, read_jsonl(directory / "samples.jsonl")


def snapshot(results_root: Path, data_root: Path, directory: Path, *,
             models: list[str] | None, tasks: list[str] | None, split: str,
             cache: Path) -> dict:
    from dci_bench.analysis.ingest import discover_cells, inspect_cell

    results_root, data_root, directory, cache = (
        path.resolve() for path in (results_root, data_root, directory, cache)
    )
    for target in (directory, cache):
        if target == results_root or results_root in target.parents or target == data_root or data_root in target.parents:
            raise ValueError("Analysis output/cache must be outside result inputs and frozen data")
    config = {"results_root": str(results_root), "data_root": str(data_root),
              "models": sorted(models) if models else None,
              "tasks": sorted(tasks) if tasks else None, "split": split}
    write_json(directory / "snapshot-request.json", {**config, "cache_dir": str(cache)})
    if (directory / "_COMPLETE").exists():
        previous, _ = load_snapshot(directory, verify=True)
        if previous["selection"] != config:
            raise ValueError("Existing snapshot has another selection; use a new output directory")
        return previous
    version = implementation_hash("ingest.py", "common.py", "workflow.py")
    package = Path(__file__).parents[1]
    version = content_hash([version, *[file_hash(package / name) for name in
                                      ("scoring/retrieval.py", "results/protocol.py", "tasks/document.py")]])
    cells = discover_cells(results_root, models=models, tasks=tasks, split=split)
    admissions, samples, inputs = [], [], {}
    reused = 0
    for candidate in cells:
        cell = Path(candidate.get("path", candidate.get("cell_path", "")))
        if not str(cell) or str(cell) == ".":
            raise ValueError(f"Discovery omitted cell path: {candidate}")
        lookup = cache / "admission" / (content_hash([str(cell), str(data_root), version]) + ".json")
        cache_record = read_json(lookup) if lookup.exists() else None
        if cache_record and content_hash(cache_record["payload"]) != cache_record["payload_sha256"]:
            raise ValueError(f"Admission cache content changed: {lookup}")
        cached = cache_record["payload"] if cache_record else None
        if cached and cached.get("inputs") and not verify_inputs(cached["inputs"]):
            inspected = cached
            reused += 1
        else:
            # A cell integrity error is an expected boundary condition, not a reason
            # to discard the inventory of the other independent cells.
            try:
                inspected = inspect_cell(cell, data_root)
            except (ValueError, OSError, KeyError) as error:
                inspected = {"admission": {**candidate, "path": str(cell),
                              "status": "rejected", "reasons": [f"{type(error).__name__}: {error}"]},
                             "samples": [], "inputs": []}
            if inspected["admission"]["status"] == "admitted":
                write_json(lookup, {"payload": inspected, "payload_sha256": content_hash(inspected)}, replace=True)
        admissions.append({**candidate, **inspected["admission"], "path": str(cell)})
        if inspected["admission"]["status"] == "admitted":
            samples.extend(inspected["samples"])
            for row in inspected["inputs"]:
                if row["path"] in inputs and inputs[row["path"]] != row:
                    raise ValueError(f"Input changed during snapshot: {row['path']}")
                inputs[row["path"]] = row
    samples.sort(key=lambda row: (row["model"], row["task"], row["tier"], row["query_id"], row["sample_id"]))
    if len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Duplicate sample identities; select one representation of each run")
    logical_keys = [(r["model"], r["task"], r["split"], r["tier"], r["query_id"]) for r in samples]
    if len(set(logical_keys)) != len(logical_keys):
        raise ValueError("Multiple runs for the same model/query; select one run per snapshot for paired analysis")
    input_rows = [inputs[key] for key in sorted(inputs)]
    changed = verify_inputs(input_rows)
    if changed:
        raise ValueError(f"Inputs changed while being read: {changed[:5]}")
    identity = content_hash({"selection": config, "inputs": input_rows,
                             "ingest_version": version, "admissions": admissions,
                             "samples_sha256": content_hash(samples)})
    write_jsonl(directory / "samples.jsonl", samples)
    write_jsonl(directory / "admission.jsonl", admissions)
    write_json(directory / "inputs.json", input_rows)
    manifest = {"schema_version": SCHEMA_VERSION, "snapshot_id": identity,
                "selection": config, "ingest_version": version,
                "cache_dir": str(cache), "samples": len(samples),
                "cells": len(admissions), "admitted_cells": sum(row["status"] == "admitted" for row in admissions),
                "artifacts": {name: file_hash(directory / name) for name in
                              ("samples.jsonl", "admission.jsonl", "inputs.json")}}
    write_json(directory / "snapshot.json", manifest)
    write_json(directory / "_COMPLETE", {"snapshot_sha256": file_hash(directory / "snapshot.json")})
    return {**manifest, "reused_cells": reused}


def prepare(directory: Path, *, workers: int = 3, sample_queries: int = 5, seed: int = 42) -> dict:
    from dci_bench.analysis.behavior import annotation_packet, extract_behavior

    if workers < 1 or sample_queries < 0:
        raise ValueError("workers must be positive and sample_queries nonnegative")
    write_json(directory / "plan-request.json", {"workers": workers, "sample_queries": sample_queries, "seed": seed})
    manifest, samples = load_snapshot(directory, verify=True)
    if (directory / "work-plan.json.seal").exists():
        return load_plan(directory)
    parser_version = implementation_hash("behavior.py")
    cache = Path(manifest["cache_dir"]) / "behavior"
    behaviors = []
    for sample in samples:
        key = content_hash([sample, parser_version, implementation_hash("common.py")])
        path = cache / (key + ".json")
        if path.exists():
            cached = read_json(path)
            if content_hash(cached["payload"]) != cached["payload_sha256"]:
                raise ValueError(f"Behavior cache content changed: {path}")
            features = cached["payload"]
        else:
            features = extract_behavior(sample)
            write_json(path, {"payload": features, "payload_sha256": content_hash(features)})
        behaviors.append(features)
    by_id = {row["sample_id"]: row for row in behaviors}
    feature_path = directory / "features" / parser_version / "behaviors.jsonl"
    write_jsonl(feature_path, behaviors)
    # Draw common query IDs independently of outcomes; preserve both tiers and models.
    eligible = [row for row in samples if row.get("trace_path") and
                by_id[row["sample_id"]]["availability"] == "available"]
    selected_ids = set()
    selection = []
    expected_llm = [row for row in samples if row.get("trace_path") or "llm" in row.get("model_kind", "")]
    for task in sorted({row["task"] for row in expected_llm}):
        task_rows = [row for row in eligible if row["task"] == task]
        expected_rows = [row for row in expected_llm if row["task"] == task]
        cells = sorted({(row["model"], row["tier"]) for row in expected_rows})
        common = set.intersection(*[{row["query_id"] for row in task_rows
                                    if (row["model"], row["tier"]) == cell} for cell in cells])
        query_ids = sorted(common, key=lambda q: content_hash([seed, task, q]))[:sample_queries]
        selection.append({"task": task, "query_ids": query_ids,
                          "eligible_common_queries": len(common),
                          "sampling_probability": len(query_ids) / len(common) if common else None,
                          "expected_traces": len(expected_rows), "eligible_traces": len(task_rows),
                          "excluded_by_availability": {state: sum(by_id[row["sample_id"]]["availability"] == state
                                                                 for row in expected_rows)
                                                       for state in sorted({by_id[r["sample_id"]]["availability"]
                                                                            for r in expected_rows}) if state != "available"},
                          "cells": [list(cell) for cell in cells]})
        selected_ids.update(row["sample_id"] for row in task_rows if row["query_id"] in query_ids)
    review_ids = set(sorted(selected_ids, key=lambda sid: content_hash([seed, "review", sid]))[
        : (len(selected_ids) + 4) // 5])
    annotation_jobs = []
    for sample in samples:
        sid = sample["sample_id"]
        if sid not in selected_ids:
            continue
        packet = annotation_packet(sample, by_id[sid])
        packet.update(schema_version=SCHEMA_VERSION, sample_id=sid,
                      taxonomy_version="primary-intent-v1", parser_version=parser_version)
        packet_path = directory / "packets" / f"{sid}.json"
        write_json(packet_path, packet)
        annotation_jobs.append({"work_id": f"annotate-{sid[:16]}", "sample_id": sid,
                                "packet": str(packet_path.resolve()), "packet_sha256": file_hash(packet_path),
                                "review_required": sid in review_ids})
    jobs = [_job_spec(key, directory, samples, f"worker-{index % workers + 1}")
            for index, key in enumerate(CATALOG)]
    for index, job in enumerate(annotation_jobs):
        job["owner"] = f"worker-{index % workers + 1}"
        job["review_owner"] = f"worker-{(index + 1) % workers + 1}" if workers > 1 else "independent-review-context"
    plan = {"schema_version": SCHEMA_VERSION, "snapshot_id": manifest["snapshot_id"],
            "parser_version": parser_version, "behaviors_path": str(feature_path.resolve()),
            "behaviors_sha256": file_hash(feature_path), "seed": seed,
            "sampling": selection, "jobs": jobs, "annotations": annotation_jobs,
            "taxonomy_version": "primary-intent-v1"}
    write_sealed_json(directory / "work-plan.json", plan)
    return plan


def load_plan(directory: Path) -> dict:
    manifest, _ = load_snapshot(directory)
    return _checked_plan(directory, manifest)


def _checked_plan(directory: Path, manifest: dict) -> dict:
    plan = read_sealed_json(directory / "work-plan.json")
    if plan["snapshot_id"] != manifest["snapshot_id"]:
        raise ValueError("Work plan belongs to another snapshot")
    keys = [job["analysis_id"] for job in plan["jobs"]]
    if not keys or not set(keys).issubset(CATALOG) or len(set(keys)) != len(keys):
        raise ValueError("Expected a nonempty subset of unique registered analyses")
    if len({job["work_id"] for job in plan["jobs"]}) != len(plan["jobs"]):
        raise ValueError("Work IDs must be unique")
    if file_hash(Path(plan["behaviors_path"])) != plan["behaviors_sha256"]:
        raise ValueError("Feature table changed")
    if plan["parser_version"] != implementation_hash("behavior.py"):
        raise ValueError("Behavior parser changed; create a new analysis snapshot/plan")
    return plan


def _validate_amendment(directory: Path, plan: dict, record: dict) -> None:
    from dci_bench.analysis.behavior import PRIMARY_INTENTS

    fields = ("amendment_id", "target_sample_id", "target_call_id", "prior_record_sha256",
              "old_primary_intent", "new_primary_intent", "rationale", "reviewer")
    if not isinstance(record, dict) or any(
        not isinstance(record.get(key), str) or not record[key].strip() for key in fields
    ):
        raise ValueError(f"Amendment requires nonempty strings: {fields}")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", record["amendment_id"]):
        raise ValueError("Invalid amendment_id")
    sid, call_id = record["target_sample_id"], record["target_call_id"]
    job = next((item for item in plan["annotations"] if item["sample_id"] == sid), None)
    if not job:
        raise ValueError(f"Unknown amendment sample: {sid}")
    packet = Path(job["packet"])
    if file_hash(packet) != job["packet_sha256"]:
        raise ValueError(f"Annotation packet changed for {sid}")
    if call_id not in {call["call_id"] for call in read_json(packet)["calls"]}:
        raise ValueError(f"Unknown amendment call: {call_id}")
    paths = [directory / folder / f"{sid}.json" for folder in ("annotations", "reviews", "adjudications")]
    active = None
    previous_hash = None
    for path in paths:
        if not path.exists():
            break
        current = read_sealed_json(path)
        if current["sample_id"] != sid or current["packet_sha256"] != job["packet_sha256"]:
            raise ValueError("Amendment record belongs to a different packet")
        if active and current.get("review_of") != previous_hash:
            raise ValueError("Amendment review chain is broken")
        active, previous_hash = current, file_hash(path)
    if not active or previous_hash != record["prior_record_sha256"]:
        raise ValueError("Amendment prior_record_sha256 differs from the active record")
    original = next((c for c in active["calls"] if c["call_id"] == call_id), None)
    if not original or original["primary_intent"] != record["old_primary_intent"]:
        raise ValueError("Amendment old_primary_intent does not match the call")
    if record["new_primary_intent"] not in PRIMARY_INTENTS or record["new_primary_intent"] == record["old_primary_intent"]:
        raise ValueError("Invalid or unchanged new_primary_intent")


def load_amendments(directory: Path, *, plan: dict | None = None) -> list[dict]:
    records = []
    targets = set()
    for path in sorted((directory / "amendments").glob("*.json")):
        if plan is None:
            plan = load_plan(directory)
        record = read_sealed_json(path)
        _validate_amendment(directory, plan, record)
        if path.stem != record["amendment_id"]:
            raise ValueError(f"Amendment filename mismatch: {path}")
        target = record["target_sample_id"], record["target_call_id"]
        if target in targets:
            raise ValueError(f"Multiple amendments target the same call: {target}")
        targets.add(target)
        records.append(record)
    return records


def import_amendment(directory: Path, source: Path) -> dict:
    plan = load_plan(directory)
    return _import_amendment(directory, plan, read_json(source))


def _import_amendment(directory: Path, plan: dict, record: dict) -> dict:
    _validate_amendment(directory, plan, record)
    sid = record["target_sample_id"]
    existing = load_amendments(directory, plan=plan)
    for old in existing:
        if old == record:
            return old
        if old["target_sample_id"] == sid and old["target_call_id"] == record["target_call_id"]:
            raise ValueError("Multiple amendments target the same call")
    # Check readiness before sealing. Pending reviews cannot be bypassed by errata.
    job = next(item for item in plan["annotations"] if item["sample_id"] == sid)
    if _annotation_record(directory, job)[1]["status"] != "complete":
        raise ValueError("Amendment requires a completed annotation and review")
    write_sealed_json(directory / "amendments" / f"{record['amendment_id']}.json", record)
    return record


def _annotation_record(directory: Path, job: dict) -> tuple[list[dict], dict]:
    sid = job["sample_id"]
    if file_hash(Path(job["packet"])) != job["packet_sha256"]:
        raise ValueError(f"Annotation packet changed for {sid}")
    path = directory / "annotations" / f"{sid}.json"
    if not Path(str(path) + ".seal").exists():
        return [], {**job, "status": "pending"}
    primary = read_sealed_json(path)
    if primary.get("sample_id") != sid or primary["packet_sha256"] != job["packet_sha256"]:
        raise ValueError(f"Annotation packet changed for {sid}")
    requires_review = job["review_required"] or any(row["confidence"] == "low" for row in primary["calls"])
    review_path = directory / "reviews" / f"{sid}.json"
    reviewed = Path(str(review_path) + ".seal").exists()
    if requires_review and not reviewed:
        return [], {**job, "status": "awaiting_review"}
    hashes = {"annotation_sha256": file_hash(path)}
    agreement = None
    record = primary
    adjudicated = False
    if reviewed:
        review = read_sealed_json(review_path)
        if review["review_of"] != hashes["annotation_sha256"]:
            raise ValueError(f"Review references another annotation for {sid}")
        hashes["review_sha256"] = file_hash(review_path)
        labels = {row["call_id"]: row["primary_intent"] for row in primary["calls"]}
        disagreements = [row["call_id"] for row in review["calls"]
                         if row["primary_intent"] != labels[row["call_id"]]]
        strategy_disagreement = {s["tag"] for s in primary["strategies"]} != {s["tag"] for s in review["strategies"]}
        agreement = 1 - len(disagreements) / len(labels) if labels else None
        resolution = directory / "adjudications" / f"{sid}.json"
        adjudicated = Path(str(resolution) + ".seal").exists()
        if (disagreements or strategy_disagreement) and not adjudicated:
            return [], {**job, **hashes, "reviewed": True, "status": "awaiting_adjudication",
                        "disagreements": disagreements, "strategy_disagreement": strategy_disagreement}
        if adjudicated:
            record = read_sealed_json(resolution)
            if record["review_of"] != hashes["review_sha256"]:
                raise ValueError(f"Adjudication references another review for {sid}")
            hashes["adjudication_sha256"] = file_hash(resolution)
        else:
            record = review

    decisions = [
        {**row, "sample_id": sid, "annotation_method": record["annotation_method"],
         "annotator": record["annotator"], "review_status": "reviewed" if reviewed else "accepted",
         "adjudicated": adjudicated,
         "strategy_tags": [s["tag"] for s in record["strategies"] if row["call_id"] in s["evidence"]]}
        for row in record["calls"]
    ]
    return decisions, {**job, **hashes, "status": "complete", "reviewed": reviewed, "adjudicated": adjudicated,
                       "primary_intent_agreement": agreement}


def annotation_state(directory: Path, plan: dict) -> tuple[list[dict], list[dict]]:
    accepted, coverage = [], []
    # Packet and decision files live on shared storage. Keep ordered results while
    # allowing independent read-only checks to overlap.
    with ThreadPoolExecutor(max_workers=6) as reader:
        for decisions, state in reader.map(lambda job: _annotation_record(directory, job), plan["annotations"]):
            accepted.extend(decisions)
            coverage.append(state)
    for amendment in load_amendments(directory, plan=plan):
        sid, cid = amendment["target_sample_id"], amendment["target_call_id"]
        step = next((row for row in accepted if row["sample_id"] == sid and row["call_id"] == cid), None)
        if not step or step["primary_intent"] != amendment["old_primary_intent"]:
            raise ValueError(f"Amendment target is not an accepted call: {sid}/{cid}")
        aid = amendment["amendment_id"]
        step.update(amended=True, amendment_id=aid, primary_intent=amendment["new_primary_intent"],
                    old_primary_intent=amendment["old_primary_intent"],
                    amendment_rationale=amendment["rationale"], amendment_reviewer=amendment["reviewer"])
        state = next(row for row in coverage if row["sample_id"] == sid)
        state.setdefault("amendments", {})[aid] = file_hash(directory / "amendments" / f"{aid}.json")
        state["amended"] = True
    return accepted, coverage


def import_annotation(directory: Path, source: Path, *, kind: str = "annotation") -> dict:
    return _import_annotation(directory, source, kind, load_plan(directory))


def _import_annotation(directory: Path, source: Path, kind: str, plan: dict) -> dict:
    from dci_bench.analysis.behavior import PRIMARY_INTENTS

    record = read_json(source)
    required = {"sample_id", "packet_sha256", "annotator", "annotation_method", "calls", "strategies"}
    if not isinstance(record, dict) or not required.issubset(record):
        raise ValueError(f"Annotation requires {sorted(required)}")
    job = next((job for job in plan["annotations"] if job["sample_id"] == record["sample_id"]), None)
    if job is None or record["packet_sha256"] != job["packet_sha256"]:
        raise ValueError("Unknown sample or stale packet hash")
    if file_hash(Path(job["packet"])) != job["packet_sha256"]:
        raise ValueError("Annotation packet was modified")
    packet = read_json(Path(job["packet"]))
    expected = {str(row["call_id"]) for row in packet["calls"]}
    labels = record["calls"]
    if not isinstance(labels, list) or {str(row["call_id"]) for row in labels} != expected or len(labels) != len(expected):
        raise ValueError("Annotation must label every call exactly once, including unknown/mixed")
    if not record["annotator"] or record["annotation_method"] not in ("agent_reviewed", "human_reviewed"):
        raise ValueError("Quantitative intent analysis requires a named agent/human review")
    for row in labels:
        if row["primary_intent"] not in PRIMARY_INTENTS or row["confidence"] not in ("high", "medium", "low"):
            raise ValueError("Invalid intent or confidence")
        if not isinstance(row.get("evidence"), list) or not row["evidence"] or not all(isinstance(s, str) and s.strip() for s in row["evidence"]):
            raise ValueError("Each intent needs a nonempty evidence reference")
        source_call = next(call for call in packet["calls"] if str(call["call_id"]) == str(row["call_id"]))
        pointers = source_call.get("evidence_pointer", [])
        if isinstance(pointers, str):
            pointers = [pointers]
        valid_refs = [str(row["call_id"]), *[str(pointer) for pointer in pointers]]
        if not any(re.search(r"(?<![\w-])" + re.escape(ref) + r"(?![\w-])", evidence)
                   for ref in valid_refs for evidence in row["evidence"]):
            raise ValueError("Intent evidence must identify its call or an original event pointer")
    for strategy in record["strategies"]:
        if strategy.get("tag") not in STRATEGY_TAGS or not strategy.get("evidence") or not set(strategy["evidence"]).issubset(expected):
            raise ValueError("Strategy tags require a registered tag and existing call IDs as evidence")
    sid = record["sample_id"]
    folders = {"annotation": "annotations", "review": "reviews", "adjudication": "adjudications"}
    if kind != "annotation":
        prior = directory / ("annotations" if kind == "review" else "reviews") / f"{sid}.json"
        if not prior.exists() or record.get("review_of") != file_hash(prior):
            raise ValueError("Review/adjudication must reference the exact previous record")
        if kind == "review" and record["annotator"] == read_json(prior)["annotator"]:
            raise ValueError("Review must be performed by another annotator")
        if kind == "adjudication":
            primary = read_sealed_json(directory / "annotations" / f"{sid}.json")
            if record["annotator"] in {primary["annotator"], read_json(prior)["annotator"]}:
                raise ValueError("Adjudication requires a third annotator")
            if not record.get("notes"):
                raise ValueError("Adjudication requires notes explaining the disagreement")
    target = directory / folders[kind] / f"{sid}.json"
    write_sealed_json(target, record)
    return {"sample_id": sid, "kind": kind, "path": str(target)}


def reuse_annotations(directory: Path, previous: Path) -> dict:
    """Carry reviewed work forward only when the complete blinded input matches."""
    plan, old_plan = load_plan(directory), load_plan(previous)
    old_jobs = {job["sample_id"]: job for job in old_plan["annotations"]}
    amendments = load_amendments(previous, plan=old_plan)
    reused, skipped = [], []
    for job in plan["annotations"]:
        sid = job["sample_id"]
        old = old_jobs.get(sid)
        if old is None or old["packet_sha256"] != job["packet_sha256"]:
            skipped.append({"sample_id": sid, "reason": "new_or_changed_packet"})
            continue
        if file_hash(Path(old["packet"])) != old["packet_sha256"]:
            raise ValueError(f"Previous annotation packet changed for {sid}")
        for kind, folder in (("annotation", "annotations"), ("review", "reviews"),
                             ("adjudication", "adjudications")):
            source = previous / folder / f"{sid}.json"
            if not Path(str(source) + ".seal").exists():
                break
            read_sealed_json(source)
            _import_annotation(directory, source, kind, plan)
            reused.append({"sample_id": sid, "kind": kind, "source": str(source.relative_to(previous)),
                           "root": "previous", "sha256": file_hash(source)})
        for amendment in amendments:
            if amendment["target_sample_id"] == sid:
                _import_amendment(directory, plan, amendment)
                source = previous / "amendments" / f"{amendment['amendment_id']}.json"
                reused.append({"sample_id": sid, "kind": "amendment", "amendment_id": amendment["amendment_id"],
                               "root": "previous", "source": str(source.relative_to(previous)),
                               "sha256": file_hash(source)})
    receipt = {"previous_snapshot_id": old_plan["snapshot_id"],
               "snapshot_id": plan["snapshot_id"], "reused": reused, "skipped": skipped}
    write_sealed_json(directory / "reuse" / f"{content_hash(receipt)}.json", receipt)
    return {"reused_records": len(reused),
            "reused_samples": len({row["sample_id"] for row in reused}),
            "new_or_changed_packets": len(skipped)}


def job_context(directory: Path, *, replicates: int = 2000, verify: bool = False,
                include_behaviors: bool = True) -> tuple[dict, list[dict], list[dict], list[dict], list[dict], str]:
    manifest, samples = load_snapshot(directory, verify=verify)
    plan = _checked_plan(directory, manifest)
    plan["jobs"] = effective_jobs(plan, directory, samples)
    annotations, coverage = annotation_state(directory, plan)
    dependency = content_hash({
        "snapshot": manifest["snapshot_id"], "features": plan["behaviors_sha256"],
        "plan": file_hash(directory / "work-plan.json"),
        "statistics": implementation_hash("statistics.py", "bootstrap.py", "common.py", "workflow.py",
                                          "enrichment.py", "semantics.py", "strata.py", "efficiency.py"),
        "scoring": file_hash(Path(__file__).parents[1] / "scoring/retrieval.py"),
        "replicates": replicates, "seed": plan["seed"],
    })
    behaviors = read_jsonl(Path(plan["behaviors_path"])) if include_behaviors else []
    return plan, samples, behaviors, annotations, coverage, dependency


def job_path(directory: Path, job: dict, dependency: str, annotations: list[dict], coverage: list[dict]) -> Path:
    # Coverage includes the sealed primary, review, adjudication and amendment hashes.
    key = content_hash([dependency, annotations, coverage]) if job["analysis_id"] in ("C", "F") else dependency
    return directory / "jobs" / job["work_id"] / key


def run(directory: Path, *, work_id: str | None = None, workers: int = 1, replicates: int = 2000) -> dict:
    from dci_bench.analysis.enrichment import enrich_behaviors
    from dci_bench.analysis.semantics import reliability_tables
    from dci_bench.analysis.statistics import analyze

    if workers < 1 or replicates < 100:
        raise ValueError("workers must be positive and bootstrap replicates at least 100")
    plan, samples, behaviors, annotations, coverage, dependency = job_context(
        directory, replicates=replicates, verify=True
    )
    jobs = [job for job in plan["jobs"] if work_id is None or job["work_id"] == work_id]
    if not jobs:
        raise ValueError(f"Unknown work ID: {work_id}")
    manifest = read_json(directory / "snapshot.json")
    outputs = {job["work_id"]: job_path(directory, job, dependency, annotations, coverage) for job in jobs}
    data_root = manifest.get("selection", {}).get("data_root")
    cache_dir = manifest.get("cache_dir")
    if data_root and cache_dir and any(
        job["analysis_id"] in ("D", "F", "H") and not (outputs[job["work_id"]] / "_COMPLETE").exists()
        for job in jobs
    ):
        enrich_behaviors(samples, behaviors, data_root=Path(data_root), cache_dir=Path(cache_dir), workers=workers)

    def execute(job: dict) -> dict:
        output = outputs[job["work_id"]]
        key = job["analysis_id"]
        extended = job.get("plan_extended", False)
        info = {"work_id": job["work_id"], "plan_extended": extended}
        if (output / "_COMPLETE").exists():
            result = _read_job(output, job, plan["snapshot_id"])
            return {**info, "reused": True, "status": result["status"]}
        missing_cohort = not coverage and any("llm" in row.get("model_kind", "") for row in samples)
        if key == "C" and (missing_cohort or any(row["status"] != "complete" for row in coverage)):
            result = {"analysis_id": key, "status": "blocked", "reason": "抽样标注、独立复核或裁定尚未完成。",
                      "tables": {"annotation_coverage": coverage}, "observations": [], "limitations": []}
        else:
            options = {}
            if key == "H":
                options = {"data_root": Path(data_root) if data_root else None,
                           "cache_dir": Path(cache_dir) if cache_dir else None,
                           "sampled_ids": [item["sample_id"] for item in plan["annotations"]]}
            result = analyze(key, samples, behaviors, annotations, seed=plan["seed"], replicates=replicates, **options)
            if key == "C" and coverage:
                result["tables"].update(reliability_tables(directory, plan))
        result.update(work_id=job["work_id"], snapshot_id=plan["snapshot_id"], dependency_hash=output.name,
                      plan_extended=extended)
        write_json(output / "result.json", result)
        if result["status"] in ("complete", "not_applicable"):
            write_json(output / "_COMPLETE", {"sha256": file_hash(output / "result.json")})
        return {**info, "reused": False, "status": result["status"]}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        completed = list(executor.map(execute, jobs))
    return {"jobs": completed, "annotations": coverage}


def _read_job(output: Path, job: dict, snapshot_id: str) -> dict:
    path = output / "result.json"
    if (output / "_COMPLETE").exists() and read_json(output / "_COMPLETE")["sha256"] != file_hash(path):
        raise ValueError(f"Job result hash mismatch: {job['work_id']}")
    result = read_json(path)
    if (result.get("snapshot_id"), result.get("work_id"), result.get("dependency_hash")) != (
        snapshot_id, job["work_id"], output.name
    ):
        raise ValueError(f"Job result has another dependency identity: {job['work_id']}")
    return result


def status(directory: Path, *, replicates: int = 2000, verify: bool = False) -> dict:
    if not (directory / "_COMPLETE").exists():
        return {"complete": False, "stage": "snapshot_pending", "jobs": [], "annotations": [],
                "resume_available": (directory / "snapshot-request.json").exists()}
    if not (directory / "work-plan.json.seal").exists():
        return {"complete": False, "stage": "plan_pending", "jobs": [], "annotations": [],
                "resume_available": True}
    context = job_context(directory, replicates=replicates, verify=verify, include_behaviors=False)
    return job_status(directory, *context, verified=verify)


def job_status(directory: Path, plan: dict, samples: list[dict], behaviors: list[dict],
               annotations: list[dict], coverage: list[dict], dependency: str, *, verified: bool) -> dict:
    jobs = []
    for job in plan["jobs"]:
        output = job_path(directory, job, dependency, annotations, coverage)
        if not (output / "result.json").exists():
            state, reason = "pending", None
        else:
            result = _read_job(output, job, plan["snapshot_id"])
            state, reason = result["status"], result.get("reason")
            if state in ("complete", "not_applicable") and not (output / "_COMPLETE").exists():
                state, reason = "pending", "结果尚无完成封条。"
        jobs.append({**job, "status": state, "reason": reason, "result_path": str(output / "result.json")})
    manifest = read_json(directory / "snapshot.json")
    data_complete = manifest["admitted_cells"] == manifest["cells"] and manifest["cells"] > 0
    summary = {
        "annotations": sum(row["status"] == "complete" for row in coverage),
        "reviews": sum(bool(row.get("reviewed")) for row in coverage),
        "adjudications": sum(bool(row.get("adjudicated")) for row in coverage),
        "amendments": sum(len(row.get("amendments", {})) for row in coverage),
        "amendment_ids": sorted(aid for row in coverage for aid in row.get("amendments", {})),
        "accepted_calls": len(annotations),
        "inspect_verify": sum(row["primary_intent"] == "inspect_verify" for row in annotations),
    }
    return {"snapshot_id": plan["snapshot_id"], "samples": len(samples), "jobs": jobs,
            "plan_extended": any(job.get("plan_extended") for job in jobs),
            "data_complete": data_complete, "admitted_cells": manifest["admitted_cells"],
            "candidate_cells": manifest["cells"], "annotation_summary": summary,
            "original_inputs_checked": verified, "annotations": coverage,
            "completed_jobs": sum(row["status"] in ("complete", "not_applicable") for row in jobs),
            "complete": data_complete and all(row["status"] in ("complete", "not_applicable") for row in jobs)
                        and all(row["status"] == "complete" for row in coverage)}


def resume(directory: Path, *, work_id: str | None = None, workers: int = 1, replicates: int = 2000) -> dict:
    """Continue the last recorded request, including interrupted preparation."""
    if not (directory / "_COMPLETE").exists():
        request = read_json(directory / "snapshot-request.json")
        snapshot(Path(request["results_root"]), Path(request["data_root"]), directory,
                 models=request["models"], tasks=request["tasks"], split=request["split"],
                 cache=Path(request["cache_dir"]))
    if not (directory / "work-plan.json.seal").exists():
        request_path = directory / "plan-request.json"
        request = read_json(request_path) if request_path.exists() else {
            "workers": workers, "sample_queries": 5, "seed": 42}
        prepare(directory, **request)
    return run(directory, work_id=work_id, workers=workers, replicates=replicates)
