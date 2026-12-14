"""Regression checks for analysis integrity and interrupted work, without models."""

from pathlib import Path

import pytest

from dci_bench.analysis.common import content_hash, file_hash, read_json, write_json, write_jsonl
from dci_bench.analysis.workflow import annotation_state, import_annotation, load_snapshot


def make_snapshot(directory: Path) -> dict:
    source = directory / "source.json"
    write_json(source, {"data": "frozen"})
    write_jsonl(directory / "samples.jsonl", [])
    write_jsonl(directory / "admission.jsonl", [])
    write_json(directory / "inputs.json", [{"path": str(source), "sha256": file_hash(source)}])
    manifest = {"snapshot_id": "snapshot", "cells": 0, "admitted_cells": 0,
                "artifacts": {name: file_hash(directory / name) for name in
                              ("samples.jsonl", "admission.jsonl", "inputs.json")}}
    write_json(directory / "snapshot.json", manifest)
    write_json(directory / "_COMPLETE", {"snapshot_sha256": file_hash(directory / "snapshot.json")})
    return manifest


def test_snapshot_detects_modified_source_and_derived_table(tmp_path):
    make_snapshot(tmp_path)
    load_snapshot(tmp_path, verify=True)
    write_json(tmp_path / "source.json", {"data": "changed"}, replace=True)
    with pytest.raises(ValueError, match="Original inputs changed"):
        load_snapshot(tmp_path, verify=True)
    # Even when original hashes are not rechecked, derived artifacts remain sealed.
    write_jsonl(tmp_path / "samples.jsonl", [{"sample_id": "inserted"}], replace=True)
    with pytest.raises(ValueError, match="artifact changed"):
        load_snapshot(tmp_path)


def test_atomic_publish_does_not_replace_previous_result(tmp_path):
    path = tmp_path / "result.json"
    write_json(path, {"score": 1})
    write_json(path, {"score": 1})
    with pytest.raises(FileExistsError):
        write_json(path, {"score": 0})
    assert read_json(path) == {"score": 1}


def setup_packet(tmp_path, monkeypatch, review_required=True):
    packet = tmp_path / "packet.json"
    write_json(packet, {"calls": [{"call_id": "c1"}, {"call_id": "c2"}]})
    plan = {"annotations": [{"sample_id": "s1", "packet": str(packet),
                             "packet_sha256": file_hash(packet), "review_required": review_required}]}
    monkeypatch.setattr("dci_bench.analysis.workflow.load_plan", lambda _: plan)
    record = {"sample_id": "s1", "packet_sha256": file_hash(packet), "annotator": "primary",
              "annotation_method": "agent_reviewed", "strategies": [],
              "calls": [{"call_id": cid, "primary_intent": "inspect_verify", "confidence": "high",
                         "evidence": [f"calls/{cid}: explicit body read"]} for cid in ("c1", "c2")]}
    return plan, record


def test_annotation_coverage_review_and_adjudication(tmp_path, monkeypatch):
    plan, record = setup_packet(tmp_path, monkeypatch)
    submission = tmp_path / "submission.json"
    write_json(submission, record)
    import_annotation(tmp_path, submission)
    accepted, coverage = annotation_state(tmp_path, plan)
    assert accepted == [] and coverage[0]["status"] == "awaiting_review"
    review = {**record, "annotator": "independent", "review_of": file_hash(tmp_path / "annotations/s1.json"),
              "calls": [dict(call) for call in record["calls"]]}
    review["calls"][0]["primary_intent"] = "unknown"
    write_json(tmp_path / "review.json", review)
    import_annotation(tmp_path, tmp_path / "review.json", kind="review")
    assert annotation_state(tmp_path, plan)[1][0]["status"] == "awaiting_adjudication"
    adjudication = {**record, "annotator": "coordinator", "review_of": file_hash(tmp_path / "reviews/s1.json"),
                    "notes": "The explicit body-read target supports inspection, rather than unknown."}
    write_json(tmp_path / "adjudication.json", adjudication)
    import_annotation(tmp_path, tmp_path / "adjudication.json", kind="adjudication")
    accepted, coverage = annotation_state(tmp_path, plan)
    assert len(accepted) == 2
    assert coverage[0]["status"] == "complete"
    assert coverage[0]["primary_intent_agreement"] == 0.5


def test_adjudicator_must_be_independent_and_explain_resolution(tmp_path, monkeypatch):
    _, record = setup_packet(tmp_path, monkeypatch)
    write_json(tmp_path / "primary.json", record)
    import_annotation(tmp_path, tmp_path / "primary.json")
    review = {**record, "annotator": "reviewer", "review_of": file_hash(tmp_path / "annotations/s1.json")}
    write_json(tmp_path / "review.json", review)
    import_annotation(tmp_path, tmp_path / "review.json", kind="review")
    resolution = {**record, "review_of": file_hash(tmp_path / "reviews/s1.json"), "notes": "Explanation"}
    write_json(tmp_path / "self.json", resolution)
    with pytest.raises(ValueError, match="third annotator"):
        import_annotation(tmp_path, tmp_path / "self.json", kind="adjudication")
    resolution.update(annotator="third", notes="")
    write_json(tmp_path / "unexplained.json", resolution)
    with pytest.raises(ValueError, match="notes explaining"):
        import_annotation(tmp_path, tmp_path / "unexplained.json", kind="adjudication")


def test_annotation_reuse_requires_identical_packets_and_preserves_review(tmp_path, monkeypatch):
    from dci_bench.analysis.workflow import reuse_annotations

    old, new = tmp_path / "old", tmp_path / "new"
    plan, record = setup_packet(old, monkeypatch)
    plan["snapshot_id"] = "old-snapshot"
    write_json(old / "primary.json", record)
    import_annotation(old, old / "primary.json")
    review = {**record, "annotator": "reviewer", "review_of": file_hash(old / "annotations/s1.json")}
    write_json(old / "review.json", review)
    import_annotation(old, old / "review.json", kind="review")
    write_json(new / "packet.json", read_json(old / "packet.json"))
    new_plan = {**plan, "snapshot_id": "new-snapshot", "annotations": [
        {**plan["annotations"][0], "packet": str(new / "packet.json")} ]}
    monkeypatch.setattr("dci_bench.analysis.workflow.load_plan", lambda d: plan if d == old else new_plan)
    assert reuse_annotations(new, old) == {"reused_records": 2, "reused_samples": 1, "new_or_changed_packets": 0}
    assert annotation_state(new, new_plan)[1][0]["reviewed"] is True
    assert file_hash(new / "reviews/s1.json") == file_hash(old / "reviews/s1.json")
    # Changed context requires new annotation even if a caller reuses a sample ID.
    changed = tmp_path / "changed"
    write_json(changed / "packet.json", {"calls": [{"call_id": "c1"}, {"call_id": "c2"}], "context": "new"})
    new_plan["annotations"][0].update(packet=str(changed / "packet.json"),
                                       packet_sha256=file_hash(changed / "packet.json"))
    assert reuse_annotations(changed, old)["new_or_changed_packets"] == 1
    assert not (changed / "annotations").exists()


def test_duplicate_or_missing_labels_cannot_enter_quantitative_results(tmp_path, monkeypatch):
    _, record = setup_packet(tmp_path, monkeypatch)
    record["calls"][1] = dict(record["calls"][0])
    write_json(tmp_path / "bad.json", record)
    with pytest.raises(ValueError, match="every call exactly once"):
        import_annotation(tmp_path, tmp_path / "bad.json")


def test_low_confidence_requires_review_outside_random_sample(tmp_path, monkeypatch):
    plan, record = setup_packet(tmp_path, monkeypatch, review_required=False)
    record["calls"][0]["confidence"] = "low"
    write_json(tmp_path / "low.json", record)
    import_annotation(tmp_path, tmp_path / "low.json")
    assert annotation_state(tmp_path, plan)[1][0]["status"] == "awaiting_review"


def test_strategy_disagreement_also_requires_adjudication(tmp_path, monkeypatch):
    plan, record = setup_packet(tmp_path, monkeypatch)
    write_json(tmp_path / "primary.json", record)
    import_annotation(tmp_path, tmp_path / "primary.json")
    review = {**record, "annotator": "independent", "review_of": file_hash(tmp_path / "annotations/s1.json"),
              "strategies": [{"tag": "local_verification", "evidence": ["c1"]}]}
    write_json(tmp_path / "review.json", review)
    import_annotation(tmp_path, tmp_path / "review.json", kind="review")
    state = annotation_state(tmp_path, plan)[1][0]
    assert state["status"] == "awaiting_adjudication"
    assert state["disagreements"] == []
    assert state["strategy_disagreement"] is True


def test_record_identity_is_independent_of_json_key_order():
    assert content_hash({"sample": "a", "score": 1}) == content_hash({"score": 1, "sample": "a"})


def test_evidence_must_match_the_whole_call_id(tmp_path, monkeypatch):
    _, record = setup_packet(tmp_path, monkeypatch)
    record["calls"][0]["evidence"] = ["calls/c10: this is another call"]
    write_json(tmp_path / "wrong-pointer.json", record)
    with pytest.raises(ValueError, match="identify its call"):
        import_annotation(tmp_path, tmp_path / "wrong-pointer.json")


def test_new_snapshots_reuse_validated_admission_but_reject_corrupt_cache(tmp_path, monkeypatch):
    from dci_bench.analysis import ingest, workflow

    source = tmp_path / "source.json"
    write_json(source, {"frozen": True})
    calls = []
    candidate = {"path": str(tmp_path / "runs/model/test/task/lite")}
    monkeypatch.setattr(ingest, "discover_cells", lambda *a, **k: [candidate])

    def inspect(*args):
        calls.append(True)
        return {"admission": {"status": "admitted", "reasons": []},
                "samples": [{"sample_id": "s", "model": "m", "task": "t", "tier": "lite",
                             "split": "test", "query_id": "q"}],
                "inputs": [{"path": str(source), "sha256": file_hash(source)}]}

    monkeypatch.setattr(ingest, "inspect_cell", inspect)
    cache = tmp_path / "cache"
    arguments = {"models": ["m"], "tasks": ["t"], "split": "test", "cache": cache}
    first = workflow.snapshot(tmp_path / "runs", tmp_path / "data", tmp_path / "first", **arguments)
    second = workflow.snapshot(tmp_path / "runs", tmp_path / "data", tmp_path / "second", **arguments)
    assert len(calls) == 1 and second["reused_cells"] == 1
    assert first["snapshot_id"] == second["snapshot_id"]
    path = next((cache / "admission").glob("*.json"))
    record = read_json(path)
    record["payload"]["samples"][0]["sample_id"] = "tampered"
    write_json(path, record, replace=True)
    with pytest.raises(ValueError, match="cache content changed"):
        workflow.snapshot(tmp_path / "runs", tmp_path / "data", tmp_path / "third", **arguments)


def test_parallel_jobs_resume_interrupted_seal_and_reuse(tmp_path, monkeypatch):
    from dci_bench.analysis import statistics, workflow
    from dci_bench.analysis.common import implementation_hash, write_sealed_json

    make_snapshot(tmp_path)
    features = tmp_path / "features.jsonl"
    write_jsonl(features, [])
    plan = {"snapshot_id": "snapshot", "seed": 42, "annotations": [],
            "parser_version": implementation_hash("behavior.py"),
            "behaviors_path": str(features), "behaviors_sha256": file_hash(features),
            "jobs": [{"analysis_id": key, "work_id": f"analysis-{key}"} for key in workflow.CATALOG]}
    write_sealed_json(tmp_path / "work-plan.json", plan)
    invoked = []

    def analyze(key, *args, **kwargs):
        invoked.append(key)
        return {"analysis_id": key, "status": "complete", "tables": {"counts": [{"n": 0}]}}

    monkeypatch.setattr(statistics, "analyze", analyze)
    first = workflow.run(tmp_path, workers=3, replicates=100)
    assert len(invoked) == len(workflow.CATALOG)
    assert all(not job["reused"] for job in first["jobs"])
    results = {path: file_hash(path) for path in tmp_path.glob("jobs/*/*/result.json")}
    # Simulate a process ending after publishing a result but before its seal.
    result_path = next(iter(results))
    result_path.with_name("_COMPLETE").unlink()
    second = workflow.resume(tmp_path, workers=1, replicates=100)
    assert len(invoked) == len(workflow.CATALOG) + 1
    assert sum(job["reused"] for job in second["jobs"]) == len(workflow.CATALOG) - 1
    assert all(file_hash(path) == digest for path, digest in results.items())
    assert all(job["reused"] for job in workflow.run(tmp_path, workers=3, replicates=100)["jobs"])


def test_amendments_validate_and_follow_identical_packets(tmp_path, monkeypatch):
    from dci_bench.analysis import workflow
    from dci_bench.analysis.common import read_sealed_json
    old, new = tmp_path / "old", tmp_path / "new"
    plan, record = setup_packet(old, monkeypatch)
    plan["snapshot_id"] = "first"
    write_json(old / "primary.json", record)
    import_annotation(old, old / "primary.json")
    review = {**record, "annotator": "second", "review_of": file_hash(old / "annotations/s1.json")}
    write_json(old / "review.json", review)
    import_annotation(old, old / "review.json", kind="review")
    amendment = {
        "amendment_id": "erratum-01", "target_sample_id": "s1", "target_call_id": "c2",
        "prior_record_sha256": file_hash(old / "reviews/s1.json"), "reviewer": "coordinator",
        "old_primary_intent": "inspect_verify", "new_primary_intent": "discover_candidates",
        "rationale": "该步在全库寻找新候选。",
    }
    before, coverage = annotation_state(old, plan)
    for field, invalid in (
        ("amendment_id", "../foo"), ("target_sample_id", "s2"), ("target_call_id", "cx"),
        ("prior_record_sha256", review["review_of"]), ("old_primary_intent", "other"),
        ("new_primary_intent", "bad"), ("rationale", " "), ("reviewer", ""),
    ):
        write_json(old / "invalid.json", {**amendment, field: invalid}, replace=True)
        with pytest.raises(ValueError):
            workflow.import_amendment(old, old / "invalid.json")
    assert not (old / "amendments").exists()
    write_json(old / "change.json", amendment)
    assert workflow.import_amendment(old, old / "change.json") == amendment
    assert workflow.import_amendment(old, old / "change.json") == amendment
    assert workflow.load_amendments(old, plan=plan) == [amendment]
    after, updated = annotation_state(old, plan)
    assert after[0] == before[0]
    assert after[1]["amended"] and after[1]["primary_intent"] == "discover_candidates"
    assert after[1]["amendment_id"] == amendment["amendment_id"]
    assert updated[0]["primary_intent_agreement"] == 1
    assert read_sealed_json(old / "reviews/s1.json") == review
    for key in "ACF":
        job = {"analysis_id": key, "work_id": f"analysis-{key}"}
        a = workflow.job_path(old, job, "base", before, coverage)
        b = workflow.job_path(old, job, "base", after, updated)
        assert (a != b) == (key in "CF")
    write_json(new / "packet.json", read_json(old / "packet.json"))
    next_plan = {**plan, "snapshot_id": "second", "annotations": [
        {**plan["annotations"][0], "packet": str(new / "packet.json")}]}
    monkeypatch.setattr(workflow, "load_plan", lambda d: plan if d == old else next_plan)
    result = workflow.reuse_annotations(new, old)
    assert result["reused_records"] == 3
    receipt = read_sealed_json(next((new / "reuse").glob("*.json")))
    assert receipt["reused"][-1]["kind"] == "amendment"
    assert annotation_state(new, next_plan)[0] == after
    assert file_hash(new / "amendments/erratum-01.json") == file_hash(old / "amendments/erratum-01.json")
    write_json(new / "amendments/erratum-01.json", {}, replace=True)
    with pytest.raises(ValueError, match="Sealed analysis record"):
        annotation_state(new, next_plan)


def test_h_is_virtual_on_seven_job_plan_and_native_on_new_plan(tmp_path):
    from dci_bench.analysis import workflow
    from dci_bench.analysis.common import implementation_hash, write_sealed_json

    make_snapshot(tmp_path)
    features = tmp_path / "features.jsonl"
    write_jsonl(features, [])
    plan = {"snapshot_id": "snapshot", "seed": 42, "annotations": [],
            "parser_version": implementation_hash("behavior.py"),
            "behaviors_path": str(features), "behaviors_sha256": file_hash(features),
            "jobs": [{"analysis_id": key, "work_id": f"analysis-{key}"} for key in "ABCDEFG"]}
    path = tmp_path / "work-plan.json"
    write_sealed_json(path, plan)
    before = [file_hash(f) for f in (path, path.with_suffix(".json.seal"))]
    assert len(workflow.load_plan(tmp_path)["jobs"]) == 7
    result = workflow.run(tmp_path, workers=2, replicates=100)
    assert len(result["jobs"]) == 8 and result["jobs"][-1]["plan_extended"]
    state = workflow.status(tmp_path, replicates=100)
    assert state["plan_extended"] and state["jobs"][-1]["work_id"] == "analysis-H"
    assert state["jobs"][-1]["status"] == "not_applicable"
    assert [file_hash(f) for f in (path, path.with_suffix(".json.seal"))] == before
    new = tmp_path / "next"
    manifest = make_snapshot(new)
    manifest["cache_dir"] = str(new / "cache")
    write_json(new / "snapshot.json", manifest, replace=True)
    write_json(new / "_COMPLETE", {"snapshot_sha256": file_hash(new / "snapshot.json")}, replace=True)
    new_plan = workflow.prepare(new)
    assert [job["analysis_id"] for job in new_plan["jobs"]] == list("ABCDEFGH")
    assert not any(job.get("plan_extended") for job in new_plan["jobs"])


def test_extending_a_selected_plan_does_not_reintroduce_excluded_modules(tmp_path):
    from dci_bench.analysis.workflow import effective_jobs

    plan = {"jobs": [{"analysis_id": "A", "work_id": "analysis-A"}]}
    jobs = effective_jobs(plan, tmp_path, [])
    assert [job["analysis_id"] for job in jobs] == ["A", "H"]
    assert jobs[-1]["plan_extended"] and len(plan["jobs"]) == 1


@pytest.mark.parametrize("keys", ["", "AA", "AZ"])
def test_invalid_plan_module_subset_is_rejected(tmp_path, keys):
    from dci_bench.analysis import workflow
    from dci_bench.analysis.common import write_sealed_json

    make_snapshot(tmp_path)
    write_sealed_json(tmp_path / "work-plan.json", {"snapshot_id": "snapshot",
                      "jobs": [{"analysis_id": key, "work_id": f"job-{i}"} for i, key in enumerate(keys)]})
    with pytest.raises(ValueError, match="subset"):
        workflow.load_plan(tmp_path)
