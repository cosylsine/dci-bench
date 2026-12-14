"""Check that a new cohort's report distinguishes coverage and numeric change."""

from base64 import b64decode
import gzip
from pathlib import Path
import re

import pytest

from dci_bench.analysis import report, workflow
from dci_bench.analysis.common import (
    content_hash, file_hash, implementation_hash, read_json, write_json,
    write_jsonl, write_sealed_json,
)


def test_annotation_agreement_is_measured_before_adjudication(tmp_path):
    primary = {"calls": [{"call_id": "a", "primary_intent": "discover_candidates"},
                         {"call_id": "b", "primary_intent": "inspect_verify"}], "strategies": []}
    review = {"calls": [{"call_id": "a", "primary_intent": "narrow_candidates"},
                        {"call_id": "b", "primary_intent": "inspect_verify"}], "strategies": []}
    write_sealed_json(tmp_path / "annotations/s.json", primary)
    write_sealed_json(tmp_path / "reviews/s.json", review)
    write_sealed_json(tmp_path / "adjudications/s.json", primary)
    plan = {"annotations": [{"sample_id": "s", "review_required": True}]}
    quality = report.annotation_quality(tmp_path, plan, [{"confidence": "medium"}, {"confidence": "high"}])
    assert quality["initial_agreement"]["random"]["call_agreement"] == 0.5
    assert quality["adjudicated_packets"] == 1
    assert quality["initial_agreement"]["additional"]["call_agreement"] is None


def test_incremental_report_records_added_samples_and_matched_metrics(tmp_path):
    metrics = {name: 1.0 for name in (
        "f1_at_10", "precision_at_10", "recall_at_10", "ndcg_at_10", "r_precision", "oracle_k_f1")}
    retained = {"sample_id": "s1", "model": "baseline", "model_kind": "bm25", "task": "task_en",
                "tier": "lite", "split": "test", "query_id": "q1", "group_id": "g1",
                "valid": True, "ranked_doc_ids": ["d1"], "qrels": {"d1": 1},
                "returned_k": 1, "gold_k": 1, "data_identity": {"pool": "same"}, "metrics": metrics}
    added = {**retained, "sample_id": "s2", "query_id": "q2", "group_id": "g2",
             "ranked_doc_ids": ["d2"], "metrics": {name: 0.0 for name in metrics}}
    old, new = tmp_path / "old", tmp_path / "new"
    for directory, samples in ((old, [retained]), (new, [retained, added])):
        write_jsonl(directory / "samples.jsonl", samples)
        write_jsonl(directory / "admission.jsonl", [{"status": "admitted"}])
        write_json(directory / "inputs.json", [])
        snapshot_id = content_hash(samples)
        manifest = {"snapshot_id": snapshot_id, "cells": 1, "admitted_cells": 1,
                    "artifacts": {name: file_hash(directory / name) for name in
                                  ("samples.jsonl", "admission.jsonl", "inputs.json")}}
        write_json(directory / "snapshot.json", manifest)
        write_json(directory / "_COMPLETE", {"snapshot_sha256": file_hash(directory / "snapshot.json")})
        features = directory / "features.jsonl"
        write_jsonl(features, [{"sample_id": row["sample_id"], "availability": "not_applicable", "calls": []}
                              for row in samples])
        plan = {"snapshot_id": snapshot_id, "seed": 42, "annotations": [],
                "parser_version": implementation_hash("behavior.py"),
                "behaviors_path": str(features), "behaviors_sha256": file_hash(features),
                "jobs": [{"analysis_id": key, "work_id": f"analysis-{key}"} for key in workflow.CATALOG]}
        write_sealed_json(directory / "work-plan.json", plan)
        workflow.run(directory, workers=2, replicates=100)
    result = report.merge(new, previous=old, replicates=100)
    assert result["complete"] is True
    output = Path(result["report"]).parent
    assert (new / "reports/latest").readlink() == Path(output.name)
    assert Path(result["portal"]).is_file()
    text = (output / "report.md").read_text()
    assert "/mnt/afs" not in text and str(tmp_path) not in text
    assert len(list(output.glob("*.svg"))) == 8
    for link in re.findall(r"\]\(([^)]+)\)", text):
        assert not Path(link).is_absolute() and (output / link.split("#")[0]).exists(), link
    html = (output / "index.html").read_text()
    assert Path(result["reader"]) == output / "reader.html"
    reader = Path(result["reader"]).read_text()
    assert "Lite 200 篇" in reader and "Full 1,000 篇" not in reader
    assert "<script" not in reader and not (output / "data").exists()
    for page in (html, reader):
        assert '<style>' in page and not re.search(r'\bsrc\s*=|href="(?!#|data:)', page)
        assert page.count('<svg ') == 8 and '<td>baseline</td>' in page
    blocks = dict(re.findall(r'<script id="block-([^"]+)" type="application/octet-stream">([^<]+)</script>', html))
    assert gzip.decompress(b64decode(blocks["trajectories"])) == b"[]"
    for name in ("report.md", "overview.json", "coverage.json", "manifest.json"):
        assert gzip.decompress(b64decode(blocks[name])) == (output / name).read_bytes()
    assert report.validate_report(output, manifest["snapshot_id"])["complete"]
    change = read_json(output / "changes.json")
    assert (change["retained_samples"], change["added_samples"], change["removed_or_changed_samples"]) == (1, 1, 0)
    f1 = {row["scope"]: row for row in change["metric_changes"] if row["metric"] == "f1_at_10"}
    assert f1["all_available"]["delta"] == -0.5
    assert f1["matched_data"]["delta"] == 0.0
    assert f1["matched_data"]["after_n"] == 1
    assert report.merge(new, previous=old, replicates=100)["reused"] is True
    write_json(output / "overview.json", [], replace=True)
    with pytest.raises(ValueError, match="Published report artifact changed"):
        report.merge(new, previous=old, replicates=100)
