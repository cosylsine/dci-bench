#!/usr/bin/env python3
"""Validate complete alert adjudications and export a separate v2 translation revision."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unicodedata


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_ROOT = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/enterprise_zh_hymt3_20261202"
)
DEFAULT_REVIEW = REPO_ROOT / "results/analysis/enterprise-zh-full-alert-review-20261203"
REVISION_ID = "enterprise-zh-hymt3-alert-review-v2-20261203"
DIFFERENCE_FIELDS = ("numbers_missing", "numbers_added", "urls_missing", "urls_added")
FINAL_CLASSIFICATIONS = {"benign", "corrected", "source_issue"}
NUMBER_RE = re.compile(r"\d+(?:[.,:/-]\d+)*")
URL_RE = re.compile(r'https?://[^\s<>"\u3400-\u9fff]+|www\.[^\s<>"\u3400-\u9fff]+')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    base = args.root / "translated_revised_v1_20261203"
    destination = args.destination or args.root / "translated_revised_v2_20261203"
    if destination.resolve().is_relative_to(base.resolve()):
        raise SystemExit("The new revision must be outside the v1 source directory")
    if destination.exists() and not args.validate_only:
        raise SystemExit(f"Refusing to overwrite existing revision: {destination}")

    plan = json.loads((args.review / "review_plan.json").read_text())
    inputs = {}
    for shard in plan["shards"]:
        path = Path(shard["input"])
        assert digest(path.read_bytes()) == shard["input_sha256"], path
        for row in map(json.loads, path.read_text().splitlines()):
            assert row["id"] not in inputs, row["id"]
            inputs[row["id"]] = row
    assert len(inputs) == plan["total_unique_items"] == 674
    decision_bytes = (args.review / "final_decisions.jsonl").read_bytes()
    decisions = [
        json.loads(line) for line in decision_bytes.decode("utf-8").splitlines()
    ]
    assert len(decisions) == len(inputs)
    assert {row["id"] for row in decisions} == set(inputs)

    seal = (base / "SHA256SUMS").read_bytes()
    expected_files = {}
    for line in seal.decode("utf-8").splitlines():
        expected, name = line.split("  ", 1)
        assert name not in expected_files, name
        expected_files[name] = expected
    base_files = {
        path.relative_to(base).as_posix(): path.read_bytes()
        for path in base.rglob("*") if path.is_file()
    }
    assert set(base_files) == set(expected_files) | {"SHA256SUMS"}
    for name, expected in expected_files.items():
        assert digest(base_files[name]) == expected, name
    original = {
        name: data for name, data in base_files.items()
        if name not in {"SHA256SUMS", "validation.json", "revision_manifest.json"}
    }
    revised = dict(original)
    changes = []
    alert_components = 0
    positive_count = 0
    for row in decisions:
        item = inputs[row["id"]]
        assert row["verdict"] in FINAL_CLASSIFICATIONS, row["id"]
        assert row["reason_zh"].strip(), row["id"]
        assert row["translation_sha256"] == item["translation_sha256"]
        name = f"corpus/{row['id']}.md"
        before = original[name].decode("utf-8")
        assert before == item["translation"]
        assert digest(before.encode("utf-8")) == row["translation_sha256"]
        expected_components = {
            (field, token, count)
            for field in DIFFERENCE_FIELDS
            for token, count in (item["alert"][field] if item["alert"] else {}).items()
        }
        actual_components = {
            (entry["field"], entry["token"], entry["count"])
            for entry in row["alert_decisions"]
        }
        assert expected_components == actual_components, row["id"]
        assert len(row["alert_decisions"]) == len(expected_components), row["id"]
        alert_components += len(expected_components)
        for entry in row["alert_decisions"]:
            assert entry["classification"] in FINAL_CLASSIFICATIONS, row["id"]
            assert entry["reason_zh"].strip()
            assert entry["source_quote"] and entry["source_quote"] in item["source"], row["id"]
            assert entry["target_quote"] and entry["target_quote"] in before, row["id"]
            flagged_quote = (
                entry["source_quote"] if entry["field"].endswith("missing")
                else entry["target_quote"]
            )
            if entry["field"].startswith("numbers"):
                quote_tokens = NUMBER_RE.findall(unicodedata.normalize("NFKC", flagged_quote))
                assert quote_tokens.count(entry["token"]) >= entry["count"], (
                    row["id"], entry["field"], entry["token"], "incomplete occurrence evidence"
                )
            else:
                assert flagged_quote.count(entry["token"]) >= entry["count"], (
                    row["id"], entry["field"], entry["token"], "incomplete URL evidence"
                )
        if item["positive_full_review_required"]:
            positive_count += 1
            review = row["positive_semantic_review"]
            assert review["status"] in {"pass", "corrected", "source_issue"}, row["id"]
            assert review["reason_zh"].strip()
            assert review["source_quote"] and review["source_quote"] in item["source"], row["id"]
            assert review["target_quote"] and review["target_quote"] in before, row["id"]
        assert bool(row["patches"]) == (row["verdict"] == "corrected"), row["id"]
        after = before
        for operation in row["patches"]:
            old, new, count = operation["old"], operation["new"], operation["expected_count"]
            assert old and old != new and isinstance(count, int) and count > 0, row["id"]
            assert after.count(old) == count, (row["id"], old, after.count(old), count)
            assert operation["reason_zh"].strip() and operation["source_evidence"], row["id"]
            for quote in operation["source_evidence"]:
                assert quote and quote in item["source"], (row["id"], quote)
            after = after.replace(old, new)
        if after != before:
            revised[name] = after.encode("utf-8")
            changes.append({
                "id": row["id"],
                "file": name,
                "patches": row["patches"],
                "before_sha256": digest(original[name]),
                "after_sha256": digest(revised[name]),
            })
    assert positive_count == 51

    legacy_bytes = (args.review / "legacy_screening_resolutions.jsonl").read_bytes()
    legacy = [json.loads(line) for line in legacy_bytes.decode("utf-8").splitlines()]
    assert len(legacy) == len({row["id"] for row in legacy}) == 394
    current_alert_ids = {identity for identity, item in inputs.items() if item["alert"]}
    old_qa = json.loads((args.root / "translated/qa_report.json").read_text())
    old_alert_ids = {row["id"] for row in old_qa["numeric_url_differences"]}
    legacy_ids = {row["id"] for row in legacy}
    assert legacy_ids == old_alert_ids - current_alert_ids
    assert len(current_alert_ids) == 624
    assert len(current_alert_ids | legacy_ids) == 1018

    spec = importlib.util.spec_from_file_location(
        "hymt3_translation", SCRIPT_DIR / "translate.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    prepared = runner.validate_prepared(args.root)
    jobs = prepared["jobs_by_id"]
    query_rows = list(map(json.loads, original["queries.jsonl"].decode("utf-8").splitlines()))
    queries = {row["_id"]: row["text"] for row in query_rows}
    assert len(query_rows) == len(queries) == 60
    qa = {
        "schema_version": "enterprise-hymt3-translation-qa-v3",
        "revision_id": REVISION_ID, "ready_for_formal": False,
        "note": (
            "Numeric/URL alerts are screening differences, not confirmed errors. "
            "Complete baseline dispositions are in alert_review_decisions.jsonl "
            "and legacy_screening_resolutions.jsonl."
        ),
        "screening_method": "20261203 audit: NFKC digit tokens and separate URL tokens, no Unicode word boundaries",
        "missing_chinese": [], "length_anomalies": [], "original_same": [], "numeric_url_differences": [],
    }
    for item in prepared["items"]:
        english = "".join(jobs[job_id]["source_text"] for job_id in item["job_ids"])
        if item["kind"] == "query":
            chinese = queries[item["id"]]
        else:
            name = runner.translated_path(item["filename"]).as_posix()
            chinese = revised[name].decode("utf-8")
        record = {
            "kind": item["kind"],
            "id": item["id"],
            "source_sha256": item["source_sha256"],
            "source_chars": len(english),
            "translated_chars": len(chinese),
        }
        if not re.search(r"[\u3400-\u9fff]", chinese):
            qa["missing_chinese"].append(record)
        ratio = len(chinese) / max(1, len(english))
        if ratio < 0.1 or ratio > 5:
            qa["length_anomalies"].append({**record, "length_ratio": ratio})
        if english.strip() == chinese.strip():
            qa["original_same"].append(record)
        source_numbers = Counter(NUMBER_RE.findall(unicodedata.normalize("NFKC", english)))
        target_numbers = Counter(NUMBER_RE.findall(unicodedata.normalize("NFKC", chinese)))
        source_urls = Counter(s.rstrip(".,;:，。；：)）]") for s in URL_RE.findall(english))
        target_urls = Counter(s.rstrip(".,;:，。；：)）]") for s in URL_RE.findall(chinese))
        if source_numbers != target_numbers or source_urls != target_urls:
            qa["numeric_url_differences"].append({
                **record,
                "numbers_missing": dict(source_numbers - target_numbers),
                "numbers_added": dict(target_numbers - source_numbers),
                "urls_missing": dict(source_urls - target_urls),
                "urls_added": dict(target_urls - source_urls),
                "baseline_reviewed": item["id"] in current_alert_ids,
            })
    new_alert_ids = {row["id"] for row in qa["numeric_url_differences"]} - current_alert_ids
    assert not new_alert_ids, f"New screening alerts require explicit review: {sorted(new_alert_ids)}"
    assert not qa["missing_chinese"] and not qa["original_same"] and not qa["length_anomalies"]
    revised["qa_report.json"] = json_bytes(qa)
    coverage = {
        "current_alert_items_reviewed": 624, "legacy_alert_items_accounted_for": 967,
        "legacy_false_positives_verified": 394, "new_alert_items_reviewed": 51,
        "unique_alert_items_accounted_for": 1018, "alert_components_reviewed": alert_components,
        "additional_positive_documents_reviewed": positive_count, "positive_documents_reviewed_total": 75,
        "previously_reviewed_queries": 60, "unresolved_review_items": 0,
        "current_alert_verdicts": dict(Counter(
            row["verdict"] for row in decisions if row["id"] in current_alert_ids
        )),
        "all_review_item_verdicts": dict(Counter(row["verdict"] for row in decisions)),
        "remaining_numeric_url_screening_alerts": len(qa["numeric_url_differences"]),
        "method": (
            "LLM-assisted contextual review plus exact-token proof for the old "
            "tokenizer false positives; not blinded human review"
        ),
        "full_corpus_semantic_review": False, "ready_for_formal": False,
    }
    metadata_before = json.loads(original["metadata.json"])
    metadata = deepcopy(metadata_before)
    metadata["translation_revision_history"] = [metadata_before["translation_revision"]]
    metadata["translation_revision"] = {
        "id": REVISION_ID, "date": "2026-12-03", "base_export": str(base),
        "method": "llm_assisted_contextual_alert_review_and_correction",
        "manifest": "revision_manifest.json", "review_coverage": "review_coverage.json",
        "decisions_sha256": digest(decision_bytes), "changed_documents": len(changes),
        "scope": "all remaining numeric/URL alerts and previously unreviewed positive documents; no automatic formal-suite admission",
    }
    for key, value in metadata_before.items():
        if key != "translation_revision":
            assert metadata[key] == value, key
    assert metadata["ready_for_formal"] is False and metadata["provenance"] == "translated"
    revised["metadata.json"] = json_bytes(metadata)
    assert revised["queries.jsonl"] == original["queries.jsonl"]
    changed_documents = sorted(
        name for name in original
        if name.startswith("corpus/") and original[name] != revised[name]
    )
    assert changed_documents == sorted(row["file"] for row in changes)
    assert len([name for name in revised if name.startswith("corpus/")]) == 6083
    validation = {
        "status": "pass", "documents": 6083, "queries": 60,
        "changed_documents": changed_documents, "unchanged_documents": 6083 - len(changes),
        "changed_queries": [], "unchanged_query_lines": 60,
        "qrels_splits_candidate_order": "unchanged", "review_coverage": coverage,
        "replacement_occurrences": "all_exact", "gpu_calls": 0, "ready_for_formal": False,
    }
    if args.validate_only:
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        return
    revised["alert_review_decisions.jsonl"] = decision_bytes
    revised["legacy_screening_resolutions.jsonl"] = legacy_bytes
    revised["review_coverage.json"] = json_bytes(coverage)
    manifest = {
        "schema_version": "enterprise-hymt3-editorial-revision-v2", "revision_id": REVISION_ID,
        "source_export": str(base), "destination": str(destination), "review_directory": str(args.review),
        "builder_sha256": digest(Path(__file__).read_bytes()), "decisions_sha256": digest(decision_bytes),
        "base_sha256sums_sha256": digest(seal), "base_revision_manifest_sha256": digest(base_files["revision_manifest.json"]),
        "source_file_sha256": {name: digest(data) for name, data in original.items()},
        "revised_content_sha256": {name: digest(data) for name, data in revised.items()},
        "changes": changes, "validation": validation,
    }
    revised["revision_manifest.json"] = json_bytes(manifest)
    revised["validation.json"] = json_bytes(validation)
    revised["SHA256SUMS"] = "".join(
        f"{digest(data)}  {name}\n" for name, data in sorted(revised.items())
    ).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    for name, data in revised.items():
        path = staging / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name, data in revised.items():
        assert (staging / name).read_bytes() == data, name
    for name, data in base_files.items():
        assert (base / name).read_bytes() == data, f"Base revision changed: {name}"
    staging.rename(destination)
    print(json.dumps({"destination": str(destination), **validation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
