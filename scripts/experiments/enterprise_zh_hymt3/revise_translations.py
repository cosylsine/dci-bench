#!/usr/bin/env python3
"""Apply reviewed text corrections into a separate, hash-sealed translation export."""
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
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/"
    "enterprise_zh_hymt3_20261202"
)
DEFAULT_AUDIT = REPO_ROOT / "results/analysis/enterprise-zh-translation-quality-20261203"
REVISION_ID = "enterprise-zh-hymt3-editorial-v1-20261203"
NUMBER_RE = re.compile(r"\d+(?:[.,:/-]\d+)*")
URL_RE = re.compile(r'https?://[^\s<>"\u3400-\u9fff]+|www\.[^\s<>"\u3400-\u9fff]+')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--patches", type=Path, default=SCRIPT_DIR / "revision_patches_v1.json")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    source = args.root / "translated"
    destination = args.destination or args.root / "translated_revised_v1_20261203"
    if destination.exists():
        raise SystemExit(f"Refusing to overwrite existing revision: {destination}")

    # Reuse the completed run's input validation without altering its script or identity.
    spec = importlib.util.spec_from_file_location("hymt3_translation", SCRIPT_DIR / "translate.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    prepared = runner.validate_prepared(args.root)
    audit_hashes = json.loads((args.audit / "input_hashes.json").read_text())
    original = {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in sorted(source.rglob("*")) if path.is_file()
    }
    for name, data in original.items():
        if digest(data) != audit_hashes[f"translated/{name}"]:
            raise SystemExit(f"Source export changed since review: {name}")

    patch_bytes = args.patches.read_bytes()
    patches = json.loads(patch_bytes)
    major = json.loads((args.audit / "confirmed_issues.json").read_text())["issues"]
    minor = json.loads((args.audit / "minor_findings.json").read_text())
    expected_ids = {item["id"] for item in major + minor}
    if len(patches) != len(expected_ids) or {p["id"] for p in patches} != expected_ids:
        raise SystemExit("Patch IDs must match the reviewed major and minor findings exactly")

    items = {item["id"]: item for item in prepared["items"]}
    jobs = prepared["jobs_by_id"]
    query_lines = original["queries.jsonl"].decode("utf-8").splitlines(keepends=True)
    original_queries = [json.loads(line) for line in query_lines]
    queries = deepcopy(original_queries)
    query_positions = {row["_id"]: index for index, row in enumerate(queries)}
    revised = dict(original)
    applied = []
    for patch in patches:
        item = items[patch["id"]]
        if patch["kind"] != item["kind"]:
            raise SystemExit(f"Patch kind mismatch: {item['id']}")
        english = "".join(jobs[job_id]["source_text"] for job_id in item["job_ids"])
        for quote in patch["source_evidence"]:
            if quote not in english:
                raise SystemExit(f"English evidence not found: {item['id']}: {quote!r}")
        if item["kind"] == "query":
            index = query_positions[item["id"]]
            before = queries[index]["text"]
            relative = "queries.jsonl"
        else:
            relative = runner.translated_path(item["filename"]).as_posix()
            before = revised[relative].decode("utf-8")
        after = before
        for operation in patch["replacements"]:
            old, new, count = operation["old"], operation["new"], operation["expected_count"]
            if not old or old == new or not isinstance(count, int) or count <= 0:
                raise SystemExit(f"Invalid replacement for {item['id']}")
            actual = after.count(old)
            if actual != count:
                raise SystemExit(f"Occurrence mismatch for {item['id']}: {old!r}: {actual} != {count}")
            after = after.replace(old, new)
        if item["kind"] == "query":
            queries[index]["text"] = after
            query_lines[index] = json.dumps(queries[index], ensure_ascii=False) + "\n"
        else:
            revised[relative] = after.encode("utf-8")
        applied.append({
            **patch, "file": relative, "applied": True,
            "source_sha256": item["source_sha256"], "source_job_ids": item["job_ids"],
            "before_text_sha256": digest(before.encode("utf-8")),
            "after_text_sha256": digest(after.encode("utf-8")),
        })
    revised["queries.jsonl"] = "".join(query_lines).encode("utf-8")

    # Recompute the same Unicode-aware screening used by the quality audit.
    # These alerts include harmless numeral/date/format changes and are not error counts.
    qa = {
        "schema_version": "enterprise-hymt3-translation-qa-v2",
        "revision_id": REVISION_ID, "ready_for_formal": False,
        "note": "Unicode-aware heuristic screening, not semantic acceptance. Remaining alerts require review.",
        "screening_method": "20261203 audit: NFKC digit tokens and separate URL tokens, no Unicode word boundaries",
        "missing_chinese": [], "length_anomalies": [], "original_same": [],
        "numeric_url_differences": [],
    }
    query_texts = {row["_id"]: row["text"] for row in queries}
    for item in prepared["items"]:
        english = "".join(jobs[job_id]["source_text"] for job_id in item["job_ids"])
        chinese = query_texts[item["id"]] if item["kind"] == "query" else revised[
            runner.translated_path(item["filename"]).as_posix()
        ].decode("utf-8")
        record = {
            "kind": item["kind"], "id": item["id"], "source_sha256": item["source_sha256"],
            "source_chars": len(english), "translated_chars": len(chinese),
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
                **record, "numbers_missing": dict(source_numbers - target_numbers),
                "numbers_added": dict(target_numbers - source_numbers),
                "urls_missing": dict(source_urls - target_urls), "urls_added": dict(target_urls - source_urls),
            })
    revised["qa_report.json"] = json_bytes(qa)
    metadata = json.loads(original["metadata.json"])
    metadata["translation_revision"] = {
        "id": REVISION_ID, "date": "2026-12-03", "base_export": str(source),
        "method": "llm_assisted_editorial_correction", "manifest": "revision_manifest.json",
        "patches_sha256": digest(patch_bytes), "resolved_major_items": len(major),
        "resolved_minor_or_editorial_items": len(minor),
        "scope": "previously confirmed findings only; broader semantic acceptance remains pending",
    }
    assert metadata["ready_for_formal"] is False and metadata["provenance"] == "translated"
    revised["metadata.json"] = json_bytes(metadata)

    changed_files = sorted(name for name in original if original[name] != revised[name])
    changed_documents = [name for name in changed_files if name.startswith("corpus/")]
    changed_queries = [old["_id"] for old, new in zip(original_queries, queries) if old != new]
    expected_documents = sorted(p["file"] for p in applied if p["kind"] == "document")
    assert changed_documents == expected_documents
    assert changed_queries == [p["id"] for p in applied if p["kind"] == "query"]
    assert len(original_queries) == len(queries) == 60
    assert len([name for name in revised if name.startswith("corpus/")]) == 6083
    for old, new in zip(original_queries, queries):
        assert {k: v for k, v in old.items() if k != "text"} == {k: v for k, v in new.items() if k != "text"}
    assert {k: v for k, v in metadata.items() if k != "translation_revision"} == json.loads(original["metadata.json"])
    validation = {
        "status": "pass", "documents": 6083, "queries": 60,
        "changed_documents": changed_documents, "changed_queries": changed_queries,
        "unchanged_documents": 6083 - len(changed_documents), "unchanged_queries": 60 - len(changed_queries),
        "query_nontext_fields": "unchanged", "source_metadata_fields": "unchanged",
        "replacement_occurrences": "all_exact", "qa_regenerated": True,
        "screening_alert_items": len(qa["numeric_url_differences"]),
        "ready_for_formal": False, "gpu_calls": 0,
    }
    revision_manifest = {
        "schema_version": "enterprise-hymt3-editorial-revision-v1", "revision_id": REVISION_ID,
        "date": "2026-12-03", "method": "llm_assisted_editorial_correction",
        "source_export": str(source), "destination": str(destination), "quality_audit": str(args.audit),
        "builder_sha256": digest(Path(__file__).read_bytes()), "patches_sha256": digest(patch_bytes),
        "source_file_sha256": {name: digest(data) for name, data in original.items()},
        "revised_content_sha256": {name: digest(data) for name, data in revised.items()},
        "changes": applied, "validation": validation,
    }
    revised["revision_manifest.json"] = json_bytes(revision_manifest)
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
    for name, data in original.items():
        assert (source / name).read_bytes() == data, f"Original changed during revision: {name}"
    staging.rename(destination)
    print(json.dumps({"destination": str(destination), **validation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
