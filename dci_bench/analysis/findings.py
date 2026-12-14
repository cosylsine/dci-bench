"""Validate sealed findings and make their evidence portable without editing the originals."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from dci_bench.analysis.common import file_hash, read_json, read_sealed_json, write_sealed_json
from dci_bench.analysis.workflow import CATALOG, load_snapshot

SCOPE_LEVELS = {"cohort_final", "round_intermediate", "case_study"}
REQUIRED = {
    "finding_id", "analysis_id", "snapshot_id", "statement", "claim_type", "scope",
    "metrics", "evidence", "limitations", "counterexamples", "reproduction",
}


def _evidence_path(directory: Path, entry: dict, *, legacy: bool) -> Path:
    path = Path(entry["path"])
    if path.is_absolute():
        if not legacy:
            raise ValueError("New findings require relative evidence paths")
    elif entry.get("root", "analysis-dir") == "analysis-dir":
        path = directory / path
    elif entry["root"] == "report":
        path = directory / "reports/latest" / path
    else:
        raise ValueError("Evidence root must be analysis-dir or report")
    path = path.resolve()
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"Evidence is missing or outside the analysis directory: {path}")
    return path


def _verify_evidence(directory: Path, findings: list[dict], *, legacy: bool) -> None:
    # Group pointers by artifact so a large result is parsed at most once.
    grouped = defaultdict(list)
    for finding in findings:
        for entry in finding["evidence"]:
            path = _evidence_path(directory, entry, legacy=legacy)
            entry.update(root="analysis-dir", path=path.relative_to(directory.resolve()).as_posix())
            grouped[path].append(entry)
    for path, entries in grouped.items():
        digest = file_hash(path)
        if any(row.get("sha256") != digest for row in entries):
            raise ValueError(f"Finding evidence changed: {path}")
        payload = None
        length = None
        for entry in entries:
            pointer = entry.get("pointer", "")
            if path.suffix == ".json" and pointer.startswith("/"):
                if payload is None:
                    payload = read_json(path)
                selected = payload
                for token in pointer[1:].split("/"):
                    part = token.replace("~1", "/").replace("~0", "~")
                    if isinstance(selected, list) and part.isdigit() and int(part) < len(selected):
                        selected = selected[int(part)]
                    elif isinstance(selected, dict) and part in selected:
                        selected = selected[part]
                    else:
                        raise ValueError(f"Unresolvable finding evidence pointer: {path} {pointer}")
            elif re.fullmatch(r"line:[1-9]\d*", pointer):
                if length is None:
                    with path.open(encoding="utf-8") as stream:
                        length = sum(1 for _ in stream)
                if int(pointer[5:]) > length:
                    raise ValueError(f"Unresolvable finding evidence line: {pointer}")
            else:
                raise ValueError("Evidence needs a JSON Pointer (/tables/...) or line:N")


def import_finding(directory: Path, source: Path) -> dict:
    manifest, _ = load_snapshot(directory)
    finding = read_json(source)
    if not isinstance(finding, dict) or not REQUIRED.issubset(finding):
        raise ValueError(f"Finding requires {sorted(REQUIRED)}")
    if finding["snapshot_id"] != manifest["snapshot_id"] or finding["analysis_id"] not in CATALOG:
        raise ValueError("Finding has an unknown question or different snapshot")
    if finding["claim_type"] not in ("observation", "association", "hypothesis"):
        raise ValueError("Invalid claim_type")
    if "scope_level" in finding and finding["scope_level"] not in SCOPE_LEVELS:
        raise ValueError("Invalid scope_level")
    if not finding["evidence"] or not finding["statement"] or not finding["reproduction"]:
        raise ValueError("A finding requires evidence, a statement and reproduction instructions")
    identifier = finding["finding_id"]
    if not isinstance(identifier, str) or not re.fullmatch("[a-z0-9_-]+", identifier):
        raise ValueError("Invalid finding_id")
    replacement = finding.get("superseded_by")
    if replacement and (not re.fullmatch("[a-z0-9_-]+", replacement) or replacement == identifier):
        raise ValueError("Invalid superseded_by")
    _verify_evidence(directory, [finding], legacy=False)
    target = directory / "findings" / f"{identifier}.json"
    write_sealed_json(target, finding)
    return {"finding_id": identifier, "root": "analysis-dir", "path": target.relative_to(directory).as_posix()}


def load_findings(directory: Path, snapshot_id: str) -> list[dict]:
    """Add display metadata to in-memory copies. A new card may supersede sealed predecessors."""
    cards = {}
    for path in sorted((directory / "findings").glob("*.json")):
        card = read_sealed_json(path)
        if card["snapshot_id"] != snapshot_id or card["finding_id"] != path.stem:
            raise ValueError(f"Finding identity mismatch: {path.name}")
        card["source_sha256"] = file_hash(path)
        if "scope_level" not in card:
            scope = str(card["scope"])
            if re.search(r"一道题|同道题|expertwritten/|4230656#|本地保存题|小影题", scope):
                card["scope_level"] = "case_study"
            elif re.search(r"20 [项个]任务|每个模型 1,000 对|16 个模型，每个模型 2,000", scope):
                card["scope_level"] = "cohort_final"
            else:
                card["scope_level"] = "round_intermediate"
        cards[path.stem] = card
    for key, card in cards.items():
        for prior_id in card.get("supersedes", []):
            if prior_id not in cards or prior_id == key:
                raise ValueError(f"Unknown or self-referencing predecessor: {prior_id}")
            prior = cards[prior_id]
            if prior.setdefault("superseded_by", key) != key:
                raise ValueError(f"Conflicting replacements for {prior_id}")
    for key, card in cards.items():
        seen = {key}
        while replacement := card.get("superseded_by"):
            if replacement not in cards or replacement in seen:
                raise ValueError(f"Unknown or circular replacement for {key}")
            seen.add(replacement)
            card = cards[replacement]
    findings = sorted(cards.values(), key=lambda c: (c["analysis_id"], c["finding_id"]))
    _verify_evidence(directory, findings, legacy=True)
    return findings
