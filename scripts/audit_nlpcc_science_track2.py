#!/usr/bin/env python3
"""Audit the pinned NLPCC science Track 2 release without generating benchmark gold."""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import re


LABELS = {"Supported", "Overstate", "Topical Match", "Irrelevant"}
CJK = re.compile(r"[\u4e00-\u9fff]")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    return {
        "count": len(ordered), "min": ordered[0], "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 2),
        **{f"p{percent}": ordered[round((len(ordered) - 1) * percent / 100)] for percent in (25, 50, 90, 95, 99)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    papers = {}
    claims = collections.defaultdict(list)
    pairs = collections.defaultdict(list)
    rows = []
    issues = []
    summaries = {}
    samples = collections.defaultdict(list)
    for split in ("traindev", "testp1", "testp2"):
        source = args.raw_dir / "data" / f"{split}-track-2.jsonl"
        split_rows = []
        fields = collections.Counter()
        evidence_counts = collections.defaultdict(collections.Counter)
        with source.open() as stream:
            for index, line in enumerate(stream):
                raw = json.loads(line)
                fields.update(raw.keys())
                claim = raw["claim_text"]
                full_text = raw["cited_paper_full_text"]
                if not isinstance(claim, str) or not isinstance(full_text, list):
                    raise ValueError(f"Invalid claim/full-text schema at {split}:{index}")
                paragraphs = {}
                paragraph_sequence = []
                duplicate_ids = []
                for paragraph in full_text:
                    if not isinstance(paragraph, dict) or len(paragraph) != 1:
                        raise ValueError(f"Invalid paragraph schema at {split}:{index}")
                    pid, text = next(iter(paragraph.items()))
                    if not isinstance(pid, str) or not isinstance(text, str):
                        raise ValueError(f"Non-text paragraph at {split}:{index}")
                    if pid in paragraphs:
                        duplicate_ids.append(pid)
                    paragraphs[pid] = text
                    paragraph_sequence.append(text)
                canonical_text = "\n\n".join(" ".join(text.split()) for text in paragraph_sequence)
                paper_id = digest(canonical_text)
                exact_paper_hash = digest(json.dumps(full_text, ensure_ascii=False, separators=(",", ":")))
                claim_hash = digest(" ".join(claim.split()))
                label = raw.get("label")
                if label is not None and label not in LABELS:
                    raise ValueError(f"Unknown support label at {split}:{index}: {label}")
                evidence_ids = raw.get("evidence_para_ids")
                evidence_texts = raw.get("evidence_texts")
                if evidence_ids is not None and (not isinstance(evidence_ids, list) or any(not isinstance(pid, str) for pid in evidence_ids)):
                    raise ValueError(f"Invalid evidence IDs at {split}:{index}")
                if evidence_texts is not None and (not isinstance(evidence_texts, dict) or any(not isinstance(text, str) for text in evidence_texts.values())):
                    raise ValueError(f"Invalid evidence text mapping at {split}:{index}")
                missing_ids = [pid for pid in evidence_ids or [] if pid not in paragraphs]
                inconsistent_texts = [pid for pid, text in (evidence_texts or {}).items() if paragraphs.get(pid) != text]
                evidence_key_mismatch = evidence_ids is not None and evidence_texts is not None and set(evidence_ids) != set(evidence_texts)
                if duplicate_ids or missing_ids or inconsistent_texts or evidence_key_mismatch:
                    issues.append({"split": split, "record_index": index, "duplicate_paragraph_ids": duplicate_ids, "unresolved_evidence_ids": missing_ids, "nonmatching_evidence_texts": inconsistent_texts, "evidence_key_mismatch": evidence_key_mismatch})
                row = {
                    "split": split, "record_index": index, "claim_text": claim,
                    "claim_sha256": claim_hash, "paper_id": paper_id,
                    "exact_paper_hash": exact_paper_hash, "label": label,
                    "claim_chars": len(claim), "claim_cjk_chars": len(CJK.findall(claim)),
                    "paper_chars": len(canonical_text), "paper_cjk_chars": len(CJK.findall(canonical_text)),
                    "paragraphs": len(full_text), "empty_paragraphs": sum(not text.strip() for text in paragraph_sequence),
                    "evidence_para_ids": evidence_ids, "evidence_fields_present": evidence_ids is not None,
                    "paragraph_id_mentions_in_claim": sorted(set(re.findall(r"\bP\d+\b", claim))),
                    "gold_paragraph_ids_in_claim": sorted(set(re.findall(r"\bP\d+\b", claim)) & set(evidence_ids or [])),
                    "evidence_texts_exactly_resolve": not missing_ids and not inconsistent_texts and not evidence_key_mismatch,
                    "duplicate_paragraph_ids": duplicate_ids,
                    "author_year_citation_pattern": bool(re.search(r"\([^)]*(?:19|20)\d{2}[a-z]?[^)]*\)", claim)),
                    "numeric_citation_pattern": bool(re.search(r"\[\s*\d+[\d,;\s-]*\]", claim)),
                    "context_dependent_opening_pattern": bool(re.match(r"(?:These|This|Those|Such|It|They|We|Our|Their)\b", claim)),
                }
                rows.append(row)
                split_rows.append(row)
                claims[claim_hash].append(row)
                pairs[(claim_hash, paper_id)].append(row)
                paper = papers.setdefault(paper_id, {
                    "paper_id": paper_id, "first_seen": {"split": split, "record_index": index},
                    "text_chars": len(canonical_text), "cjk_chars": row["paper_cjk_chars"],
                    "paragraphs": len(full_text), "first_paragraphs": paragraph_sequence[:3],
                    "splits": set(), "labels": collections.Counter(), "occurrences": 0,
                    "exact_paper_hashes": set(),
                })
                paper["splits"].add(split)
                paper["labels"][label or "<withheld>"] += 1
                paper["occurrences"] += 1
                paper["exact_paper_hashes"].add(exact_paper_hash)
                if label:
                    evidence_counts[label][len(evidence_ids or [])] += 1
                if split == "traindev":
                    samples[label].append({"record_index": index, **raw})
        split_papers = {row["paper_id"] for row in split_rows}
        supported_rows = [row for row in split_rows if row["label"] == "Supported"]
        summaries[split] = {
            "records": len(split_rows), "field_presence": dict(fields),
            "label_counts": dict(collections.Counter(row["label"] or "<withheld>" for row in split_rows)),
            "unique_claims_whitespace_normalized": len({row["claim_sha256"] for row in split_rows}),
            "unique_paper_exact_hashes": len({row["exact_paper_hash"] for row in split_rows}),
            "unique_paper_text_hashes": len(split_papers),
            "unique_supported_claims": len({row["claim_sha256"] for row in supported_rows}),
            "unique_supported_seed_papers": len({row["paper_id"] for row in supported_rows}),
            "claims_with_cjk": sum(row["claim_cjk_chars"] > 0 for row in split_rows),
            "paper_records_with_cjk": sum(row["paper_cjk_chars"] > 0 for row in split_rows),
            "unique_papers_with_cjk": sum(papers[paper_id]["cjk_chars"] > 0 for paper_id in split_papers),
            "empty_claims": sum(not row["claim_text"].strip() for row in split_rows),
            "empty_papers": sum(row["paper_chars"] == 0 for row in split_rows),
            "claim_chars": distribution([row["claim_chars"] for row in split_rows]),
            "paper_chars": distribution([row["paper_chars"] for row in split_rows]),
            "paragraph_counts": distribution([row["paragraphs"] for row in split_rows]),
            "evidence_count_by_label": {label: dict(counts) for label, counts in evidence_counts.items()},
            "author_year_citations_in_claims": sum(row["author_year_citation_pattern"] for row in split_rows),
            "numeric_citations_in_claims": sum(row["numeric_citation_pattern"] for row in split_rows),
            "context_dependent_opening_pattern": sum(row["context_dependent_opening_pattern"] for row in split_rows),
        }
        print(f"Scanned {split}: {len(split_rows)} records, {len(split_papers)} text hashes", flush=True)
    for filename, records in (("record_audit.jsonl", rows), ("paper_inventory.jsonl", papers.values())):
        with (args.output / filename).open("x") as stream:
            for record in records:
                if filename == "paper_inventory.jsonl":
                    record = {**record, "splits": sorted(record["splits"]), "labels": dict(record["labels"]), "exact_paper_hashes": sorted(record["exact_paper_hashes"])}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    sample = []
    for label in sorted(samples):
        sample.extend(random.Random(42).sample(samples[label], min(10, len(samples[label]))))
    sample.sort(key=lambda record: record["record_index"])
    with (args.output / "content_sample_seed42_10_per_label.jsonl").open("x") as stream:
        for record in sample:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    train = [row for row in rows if row["split"] == "traindev"]
    train_claims = collections.defaultdict(list)
    for row in train:
        train_claims[row["claim_sha256"]].append(row)
    same_claim_multiple_papers = [group for group in train_claims.values() if len({row["paper_id"] for row in group}) > 1]
    supported_with_negative_pair = [group for group in train_claims.values() if any(row["label"] == "Supported" for row in group) and any(row["label"] != "Supported" for row in group)]
    supported_groups = [group for group in train_claims.values() if any(row["label"] == "Supported" for row in group)]
    known_positive_counts = collections.Counter(
        len({row["paper_id"] for row in group if row["label"] == "Supported"})
        for group in supported_groups
    )
    known_paragraph_counts = collections.Counter(
        len({(row["paper_id"], pid) for row in group if row["label"] == "Supported" for pid in row["evidence_para_ids"]})
        for group in supported_groups
    )
    paired_conflicts = [group for group in pairs.values() if len({row["label"] for row in group if row["label"] is not None}) > 1]
    paper_overlap = {}
    claim_overlap = {}
    for left, right in (("traindev", "testp1"), ("traindev", "testp2"), ("testp1", "testp2")):
        a = {row["paper_id"] for row in rows if row["split"] == left}
        b = {row["paper_id"] for row in rows if row["split"] == right}
        paper_overlap[f"{left}__{right}"] = len(a & b)
        a = {row["claim_sha256"] for row in rows if row["split"] == left}
        b = {row["claim_sha256"] for row in rows if row["split"] == right}
        claim_overlap[f"{left}__{right}"] = len(a & b)
    query_relations = []
    for group in supported_with_negative_pair:
        query_relations.append({"claim_text": group[0]["claim_text"], "claim_sha256": group[0]["claim_sha256"], "pairs": [{"record_index": row["record_index"], "paper_id": row["paper_id"], "label": row["label"]} for row in group]})
    (args.output / "same_claim_cross_paper_labels.json").write_text(json.dumps(query_relations, ensure_ascii=False, indent=2) + "\n")
    summary = {
        "schema_version": "nlpcc-science-track2-audit-v1", "raw_dir": str(args.raw_dir),
        "raw_revision": args.raw_dir.name, "splits": summaries,
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "total_records": len(rows), "unique_paper_text_hashes_all_splits": len(papers),
        "unique_paper_exact_hashes_all_splits": len({row["exact_paper_hash"] for row in rows}),
        "paragraph_slots_in_text_deduplicated_papers": sum(paper["paragraphs"] for paper in papers.values()),
        "language_screen_all_papers": {
            "maximum_cjk_character_fraction": max(paper["cjk_chars"] / paper["text_chars"] for paper in papers.values()),
            "paper_text_hashes_at_least_1_percent_cjk": sum(paper["cjk_chars"] >= paper["text_chars"] * 0.01 for paper in papers.values()),
            "claims_with_cjk_all_splits": sum(row["claim_cjk_chars"] > 0 for row in rows),
        },
        "paper_hashes_shared_across_splits": paper_overlap,
        "claim_hashes_shared_across_splits": claim_overlap,
        "train_label_inventory": {
            label: {
                "unique_claims": len({row["claim_sha256"] for row in train if row["label"] == label}),
                "unique_paper_text_hashes": len({row["paper_id"] for row in train if row["label"] == label}),
                "empty_evidence_records": sum(not row["evidence_para_ids"] for row in train if row["label"] == label),
            }
            for label in sorted(LABELS)
        },
        "train_repeated_claim_paper_rows": len(train) - len({(row["claim_sha256"], row["paper_id"]) for row in train}),
        "train_claim_groups_with_multiple_papers": len(same_claim_multiple_papers),
        "train_supported_claim_groups_with_non_supported_pair": len(supported_with_negative_pair),
        "train_supported_known_positive_paper_count_distribution": dict(sorted(known_positive_counts.items())),
        "train_supported_known_gold_paragraph_count_distribution": dict(sorted(known_paragraph_counts.items())),
        "train_supported_claim_features": {
            "author_year_citation_pattern": sum(group[0]["author_year_citation_pattern"] for group in supported_groups),
            "context_dependent_opening_pattern": sum(group[0]["context_dependent_opening_pattern"] for group in supported_groups),
        },
        "paragraph_id_mentions_in_claims_by_split": {
            split: sum(bool(row["paragraph_id_mentions_in_claim"]) for row in rows if row["split"] == split)
            for split in summaries
        },
        "train_claims_mentioning_gold_paragraph_ids": [
            {"record_index": row["record_index"], "label": row["label"], "gold_paragraph_ids_in_claim": row["gold_paragraph_ids_in_claim"]}
            for row in train if row["gold_paragraph_ids_in_claim"]
        ],
        "train_label_row_ranges": {
            label: {
                "first_index": min(row["record_index"] for row in train if row["label"] == label),
                "last_index": max(row["record_index"] for row in train if row["label"] == label),
            }
            for label in sorted(LABELS)
        },
        "claim_paper_pairs_with_conflicting_labels": len(paired_conflicts),
        "conflicting_pair_records": [[{"split": row["split"], "record_index": row["record_index"], "label": row["label"]} for row in group] for group in paired_conflicts],
        "structural_issue_records": len(issues), "structural_issues": issues,
        "paper_hash_deduplication": "SHA-256 of ordered paragraph text, whitespace normalized within paragraphs; paragraph IDs excluded. This is not bibliographic parent-paper verification.",
        "language_screen": "CJK character counts plus stratified content review; CJK presence alone does not prove Chinese language or native origin.",
        "limits": [
            "An evidence paragraph supports the support-relation judgment, including non-Supported labels; it is not automatically positive evidence for the claim.",
            "Only the provided claim-paper pair is judged; other corpus papers remain unjudged.",
            "No expert judgments, benchmark release, candidate-pool quality claim, or model evaluation is produced.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("structural_issues", "conflicting_pair_records")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
