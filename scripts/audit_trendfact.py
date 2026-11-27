#!/usr/bin/env python3
"""Inventory TrendFact science claims and verify their evidence-library mappings.

The source flags in this report are screening leads, not publication judgments.
No benchmark data, qrels, or candidate pools are produced.
"""

import argparse
import collections
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq


PUBLICATION_HOST = re.compile(
    r"(^|\.)(cnki\.net|wanfangdata\.com\.cn|cqvip\.com|doi\.org|arxiv\.org|"
    r"nature\.com|science\.org|springer\.com|springeropen\.com|sciencedirect\.com|"
    r"wiley\.com|cell\.com|mdpi\.com|sciengine\.com|scichina\.com|sciopen\.com|"
    r"chinaxiv\.org|pnas\.org|yiigle\.com|ncbi\.nlm\.nih\.gov|"
    r"biorxiv\.org|medrxiv\.org|researchgate\.net|frontiersin\.org|"
    r"iop\.org|acs\.org|rsc\.org|jamanetwork\.com|nejm\.org|thelancet\.com)$"
)
INSTITUTION_HOST = re.compile(r"(^|\.)(edu\.cn|edu\.tw|ac\.cn|cas\.cn)$")
PUBLICATION_PATH = re.compile(
    r"/doi/|/article/doi/|/EN/10\.|/CN/10\.|/article/id/|/thesis/|/journal/|"
    r"\.pdf(?:$|\?)|/handle/|/bitstream/|/cmaid/|/yufabiao/", re.I
)
STRUCTURED_PAPER = re.compile(
    r"(?:摘要|摘\s*要|Abstract).{0,2500}(?:关键词|關鍵詞|关键字|Keywords)|"
    r"(?:目的|目\s*的).{0,1000}(?:方法|方\s*法).{0,2000}(?:结果|結果)", re.S
)
REPORT_TERMS = re.compile(
    r"研究报告|研究報告|技术报告|技術報告|调查报告|調查報告|白皮书|白皮書|"
    r"全球.{0,12}报告|全球.{0,12}報告|统计公报|統計公報"
)


def url_host(url):
    if not url:
        return "<missing>"
    return urlsplit(url if "://" in url else "//" + url).hostname or "<unparsed>"


def evidence_items(claim):
    raw = claim["evidence"]
    if "text" in raw:
        return [("single", raw)]
    return list(raw.items())


def source_flags(url, text):
    host = url_host(url)
    flags = []
    if PUBLICATION_HOST.search(host):
        flags.append("publication_platform")
    if INSTITUTION_HOST.search(host):
        flags.append("academic_institution")
    if PUBLICATION_PATH.search(url):
        flags.append("publication_or_pdf_path")
    if STRUCTURED_PAPER.search(text):
        flags.append("structured_research_text")
    if REPORT_TERMS.search(text[:500]):
        flags.append("report_terms_in_opening")
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    claims = json.loads((args.raw_dir / "TrendFact.json").read_text())
    if not isinstance(claims, list):
        raise ValueError("Expected a list of claims")
    for index, claim in enumerate(claims):
        if claim["label"] not in (0, 1, 2):
            raise ValueError(f"Unknown verification label at row {index}")
        for slot, evidence in evidence_items(claim):
            if not isinstance(evidence["text"], str):
                raise ValueError(f"Non-string evidence at row {index}, slot {slot}")
            if evidence.get("target_idx") is not None and not isinstance(evidence["target_idx"], int):
                raise ValueError(f"Non-integer target_idx at row {index}, slot {slot}")
            if evidence.get("url") is not None and not isinstance(evidence["url"], str):
                raise ValueError(f"Non-string URL at row {index}, slot {slot}")
    science = [(index, claim) for index, claim in enumerate(claims) if claim["domain"] == "科学"]
    sample = sorted(random.Random(42).sample(science, min(120, len(science))))
    science_indices = {index for index, _ in science}
    gold = []
    all_gold = []
    targets = collections.defaultdict(list)
    for index, claim in enumerate(claims):
        for slot, evidence in evidence_items(claim):
            row = {
                "claim_index": index,
                "evidence_slot": slot,
                "domain": claim["domain"],
                "label": claim["label"],
                "claim": claim["claim"],
                "url": evidence.get("url") or "",
                "host": url_host(evidence.get("url") or ""),
                "target_idx": evidence.get("target_idx"),
                "text_sha256": hashlib.sha256(evidence["text"].encode()).hexdigest(),
                "text_chars": len(evidence["text"]),
                "text": evidence["text"],
                "source_flags": source_flags(evidence.get("url") or "", evidence["text"]),
            }
            all_gold.append(row)
            if index in science_indices:
                gold.append(row)
            if row["target_idx"] is not None:
                targets[row["target_idx"]].append(row)
    for filename, rows in (
        ("science_claims.jsonl", [{"claim_index": index, **claim} for index, claim in science]),
        ("science_gold_evidence.jsonl", gold),
        ("science_sample_seed42_n120.jsonl", [{"claim_index": index, **claim} for index, claim in sample]),
        ("science_research_screening_leads.jsonl", [row for row in gold if row["source_flags"]]),
    ):
        with (args.output / filename).open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    host_counts = collections.Counter(row["host"] for row in gold)
    with (args.output / "science_evidence_hosts.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["host", "evidence_references", "unique_urls", "claims"])
        for host, count in host_counts.most_common():
            rows = [row for row in gold if row["host"] == host]
            writer.writerow([host, count, len({row["url"] for row in rows}), len({row["claim_index"] for row in rows})])
    parquet = pq.ParquetFile(args.raw_dir / "evidence.parquet")
    print(f"Corpus schema: {parquet.schema_arrow}", flush=True)
    corpus_stats = collections.Counter()
    corpus_hosts = collections.Counter()
    corpus_flag_counts = collections.Counter()
    unique_texts = set()
    unique_urls = set()
    mapped = collections.Counter()
    science_mapped = collections.Counter()
    mapping_failures = []
    corpus_lead_count = 0
    corpus_index = 0
    corpus_lead_stream = (args.output / "corpus_publication_platform_leads.jsonl").open("x")
    for batch in parquet.iter_batches(batch_size=512):
        for record in batch.to_pylist():
            text = record.get("text") or ""
            url = record.get("url") or ""
            host = url_host(url)
            corpus_hosts[host] += 1
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            unique_texts.add(text_hash)
            unique_urls.add(url)
            corpus_stats["rows"] += 1
            corpus_stats["empty_text"] += not bool(text.strip())
            corpus_stats["missing_url"] += not bool(url)
            corpus_stats["schemeless_url"] += bool(url) and "://" not in url
            flags = source_flags(url, text)
            corpus_flag_counts.update(flags)
            if "publication_platform" in flags:
                corpus_lead_stream.write(json.dumps({"row_index": corpus_index, "url": url, "host": host, "text_chars": len(text), "source_flags": flags, "text": text}, ensure_ascii=False) + "\n")
                corpus_lead_count += 1
            for reference in targets.get(corpus_index, []):
                same_text = reference["text"] == text
                same_url = reference["url"] == url
                mapped["references_resolved_by_zero_based_row"] += 1
                mapped["text_exact_match"] += same_text
                mapped["url_exact_match"] += same_url
                mapped["text_and_url_exact_match"] += same_text and same_url
                if reference["claim_index"] in science_indices:
                    science_mapped["references_resolved_by_zero_based_row"] += 1
                    science_mapped["text_exact_match"] += same_text
                    science_mapped["url_exact_match"] += same_url
                    science_mapped["text_and_url_exact_match"] += same_text and same_url
                if not same_text or not same_url:
                    mapping_failures.append({"claim_index": reference["claim_index"], "slot": reference["evidence_slot"], "target_idx": corpus_index, "gold_url": reference["url"], "corpus_url": url, "text_equal": same_text, "url_equal": same_url, "corpus_text_sha256": text_hash})
            corpus_index += 1
        if corpus_index % 51200 == 0:
            print(f"Scanned {corpus_index:,} evidence rows", flush=True)
    corpus_lead_stream.close()
    with (args.output / "corpus_hosts.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["host", "rows"])
        writer.writerows(corpus_hosts.most_common())
    missing_target_science = [row for row in gold if row["target_idx"] is None]
    missing_target_exact_matches = sum(row["text_sha256"] in unique_texts for row in missing_target_science)
    science_missing_text_matches = sum(row["text_sha256"] not in unique_texts for row in gold)
    summary = {
        "schema_version": "trendfact-audit-v1",
        "raw_dir": str(args.raw_dir),
        "raw_revision": args.raw_dir.name,
        "index_convention": "zero_based_TrendFact.json_list_index; zero_based_parquet_row_index",
        "domain_mapping": {"science": "科学", "public_health": "公卫"},
        "claims": len(claims),
        "domain_counts": dict(collections.Counter(claim["domain"] for claim in claims)),
        "label_counts": dict(collections.Counter(claim["label"] for claim in claims)),
        "claim_evidence_references": len(all_gold),
        "science": {
            "claims": len(science),
            "labels": dict(collections.Counter(claim["label"] for _, claim in science)),
            "unique_claim_texts": len({claim["claim"] for _, claim in science}),
            "evidence_cardinality": dict(collections.Counter(len(evidence_items(claim)) for _, claim in science)),
            "evidence_references": len(gold),
            "unique_nonempty_urls": len({row["url"] for row in gold if row["url"]}),
            "unique_evidence_text_hashes": len({row["text_sha256"] for row in gold}),
            "unique_target_indices": len({row["target_idx"] for row in gold if row["target_idx"] is not None}),
            "references_without_url": sum(not row["url"] for row in gold),
            "references_with_schemeless_url": sum(bool(row["url"]) and "://" not in row["url"] for row in gold),
            "references_without_target_idx": len(missing_target_science),
            "without_target_idx_text_found_elsewhere_in_corpus": missing_target_exact_matches,
            "gold_text_not_anywhere_in_corpus": science_missing_text_matches,
            "host_count": len(host_counts) - int("<missing>" in host_counts),
            "top_hosts": host_counts.most_common(30),
            "source_flag_counts": dict(collections.Counter(flag for row in gold for flag in row["source_flags"])),
            "mapping": dict(science_mapped),
        },
        "corpus": {
            **dict(corpus_stats),
            "parquet_metadata_rows": parquet.metadata.num_rows,
            "unique_text_sha256": len(unique_texts),
            "unique_nonempty_urls": len(unique_urls) - int("" in unique_urls),
            "source_flag_counts": dict(corpus_flag_counts),
            "publication_platform_leads": corpus_lead_count,
            "top_hosts": corpus_hosts.most_common(30),
        },
        "all_evidence_mapping": dict(mapped),
        "mapping_failures": mapping_failures,
        "sampling": {"seed": 42, "size": len(sample), "algorithm": "random.Random(42).sample(science_with_original_indices,120), then sort by original index"},
        "limits": [
            "Source flags identify review leads; they do not establish research publication type or native Chinese origin.",
            "SUPPORT/REFUTE/NEI are verification labels, not retrieval relevance judgments.",
            "No URL accessibility conclusion is inferred from presence in the offline library.",
            "No expert relevance judgments, benchmark release, or model evaluation is produced.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"claims": len(claims), "science": summary["science"], "corpus": summary["corpus"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
