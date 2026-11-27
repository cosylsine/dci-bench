#!/usr/bin/env python3
"""Probe a recorded sample of TrendFact gold URLs using direct connections."""

import argparse
import collections
import concurrent.futures
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import random
import re
from urllib.parse import urldefrag

import requests


class PageText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.title_parts = []
        self.metadata = {}
        self.links = []
        self.hidden = 0
        self.in_title = False

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag in ("script", "style", "noscript"):
            self.hidden += 1
        if tag == "title":
            self.in_title = True
        if tag == "meta":
            name = attributes.get("name") or attributes.get("property")
            if name:
                self.metadata[name] = attributes.get("content", "")
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self.hidden = max(0, self.hidden - 1)
        if tag == "title":
            self.in_title = False

    def handle_data(self, value):
        if self.in_title:
            self.title_parts.append(value)
        if not self.hidden:
            self.parts.append(value)


def probe(item, snapshots):
    url, references, strata = item
    probe_url = urldefrag(url if "://" in url else "https://" + url)[0]
    key = hashlib.sha256(url.encode()).hexdigest()
    result = {
        "url": url,
        "probe_url": probe_url,
        "selection_strata": sorted(strata),
        "claim_indices": sorted({row["claim_index"] for row in references}),
        "proxy_used": False,
    }
    session = requests.Session()
    session.trust_env = False
    session.headers["User-Agent"] = "Mozilla/5.0 (compatible; DCI-Bench source-accessibility-audit/1.0)"
    try:
        with session.get(probe_url, timeout=(5, 12), stream=True) as response:
            result.update({"status_code": response.status_code, "final_url": response.url, "content_type": response.headers.get("Content-Type", "")})
            body = bytearray()
            for block in response.iter_content(chunk_size=64 * 1024):
                body.extend(block)
                if len(body) >= 2 * 1024 * 1024:
                    break
            result["body_bytes"] = len(body)
            result["body_truncated_at_2mib"] = len(body) >= 2 * 1024 * 1024
            result["body_sha256"] = hashlib.sha256(body).hexdigest()
            (snapshots / f"{key}.body").write_bytes(body)
            charset = re.search(r"charset\s*=\s*[\"']?([A-Za-z0-9_-]+)", result["content_type"], re.I)
            if not charset:
                charset = re.search(r"charset\s*=\s*[\"']?([A-Za-z0-9_-]+)", bytes(body[:8192]).decode("ascii", errors="ignore"), re.I)
            encoding = charset.group(1) if charset else "utf-8"
            if encoding.lower() in ("gb2312", "gbk"):
                encoding = "gb18030"
            page = bytes(body).decode(encoding, errors="replace")
            parser = PageText()
            parser.feed(page)
            text = "\n".join(parser.parts)
            normalized = re.sub(r"[\W_]", "", html.unescape(text))
            anchors = set()
            for reference in references:
                source = re.sub(r"[\W_]", "", html.unescape(reference["text"]))
                if len(source) >= 40:
                    for fraction in (0.05, 0.4, 0.7):
                        start = int((len(source) - 40) * fraction)
                        anchors.add(source[start:start + 40])
            result["title"] = " ".join(parser.title_parts).strip()
            result["visible_text_chars"] = len(text)
            result["gold_anchor_count"] = len(anchors)
            result["gold_anchor_matches"] = sum(anchor in normalized for anchor in anchors)
            response_text = re.sub(r"[\W_]", "", html.unescape(page))
            result["response_gold_anchor_matches"] = sum(anchor in response_text for anchor in anchors)
            result["citation_metadata"] = {name: value for name, value in parser.metadata.items() if name.startswith("citation_") or name in ("DC.Title", "DC.Identifier", "dc.identifier", "og:title")}
            result["doi_links"] = sorted({link for link in parser.links if "doi.org/" in link})
            block_markers = ("访问验证", "安全验证", "访问被拒绝", "Access Denied", "Just a moment", "您访问的页面不存在")
            result["possible_block_or_error_markers"] = [marker for marker in block_markers if marker in text[:12000]]
            if response.status_code != 200:
                result["access_status"] = f"http_{response.status_code}"
            elif result["gold_anchor_matches"]:
                result["access_status"] = "http_200_gold_text_overlap"
            elif result["response_gold_anchor_matches"]:
                result["access_status"] = "http_200_embedded_gold_text_overlap"
            else:
                result["access_status"] = "http_200_without_confirmed_gold_text"
            result["snapshot_key"] = key
            (snapshots / f"{key}.txt").write_text(text)
    except (requests.RequestException, UnicodeError, LookupError, ValueError) as error:
        result["access_status"] = "request_or_decode_error"
        result["error_type"] = type(error).__name__
        result["error"] = str(error)[:350]
    finally:
        session.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    snapshots = args.output / "snapshots"
    snapshots.mkdir()
    evidence = [json.loads(line) for line in (args.audit_dir / "science_gold_evidence.jsonl").read_text().splitlines()]
    by_url = collections.defaultdict(list)
    for row in evidence:
        if row["url"]:
            by_url[row["url"]].append(row)
    selected = collections.defaultdict(set)
    for url in sorted(by_url):
        if any(row["source_flags"] for row in by_url[url]):
            selected[url].add("all_research_screening_leads")
    random_urls = random.Random(42).sample(sorted(by_url), min(args.sample_size, len(by_url)))
    for url in random_urls:
        selected[url].add("simple_random_unique_url_sample_seed42")
    top_hosts = [host for host, _ in collections.Counter(row["host"] for row in evidence if row["url"]).most_common(20)]
    for host in top_hosts:
        url = min(row["url"] for row in evidence if row["host"] == host)
        selected[url].add("one_per_top20_host")
    selection = [{"url": url, "strata": sorted(strata)} for url, strata in sorted(selected.items())]
    (args.output / "selection.json").write_text(json.dumps({"seed": 42, "random_sample_size": len(random_urls), "total_selected_urls": len(selection), "selection": selection}, ensure_ascii=False, indent=2) + "\n")
    results = []
    with (args.output / "url_probes.jsonl").open("x") as stream:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(probe, (url, by_url[url], strata), snapshots) for url, strata in sorted(selected.items())]
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                if len(results) % 25 == 0:
                    print(f"Probed {len(results)}/{len(selection)} URLs", flush=True)
    counts = collections.Counter(result["access_status"] for result in results)
    random_counts = collections.Counter(result["access_status"] for result in results if "simple_random_unique_url_sample_seed42" in result["selection_strata"])
    summary = {
        "proxy_used": False,
        "unique_science_gold_urls": len(by_url),
        "probed_urls": len(results),
        "counts": dict(counts),
        "simple_random_sample_size": len(random_urls),
        "simple_random_sample_counts": dict(random_counts),
        "limits": ["HTTP 200 alone does not establish original-text access.", "No failure is equated with permanent unavailability.", "The selected URL set combines research leads, a random sample, and top-host representatives; overall counts are not a dataset-wide availability rate.", "Requests use a direct local connection; other locations or authenticated access can differ."],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
