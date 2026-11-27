#!/usr/bin/env python3
"""Download pinned Track 2 data and its official documentation without proxies."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests


def download_range(job):
    url, destination, start, end, total = job
    size = end - start + 1
    if destination.exists() and destination.stat().st_size == size:
        return size
    partial = destination.with_name(destination.name + ".part")
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            expected_range = f"bytes {start}-{end}/{total}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                raise ValueError(f"Unexpected range response for offset {start}")
            with partial.open("wb") as stream:
                for block in response.iter_content(64 * 1024):
                    stream.write(block)
    if partial.stat().st_size != size:
        raise ValueError(f"Incomplete range at offset {start}; partial preserved")
    partial.rename(destination)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="79246231d1d7463424634ac3629c2dc56ae64de8")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    output = args.output or Path(
        "/mnt/afs2/202611/embedding_models/dci-bench/raw_data/"
        f"nlpcc2026_task10_science_20261123/{args.revision}"
    )
    output.mkdir(parents=True, exist_ok=True)
    repository = "NLP2CT/NLPCC-2026-Task10-Science"
    session = requests.Session()
    session.trust_env = False
    response = session.get(
        f"https://api.github.com/repos/{repository}/git/trees/{args.revision}",
        params={"recursive": 1}, timeout=(10, 60),
    )
    response.raise_for_status()
    tree = response.json()
    if tree.get("truncated"):
        raise ValueError("The source tree is truncated")
    tree_path = output / "source_tree.json"
    if not tree_path.exists():
        tree_path.write_text(json.dumps(tree, ensure_ascii=False, indent=2) + "\n")
    entries = {entry["path"]: entry for entry in tree["tree"] if entry["type"] == "blob"}
    paths = [
        "README.md", "README_zh.md", "GUIDELINES.md", "GUIDELINES_ZH.md",
        "data/traindev-track-2.jsonl", "data/testp1-track-2.jsonl", "data/testp2-track-2.jsonl",
        "data/testp1-manifest.json", "data/testp2-manifest.json", ".gitattributes",
    ]
    paths.extend(sorted(path for path in entries if path.startswith(("baseline_prompting/", "offline_eval/"))))
    files = []
    for relative in paths:
        entry = entries[relative]
        raw_url = f"https://raw.githubusercontent.com/{repository}/{args.revision}/{relative}"
        response = session.get(raw_url, timeout=(10, 60))
        response.raise_for_status()
        git_content = response.content
        git_sha = hashlib.sha1(f"blob {len(git_content)}\0".encode() + git_content).hexdigest()
        if len(git_content) != entry["size"] or git_sha != entry["sha"]:
            raise ValueError(f"Git blob mismatch: {relative}")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        lfs = git_content.startswith(b"version https://git-lfs.github.com/spec/v1\n")
        if lfs:
            pointer = git_content.decode()
            expected_sha = re.search(r"^oid sha256:([0-9a-f]{64})$", pointer, re.M).group(1)
            expected_size = int(re.search(r"^size (\d+)$", pointer, re.M).group(1))
            pointer_path = output / "lfs_pointers" / relative
            pointer_path.parent.mkdir(parents=True, exist_ok=True)
            if not pointer_path.exists():
                pointer_path.write_bytes(git_content)
            download_url = f"https://media.githubusercontent.com/media/{repository}/{args.revision}/{relative}"
            if not destination.exists():
                print(f"Downloading {relative}: {expected_size:,} bytes", flush=True)
                parts = output / ".download_parts" / relative
                parts.mkdir(parents=True, exist_ok=True)
                chunk_size = 1024 * 1024
                jobs = [
                    (download_url, parts / f"{start // chunk_size:06d}", start,
                     min(start + chunk_size, expected_size) - 1, expected_size)
                    for start in range(0, expected_size, chunk_size)
                ]
                completed = 0
                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = [executor.submit(download_range, job) for job in jobs]
                    for count, future in enumerate(as_completed(futures), 1):
                        completed += future.result()
                        if count % 32 == 0 or completed == expected_size:
                            print(f"Downloaded {relative}: {completed:,}/{expected_size:,} bytes", flush=True)
                assembled = destination.with_name(destination.name + ".assembled.part")
                with assembled.open("wb") as stream:
                    for _, part, *_ in jobs:
                        stream.write(part.read_bytes())
                checked = assembled
            else:
                checked = destination
        else:
            expected_sha = hashlib.sha256(git_content).hexdigest()
            expected_size = len(git_content)
            download_url = raw_url
            if not destination.exists():
                destination.write_bytes(git_content)
            checked = destination
        digest = hashlib.sha256()
        with checked.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if checked.stat().st_size != expected_size or digest.hexdigest() != expected_sha:
            raise ValueError(f"Content size/SHA-256 mismatch: {relative}; file preserved")
        if checked != destination:
            checked.rename(destination)
        files.append({
            "path": relative, "bytes": expected_size, "sha256": expected_sha,
            "git_blob_sha1": git_sha, "git_lfs": lfs, "hash_verified": True,
            "download_url": download_url,
        })
        print(f"Verified {relative}", flush=True)
    receipt = {
        "schema_version": "nlpcc-science-track2-source-v1",
        "repository": repository, "revision": args.revision,
        "scope": "Track 2 train-dev/test inputs and official docs/evaluation source; Track 1 data and image archives excluded",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "proxy_used": False, "transport": "requests trust_env=False; validated direct HTTPS ranges",
        "files": files,
    }
    receipt_path = output / "download_receipt.json"
    if not receipt_path.exists():
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()
