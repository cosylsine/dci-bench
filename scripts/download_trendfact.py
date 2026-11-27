#!/usr/bin/env python3
"""Download an immutable TrendFact snapshot without environment proxies."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--revision", default="f0838d22138f341189602fb719998787875985fe")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "/mnt/afs2/202611/embedding_models/dci-bench/raw_data/"
            "trendfact_20261121/f0838d22138f341189602fb719998787875985fe"
        ),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.trust_env = False
    api = f"{args.endpoint.rstrip('/')}/api/datasets/zxc123cc/TrendFact"
    response = session.get(f"{api}/revision/{args.revision}", timeout=(15, 60))
    response.raise_for_status()
    metadata = response.json()
    if metadata["sha"] != args.revision:
        raise ValueError("Metadata revision does not match the pinned revision")
    response = session.get(
        f"{api}/tree/{args.revision}",
        params={"recursive": "true", "expand": "false"},
        timeout=(15, 60),
    )
    response.raise_for_status()
    tree = response.json()
    for name, value in (("source_metadata.json", metadata), ("source_tree.json", tree)):
        destination = args.output / name
        if not destination.exists():
            destination.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    manifest = {
        "schema_version": "trendfact-source-v1",
        "repository": "zxc123cc/TrendFact",
        "revision": args.revision,
        "endpoint": args.endpoint,
        "proxy_used": False,
        "transport": "requests trust_env=False; curl --noproxy '*'",
        "files": [],
    }
    for entry in tree:
        if entry["type"] != "file":
            continue
        relative = entry["path"]
        destination = args.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = (
            f"{args.endpoint.rstrip('/')}/datasets/zxc123cc/TrendFact/"
            f"resolve/{args.revision}/{relative}"
        )
        if not destination.exists():
            partial = destination.with_name(destination.name + ".part")
            print(f"Downloading {relative}: {entry['size']:,} bytes", flush=True)
            subprocess.run(
                [
                    "curl", "--noproxy", "*", "--fail", "--location",
                    "--silent", "--show-error", "--retry", "4", "--retry-delay", "2",
                    "--connect-timeout", "15",
                    "--continue-at", "-", "--output", str(partial),
                    "--write-out", "remote=%{remote_ip}:%{remote_port} bytes=%{size_download}\n",
                    url,
                ],
                check=True,
            )
            checked = partial
        else:
            checked = destination
        size = checked.stat().st_size
        if size != entry["size"]:
            raise ValueError(f"Size mismatch for {relative}: {size} != {entry['size']}")
        sha256 = hashlib.sha256()
        git_hash = hashlib.sha1(f"blob {size}\0".encode())
        with checked.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha256.update(block)
                git_hash.update(block)
        expected = entry.get("lfs", {}).get("oid")
        if expected and sha256.hexdigest() != expected:
            raise ValueError(f"LFS SHA-256 mismatch for {relative}; partial preserved")
        if not expected and git_hash.hexdigest() != entry["oid"]:
            raise ValueError(f"Git blob hash mismatch for {relative}; partial preserved")
        if checked != destination:
            checked.rename(destination)
        manifest["files"].append(
            {
                "path": relative,
                "bytes": size,
                "sha256": sha256.hexdigest(),
                "upstream_sha256": expected,
                "upstream_git_blob": entry["oid"],
                "hash_verified": True,
                "download_url": url,
                "canonical_url": url.replace(args.endpoint.rstrip('/'), "https://huggingface.co", 1),
            }
        )
        print(f"Verified {relative}: sha256={sha256.hexdigest()}", flush=True)
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    receipt = args.output / "download_receipt.json"
    if not receipt.exists():
        receipt.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
