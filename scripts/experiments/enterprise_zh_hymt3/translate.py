#!/usr/bin/env python3
"""Run and export the prepared Hy-MT3 enterprise translation jobs.

The prepared directory is intentionally treated as immutable input.  Successful
responses are append-only artifacts, which makes an interrupted run resumable
without mixing requests made with different model or sampling settings.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import sys
import tempfile
import time
from typing import Any, Iterator


DEFAULT_OUTPUT = Path(
    "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/"
    "enterprise_zh_hymt3_20261202"
)
DEFAULT_BASE_URL = "http://127.0.0.1:8020/v1"
DEFAULT_MODEL = "Hy-MT3-30B-A3B"
OFFICIAL_SAMPLING = {
    "temperature": 0.7,
    "top_p": 1.0,
    "top_k": -1,
    "repetition_penalty": 1.0,
    "max_tokens": 4096,
}
CHAT_TEMPLATE_KWARGS = {"reasoning_effort": "no_think"}
CONTEXT_LENGTH = 8192
MAX_HASHED_MODEL_FILE_BYTES = 128 * 1024 * 1024
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt"}
THINK_RE = re.compile(r"<\s*/?\s*(?:think|analysis)\b", re.IGNORECASE)
NUMBER_OR_URL_RE = re.compile(
    r"https?://[^\s<>()]+|www\.[^\s<>()]+|"
    r"(?<![\w])\d+(?:[.,:/-]\d+)*(?![\w])"
)


class TranslationError(RuntimeError):
    """A prepared-input, identity, or export contract failure."""


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TranslationError(f"Missing JSON file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise TranslationError(f"Invalid JSON: {path}: {exc}") from exc


def write_bytes_if_absent(path: Path, data: bytes) -> bool:
    """Atomically create a file, returning False when the exact file exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise TranslationError(f"Refusing to overwrite existing file: {path}")
    temporary = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        try:
            os.link(temporary_path, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise TranslationError(f"Refusing to overwrite existing file: {path}")
            return False
        return True
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json_if_absent(path: Path, value: Any) -> bool:
    return write_bytes_if_absent(
        path, json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )


@contextmanager
def output_lock(output: Path) -> Iterator[None]:
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".translate.lock"
    handle = lock_path.open("a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise TranslationError(f"Another translation process holds {lock_path}") from exc
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def safe_prepared_path(prepared: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise TranslationError(f"Unsafe prepared path: {name!r}")
    candidate = prepared.joinpath(*relative.parts)
    if candidate.parent != prepared:
        raise TranslationError(f"Unexpected nested prepared path: {name!r}")
    return candidate


def verify_prepared_hashes(prepared: Path, manifest: dict[str, Any]) -> None:
    expected_files = manifest.get("prepared_files")
    if not isinstance(expected_files, dict) or not expected_files:
        raise TranslationError("manifest.prepared_files is missing or empty")
    for name, expected in expected_files.items():
        if not isinstance(name, str) or not isinstance(expected, str):
            raise TranslationError("manifest.prepared_files has an invalid entry")
        path = safe_prepared_path(prepared, name)
        if not path.is_file():
            raise TranslationError(f"Prepared file is missing: {path}")
        actual = digest_file(path)
        if actual != expected:
            raise TranslationError(
                f"Prepared hash mismatch for {name}: expected {expected}, got {actual}"
            )


def validate_prepared(output: Path) -> dict[str, Any]:
    prepared = output / "prepared"
    if not prepared.is_dir():
        raise TranslationError(f"Missing prepared directory: {prepared}")
    manifest = load_json(prepared / "manifest.json")
    if not isinstance(manifest, dict):
        raise TranslationError("prepared/manifest.json must be an object")
    verify_prepared_hashes(prepared, manifest)
    required = ["jobs.jsonl", "items.json", "metadata.json", "source_hashes.json"]
    for name in required:
        if not (prepared / name).is_file():
            raise TranslationError(f"Missing prepared file: {prepared / name}")
    if manifest.get("context_length") != CONTEXT_LENGTH:
        raise TranslationError(
            f"Prepared context_length must be {CONTEXT_LENGTH}, got "
            f"{manifest.get('context_length')!r}"
        )
    if manifest.get("sampling") != OFFICIAL_SAMPLING:
        raise TranslationError(
            "Prepared sampling does not match the official Hy-MT3 settings: "
            f"{manifest.get('sampling')!r}"
        )
    prompt_prefix = manifest.get("prompt_prefix")
    if not isinstance(prompt_prefix, str) or not prompt_prefix:
        raise TranslationError("Prepared prompt_prefix is missing or empty")

    jobs: list[dict[str, Any]] = []
    jobs_by_id: dict[str, dict[str, Any]] = {}
    try:
        lines = (prepared / "jobs.jsonl").read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise TranslationError("jobs.jsonl is not UTF-8") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line:
            raise TranslationError(f"Blank jobs.jsonl line {line_number}")
        try:
            job = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TranslationError(f"Invalid jobs.jsonl line {line_number}") from exc
        if not isinstance(job, dict):
            raise TranslationError(f"jobs.jsonl line {line_number} is not an object")
        for key in (
            "job_id",
            "kind",
            "item_id",
            "part",
            "source_text",
            "source_sha256",
            "prompt_tokens",
            "seed",
        ):
            if key not in job:
                raise TranslationError(f"Job line {line_number} lacks {key}")
        job_id = job["job_id"]
        if not isinstance(job_id, str) or not job_id or job_id in jobs_by_id:
            raise TranslationError(f"Duplicate or invalid job_id at line {line_number}")
        source_text = job["source_text"]
        if not isinstance(source_text, str) or not source_text:
            raise TranslationError(f"Empty job source_text at line {line_number}")
        actual_source_hash = digest_bytes(source_text.encode("utf-8"))
        if actual_source_hash != job["source_sha256"]:
            raise TranslationError(f"Job source hash mismatch: {job_id}")
        if not isinstance(job["prompt_tokens"], int) or job["prompt_tokens"] <= 0:
            raise TranslationError(f"Invalid prompt_tokens: {job_id}")
        if job["prompt_tokens"] + manifest["sampling"]["max_tokens"] > CONTEXT_LENGTH:
            raise TranslationError(f"Prepared context overflow: {job_id}")
        if not isinstance(job["seed"], int):
            raise TranslationError(f"Invalid seed: {job_id}")
        if job["kind"] not in {"document", "query"}:
            raise TranslationError(f"Invalid job kind: {job_id}")
        jobs.append(job)
        jobs_by_id[job_id] = job

    items = load_json(prepared / "items.json")
    if not isinstance(items, list):
        raise TranslationError("prepared/items.json must be a list")
    item_keys: set[tuple[str, str]] = set()
    referenced_jobs: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise TranslationError("An item is not an object")
        for key in ("kind", "id", "source_sha256", "source_tokens", "job_ids"):
            if key not in item:
                raise TranslationError(f"Item lacks {key}")
        key = (item["kind"], item["id"])
        if key in item_keys or item["kind"] not in {"document", "query"}:
            raise TranslationError(f"Duplicate or invalid item: {key}")
        item_keys.add(key)
        job_ids = item["job_ids"]
        if not isinstance(job_ids, list) or not job_ids:
            raise TranslationError(f"Item has no jobs: {key}")
        item_jobs: list[dict[str, Any]] = []
        for job_id in job_ids:
            if job_id in referenced_jobs or job_id not in jobs_by_id:
                raise TranslationError(f"Invalid or repeated item job: {job_id}")
            referenced_jobs.add(job_id)
            job = jobs_by_id[job_id]
            if (job["kind"], job["item_id"]) != key:
                raise TranslationError(f"Job/item mismatch: {job_id}")
            item_jobs.append(job)
        parts = [job["part"] for job in item_jobs]
        if parts != list(range(len(parts))):
            raise TranslationError(f"Non-contiguous item parts: {key}")
        source_text = "".join(job["source_text"] for job in item_jobs)
        if digest_bytes(source_text.encode("utf-8")) != item["source_sha256"]:
            raise TranslationError(f"Item source hash mismatch: {key}")
    if referenced_jobs != set(jobs_by_id):
        raise TranslationError("Some jobs are not referenced exactly once by items")

    metadata = load_json(prepared / "metadata.json")
    if not isinstance(metadata, dict):
        raise TranslationError("prepared/metadata.json must be an object")
    for key in ("qrels", "original_qrels", "candidate_pools", "splits", "query_groups"):
        if key not in metadata:
            raise TranslationError(f"Prepared metadata lacks {key}")
    model_path = manifest.get("model_path")
    model_hashes = manifest.get("model_hashes")
    if not isinstance(model_path, str) or not model_path:
        raise TranslationError("manifest.model_path is missing")
    if not isinstance(model_hashes, dict) or not model_hashes:
        raise TranslationError("manifest.model_hashes is missing or empty")
    if manifest.get("jobs") not in (None, len(jobs)):
        raise TranslationError("manifest.jobs does not match jobs.jsonl")

    return {
        "output": output,
        "prepared": prepared,
        "manifest": manifest,
        "jobs": jobs,
        "jobs_by_id": jobs_by_id,
        "items": items,
        "metadata": metadata,
    }


def verify_model_fingerprint(manifest: dict[str, Any]) -> dict[str, Any]:
    model_root = Path(manifest["model_path"])
    if not model_root.is_dir():
        raise TranslationError(f"Model path is missing: {model_root}")
    expected_files: dict[str, str] = manifest["model_hashes"]
    verified: dict[str, str] = {}
    skipped_large: dict[str, int] = {}
    for name, expected in expected_files.items():
        if not isinstance(name, str) or not isinstance(expected, str):
            raise TranslationError("manifest.model_hashes has an invalid entry")
        path = model_root / name
        if not path.is_file():
            raise TranslationError(f"Model fingerprint file is missing: {path}")
        size = path.stat().st_size
        if path.suffix.lower() in WEIGHT_SUFFIXES or size > MAX_HASHED_MODEL_FILE_BYTES:
            skipped_large[name] = size
            continue
        actual = digest_file(path)
        if actual != expected:
            raise TranslationError(
                f"Model file hash mismatch for {name}: expected {expected}, got {actual}"
            )
        verified[name] = actual

    receipt_path = model_root / "modelscope_download_receipt.json"
    receipt_sizes: dict[str, int] = {}
    if receipt_path.is_file():
        receipt = load_json(receipt_path)
        for record in receipt.get("files", []):
            if not isinstance(record, dict) or not isinstance(record.get("path"), str):
                raise TranslationError("Invalid modelscope receipt entry")
            path = model_root / record["path"]
            expected_size = record.get("bytes")
            if not path.is_file() or not isinstance(expected_size, int):
                raise TranslationError(f"Invalid/missing model receipt file: {path}")
            if path.stat().st_size != expected_size:
                raise TranslationError(f"Model receipt size mismatch: {path}")
            if path.suffix.lower() in WEIGHT_SUFFIXES or expected_size > MAX_HASHED_MODEL_FILE_BYTES:
                receipt_sizes[record["path"]] = expected_size
    return {
        "revision": manifest.get("model_revision"),
        "expected_files": expected_files,
        "verified_small_files": verified,
        "unhashed_large_files": skipped_large,
        "receipt_checked_sizes": receipt_sizes,
    }


def response_contract_error(raw_response: Any) -> tuple[str | None, str | None]:
    if not isinstance(raw_response, dict):
        return None, "response is not a JSON object"
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, "response has no choices"
    choice = choices[0]
    if not isinstance(choice, dict):
        return None, "response choice is not an object"
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        return None, f"finish_reason must be stop, got {finish_reason!r}"
    message = choice.get("message")
    if not isinstance(message, dict):
        return None, "response choice has no message"
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return None, "message.content is empty or not a string"
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return None, "reasoning_content is present"
    for key in ("reasoning", "analysis"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return None, f"message.{key} is present"
    if THINK_RE.search(content):
        return None, "message.content contains reasoning tags"
    return content.strip(), None


def validate_success_artifact(
    path: Path,
    job: dict[str, Any],
    manifest: dict[str, Any],
    model: str,
) -> str:
    artifact = load_json(path)
    if not isinstance(artifact, dict) or artifact.get("status") != "success":
        raise TranslationError(f"Invalid success artifact: {path}")
    for key, expected in (
        ("job_id", job["job_id"]),
        ("kind", job["kind"]),
        ("item_id", job["item_id"]),
        ("part", job["part"]),
        ("source_sha256", job["source_sha256"]),
    ):
        if artifact.get(key) != expected:
            raise TranslationError(f"Response/job mismatch in {path}: {key}")
    raw_response = artifact.get("raw_response")
    translation, contract_error = response_contract_error(raw_response)
    if contract_error is not None or translation is None:
        raise TranslationError(f"Invalid raw_response in {path}: {contract_error}")
    if artifact.get("translation") != translation:
        raise TranslationError(f"Translation/raw_response mismatch in {path}")
    if artifact.get("finish_reason") != "stop":
        raise TranslationError(f"Invalid finish_reason in {path}")
    expected_request = request_body(job, manifest, model)
    if artifact.get("request") != expected_request:
        raise TranslationError(f"Request/job mismatch in {path}")
    return translation


def validate_existing_responses(
    output: Path,
    jobs_by_id: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    model: str,
) -> dict[str, tuple[Path, str]]:
    responses = output / "responses"
    if not responses.exists():
        return {}
    if not responses.is_dir():
        raise TranslationError(f"Responses path is not a directory: {responses}")
    valid: dict[str, tuple[Path, str]] = {}
    for path in sorted(responses.glob("*.json")):
        name = path.name
        job_id = name.split(".attempt-", 1)[0]
        if job_id.endswith(".json"):
            job_id = job_id[:-5]
        if job_id not in jobs_by_id:
            raise TranslationError(f"Unknown response artifact: {path}")
        artifact = load_json(path)
        if not isinstance(artifact, dict):
            raise TranslationError(f"Response artifact is not an object: {path}")
        status = artifact.get("status")
        if status == "success":
            translation = validate_success_artifact(
                path, jobs_by_id[job_id], manifest, model
            )
            if name == f"{job_id}.json" or job_id not in valid:
                valid[job_id] = (path, translation)
        elif status == "error" and ".attempt-" in name:
            if artifact.get("job_id") != job_id:
                raise TranslationError(f"Error attempt/job mismatch: {path}")
        else:
            raise TranslationError(f"Unexpected response artifact status/name: {path}")
    return valid


def request_body(job: dict[str, Any], manifest: dict[str, Any], model: str) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": manifest["prompt_prefix"] + job["source_text"],
            }
        ],
        **manifest["sampling"],
        "seed": job["seed"],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "stream": False,
    }


def build_identity(
    prepared_data: dict[str, Any],
    args: argparse.Namespace,
    model_fingerprint: dict[str, Any],
) -> dict[str, Any]:
    manifest = prepared_data["manifest"]
    return {
        "schema_version": "enterprise-hymt3-run-v1",
        "served_model": args.model,
        "prepared_manifest_sha256": digest_file(prepared_data["prepared"] / "manifest.json"),
        "model": {
            "path": manifest["model_path"],
            "id": manifest.get("model_id"),
            "revision": manifest.get("model_revision"),
            "fingerprint": model_fingerprint,
        },
        "request": {
            "prompt_prefix": manifest["prompt_prefix"],
            "sampling": manifest["sampling"],
            "context_length": manifest["context_length"],
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
            "single_user_message": True,
            "seed_policy": manifest.get("seed_policy"),
        },
        "script_sha256": digest_file(Path(__file__).resolve()),
    }


def lock_identity(output: Path, identity: dict[str, Any]) -> None:
    path = output / "run_identity.json"
    if path.exists():
        existing = load_json(path)
        if canonical_json(existing) != canonical_json(identity):
            raise TranslationError(
                f"run_identity mismatch at {path}; refusing to mix configurations"
            )
        return
    write_json_if_absent(path, identity)


def failure_artifact(
    job: dict[str, Any],
    body: dict[str, Any],
    error_type: str,
    error: str,
    *,
    http_status: int | None = None,
    raw_response: Any = None,
) -> dict[str, Any]:
    return {
        "schema_version": "enterprise-hymt3-response-v1",
        "status": "error",
        "job_id": job["job_id"],
        "kind": job["kind"],
        "item_id": job["item_id"],
        "part": job["part"],
        "source_sha256": job["source_sha256"],
        "error_type": error_type,
        "error": error,
        "http_status": http_status,
        "request": body,
        "raw_response": raw_response,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_failure_attempt(
    responses: Path,
    job: dict[str, Any],
    artifact: dict[str, Any],
) -> Path:
    attempt_name = (
        f"{job['job_id']}.attempt-{time.time_ns()}-"
        f"{os.getpid()}-{secrets.token_hex(4)}.json"
    )
    path = responses / attempt_name
    write_json_if_absent(path, artifact)
    return path


def write_success(
    responses: Path,
    job: dict[str, Any],
    body: dict[str, Any],
    raw_response: dict[str, Any],
    translation: str,
) -> Path:
    artifact = {
        "schema_version": "enterprise-hymt3-response-v1",
        "status": "success",
        "job_id": job["job_id"],
        "kind": job["kind"],
        "item_id": job["item_id"],
        "part": job["part"],
        "source_sha256": job["source_sha256"],
        "translation": translation,
        "finish_reason": "stop",
        "request": body,
        "raw_response": raw_response,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    canonical = responses / f"{job['job_id']}.json"
    write_json_if_absent(canonical, artifact)
    return canonical


async def check_served_model(client: Any, base_url: str, model: str) -> None:
    response = await client.get(base_url.rstrip("/") + "/models")
    if response.status_code >= 400:
        raise TranslationError(
            f"GET /models failed with HTTP {response.status_code}: {response.text}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise TranslationError("GET /models did not return JSON") from exc
    ids = {
        entry.get("id")
        for entry in payload.get("data", [])
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    }
    if model not in ids:
        raise TranslationError(f"Served model {model!r} is absent from /models: {sorted(ids)}")


async def request_one(
    client: Any,
    semaphore: asyncio.Semaphore,
    base_url: str,
    job: dict[str, Any],
    manifest: dict[str, Any],
    model: str,
    responses: Path,
) -> bool:
    import httpx

    body = request_body(job, manifest, model)
    async with semaphore:
        try:
            response = await client.post(
                base_url.rstrip("/") + "/chat/completions", json=body
            )
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            write_failure_attempt(
                responses,
                job,
                failure_artifact(job, body, type(exc).__name__, str(exc)),
            )
            return False
        if response.status_code >= 400:
            write_failure_attempt(
                responses,
                job,
                failure_artifact(
                    job,
                    body,
                    "HTTPError",
                    f"HTTP {response.status_code}",
                    http_status=response.status_code,
                    raw_response=response.text,
                ),
            )
            return False
        try:
            raw_response = response.json()
        except ValueError as exc:
            write_failure_attempt(
                responses,
                job,
                failure_artifact(
                    job,
                    body,
                    "InvalidJSON",
                    str(exc),
                    http_status=response.status_code,
                    raw_response=response.text,
                ),
            )
            return False
        translation, contract_error = response_contract_error(raw_response)
        if contract_error is not None or translation is None:
            write_failure_attempt(
                responses,
                job,
                failure_artifact(
                    job,
                    body,
                    "ResponseContract",
                    contract_error or "empty translation",
                    http_status=response.status_code,
                    raw_response=raw_response,
                ),
            )
            return False
        write_success(responses, job, body, raw_response, translation)
        return True


async def request_jobs(
    selected_jobs: list[dict[str, Any]],
    args: argparse.Namespace,
    prepared_data: dict[str, Any],
) -> list[bool]:
    try:
        import httpx
    except ImportError as exc:
        raise TranslationError("httpx is required for live translation") from exc
    timeout = httpx.Timeout(connect=30.0, read=1800.0, write=60.0, pool=60.0)
    responses = prepared_data["output"] / "responses"
    responses.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        await check_served_model(client, args.base_url, args.model)
        semaphore = asyncio.Semaphore(args.concurrency)
        tasks = [
            request_one(
                client,
                semaphore,
                args.base_url,
                job,
                prepared_data["manifest"],
                args.model,
                responses,
            )
            for job in selected_jobs
        ]
        results: list[bool] = []
        completed = 0
        for task in asyncio.as_completed(tasks):
            results.append(await task)
            completed += 1
            if completed % 25 == 0 or completed == len(tasks):
                print(
                    f"Progress: {completed}/{len(tasks)} jobs completed.",
                    flush=True,
                )
        return results


def numeric_url_tokens(text: str) -> Counter[str]:
    return Counter(match.group(0).rstrip(".,;:)") for match in NUMBER_OR_URL_RE.finditer(text))


def translated_path(filename: str) -> Path:
    relative = PurePosixPath(filename)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise TranslationError(f"Unsafe document filename: {filename!r}")
    return Path("corpus", *relative.parts)


def build_export_files(
    prepared_data: dict[str, Any],
    translations: dict[str, tuple[Path, str]],
) -> dict[str, bytes]:
    items = prepared_data["items"]
    jobs_by_id = prepared_data["jobs_by_id"]
    files: dict[str, bytes] = {}
    qa = {
        "schema_version": "enterprise-hymt3-translation-qa-v1",
        "ready_for_formal": False,
        "note": "Heuristic checks only; manual review and semantic validation are required.",
        "missing_chinese": [],
        "length_anomalies": [],
        "original_same": [],
        "numeric_url_differences": [],
    }
    query_lines: list[str] = []
    for item in items:
        chunks: list[str] = []
        for job_id in item["job_ids"]:
            if job_id not in translations:
                raise TranslationError(f"Missing successful response for job: {job_id}")
            chunks.append(translations[job_id][1])
        translation = "\n".join(chunks)
        source = "".join(jobs_by_id[job_id]["source_text"] for job_id in item["job_ids"])
        record = {
            "kind": item["kind"],
            "id": item["id"],
            "source_sha256": item["source_sha256"],
            "source_chars": len(source),
            "translated_chars": len(translation),
        }
        if not re.search(r"[\u3400-\u9fff]", translation):
            qa["missing_chinese"].append(record)
        ratio = len(translation) / max(1, len(source))
        if ratio < 0.1 or ratio > 5.0:
            qa["length_anomalies"].append({**record, "length_ratio": ratio})
        if source.strip() == translation.strip():
            qa["original_same"].append(record)
        source_tokens = numeric_url_tokens(source)
        translated_tokens = numeric_url_tokens(translation)
        if source_tokens != translated_tokens:
            qa["numeric_url_differences"].append(
                {
                    **record,
                    "source_tokens": dict(source_tokens),
                    "translated_tokens": dict(translated_tokens),
                }
            )
        if item["kind"] == "document":
            relative = translated_path(item["filename"])
            name = relative.as_posix()
            if name in files:
                raise TranslationError(f"Duplicate document filename: {name}")
            files[name] = translation.encode("utf-8")
        else:
            query = {
                "_id": item["id"],
                "text": translation,
                "provenance": "translated",
                "source_query_id": item["id"],
                "parallel_group_id": item["parallel_group_id"],
            }
            query_lines.append(json.dumps(query, ensure_ascii=False) + "\n")

    files["queries.jsonl"] = "".join(query_lines).encode("utf-8")
    metadata = deepcopy(prepared_data["metadata"])
    metadata["provenance"] = "translated"
    metadata["ready_for_formal"] = False
    metadata["translation_model"] = prepared_data["manifest"].get("model_id")
    metadata["translation_model_revision"] = prepared_data["manifest"].get("model_revision")
    files["metadata.json"] = (
        json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    files["qa_report.json"] = json.dumps(qa, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    return files


def install_export(output: Path, files: dict[str, bytes]) -> bool:
    translated = output / "translated"
    if translated.exists():
        if not translated.is_dir():
            raise TranslationError(f"Export path is not a directory: {translated}")
        existing = {
            path.relative_to(translated).as_posix(): path.read_bytes()
            for path in translated.rglob("*")
            if path.is_file()
        }
        if set(existing) != set(files) or any(existing[name] != data for name, data in files.items()):
            raise TranslationError(
                f"Existing export differs at {translated}; refusing to overwrite it"
            )
        return False

    staging = Path(tempfile.mkdtemp(prefix=".translated-", dir=output))
    try:
        for name, data in files.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        os.rename(staging, translated)
        return True
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def export_if_complete(prepared_data: dict[str, Any], model: str) -> bool:
    translations = validate_existing_responses(
        prepared_data["output"], prepared_data["jobs_by_id"], prepared_data["manifest"], model
    )
    missing = [job_id for job_id in prepared_data["jobs_by_id"] if job_id not in translations]
    if missing:
        print(f"Incomplete: {len(missing)} successful chunks missing; export skipped.")
        return False
    files = build_export_files(prepared_data, translations)
    installed = install_export(prepared_data["output"], files)
    print("Exported translated/" if installed else "Export already present and identical.")
    return True


def print_validation(
    prepared_data: dict[str, Any],
    model_fingerprint: dict[str, Any],
    model: str,
) -> None:
    translations = validate_existing_responses(
        prepared_data["output"], prepared_data["jobs_by_id"], prepared_data["manifest"], model
    )
    jobs = prepared_data["jobs"]
    print(
        json.dumps(
            {
                "prepared": str(prepared_data["prepared"]),
                "jobs": len(jobs),
                "successful_responses": len(translations),
                "pending": len(jobs) - len(translations),
                "model_revision": model_fingerprint["revision"],
                "hashed_small_model_files": sorted(model_fingerprint["verified_small_files"]),
                "unhashed_large_model_files": sorted(model_fingerprint["unhashed_large_files"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def run(args: argparse.Namespace) -> int:
    prepared_data = validate_prepared(args.output)
    model_fingerprint = verify_model_fingerprint(prepared_data["manifest"])
    if args.validate_only:
        # Validation is deliberately read-only: in particular it must not
        # create a run identity that would constrain a later live run.
        print_validation(prepared_data, model_fingerprint, args.model)
        return 0
    with output_lock(args.output):
        lock_identity(
            args.output,
            build_identity(prepared_data, args, model_fingerprint),
        )
        if args.export_only:
            return 0 if export_if_complete(prepared_data, args.model) else 2

        existing = validate_existing_responses(
            args.output, prepared_data["jobs_by_id"], prepared_data["manifest"], args.model
        )
        pending = [job for job in prepared_data["jobs"] if job["job_id"] not in existing]
        selected = pending if args.limit == 0 else pending[: args.limit]
        if not selected:
            if pending:
                print(f"No jobs selected; {len(pending)} jobs remain pending.")
                return 0
            return 0 if export_if_complete(prepared_data, args.model) else 2
        print(f"Requesting {len(selected)} of {len(pending)} pending jobs.")
        results = asyncio.run(request_jobs(selected, args, prepared_data))
        failed = len(results) - sum(results)
        if failed:
            print(f"Completed with {failed} failed attempt(s); successful responses were kept.")
            return 1
        # A bounded smoke run is successful once its selected jobs finish; the
        # remaining jobs deliberately keep the export incomplete.  A full run
        # reaches export_if_complete and installs the corpus atomically.
        if args.limit:
            export_if_complete(prepared_data, args.model)
            return 0
        return 0 if export_if_complete(prepared_data, args.model) else 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Select the first N pending jobs; 0 selects all pending jobs.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export-only", action="store_true")
    modes.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    return args


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except TranslationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
