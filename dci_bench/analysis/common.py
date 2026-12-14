"""Small persistence primitives shared by the offline analysis commands."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


def content_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: Any, *, replace: bool = False) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2,
                               sort_keys=True, allow_nan=False) + "\n", replace=replace)


def write_jsonl(path: Path, rows: list[dict], *, replace: bool = False) -> None:
    write_text(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                      allow_nan=False) + "\n" for row in rows), replace=replace)


def write_text(path: Path, value: str, *, replace: bool = False) -> None:
    """Publish a complete file; an interrupted temporary file is never a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        if path.read_text(encoding="utf-8") == value:
            return
        raise FileExistsError(f"Refusing to replace immutable analysis artifact: {path}")
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(temporary, path)
    else:
        # link publishes without replacing an existing destination.
        os.link(temporary, path)
        temporary.unlink()


def implementation_hash(*names: str) -> str:
    package = Path(__file__).parent
    return content_hash({name: file_hash(package / name) for name in names})


def verify_inputs(inputs: list[dict]) -> list[str]:
    return [row["path"] for row in inputs
            if not Path(row["path"]).is_file()
            or file_hash(Path(row["path"])) != row["sha256"]]


def write_sealed_json(path: Path, value: Any) -> None:
    write_json(path, value)
    write_json(Path(str(path) + ".seal"), {"sha256": file_hash(path)})


def read_sealed_json(path: Path) -> Any:
    seal = read_json(Path(str(path) + ".seal"))
    if file_hash(path) != seal["sha256"]:
        raise ValueError(f"Sealed analysis record changed: {path}")
    return read_json(path)
