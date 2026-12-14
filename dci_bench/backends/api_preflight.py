"""Shared environment, sandbox preparation, and online preflight for remote API models."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from dci_bench.models.api_config import apply_endpoint_proxy_env
from dci_bench.results.protocol import sha256_file, write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FROZEN_RUNTIME_CONFIG = ROOT / "configs" / "runtime" / "frozen-debian13.json"
DEFAULT_FROZEN_RUNTIME_BUNDLE = (
    ROOT / "results" / "frozen-runtime" / "20261111-xaDmpt" / "release-v2" / "rootfs.tar"
)
DEFAULT_API_BRIDGE_PORT = 28100


def default_frozen_runtime_config(runtime_config: str | Path | None = None) -> Path | None:
    if runtime_config is not None:
        return Path(runtime_config).resolve()
    return DEFAULT_FROZEN_RUNTIME_CONFIG if DEFAULT_FROZEN_RUNTIME_CONFIG.is_file() else None


def build_api_subprocess_env(
    *,
    python_exe: str,
    api_key: str | None = None,
    proxy: str | None = None,
    runtime_config: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct an isolated child environment for API preflight and evaluation."""
    env = dict(os.environ if base_env is None else base_env)
    lib_dir = Path(python_exe).resolve().parents[1] / "lib"
    if lib_dir.is_dir():
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else str(lib_dir)

    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}:{prev_py}" if prev_py else str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TSX_DISABLE_CACHE"] = "1"
    env["DCI_EVALUATION_TRACK"] = "document"
    env["DCI_BENCH_PYTHON"] = python_exe
    for stale in ("DCI_PROTOCOL_PROFILE", "DCI_PROTOCOL_CONTRACT_SHA256", "DCI_CODE_RUNTIME_CONTRACT", "DCI_DOCUMENT_TOKEN_BUDGET"):
        env.pop(stale, None)

    node_timeout_mjs = ROOT / "scripts" / "runtime" / "node_bridge_fetch_timeout.mjs"
    if node_timeout_mjs.is_file():
        import_flag = f"--import {node_timeout_mjs}"
        existing_node_opts = env.get("NODE_OPTIONS", "").strip()
        if import_flag not in existing_node_opts:
            env["NODE_OPTIONS"] = f"{existing_node_opts} {import_flag}".strip()

    if runtime_config is not None:
        env["DCI_RUNTIME_CONFIG"] = str(runtime_config.resolve())
        if "DCI_RUNTIME_BUNDLE" not in env and DEFAULT_FROZEN_RUNTIME_BUNDLE.is_file():
            env["DCI_RUNTIME_BUNDLE"] = str(DEFAULT_FROZEN_RUNTIME_BUNDLE)

    if api_key is not None:
        env["DCI_API_KEY"] = api_key

    return apply_endpoint_proxy_env(env, proxy)


def prepare_frozen_sandbox_tools(
    *,
    env: Mapping[str, str],
    runtime_config: Path | None,
) -> None:
    """Verify host bwrap and Frozen Debian 13 runtime before remote API calls."""
    if runtime_config is None:
        return
    prep_env = dict(env, DRY_RUN="0")
    prep_env.pop("DCI_API_KEY", None)
    subprocess.run(
        ["bash", str(ROOT / "scripts" / "runtime" / "ensure_pool_smoke_tools.sh")],
        cwd=ROOT,
        env=prep_env,
        check=True,
    )
    subprocess.run(
        ["bash", str(ROOT / "scripts" / "runtime" / "prepare_frozen_runtime.sh")],
        cwd=ROOT,
        env=prep_env,
        check=True,
    )


def _preflight_cache_matches(marker_path: Path, manifest_sha256: str) -> bool:
    if not marker_path.is_file():
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(marker, dict)
        and marker.get("schema_version") == "dci-api-preflight-v1"
        and marker.get("backend_manifest_sha256") == manifest_sha256
    )


def run_api_online_preflight(
    *,
    python_exe: str,
    manifest_path: Path,
    preflight_dir: Path,
    env: Mapping[str, str],
    runtime_config: Path | None,
    bridge_port: int = DEFAULT_API_BRIDGE_PORT,
    concurrency: int = 1,
    rounds: int = 1,
    run_warmup: bool = True,
    run_harness: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Run cached warmup + harness checks, preserving prior attempts on retry."""
    manifest_sha = sha256_file(manifest_path)
    marker_path = preflight_dir / "_PASSED.json"
    if not force and run_warmup and run_harness and _preflight_cache_matches(marker_path, manifest_sha):
        return {"skipped": True, "marker": str(marker_path), "backend_manifest_sha256": manifest_sha}

    if preflight_dir.exists():
        # Inspect seals its private tools read-only. Keep the prior probe at
        # its original path and give each retry fresh output directories.
        attempt_dir = Path(tempfile.mkdtemp(prefix="attempt-", dir=preflight_dir))
        if marker_path.exists():
            marker_path.replace(attempt_dir / "_PREVIOUS_PASSED.json")
    else:
        preflight_dir.mkdir(parents=True)
        attempt_dir = preflight_dir

    probe_env = dict(env, DCI_PROTOCOL_PROFILE="document-pool-v2-lite")
    warmup_out = attempt_dir / "warmup.json"
    harness_out = attempt_dir / "model-harness-smoke"

    if run_warmup:
        subprocess.run(
            [
                python_exe,
                str(ROOT / "scripts" / "serving" / "warmup_serving.py"),
                "--backend-manifest",
                str(manifest_path),
                "--concurrency",
                str(concurrency),
                "--rounds",
                str(rounds),
                "--output",
                str(warmup_out),
            ],
            cwd=ROOT,
            env=probe_env,
            check=True,
        )

    if run_harness:
        cmd = [
            python_exe,
            str(ROOT / "scripts" / "serving" / "check_model_harness.py"),
            "--backend-manifest",
            str(manifest_path),
            "--concurrency",
            str(concurrency),
            "--bridge-port",
            str(bridge_port),
            "--output",
            str(harness_out),
        ]
        if runtime_config is not None:
            cmd.extend(["--runtime-config", str(runtime_config)])
        subprocess.run(cmd, cwd=ROOT, env=probe_env, check=True)

    record = {
        "schema_version": "dci-api-preflight-v1",
        "backend_manifest_sha256": manifest_sha,
        "concurrency": concurrency,
        "rounds": rounds,
        "warmup": str(warmup_out) if run_warmup else None,
        "harness_smoke": str(harness_out) if run_harness else None,
    }
    if run_warmup and run_harness:
        write_json_atomic(marker_path, record)
    return {"skipped": False, **record}
