#!/usr/bin/env python3
"""Verify a configured remote API model via warmup and synthetic harness probes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dci_bench.backends.api_preflight import (
    DEFAULT_API_BRIDGE_PORT,
    build_api_subprocess_env,
    default_frozen_runtime_config,
    prepare_frozen_sandbox_tools,
    run_api_online_preflight,
)
from dci_bench.models.api_config import DEFAULT_BENCH_PYTHON, resolve_api_runtime
from dci_bench.results.protocol import write_json_atomic


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="API model key or alias from configs/api/local.json")
    parser.add_argument("--config", type=Path, help="Optional override path for local API JSON config")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--warmup-only", action="store_true", help="Run only warmup protocol probes")
    mode.add_argument("--harness-only", action="store_true", help="Run only synthetic bwrap harness probe")
    parser.add_argument("--concurrency", type=int, choices=[1, 2, 4, 8, 16], default=1)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--bridge-port", type=int, default=DEFAULT_API_BRIDGE_PORT)
    parser.add_argument("--runtime-config", type=Path, help="Override Frozen RootFS config JSON")
    parser.add_argument("--no-frozen-runtime", action="store_true", help="Skip Frozen RootFS runtime binding")
    parser.add_argument("--output", type=Path, help="Output directory for probe artifacts")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and print plan without HTTP calls")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rounds < 1:
        raise ValueError("--rounds must be positive")
    runtime = resolve_api_runtime(args.model, config_path=args.config)
    manifest_payload = runtime.build_backend_manifest()
    runtime_config = None if args.no_frozen_runtime else default_frozen_runtime_config(args.runtime_config)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model_key": runtime.model_key,
                    "endpoint": runtime.endpoint_name,
                    "provider": runtime.provider,
                    "adapter": runtime.adapter,
                    "served_model_name": runtime.served_model_name,
                    "base_url": runtime.base_url,
                    "proxy": runtime.proxy,
                    "context_length": runtime.context_length,
                    "stream": runtime.stream,
                    "max_retries": runtime.max_retries,
                    "supports_named_tool_choice": runtime.supports_named_tool_choice,
                    "thinking_policy": runtime.thinking_policy,
                    "generation_config": runtime.generation_config,
                    "runtime_config": str(runtime_config) if runtime_config else None,
                    "run_warmup": not args.harness_only,
                    "run_harness": not args.warmup_only,
                    "concurrency": args.concurrency,
                    "rounds": args.rounds,
                    "bridge_port": args.bridge_port,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output.resolve()
        if args.output
        else (ROOT / "results" / "api-checks" / runtime.model_key / stamp).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "backend.json"
    write_json_atomic(manifest_path, manifest_payload)

    py = DEFAULT_BENCH_PYTHON if Path(DEFAULT_BENCH_PYTHON).is_file() else sys.executable
    env = build_api_subprocess_env(
        python_exe=py,
        api_key=runtime.api_key,
        proxy=runtime.proxy,
        runtime_config=runtime_config,
    )
    if not args.warmup_only:
        prepare_frozen_sandbox_tools(env=env, runtime_config=runtime_config)
    result = run_api_online_preflight(
        python_exe=py,
        manifest_path=manifest_path,
        preflight_dir=output_dir / "preflight",
        env=env,
        runtime_config=runtime_config,
        bridge_port=args.bridge_port,
        concurrency=args.concurrency,
        rounds=args.rounds,
        run_warmup=not args.harness_only,
        run_harness=not args.warmup_only,
        force=True,
    )
    print(
        json.dumps(
            {
                "success": True,
                "model_key": runtime.model_key,
                "output_dir": str(output_dir),
                "backend_manifest": str(manifest_path),
                "preflight": result,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
