"""Check serving commands without importing vLLM or loading model weights."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

from dci_bench.models.registry import get_model


ROOT = Path(__file__).resolve().parents[2]


class ServingLauncherTest(unittest.TestCase):
    def test_5090_launcher_preserves_model_compatibility_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bin_dir = directory / "bin"
            bin_dir.mkdir()
            model_dir = directory / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            python = bin_dir / "python"
            # Run the real registry export, replacing only local artifact paths.
            # At the dry-run boundary, capture serve_vllm.sh's final argv.
            python.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
                from dataclasses import replace
                import json
                import os
                import sys
                from unittest.mock import patch
                import dci_bench.models.registry as registry

                if sys.argv[1] == "-":
                    sys.argv = sys.argv[1:]
                    original_get_model = registry.get_model
                    with patch.object(registry, "get_model", side_effect=lambda name: replace(
                        original_get_model(name),
                        path=os.environ["TEST_MODEL_PATH"],
                        serving_env=os.environ["BENCH_ENV"],
                    )):
                        exec(compile(sys.stdin.read(), "<launcher registry export>", "exec"))
                elif sys.argv[1] == "scripts/eval/run_benchmark.py":
                    os.execv("/bin/bash", ["bash", "scripts/serving/serve_vllm.sh"])
                elif sys.argv[1:3] in (
                    ["-m", "vllm.entrypoints.cli.main"],
                    ["-m", "vllm.entrypoints.openai.api_server"],
                ):
                    print(json.dumps({
                        "args": sys.argv[1:],
                        "recorded_extra_args": os.environ["VLLM_EXTRA_ARGS"],
                        "engine_ready_timeout": os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S"),
                    }))
                else:
                    raise SystemExit(f"Unexpected command in CPU test: {sys.argv[1:]}")
                """), encoding="utf-8")
            python.chmod(0o755)

            cases = (
                ("qwen4-35b-a3b", None, "--no-numa-bind --max-cudagraph-capture-size 32"),
                ("minicpm5-15b-a2.5b", None, "--attention-backend TRITON_ATTN --max-cudagraph-capture-size 32"),
                ("qwen4-35b-a3b", "--enforce-eager", "--no-numa-bind --enforce-eager"),
                ("minicpm5-15b-a2.5b", "--enforce-eager --disable-flashinfer-autotune",
                 "--attention-backend TRITON_ATTN --enforce-eager --disable-flashinfer-autotune"),
                ("minicpm5-15b-a2.5b", "--attention-backend FLASHINFER --enforce-eager",
                 "--attention-backend TRITON_ATTN --attention-backend FLASHINFER --enforce-eager"),
                ("gemma-4-E4B-it", None, "--enforce-eager"),
                ("Qwen3.8-27B", None,
                 "--enable-prefix-caching --mamba-cache-mode align --enable-chunked-prefill --max-cudagraph-capture-size 32"),
            )
            for name, override, expected in cases:
                with self.subTest(model=name, extra_args=override):
                    env = {
                        key: value for key, value in os.environ.items()
                        if not key.startswith(("VLLM_", "DCI_"))
                    }
                    env.update(
                        BENCH_ENV=str(directory), SERVING_ENV=str(directory),
                        TEST_MODEL_PATH=str(model_dir), DRY_RUN="1", CONCURRENCY="4",
                        PYTHONDONTWRITEBYTECODE="1",
                    )
                    if override is not None:
                        env["VLLM_EXTRA_ARGS"] = override
                    result = subprocess.run(
                        ["bash", str(ROOT / "scripts/serving/launch_llm_5090.sh"),
                         "--model", name, "--serving-smoke-only"],
                        env=env, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    payload = json.loads(result.stdout)
                    self.assertEqual(payload["recorded_extra_args"], expected)
                    self.assertEqual(payload["engine_ready_timeout"],
                                     "1800" if name == "qwen4-35b-a3b" else None)
                    expected_args = expected.split()
                    start = payload["args"].index(expected_args[0])
                    self.assertEqual(payload["args"][start:start + len(expected_args)], expected_args)

    def test_new_models_use_their_required_frontend_and_parsers(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            python = directory / "python"
            python.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@"\n', encoding="utf-8")
            python.chmod(0o755)
            model_path = str(directory / "model")

            for name in ("Qwen4-35B-A3B", "MiniCPM5-15B-A2.5B"):
                with self.subTest(model=name):
                    spec = get_model(name)
                    rust = spec.defaults.get("vllm_use_rust_frontend", False)
                    env = dict(
                        os.environ,
                        PATH=f"{directory}:{os.environ['PATH']}",
                        MODEL_PATH=model_path,
                        SERVED_MODEL_NAME=name,
                        TOOL_CALL_PARSER=spec.defaults["tool_call_parser"],
                        REASONING_PARSER=spec.defaults["reasoning_parser"],
                        TRUST_REMOTE_CODE=str(int(spec.defaults.get("trust_remote_code", False))),
                        LANGUAGE_MODEL_ONLY=str(int(spec.defaults.get("language_model_only", False))),
                        VLLM_USE_RUST_FRONTEND=str(int(rust)),
                    )
                    result = subprocess.run(
                        ["bash", str(ROOT / "scripts/serving/serve_vllm.sh")],
                        env=env,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    args = result.stdout.splitlines()
                    expected_prefix = (
                        ["-m", "vllm.entrypoints.cli.main", "serve", model_path]
                        if rust else
                        ["-m", "vllm.entrypoints.openai.api_server", "--model", model_path]
                    )
                    self.assertEqual(args[:4], expected_prefix)
                    self.assertEqual(args[args.index("--served-model-name") + 1], name)
                    self.assertEqual(args[args.index("--tool-call-parser") + 1], spec.defaults["tool_call_parser"])
                    self.assertEqual(args[args.index("--reasoning-parser") + 1], spec.defaults["reasoning_parser"])
                    self.assertEqual("--trust-remote-code" in args, spec.defaults.get("trust_remote_code", False))
                    self.assertEqual("--language-model-only" in args, spec.defaults.get("language_model_only", False))
                    self.assertNotIn("--tokenizer-mode", args)

    def test_qwen38_and_qwen36_export_generation_and_thinking_defaults(self):
        from dci_bench.backends.adapters.openai_chat import OpenAIChatAdapter
        from dci_bench.backends.manifest import resolve_generation_config

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bin_dir = directory / "bin"
            bin_dir.mkdir()
            model_dir = directory / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            python = bin_dir / "python"
            python.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""\
                from dataclasses import replace
                import json
                import os
                import sys
                from unittest.mock import patch
                import dci_bench.models.registry as registry

                if sys.argv[1] == "-":
                    sys.argv = sys.argv[1:]
                    original_get_model = registry.get_model
                    with patch.object(registry, "get_model", side_effect=lambda name: replace(
                        original_get_model(name),
                        path=os.environ["TEST_MODEL_PATH"],
                        serving_env=os.environ["BENCH_ENV"],
                    )):
                        exec(compile(sys.stdin.read(), "<launcher registry export>", "exec"))
                elif sys.argv[1] == "scripts/eval/run_benchmark.py":
                    exported = {
                        key: value for key, value in os.environ.items()
                        if key in {
                            "DCI_TEMPERATURE", "DCI_TOP_P", "DCI_TOP_K", "DCI_MIN_P",
                            "DCI_PRESENCE_PENALTY", "DCI_REPETITION_PENALTY",
                            "DCI_ENABLE_THINKING", "DCI_PRESERVE_THINKING",
                            "DCI_REASONING_EFFORT", "DCI_PARALLEL_TOOL_CALLS",
                        }
                    }
                    print(json.dumps(exported, sort_keys=True))
                else:
                    raise SystemExit(f"Unexpected command in CPU test: {sys.argv[1:]}")
                """), encoding="utf-8")
            python.chmod(0o755)

            expected_cases = (
                (
                    "Qwen3.8-27B",
                    {
                        "DCI_ENABLE_THINKING": "true",
                        "DCI_MIN_P": "0.0",
                        "DCI_PARALLEL_TOOL_CALLS": "false",
                        "DCI_PRESENCE_PENALTY": "0.0",
                        "DCI_PRESERVE_THINKING": "true",
                        "DCI_REASONING_EFFORT": "xhigh",
                        "DCI_REPETITION_PENALTY": "1.0",
                        "DCI_TEMPERATURE": "1.0",
                        "DCI_TOP_K": "20",
                        "DCI_TOP_P": "0.95",
                    },
                    {
                        "temperature": 1.0,
                        "seed": 0,
                        "parallel_tool_calls": False,
                        "top_p": 0.95,
                        "presence_penalty": 0.0,
                        "extra_body": {
                            "chat_template_kwargs": {
                                "enable_thinking": True,
                                "reasoning_effort": "xhigh",
                                "preserve_thinking": True,
                            },
                            "top_k": 20,
                            "min_p": 0.0,
                            "repetition_penalty": 1.0,
                        },
                    },
                ),
                (
                    "Qwen3.6-35B-A3B",
                    {
                        "DCI_ENABLE_THINKING": "true",
                        "DCI_MIN_P": "0.0",
                        "DCI_PARALLEL_TOOL_CALLS": "false",
                        "DCI_PRESENCE_PENALTY": "1.5",
                        "DCI_PRESERVE_THINKING": "true",
                        "DCI_REPETITION_PENALTY": "1.0",
                        "DCI_TEMPERATURE": "1.0",
                        "DCI_TOP_K": "20",
                        "DCI_TOP_P": "0.95",
                    },
                    {
                        "temperature": 1.0,
                        "seed": 0,
                        "parallel_tool_calls": False,
                        "top_p": 0.95,
                        "presence_penalty": 1.5,
                        "extra_body": {
                            "chat_template_kwargs": {
                                "enable_thinking": True,
                                "preserve_thinking": True,
                            },
                            "top_k": 20,
                            "min_p": 0.0,
                            "repetition_penalty": 1.0,
                        },
                    },
                ),
            )
            adapter = OpenAIChatAdapter()
            for name, expected_env, expected_kwargs in expected_cases:
                with self.subTest(model=name):
                    env = {
                        key: value for key, value in os.environ.items()
                        if not key.startswith(("VLLM_", "DCI_"))
                    }
                    env.update(
                        BENCH_ENV=str(directory), SERVING_ENV=str(directory),
                        TEST_MODEL_PATH=str(model_dir), DRY_RUN="1", CONCURRENCY="4",
                        PYTHONDONTWRITEBYTECODE="1",
                    )
                    result = subprocess.run(
                        ["bash", str(ROOT / "scripts/serving/launch_llm_5090.sh"),
                         "--model", name, "--serving-smoke-only"],
                        env=env, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    exported = json.loads(result.stdout)
                    self.assertEqual(exported, expected_env)

                    gen_cfg = {
                        "max_tokens": None,
                        "seed": 0,
                        "temperature": float(exported["DCI_TEMPERATURE"]),
                        "top_p": float(exported["DCI_TOP_P"]),
                        "top_k": int(exported["DCI_TOP_K"]),
                        "min_p": float(exported["DCI_MIN_P"]),
                        "presence_penalty": float(exported["DCI_PRESENCE_PENALTY"]),
                        "repetition_penalty": float(exported["DCI_REPETITION_PENALTY"]),
                        "enable_thinking": json.loads(exported["DCI_ENABLE_THINKING"]),
                        "preserve_thinking": json.loads(exported["DCI_PRESERVE_THINKING"]),
                        "parallel_tool_calls": json.loads(exported["DCI_PARALLEL_TOOL_CALLS"]),
                    }
                    if "DCI_REASONING_EFFORT" in exported:
                        gen_cfg["reasoning_effort"] = exported["DCI_REASONING_EFFORT"]
                    backend = {"kind": "vllm", "generation_config": gen_cfg}
                    resolved = resolve_generation_config(backend, unbudgeted=True)
                    actual_kwargs = adapter.generation_kwargs(
                        resolved["generation_config"],
                        resolved["thinking_extra_body"],
                    )
                    self.assertEqual(actual_kwargs, expected_kwargs)
