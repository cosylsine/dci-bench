"""End-to-end mock-HTTP tests for OpenAI, Qwen (DashScope), DeepSeek, warmup, runner, and CLI."""

from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from dci_bench import cli
from dci_bench.backends.adapters import inspect_model_kwargs
from dci_bench.backends.manifest import build_api_manifest, write_json_atomic
from dci_bench.models.api_config import REPO_ROOT, resolve_api_runtime
from dci_bench.models.registry import get_model
from dci_bench.runner import build_execution_plan, execute_plan
from scripts.eval import run_benchmark


def _write_api_config(path: Path, base_url: str) -> None:
    payload = {
        "schema_version": "dci-api-config-v1",
        "endpoints": {
            "mock_ep": {
                "base_url": base_url,
                "api_key": "sk-mock-secret-999",
                "proxy": "none",
            }
        },
        "models": {
            "o3-mock": {
                "endpoint": "mock_ep",
                "provider": "openai",
                "model_name": "o3",
                "thinking_effort": "high",
            },
            "gpt-6-luna-mock": {
                "endpoint": "mock_ep",
                "provider": "openai",
                "model_name": "gpt-6-luna",
                "thinking_effort": "high",
                "api_mode": "responses",
            },
            "qwen3-max-mock": {
                "endpoint": "mock_ep",
                "provider": "dashscope",
                "model_name": "qwen3-max",
                "thinking_effort": "on",
            },
            "deepseek-reasoner-mock": {
                "endpoint": "mock_ep",
                "provider": "deepseek",
                "model_name": "deepseek-reasoner",
                "thinking_effort": "on",
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    path.chmod(0o600)


class ApiAdapterE2ETests(unittest.TestCase):
    def test_openai_o3_warmup_omits_unsupported_sampling_fields(self):
        from scripts.serving.warmup_serving import run_warmup

        captured: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                captured.append(body)
                if body.get("tools"):
                    named = isinstance(body.get("tool_choice"), dict)
                    name = "read" if named else "bash"
                    args = {"path": "/workspace/corpus/__warmup__.md"} if named else {"command": "printf warmup"}
                    msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
                    finish = "tool_calls"
                else:
                    msg = {"role": "assistant", "content": "final"}
                    finish = "stop"
                raw = json.dumps({
                    "id": "oai-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "o3",
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24, "prompt_tokens_details": {"cached_tokens": 5}},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = Path(tmp) / "local.json"
                _write_api_config(cfg, f"http://127.0.0.1:{server.server_port}/v1")
                with patch.dict(os.environ, {"DCI_API_CONFIG": str(cfg)}):
                    os.environ.pop("DCI_API_KEY", None)
                    runtime = resolve_api_runtime("o3-mock")
                    manifest = runtime.build_backend_manifest()
                manifest_path = Path(tmp) / "backend.json"
                warmup_out = Path(tmp) / "warmup.json"
                write_json_atomic(manifest_path, manifest)
                env = dict(
                    os.environ,
                    DCI_PROTOCOL_PROFILE="document-pool-v2-lite",
                    DCI_API_KEY=runtime.api_key,
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                subprocess.check_call(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "serving" / "warmup_serving.py"),
                        "--backend-manifest", str(manifest_path),
                        "--concurrency", "1",
                        "--rounds", "1",
                        "--output", str(warmup_out),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                )
                result = json.loads(warmup_out.read_text(encoding="utf-8"))
                self.assertEqual(result["completed_requests"], 3)
                self.assertEqual(len(captured), 3)
                for req in captured:
                    self.assertNotIn("temperature", req)
                    self.assertNotIn("seed", req)
                    self.assertNotIn("parallel_tool_calls", req)
                    self.assertNotIn("max_tokens", req)
                    self.assertEqual(req["reasoning_effort"], "high")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_dashscope_streaming_warmup_and_inspect_stream_options(self):
        from scripts.serving.warmup_serving import run_warmup

        captured: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                captured.append(body)
                if body.get("tools"):
                    named = isinstance(body.get("tool_choice"), dict)
                    name = "read" if named else "bash"
                    args = {"path": "/workspace/corpus/__warmup__.md"} if named else {"command": "printf warmup"}
                    chunks = [
                        {"id": "q1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "plan "}}]},
                        {"id": "q1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_0", "type": "function", "function": {"name": name, "arguments": "{\"command\"" if not named else "{\"path\""}}]}}]},
                        {"id": "q1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": \"printf warmup\"}" if not named else ": \"/workspace/corpus/__warmup__.md\"}"}}]}}]},
                        {"id": "q1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
                        {"id": "q1", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18, "prompt_tokens_details": {"cached_tokens": 4}}},
                    ]
                else:
                    chunks = [
                        {"id": "q2", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "done"}}]},
                        {"id": "q2", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                        {"id": "q2", "object": "chat.completion.chunk", "created": 0, "model": "qwen3-max",
                         "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}},
                    ]
                sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                raw = sse.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = Path(tmp) / "local.json"
                _write_api_config(cfg, f"http://127.0.0.1:{server.server_port}/v1")
                with patch.dict(os.environ, {"DCI_API_CONFIG": str(cfg)}):
                    os.environ.pop("DCI_API_KEY", None)
                    runtime = resolve_api_runtime("qwen3-max-mock")
                    manifest = runtime.build_backend_manifest()
                manifest_path = Path(tmp) / "backend.json"
                warmup_out = Path(tmp) / "warmup.json"
                write_json_atomic(manifest_path, manifest)
                env = dict(
                    os.environ,
                    DCI_PROTOCOL_PROFILE="document-pool-v2-lite",
                    DCI_API_KEY=runtime.api_key,
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                subprocess.check_call(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "serving" / "warmup_serving.py"),
                        "--backend-manifest", str(manifest_path),
                        "--concurrency", "1",
                        "--rounds", "1",
                        "--output", str(warmup_out),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                )
                result = json.loads(warmup_out.read_text(encoding="utf-8"))
                self.assertEqual(result["completed_requests"], 3)
                self.assertEqual(result["usage"]["total_tokens"], 49)
                for req in captured:
                    self.assertTrue(req["stream"])
                    self.assertEqual(req["stream_options"], {"include_usage": True})
                    self.assertTrue(req["enable_thinking"])

                # Also verify Inspect runtime wrapper injects stream_options automatically in a fresh interpreter.
                tools_dir = Path(tmp) / "inspect-tools"
                code = """
import asyncio, json, os, sys
from pathlib import Path
from inspect_ai.model import GenerateConfig, get_model
from scripts.eval.inspect_local_runtime import activate, prepare
from dci_bench.backends.adapters import inspect_model_kwargs
from dci_bench.backends.manifest import load_backend_manifest, inspect_generation_kwargs

prepare(Path(sys.argv[1]))
activate(Path(sys.argv[1]))
m = load_backend_manifest(Path(sys.argv[2]))
ikw = inspect_model_kwargs(m["backend"], m["model"], api_key="sk-mock", disable_retries=True)
gkw = inspect_generation_kwargs(m["backend"])
async def run():
    async with get_model(ikw["model"], base_url=ikw["model_base_url"], **ikw["model_args"]) as model:
        out = await model.generate("Say hi", config=GenerateConfig(**gkw))
        return out.usage.input_tokens_cache_read, out.usage.total_tokens
print(json.dumps(asyncio.run(run())))
"""
                lib_dir = str(Path(sys.executable).resolve().parents[1] / "lib")
                env = dict(
                    os.environ,
                    DCI_PROTOCOL_PROFILE="document-pool-v2-lite",
                    LD_LIBRARY_PATH=lib_dir,
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                out = subprocess.check_output(
                    [sys.executable, "-B", "-c", code, str(tools_dir), str(manifest_path)],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                )
                cache_read, total_tokens = json.loads(out)
                self.assertIsNone(cache_read)
                self.assertEqual(total_tokens, 13)
                self.assertEqual(captured[-1]["stream_options"], {"include_usage": True})
                self.assertTrue(captured[-1]["stream"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_deepseek_reasoner_named_fallback_retry_and_cache_usage(self):
        from scripts.serving.warmup_serving import run_warmup
        from scripts.eval import inspect_local_runtime as runtime_mod

        requests: list[dict] = []
        attempts = {"count": 0}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                attempts["count"] += 1
                if attempts["count"] == 4:
                    # Simulate one transient 429 during Inspect call to verify bounded HTTP retry recovery.
                    err = json.dumps({"error": {"message": "rate limited", "type": "rate_limit_error"}}).encode()
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if body.get("tools"):
                    # DeepSeek thinking mode rejects forced function tool_choice; assert it stays "auto".
                    if body.get("tool_choice") != "auto":
                        raise AssertionError(f"Expected tool_choice='auto', got {body.get('tool_choice')!r}")
                if body.get("tools") and not any(message["role"] == "tool" for message in body["messages"]):
                    only_read = len(body["tools"]) == 1 and body["tools"][0]["function"]["name"] == "read"
                    name = "read" if only_read else "bash"
                    args = {"path": "/workspace/corpus/__warmup__.md"} if only_read else {"command": "printf warmup"}
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "reasoning step",
                        "tool_calls": [{"id": "ds_1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
                    }
                    finish = "tool_calls"
                else:
                    msg = {"role": "assistant", "content": "final", "reasoning_content": "final thinking"}
                    finish = "stop"
                completion = {
                    "id": "ds-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "deepseek-reasoner",
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": 10,
                        "total_tokens": 40,
                        "prompt_cache_hit_tokens": 12,
                        "prompt_cache_miss_tokens": 18,
                    },
                }
                if body.get("stream"):
                    delta = dict(msg)
                    if delta.get("tool_calls"):
                        delta["tool_calls"] = [dict(call, index=index) for index, call in enumerate(delta["tool_calls"])]
                    chunks = [
                        {**completion, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta}]},
                        {**completion, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                        {**completion, "object": "chat.completion.chunk", "choices": []},
                    ]
                    for chunk in chunks[:-1]:
                        chunk.pop("usage", None)
                    # WX omits the blank SSE separators between JSON records.
                    raw = ("".join(f"data:{json.dumps(chunk)}\n" for chunk in chunks) + "data:[DONE]\n").encode()
                else:
                    raw = json.dumps(completion).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = Path(tmp) / "local.json"
                _write_api_config(cfg, f"http://127.0.0.1:{server.server_port}/v1")
                config = json.loads(cfg.read_text())
                config["models"]["deepseek-reasoner-mock"]["stream"] = True
                cfg.write_text(json.dumps(config))
                with patch.dict(os.environ, {"DCI_API_CONFIG": str(cfg)}):
                    os.environ.pop("DCI_API_KEY", None)
                    runtime = resolve_api_runtime("deepseek-reasoner-mock")
                    manifest = runtime.build_backend_manifest()
                manifest_path = Path(tmp) / "backend.json"
                warmup_out = Path(tmp) / "warmup.json"
                write_json_atomic(manifest_path, manifest)
                env = dict(
                    os.environ,
                    DCI_PROTOCOL_PROFILE="document-pool-v2-lite",
                    DCI_API_KEY=runtime.api_key,
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                subprocess.check_call(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "serving" / "warmup_serving.py"),
                        "--backend-manifest", str(manifest_path),
                        "--concurrency", "1",
                        "--rounds", "1",
                        "--output", str(warmup_out),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                )
                warmup_res = json.loads(warmup_out.read_text(encoding="utf-8"))
                self.assertEqual(warmup_res["completed_requests"], 3)

                # Now exercise Inspect call with HTTP 429 retry, DeepSeek cache hit tokens, and reasoning replay.
                tools_dir = Path(tmp) / "inspect-tools"
                code = """
import asyncio, json, sys
from pathlib import Path
from inspect_ai.model import ChatMessageTool, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.tool import ToolInfo
from scripts.eval.inspect_local_runtime import activate, prepare
from dci_bench.backends.adapters import inspect_model_kwargs
from dci_bench.backends.manifest import load_backend_manifest, inspect_generation_kwargs

prepare(Path(sys.argv[1]))
activate(Path(sys.argv[1]))
m = load_backend_manifest(Path(sys.argv[2]))
ikw = inspect_model_kwargs(m["backend"], m["model"], api_key="sk-mock", disable_retries=True)
assert ikw["model_args"]["max_retries"] == 4
gkw = inspect_generation_kwargs(m["backend"])
async def run():
    async with get_model(ikw["model"], base_url=ikw["model_base_url"], **ikw["model_args"]) as model:
        tools = [ToolInfo(name="read", description="Read a document", parameters={
            "type": "object", "properties": {"path": {"type": "string"},
            "offset": {"type": "integer", "default": 0}}, "required": ["path"],
            "additionalProperties": False})]
        out1 = await model.generate("First", tools=tools, config=GenerateConfig(**gkw))
        out2 = await model.generate([
            ChatMessageUser(content="First"),
            out1.message,
            ChatMessageTool(content="Document text", function="read", tool_call_id="ds_1"),
        ], tools=tools, config=GenerateConfig(**gkw))
        return out2.usage.input_tokens, out2.usage.input_tokens_cache_read, out2.usage.total_tokens
print(json.dumps(asyncio.run(run())))
"""
                lib_dir = str(Path(sys.executable).resolve().parents[1] / "lib")
                env = dict(
                    os.environ,
                    DCI_PROTOCOL_PROFILE="document-pool-v2-lite",
                    LD_LIBRARY_PATH=lib_dir,
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                out = subprocess.check_output(
                    [sys.executable, "-B", "-c", code, str(tools_dir), str(manifest_path)],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                )
                inp, cached, total = json.loads(out)
                self.assertEqual(cached, 12)
                self.assertEqual(inp, 18)
                self.assertEqual(total, 40)
                # Last request replayed assistant reasoning_content from out1.message.
                self.assertEqual(requests[-1]["messages"][1]["reasoning_content"], "reasoning step")
                # The regular DeepSeek endpoint does not support strict tool schemas.
                for request in requests[3:]:
                    self.assertFalse(request["tools"][0]["function"]["strict"])
                    self.assertTrue(request["stream"])
                    self.assertEqual(request["stream_options"], {"include_usage": True})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_run_benchmark_allows_low_concurrency_and_optional_prices_for_api(self):
        from tests.runner.test_resume_source_drift import _make_suite

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("dci_bench.data.suite.audit_suite"),
            patch.object(run_benchmark, "verify_runtime_config", return_value=None),
            patch.object(run_benchmark, "runtime_identity_payload", return_value=None),
            patch("scripts.eval.inspect_local_runtime.prepare"),
            patch.object(run_benchmark, "summarize", return_value={"tiers": {"lite": {}, "full": {}}, "samples": []}),
        ):
            root = Path(tmp)
            _make_suite(root, ready=("scientific_zh",))
            backend_path = root / "backend.json"
            manifest = build_api_manifest(
                model_key="fixture",
                served_model_name="fixture-v1",
                provider="deepseek",
                revision="v1",
                base_url="https://example.test/v1",
                thinking_policy={"mode": "native_enabled", "evidence": "synthetic"},
            )
            write_json_atomic(backend_path, manifest)

            def fake_run_child(command, *, env, log, timeout, progress=None, progress_interval=30):
                run_id = command[command.index("--run-id") + 1]
                results_root = Path(command[command.index("--results-root") + 1])
                run_dir = results_root / "fixture" / "scientific_zh" / "runs" / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "_COMPLETE").write_text("{}", encoding="utf-8")
                return 0

            def fake_completed(run, job):
                return [{"task_id": job["task_id"], "query_id": qid, "tier": job["tier"], "valid": True, "usage": {"available": False}} for qid in job["query_ids"]]

            out = root / "out"
            with (
                patch.object(run_benchmark, "run_child", side_effect=fake_run_child),
                patch.object(run_benchmark, "completed_samples", side_effect=fake_completed),
            ):
                code = run_benchmark.main([
                    "--suite", str(root),
                    "--model", "fixture",
                    "--split", "smoke",
                    "--tasks", "scientific_zh",
                    "--backend-manifest", str(backend_path),
                    "--concurrency", "1",
                    "--output", str(out),
                    "--execute",
                ])
            self.assertEqual(code, 0)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["concurrency"], 1)
            self.assertEqual(summary["cost_reporting"]["availability"], "not_requested")

    def test_runner_api_llm_config_preflight_cache_env_and_cli_dry_run(self):
        from tests.runner.test_cell_runner import CellRunnerTest

        helper = CellRunnerTest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = helper._make_fake_data_root(root / "data", "scientific_zh")
            out_root = root / "runs"
            cfg_path = root / "local.json"
            _write_api_config(cfg_path, "https://api.deepseek.com/v1")

            with patch.dict(os.environ, {"DCI_API_CONFIG": str(cfg_path)}):
                os.environ.pop("DCI_API_KEY", None)
                models = [get_model("deepseek-reasoner-mock")]
                from dci_bench.tasks.document import resolve_tasks
                tasks = resolve_tasks("scientific_zh", data_root=data_root)
                plan = build_execution_plan(
                    models=models, tasks=tasks, tiers=["lite", "full"], split="smoke",
                    output_root=out_root, data_root=data_root,
                )

                seen_cmds: list[list[str]] = []
                seen_envs: list[dict[str, str]] = []

                def fake_subproc(cmd, *, cwd=None, env=None, check=False):
                    seen_cmds.append(list(cmd))
                    seen_envs.append(dict(env or {}))
                    if len(cmd) >= 2 and cmd[1].endswith("warmup_serving.py"):
                        Path(cmd[cmd.index("--output") + 1]).write_text("{}", encoding="utf-8")
                    elif len(cmd) >= 2 and cmd[1].endswith("check_model_harness.py"):
                        Path(cmd[cmd.index("--output") + 1]).mkdir(parents=True, exist_ok=True)
                    elif len(cmd) >= 2 and cmd[1].endswith("run_benchmark.py"):
                        out_dir = Path(cmd[cmd.index("--output") + 1])
                        if "--resume" not in cmd:
                            self.assertFalse(out_dir.exists())
                            out_dir.mkdir(parents=True)
                        (out_dir / "launch.json").write_text(
                            json.dumps({
                                "split": "smoke",
                                "selected_tasks": ["scientific_zh"],
                                "concurrency": 1,
                                "model_key": "deepseek-reasoner-mock",
                            }),
                            encoding="utf-8",
                        )

                def fake_sync(*, staging_split_dir, model_name, model_kind, tasks, tiers, split, output_root, data_root):
                    from dci_bench.runner import cell_dir
                    for task in tasks:
                        for tier in tiers:
                            cdir = cell_dir(output_root, model_name, split, task.name, tier)
                            cdir.mkdir(parents=True, exist_ok=True)
                            (cdir / "predictions.jsonl").write_text("", encoding="utf-8")
                            (cdir / "summary.json").write_text(json.dumps({"model": model_name}), encoding="utf-8")
                            (cdir / "_COMPLETE").write_text("{}", encoding="utf-8")

                with (
                    patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=fake_subproc),
                    patch("dci_bench.runner.subprocess.run", side_effect=fake_subproc),
                    patch("dci_bench.runner._sync_llm_run_into_cells", side_effect=fake_sync),
                ):
                    execute_plan(plan, models=models, tasks=tasks, concurrency=1)

                staging = out_root / "_staging" / "deepseek-reasoner-mock" / "smoke-scientific_zh"
                self.assertTrue((staging / "backend.json").is_file())
                self.assertNotIn("sk-mock-secret-999", (staging / "backend.json").read_text(encoding="utf-8"))
                self.assertTrue((staging / "api-preflight" / "_PASSED.json").is_file())
                self.assertTrue(any("warmup_serving.py" in " ".join(c) for c in seen_cmds))
                self.assertTrue(any("check_model_harness.py" in " ".join(c) for c in seen_cmds))
                bm_env = seen_envs[-1]
                self.assertEqual(bm_env["DCI_API_KEY"], "sk-mock-secret-999")
                self.assertIn("node_bridge_fetch_timeout.mjs", bm_env["NODE_OPTIONS"])
                self.assertIn("127.0.0.1", bm_env["NO_PROXY"])

                # Simulate interrupted resume (force=True in plan=False, remove _COMPLETE on one cell):
                seen_cmds.clear()
                force_cell = out_root / "deepseek-reasoner-mock" / "smoke" / "scientific_zh" / "full" / "_COMPLETE"
                force_cell.unlink()
                plan_resume = build_execution_plan(
                    models=models, tasks=tasks, tiers=["lite", "full"], split="smoke",
                    output_root=out_root, data_root=data_root,
                )
                with (
                    patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=fake_subproc),
                    patch("dci_bench.runner.subprocess.run", side_effect=fake_subproc),
                    patch("dci_bench.runner._sync_llm_run_into_cells", side_effect=fake_sync),
                ):
                    execute_plan(plan_resume, models=models, tasks=tasks, concurrency=1)
                self.assertFalse(any("warmup_serving.py" in " ".join(c) for c in seen_cmds))
                self.assertTrue(any("--resume" in c for c in seen_cmds))

                # Also verify check_api_model.py --dry-run never prints the API key.
                dry = subprocess.check_output(
                    [sys.executable, str(REPO_ROOT / "scripts" / "serving" / "check_api_model.py"),
                     "--model", "deepseek-reasoner-mock", "--dry-run"],
                    cwd=REPO_ROOT,
                    env=os.environ,
                    text=True,
                )
                self.assertNotIn("sk-mock-secret-999", dry)
                self.assertEqual(json.loads(dry)["model_key"], "deepseek-reasoner-mock")

    def test_openai_responses_gpt6_warmup_and_inspect_gpt6_reasoning(self):
        captured: list[tuple[str, dict]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                captured.append((self.path, body))
                if body.get("tools"):
                    tc = body.get("tool_choice")
                    named = isinstance(tc, dict) and tc.get("type") == "function"
                    name = "read" if named else "bash"
                    args = {"path": "/workspace/corpus/__warmup__.md"} if named else {"command": "printf warmup"}
                    output = [
                        {
                            "id": "fc_1",
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": name,
                            "arguments": json.dumps(args),
                            "status": "completed",
                        }
                    ]
                else:
                    output = [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                        }
                    ]
                raw = json.dumps({
                    "id": "resp_1",
                    "object": "response",
                    "created_at": 0,
                    "status": "completed",
                    "model": "gpt-6-luna",
                    "output": output,
                    "usage": {
                        "input_tokens": 20,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 5,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 25,
                    },
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = Path(tmp) / "local.json"
                _write_api_config(cfg, f"http://127.0.0.1:{server.server_port}/v1")
                with patch.dict(os.environ, {"DCI_API_CONFIG": str(cfg)}):
                    os.environ.pop("DCI_API_KEY", None)
                    runtime = resolve_api_runtime("gpt-6-luna-mock")
                    manifest = runtime.build_backend_manifest()
                self.assertEqual(manifest["backend"]["adapter"], "openai-responses")
                self.assertEqual(manifest["backend"]["version"], "openai-responses-v1")
                manifest_path = Path(tmp) / "backend.json"
                warmup_out = Path(tmp) / "warmup.json"
                write_json_atomic(manifest_path, manifest)

                env = dict(
                    os.environ,
                    DCI_PROTOCOL_PROFILE="document-pool-v2-lite",
                    DCI_API_KEY=runtime.api_key,
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                subprocess.check_call(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "serving" / "warmup_serving.py"),
                        "--backend-manifest", str(manifest_path),
                        "--concurrency", "1",
                        "--rounds", "1",
                        "--output", str(warmup_out),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                )
                warmup = json.loads(warmup_out.read_text(encoding="utf-8"))
                self.assertEqual(warmup["completed_requests"], 3)
                self.assertEqual(len(captured), 3)
                self.assertTrue(all(path == "/v1/responses" for path, _ in captured))
                self.assertEqual(captured[0][1]["reasoning"], {"effort": "high"})
                self.assertEqual(captured[0][1]["tools"][0]["strict"], False)
                self.assertEqual(captured[1][1]["tool_choice"], {"type": "function", "name": "read"})
                self.assertIs(captured[0][1]["store"], False)

                # Also verify inspect_local_runtime.activate() enables gpt-6+ reasoning options cleanly.
                tools_dir = Path(tmp) / "inspect-tools"
                code = """
import asyncio, json, sys
from pathlib import Path
from inspect_ai.model import GenerateConfig, get_model
from scripts.eval.inspect_local_runtime import activate, prepare
from dci_bench.backends.adapters import inspect_model_kwargs
from dci_bench.backends.manifest import load_backend_manifest, inspect_generation_kwargs

prepare(Path(sys.argv[1]))
activate(Path(sys.argv[1]))
m = load_backend_manifest(Path(sys.argv[2]))
ikw = inspect_model_kwargs(m["backend"], m["model"], api_key="sk-mock", disable_retries=True)
gkw = inspect_generation_kwargs(m["backend"])
async def run():
    async with get_model(ikw["model"], base_url=ikw["model_base_url"], **ikw["model_args"]) as model:
        has_opts = model.api.has_reasoning_options()
        is_plus = model.api.is_gpt_5_plus()
        out = await model.generate("Say ok", config=GenerateConfig(**gkw))
        return has_opts, is_plus, out.completion, out.usage.total_tokens
print(json.dumps(asyncio.run(run())))
"""
                lib_dir = str(Path(sys.executable).resolve().parents[1] / "lib")
                sub_env = dict(
                    os.environ,
                    DCI_PROTOCOL_PROFILE="document-pool-v2-lite",
                    LD_LIBRARY_PATH=lib_dir,
                    NO_PROXY="127.0.0.1,localhost",
                    no_proxy="127.0.0.1,localhost",
                )
                out = subprocess.check_output(
                    [sys.executable, "-B", "-c", code, str(tools_dir), str(manifest_path)],
                    cwd=REPO_ROOT,
                    env=sub_env,
                    text=True,
                )
                has_opts, is_plus, completion, total_tokens = json.loads(out)
                self.assertTrue(has_opts)
                self.assertTrue(is_plus)
                self.assertEqual(completion, "ok")
                self.assertEqual(total_tokens, 25)
                self.assertEqual(captured[-1][0], "/v1/responses")
                self.assertEqual(captured[-1][1]["reasoning"], {"effort": "high"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_run_benchmark_build_plan_slices_max_queries_and_tiers(self):
        from tests.runner.test_resume_source_drift import _make_suite

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("dci_bench.data.suite.audit_suite"),
            patch.object(run_benchmark, "verify_runtime_config", return_value=None),
            patch.object(run_benchmark, "runtime_identity_payload", return_value=None),
        ):
            root = Path(tmp)
            _make_suite(root, ready=("scientific_zh",))
            backend_path = root / "backend.json"
            manifest = build_api_manifest(
                model_key="fixture",
                served_model_name="fixture-v1",
                provider="deepseek",
                revision="v1",
                base_url="https://example.test/v1",
                thinking_policy={"mode": "native_enabled", "evidence": "synthetic"},
            )
            write_json_atomic(backend_path, manifest)

            plan = run_benchmark.build_plan(
                root,
                split="dev",
                concurrency=4,
                backend_path=backend_path,
                tasks="scientific_zh",
                tiers=["lite"],
                max_queries=5,
            )
            self.assertEqual(plan["max_queries"], 5)
            self.assertTrue(plan["debug_subset"])
            self.assertFalse(plan["complete_scope"])
            self.assertEqual(plan["selected_tiers"], ["lite"])
            self.assertEqual(len(plan["jobs"]), 1)
            self.assertEqual(plan["jobs"][0]["tier"], "lite")
            self.assertEqual(len(plan["jobs"][0]["query_ids"]), 5)
            self.assertEqual(plan["execution_count"], 5)

            with self.assertRaisesRegex(ValueError, "exceeds smoke split size"):
                run_benchmark.build_plan(
                    root,
                    split="smoke",
                    concurrency=1,
                    backend_path=backend_path,
                    tasks="scientific_zh",
                    max_queries=5,
                )

    def test_runner_and_cli_max_queries_debug_flow_cost_and_isolation(self):
        from tests.runner.test_cell_runner import CellRunnerTest

        helper = CellRunnerTest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = helper._make_fake_data_root(root / "data", "scientific_zh")
            out_root = root / "runs"
            cfg_path = root / "local.json"
            _write_api_config(cfg_path, "https://api.openai.com/v1")
            prices_path = root / "prices.json"
            prices_path.write_text(
                json.dumps(
                    {
                        "model_key": "gpt-6-luna-mock",
                        "as_of": "2026-12-07",
                        "source": "unit-test",
                        "currency": "CNY",
                        "input_per_million": 10.0,
                        "output_per_million": 40.0,
                        "cache_read_per_million": 2.5,
                        "cache_write_per_million": 0.0,
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"DCI_API_CONFIG": str(cfg_path)}):
                os.environ.pop("DCI_API_KEY", None)
                models = [get_model("gpt-6-luna-mock")]
                from dci_bench.tasks.document import resolve_tasks
                tasks = resolve_tasks("scientific_zh", data_root=data_root)

                with self.assertRaisesRegex(ValueError, "only supported for api_llm"):
                    build_execution_plan(
                        models=[get_model("BM25")],
                        tasks=tasks,
                        tiers=["lite"],
                        split="dev",
                        output_root=out_root,
                        data_root=data_root,
                        max_queries=5,
                    )

                seen_cmds: list[list[str]] = []

                def fake_subproc(cmd, *, cwd=None, env=None, check=False):
                    seen_cmds.append(list(cmd))
                    if len(cmd) >= 2 and cmd[1].endswith("warmup_serving.py"):
                        Path(cmd[cmd.index("--output") + 1]).write_text("{}", encoding="utf-8")
                    elif len(cmd) >= 2 and cmd[1].endswith("check_model_harness.py"):
                        Path(cmd[cmd.index("--output") + 1]).mkdir(parents=True, exist_ok=True)
                    elif len(cmd) >= 2 and cmd[1].endswith("run_benchmark.py"):
                        out_dir = Path(cmd[cmd.index("--output") + 1])
                        self.assertNotIn("--resume", cmd)
                        self.assertFalse(out_dir.exists())
                        out_dir.mkdir(parents=True)
                        max_q = int(cmd[cmd.index("--max-queries") + 1])
                        tier = cmd[cmd.index("--tiers") + 1] if "--tiers" in cmd else "lite"
                        samples_summary = []
                        for idx in range(max_q):
                            qid = f"q_{idx}"
                            res_path = out_dir / f"{qid}.result.json"
                            res_path.write_text(
                                json.dumps(
                                    {
                                        "status": "ok",
                                        "valid_output": True,
                                        "ranked_doc_ids": ["d000001", "d000002"],
                                        "failure": None,
                                    }
                                ),
                                encoding="utf-8",
                            )
                            samples_summary.append(
                                {
                                    "task_id": "scientific_zh",
                                    "tier": tier,
                                    "query_id": qid,
                                    "valid": True,
                                    "metrics": {"f1_at_10": 0.5, "ndcg_at_10": 0.75, "recall_at_10": 0.8, "returned_k": 2},
                                    "usage": {
                                        "available": True,
                                        "input_tokens": 1000,
                                        "cache_read_tokens": 200,
                                        "cache_write_tokens": 0,
                                        "output_tokens": 100,
                                        "total_tokens": 1100,
                                    },
                                    "wall_seconds": 4.2,
                                    "failure": None,
                                    "result_path": str(res_path),
                                }
                            )
                        write_json_atomic(
                            out_dir / "summary.json",
                            {
                                "elapsed_seconds": 12.5,
                                "samples": samples_summary,
                                "cost_reporting": {
                                    "availability": "complete",
                                    "accounted_cost_cny": 0.0625,
                                    "price_quote": {"currency": "CNY"},
                                },
                                "cost_basis": ["provider_usage_times_pinned_quote"],
                            },
                        )

                with (
                    patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=fake_subproc),
                    patch("dci_bench.runner.subprocess.run", side_effect=fake_subproc),
                ):
                    rc = cli.main(
                        [
                            "--model", "gpt-6-luna-mock",
                            "--tasks", "scientific_zh",
                            "--split", "dev",
                            "--tiers", "lite",
                            "--max-queries", "5",
                            "--data-root", str(data_root),
                            "--output-root", str(out_root),
                            "--prices", str(prices_path),
                            "--execute",
                        ]
                    )
                self.assertEqual(rc, 0)
                bm_cmd = [c for c in seen_cmds if len(c) >= 2 and c[1].endswith("run_benchmark.py")][-1]
                self.assertIn("--max-queries", bm_cmd)
                self.assertEqual(bm_cmd[bm_cmd.index("--max-queries") + 1], "5")
                self.assertEqual(bm_cmd[bm_cmd.index("--tiers") + 1], "lite")
                self.assertNotIn("--resume", bm_cmd)

                # Official cell tree must remain untouched.
                self.assertFalse((out_root / "gpt-6-luna-mock").exists())
                self.assertTrue((out_root / "_debug" / "gpt-6-luna-mock" / "_preflight" / "_PASSED.json").is_file())
                debug_files = list((out_root / "_debug" / "gpt-6-luna-mock").glob("*/debug-summary.json"))
                self.assertEqual(len(debug_files), 1)
                report = json.loads(debug_files[0].read_text(encoding="utf-8"))
                self.assertTrue(report["debug_only"])
                self.assertFalse(report["writes_official_cells"])
                self.assertEqual(report["completed"], 5)
                self.assertEqual(report["usage_totals"]["input_tokens"], 5000)
                self.assertEqual(report["usage_totals"]["output_tokens"], 500)
                self.assertEqual(report["usage_totals"]["total_tokens"], 5500)
                self.assertAlmostEqual(report["cost"]["cost_cny"], 0.0625)
                self.assertEqual(report["extrapolated_test_estimates"]["one_task_single_tier_50q"]["total_tokens"], 55000)
                self.assertAlmostEqual(report["extrapolated_test_estimates"]["one_task_single_tier_50q"]["cost_cny"], 0.625)

                # Second debug run reuses cached _debug/<model>/_preflight without re-running warmup/harness.
                seen_cmds.clear()
                with (
                    patch("dci_bench.backends.api_preflight.subprocess.run", side_effect=fake_subproc),
                    patch("dci_bench.runner.subprocess.run", side_effect=fake_subproc),
                ):
                    rc2 = cli.main(
                        [
                            "--model", "gpt-6-luna-mock",
                            "--tasks", "scientific_zh",
                            "--split", "dev",
                            "--tiers", "lite",
                            "--max-queries", "3",
                            "--data-root", str(data_root),
                            "--output-root", str(out_root),
                            "--execute",
                        ]
                    )
                self.assertEqual(rc2, 0)
                self.assertFalse(any("warmup_serving.py" in " ".join(c) for c in seen_cmds))

    def test_remote_api_circuit_breaker_leaves_transport_failures_unsealed_for_resume(self):
        import argparse
        from types import SimpleNamespace
        from dci_bench.backends.adapters import ADAPTERS
        from dci_bench.protocol.contracts import BENCHMARK_CONTRACT_VERSION
        from dci_bench.results import incremental, document_runner
        from dci_bench.results.protocol import sample_directory_name
        from tests.models.test_backend_adapters import FixtureAdapter

        # 1. Classification unit checks
        for error_name in ("RateLimitError", "InternalServerError"):
            with self.subTest(upstream_error=error_name):
                self.assertTrue(
                    document_runner.is_remote_api_transport_failure(
                        {
                            "kind": "agent_error",
                            "message": f'RetryError[<Future state=finished raised {error_name}>]',
                        }
                    )
                )
        self.assertTrue(
            document_runner.is_remote_api_transport_failure(
                {
                    "kind": "agent_error",
                    "message": '{"error":{"message":"RetryError[<Future raised APIConnectionError>]","type":"invalid_request_error"}}',
                }
            )
        )
        self.assertTrue(
            document_runner.is_remote_api_transport_failure(
                {"kind": "infrastructure_error", "message": "httpx.ConnectError: All connection attempts failed"}
            )
        )
        self.assertFalse(
            document_runner.is_remote_api_transport_failure(
                {"kind": "invalid_json", "message": "final answer did not match DCI ranked_doc_ids JSON schema"}
            )
        )
        self.assertFalse(
            document_runner.is_remote_api_transport_failure(
                {"kind": "timeout", "message": "sample timed out"}
            )
        )
        self.assertFalse(
            document_runner.is_remote_api_transport_failure(
                {"kind": "agent_error", "message": "HTTP 400 invalid_request_error"}
            )
        )

        metrics_payload = {
            f"{family}_at_{cutoff}": 1.0
            for family in ("recall", "f1", "ndcg")
            for cutoff in (1, 3, 5, 10, 20)
        }
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(ADAPTERS, {"fixture-native": FixtureAdapter()}),
            patch.object(document_runner, "load_backend_manifest") as mock_load_manifest,
        ):
            root = Path(temporary)
            metadata = root / "metadata" / "LLMPublicHealthQA"
            metadata.mkdir(parents=True)
            (metadata / "queries.jsonl").write_text(
                "\n".join(json.dumps({"_id": qid, "text": f"query {qid}"}) for qid in ("Q1", "Q2")) + "\n",
                encoding="utf-8",
            )
            (metadata / "qrels.json").write_text(
                json.dumps({"Q1": {"D1": 1}, "Q2": {"D1": 1}}) + "\n",
                encoding="utf-8",
            )
            (metadata / "manifest.json").write_text(
                json.dumps(
                    {
                        "task": "LLMPublicHealthQA",
                        "dataset": "mteb/llm-eval-public-health-qa",
                        "revision": "b05938525381",
                        "resolved_revision": "b05938525381-resolved",
                        "corpus_hash": "a" * 64,
                        "source_parquet_hash": "b" * 64,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            backend = build_api_manifest(
                model_key="gpt-6-luna-cb",
                served_model_name="gpt-6-luna",
                provider="openai",
                revision="gpt-6-luna",
                base_url="http://127.0.0.1:1",
                thinking_policy={"mode": "not_supported", "evidence": "synthetic fixture"},
                context_length=32768,
                adapter="fixture-native",
                transport_version="fixture-native-v1",
            )
            backend_path = root / "backend.json"
            write_json_atomic(backend_path, backend)
            mock_load_manifest.return_value = backend

            seen_pending: list[list[str]] = []

            def write_staged_sample(output_dir: Path, qid: str, *, valid: bool, failure_msg: str | None = None):
                sdir = output_dir / sample_directory_name(qid)
                sdir.mkdir(parents=True, exist_ok=True)
                usage_summary = {
                    "available": valid,
                    "input_tokens": 10 if valid else 0,
                    "output_tokens": 5 if valid else 0,
                    "total_tokens": 15 if valid else 0,
                    "turns": 1 if valid else 0,
                }
                final_payload = {
                    "contract_version": BENCHMARK_CONTRACT_VERSION,
                    "valid_output": valid,
                    "failure_reason": failure_msg,
                    "failure": ({"kind": "agent_error", "message": failure_msg} if not valid else None),
                    "ranked_doc_ids": ["D1"] if valid else [],
                    "agent_steps": 1,
                    "tool_calls": 0,
                    "repair_attempts": 0,
                    "repair_reasons": [],
                    "usage_summary": usage_summary,
                    "inspect_sandbox": "local",
                    "tool_sandbox": "bubblewrap",
                }
                (sdir / "final.json").write_text(json.dumps(final_payload), encoding="utf-8")
                (sdir / "trace.json").write_text(
                    json.dumps({"events": [], "messages": [], "usage_summary": usage_summary, "usage_by_turn": []}),
                    encoding="utf-8",
                )
                raw_usage = SimpleNamespace(
                    input_tokens=10,
                    output_tokens=5,
                    total_tokens=15,
                    input_tokens_cache_read=None,
                    input_tokens_cache_write=None,
                )
                return SimpleNamespace(
                    id=qid,
                    model_usage=({"fixture-native/gpt-6-luna": raw_usage} if valid else {}),
                    scores={"dci_retrieval_scorer": SimpleNamespace(value=metrics_payload)},
                    started_at="2026-12-07T00:00:00Z",
                    completed_at="2026-12-07T00:00:02Z",
                    total_time=2.0,
                    working_time=1.5,
                    error=None,
                )

            def eval_q1_ok_q2_rate_limit(task, **kwargs):
                seen_pending.append(list(task["query_ids"]))
                out_dir = Path(task["output_dir"])
                s1 = write_staged_sample(out_dir, "Q1", valid=True)
                s2 = write_staged_sample(
                    out_dir,
                    "Q2",
                    valid=False,
                    failure_msg='{"error":{"message":"RetryError[<Future raised RateLimitError>]","type":"invalid_request_error"}}',
                )
                hook = incremental.IncrementalPublicationHook()
                pub = incremental._ACTIVE_PUBLICATION.get()
                if pub is not None:
                    asyncio.run(hook.on_sample_end(SimpleNamespace(sample=s1)))
                    asyncio.run(hook.on_sample_end(SimpleNamespace(sample=s2)))
                log_path = Path(kwargs["log_dir"]) / "batch1.eval"
                log_path.write_text("inspect-log", encoding="utf-8")
                return [SimpleNamespace(location=str(log_path), samples=[s1, s2])]

            args_init = argparse.Namespace(
                model_key="gpt-6-luna-cb",
                task="LLMPublicHealthQA",
                backend_manifest=backend_path,
                metadata_root=root / "metadata",
                workspace_root=root / "workspaces",
                results_root=root / "results",
                metric_ks=[1, 3, 5, 10, 20],
                bridge_port=13131,
                max_concurrency=1,
                api_key="SECRET_TEST_KEY",
                run_id="cb-run",
                resume_run=None,
                backend_artifact=[],
            )
            audit = {
                "dci_bench": {"revision": "r1", "dirty": False, "diff_fingerprint": "1" * 64, "audit_unavailable": False},
                "pi": {"revision": "p1", "dirty": False, "diff_fingerprint": "2" * 64, "audit_unavailable": False},
                "inspect_version": "0.3.260",
                "source_tree_fingerprint": "3" * 64,
                "environment": {},
            }
            orig_protocol_contract = document_runner.protocol_contract

            def v2_lite_contract(*, task_name: str, task_instruction: str = ""):
                payload = dict(orig_protocol_contract(task_name=task_name, task_instruction=task_instruction))
                payload["protocol_profile"] = "document-pool-v2-lite"
                return payload

            with (
                patch.object(document_runner, "code_audit", return_value=audit),
                patch.object(document_runner, "protocol_contract", side_effect=v2_lite_contract),
            ):
                with self.assertRaises(document_runner.RemoteApiConnectionAborted):
                    document_runner.execute_document_run(
                        args_init,
                        selected_query_ids=["Q1", "Q2"],
                        inspect_eval_fn=eval_q1_ok_q2_rate_limit,
                        task_factory=lambda **kw: kw,
                    )

            run_dir = root / "results" / "gpt-6-luna-cb" / "LLMPublicHealthQA" / "runs" / "cb-run"
            self.assertTrue((run_dir / sample_directory_name("Q1") / "_COMPLETE").is_file())
            self.assertFalse((run_dir / sample_directory_name("Q2")).exists())
            self.assertFalse((run_dir / "task-result.json").exists())
            self.assertFalse((run_dir / "_COMPLETE").exists())

            # Resume recovers Q2 only and seals the batch cleanly.
            def eval_resume_q2_ok(task, **kwargs):
                seen_pending.append(list(task["query_ids"]))
                out_dir = Path(task["output_dir"])
                samples = [write_staged_sample(out_dir, qid, valid=True) for qid in task["query_ids"]]
                hook = incremental.IncrementalPublicationHook()
                pub = incremental._ACTIVE_PUBLICATION.get()
                if pub is not None:
                    for s in samples:
                        asyncio.run(hook.on_sample_end(SimpleNamespace(sample=s)))
                log_path = Path(kwargs["log_dir"]) / "batch2.eval"
                log_path.write_text("inspect-log", encoding="utf-8")
                return [SimpleNamespace(location=str(log_path), samples=samples)]

            args_resume = argparse.Namespace(**{**vars(args_init), "run_id": None, "resume_run": "cb-run"})
            with (
                patch.object(document_runner, "code_audit", return_value=audit),
                patch.object(document_runner, "protocol_contract", side_effect=v2_lite_contract),
            ):
                resumed = document_runner.execute_document_run(
                    args_resume,
                    selected_query_ids=["Q1", "Q2"],
                    inspect_eval_fn=eval_resume_q2_ok,
                    task_factory=lambda **kw: kw,
                )
            self.assertEqual(seen_pending, [["Q1", "Q2"], ["Q2"]])
            self.assertEqual(resumed.valid_samples, 2)
            self.assertEqual(resumed.invalid_samples, 0)
            self.assertTrue((run_dir / "_COMPLETE").is_file())

            # Non-transport failure (e.g. schema error) must still seal normally without aborting.
            def eval_non_transport_fail(task, **kwargs):
                out_dir = Path(task["output_dir"])
                s1 = write_staged_sample(
                    out_dir,
                    "Q1",
                    valid=False,
                    failure_msg="final answer did not match DCI ranked_doc_ids JSON schema",
                )
                s2 = write_staged_sample(out_dir, "Q2", valid=True)
                hook = incremental.IncrementalPublicationHook()
                pub = incremental._ACTIVE_PUBLICATION.get()
                if pub is not None:
                    asyncio.run(hook.on_sample_end(SimpleNamespace(sample=s1)))
                    asyncio.run(hook.on_sample_end(SimpleNamespace(sample=s2)))
                log_path = Path(kwargs["log_dir"]) / "batch3.eval"
                log_path.write_text("inspect-log", encoding="utf-8")
                return [SimpleNamespace(location=str(log_path), samples=[s1, s2])]

            args_normal_fail = argparse.Namespace(**{**vars(args_init), "run_id": "non-transport-run"})
            with (
                patch.object(document_runner, "code_audit", return_value=audit),
                patch.object(document_runner, "protocol_contract", side_effect=v2_lite_contract),
            ):
                normal_fail_exec = document_runner.execute_document_run(
                    args_normal_fail,
                    selected_query_ids=["Q1", "Q2"],
                    inspect_eval_fn=eval_non_transport_fail,
                    task_factory=lambda **kw: kw,
                )
            self.assertEqual(normal_fail_exec.valid_samples, 1)
            self.assertEqual(normal_fail_exec.invalid_samples, 1)
            run_dir_nf = root / "results" / "gpt-6-luna-cb" / "LLMPublicHealthQA" / "runs" / "non-transport-run"
            self.assertTrue((run_dir_nf / sample_directory_name("Q1") / "_COMPLETE").is_file())
            self.assertTrue((run_dir_nf / "_COMPLETE").is_file())


if __name__ == "__main__":
    unittest.main()
