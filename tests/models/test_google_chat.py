"""Gemini signatures must survive Inspect conversion and bridge reconstruction."""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import unittest
from unittest.mock import patch

from dci_bench.backends.adapters import inspect_model_kwargs


class GoogleChatTests(unittest.TestCase):
    def test_tool_signature_reaches_continuation_with_and_without_message_metadata(self):
        from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ChatMessageUser, GenerateConfig, get_model
        from inspect_ai.tool import ToolInfo

        requests = []
        signature = "synthetic-google-signature"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                if body.get("tools"):
                    message = {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "google-call-1", "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                        "extra_content": {"google": {"thought_signature": signature}},
                    }]}
                    finish = "tool_calls"
                else:
                    message = {"role": "assistant", "content": "probe-value"}
                    finish = "stop"
                raw = json.dumps({
                    "id": "google-completion", "object": "chat.completion", "created": 0,
                    "model": "gemini-4-hydrogen",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        kwargs = inspect_model_kwargs(
            {"adapter": "google-chat-completions", "openai_service": "google",
             "base_url": f"http://127.0.0.1:{server.server_port}/v1"},
            {"served_model_name": "gemini-4-hydrogen"}, api_key="sk-mock", disable_retries=True,
        )

        async def run():
            async with get_model(kwargs["model"], base_url=kwargs["model_base_url"], **kwargs["model_args"]) as model:
                user = ChatMessageUser(content="Call lookup, then return its value.")
                tool = ToolInfo(name="lookup", description="Return the probe value.")
                # The real Pi bridge supplies seed=0 despite the API manifest's
                # null seed. It must not escape into Google's provider request.
                cfg = GenerateConfig(seed=0, extra_body={"reasoning_effort": "high"}, max_retries=0)
                first = await model.generate([user], tools=[tool], config=cfg, cache=False)
                result = ChatMessageTool(content="probe-value", tool_call_id=first.message.tool_calls[0].id)
                # Serialized Inspect messages retain metadata; Pi bridge messages do not.
                restored = ChatMessageAssistant.model_validate(first.message.model_dump())
                for assistant in (restored, restored.model_copy(update={"metadata": None})):
                    final = await model.generate([user, assistant, result], config=cfg, cache=False)
                    self.assertEqual(final.completion, "probe-value")

        with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}):
            asyncio.run(run())
        self.assertEqual(len(requests), 3)
        for body in requests:
            self.assertNotIn("seed", body)
        for body in requests[1:]:
            replay = body["messages"][1]["tool_calls"][0]
            self.assertEqual(replay["extra_content"]["google"]["thought_signature"], signature)
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertNotIn("max_tokens", body)
