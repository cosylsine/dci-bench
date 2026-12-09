"""OpenAI Responses API (/v1/responses) backend transport and parameter mapping."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
from typing import Any
from urllib.parse import urlsplit
from urllib.request import Request

from .openai_chat import OpenAIChatAdapter


class OpenAIResponsesAdapter:
    """BackendAdapter for OpenAI native `/v1/responses` endpoints."""

    def validate(self, backend: Mapping[str, Any]) -> None:
        if backend.get("kind") != "remote_api" or backend.get("version") != "openai-responses-v1":
            raise ValueError("remote backend must use the supported OpenAI Responses transport")

    def thinking_body(self, backend: Mapping[str, Any], generation: Mapping[str, Any]) -> dict:
        return OpenAIChatAdapter().thinking_body(backend, generation)

    def generation_kwargs(self, generation: Mapping[str, Any], thinking: dict) -> dict:
        kwargs: dict[str, Any] = {}
        extra_body = deepcopy(thinking) if thinking else {}
        effort = extra_body.pop("reasoning_effort", generation.get("reasoning_effort"))
        if isinstance(effort, str) and effort.strip() and effort.strip().lower() not in {"none", "off"}:
            kwargs["reasoning_effort"] = effort.strip().lower()
            kwargs["reasoning_summary"] = "none"

        if generation.get("temperature") is not None:
            kwargs["temperature"] = generation["temperature"]
        if generation.get("top_p") is not None:
            kwargs["top_p"] = generation["top_p"]
        if generation.get("max_tokens") is not None:
            kwargs["max_tokens"] = generation["max_tokens"]

        parallel_tool_calls = (
            generation.get("parallel_tool_calls")
            if "parallel_tool_calls" in generation
            else False
        )
        if parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = parallel_tool_calls

        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    def inspect_kwargs(
        self,
        backend: Mapping[str, Any],
        model: Mapping[str, Any],
        *,
        api_key: str,
        disable_retries: bool,
    ) -> dict[str, Any]:
        model_args: dict[str, Any] = {
            "api_key": api_key,
            "responses_api": True,
            "responses_store": False,
        }
        http_max_retries = backend.get("http_max_retries")
        if (
            backend.get("kind") == "remote_api"
            and isinstance(http_max_retries, int)
            and not isinstance(http_max_retries, bool)
            and http_max_retries > 0
        ):
            model_args["max_retries"] = http_max_retries
        elif disable_retries:
            model_args["max_retries"] = 0
        return {
            "model": model.get("inspect_model") or f"openai/{model['served_model_name']}",
            "model_base_url": backend.get("base_url"),
            "model_args": model_args,
        }

    def warmup_request(self, base_url: str, body: dict, api_key: str | None) -> Request:
        value = base_url.rstrip("/")
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base URL must be an absolute http(s) URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("base URL must not contain credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("base URL must not contain a query or fragment")
        url = value if value.endswith("/responses") else f"{value}/responses"

        payload: dict[str, Any] = {
            "model": body["model"],
            "store": False,
            "input": [
                {"role": message["role"], "content": message["content"]}
                for message in body.get("messages", [])
            ],
        }
        reasoning_effort = body.get("reasoning_effort")
        if (
            isinstance(reasoning_effort, str)
            and reasoning_effort.strip()
            and reasoning_effort.strip().lower() not in {"none", "off"}
        ):
            payload["reasoning"] = {"effort": reasoning_effort.strip().lower()}

        tools = body.get("tools")
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description", ""),
                    "parameters": tool["function"].get("parameters", {}),
                    "strict": False,
                }
                for tool in tools
            ]
            if body.get("parallel_tool_calls") is not None:
                payload["parallel_tool_calls"] = body["parallel_tool_calls"]

        tool_choice = body.get("tool_choice")
        if tool_choice is not None:
            if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
                fn = tool_choice.get("function") or {}
                payload["tool_choice"] = {"type": "function", "name": fn["name"]}
            else:
                payload["tool_choice"] = tool_choice

        if body.get("max_tokens") is not None:
            payload["max_output_tokens"] = body["max_tokens"]
        if "reasoning" not in payload:
            if body.get("temperature") is not None:
                payload["temperature"] = body["temperature"]
            if body.get("top_p") is not None:
                payload["top_p"] = body["top_p"]

        return Request(
            url,
            data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            },
            method="POST",
        )

    def normalize_warmup_response(self, payload: Any) -> Any:
        if not isinstance(payload, dict) or not isinstance(payload.get("output"), list):
            return payload

        tool_calls: list[dict[str, Any]] = []
        text_parts: list[str] = []
        for idx, item in enumerate(payload["output"]):
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "function_call":
                tool_calls.append(
                    {
                        "id": item.get("call_id") or item.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {
                            "name": item.get("name"),
                            "arguments": item.get("arguments"),
                        },
                    }
                )
            elif item_type == "message":
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") in {"output_text", "text"}
                            and isinstance(part.get("text"), str)
                        ):
                            text_parts.append(part["text"])

        status = payload.get("status")
        if status == "incomplete":
            details = payload.get("incomplete_details") or {}
            reason = details.get("reason") if isinstance(details, dict) else None
            if reason == "max_output_tokens":
                finish_reason = "length"
            elif reason == "content_filter":
                finish_reason = "content_filter"
            else:
                finish_reason = "incomplete"
        elif status == "completed":
            finish_reason = "tool_calls" if tool_calls else "stop"
        else:
            finish_reason = str(status) if status is not None else None

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts) if text_parts else None,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls

        raw_usage = payload.get("usage")
        normalized_usage: Any = raw_usage
        if isinstance(raw_usage, dict):
            prompt_tokens = raw_usage.get("input_tokens")
            completion_tokens = raw_usage.get("output_tokens")
            total_tokens = raw_usage.get("total_tokens")
            if (
                total_tokens is None
                and isinstance(prompt_tokens, int)
                and not isinstance(prompt_tokens, bool)
                and isinstance(completion_tokens, int)
                and not isinstance(completion_tokens, bool)
            ):
                total_tokens = prompt_tokens + completion_tokens
            normalized_usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }

        return {
            "id": payload.get("id"),
            "object": "chat.completion",
            "model": payload.get("model"),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": normalized_usage,
        }
