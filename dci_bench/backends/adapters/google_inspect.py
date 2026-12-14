"""Preserve Gemini tool signatures at Inspect's provider conversion boundary."""

from copy import deepcopy
from typing import Any

from inspect_ai.model import ChatMessage, ChatCompletionChoice, GenerateConfig, modelapi
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI
from inspect_ai.tool import ToolInfo
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

GOOGLE_INSPECT_PROVIDER = "dci-google"


@modelapi(name=GOOGLE_INSPECT_PROVIDER)
class GoogleChatAPI(OpenAICompatibleAPI):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Inspect's agent bridge reconstructs assistant messages without metadata.
        # Retain provider extras by the original tool-call ID for those requests.
        self._tool_extra_content: dict[str, Any] = {}

    def completion_params(self, config: GenerateConfig, tools: bool) -> dict[str, Any]:
        params = super().completion_params(config, tools)
        # Pi sends seed=0 even when the manifest leaves it unset. Inspect's
        # bridge retains that default; Google's compatible endpoint rejects it.
        # Explicit manifest seeds are rejected by GoogleChatAdapter.
        params.pop("seed", None)
        return params

    def chat_choices_from_completion(self, completion: ChatCompletion,
                                     tools: list[ToolInfo]) -> list[ChatCompletionChoice]:
        choices = super().chat_choices_from_completion(completion, tools)
        for source, choice in zip(sorted(completion.choices, key=lambda item: item.index), choices):
            extras = {}
            for call in source.message.tool_calls or []:
                extra_content = (call.model_extra or {}).get("extra_content")
                if extra_content is not None:
                    extras[call.id] = deepcopy(extra_content)
            if extras:
                choice.message.metadata = {
                    **(choice.message.metadata or {}),
                    "google_tool_extra_content": extras,
                }
                self._tool_extra_content.update(extras)
        return choices

    async def messages_to_openai(self, input: list[ChatMessage]) -> list[ChatCompletionMessageParam]:
        messages = await super().messages_to_openai(input)
        for source, message in zip(input, messages):
            extras = (source.metadata or {}).get("google_tool_extra_content", {})
            for call in message.get("tool_calls", []):
                extra_content = extras.get(call["id"], self._tool_extra_content.get(call["id"]))
                if extra_content is not None:
                    call["extra_content"] = deepcopy(extra_content)
        return messages
