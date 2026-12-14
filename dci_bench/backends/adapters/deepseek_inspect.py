"""Stream DeepSeek tool calls without the SDK's strict-tool auto-parsing."""

from typing import Any

from inspect_ai.model import GenerateConfig, modelapi
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI
from openai.lib.streaming.chat._completions import ChatCompletionStreamState
from openai.types.chat import ChatCompletion, ChatCompletionChunk

DEEPSEEK_INSPECT_PROVIDER = "dci-deepseek"


@modelapi(name=DEEPSEEK_INSPECT_PROVIDER)
class DeepSeekChatAPI(OpenAICompatibleAPI):
    async def _generate_completion(self, request: dict[str, Any],
                                   config: GenerateConfig) -> ChatCompletion:
        if not (self.stream or self.should_stream(config)):
            return await super()._generate_completion(request, config)
        request = dict(request, stream=True)
        request.setdefault("stream_options", {"include_usage": True})
        # WX sends one complete JSON data record per line, without SSE blank
        # separators. Read those records directly and reuse SDK chunk assembly.
        # Inspect parses arguments, so the SDK needs no strict auto-parse tools.
        state = ChatCompletionStreamState()
        async with self.client.chat.completions.with_streaming_response.create(**request) as response:
            async for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                state.handle_chunk(ChatCompletionChunk.model_validate_json(payload))
        return state.current_completion_snapshot
