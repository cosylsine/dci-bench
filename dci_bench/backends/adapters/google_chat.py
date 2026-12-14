"""Google's OpenAI-compatible chat transport with thought-signature replay."""

from collections.abc import Mapping
from typing import Any

from .openai_chat import OpenAIChatAdapter


class GoogleChatAdapter(OpenAIChatAdapter):
    def thinking_body(self, backend: Mapping[str, Any], generation: Mapping[str, Any]) -> dict:
        if generation.get("seed") is not None:
            raise ValueError("Google Gemini OpenAI-compatible API does not support seed; leave seed unset")
        return super().thinking_body(backend, generation)

    def inspect_kwargs(self, backend: Mapping[str, Any], model: Mapping[str, Any], *,
                       api_key: str, disable_retries: bool) -> dict:
        # Keep Inspect optional for config loading and HTTP-only warmup.
        from .google_inspect import GOOGLE_INSPECT_PROVIDER

        kwargs = super().inspect_kwargs(
            backend, model, api_key=api_key, disable_retries=disable_retries,
        )
        kwargs["model"] = f"{GOOGLE_INSPECT_PROVIDER}/google/{model['served_model_name']}"
        return kwargs
