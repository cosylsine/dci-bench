"""Names for readers. Run directories and API requests keep the configured keys."""

from __future__ import annotations

import re

# Historical labels also have to work when the original config is absent.
_RELAY_SUFFIX = re.compile(
    r"(?<=[a-z0-9])-(?:tokenplus(?:-\d+)?|wx|sudocode)(?=(?:-(?:low|medium|high|max))?(?![a-z0-9_-]))",
    re.IGNORECASE,
)


def display_model_names(text: str) -> str:
    """Normalize archived model names in reader-facing text and chart labels."""
    text = _RELAY_SUFFIX.sub("", text)
    # WX used a hyphen for the decimal point and a numeric upstream model ID.
    text = text.replace("deepseek-v4-1-flash-", "deepseek-v4.1-flash-")
    text = text.replace("DeepSeek V4.1 Flash 1017 High", "deepseek-v4.1-flash-1017-high")
    # The original DeepSeek and merged GLM runs used high without a suffix.
    return re.sub(r"\b(deepseek-v4\.1-flash-(?:1017|1214)|glm-5\.3-flash)(?![\w-])", r"\1-high", text)


def display_model_name(key: str, endpoint: str = "") -> str:
    """A configured suffix is the endpoint key, not the upstream API model ID."""
    if endpoint:
        key = key.removesuffix(f"-{endpoint}")
    return display_model_names(key)
