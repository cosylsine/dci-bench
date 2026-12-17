"""Local remote-API endpoint and model configuration loader for DCI-Bench."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

DEFAULT_BENCH_PYTHON = os.environ.get(
    "DCI_BENCH_PYTHON",
    "/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python",
)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_API_CONFIG_PATH = REPO_ROOT / "configs" / "api" / "local.json"
DEFAULT_API_CONTEXT_LENGTH = 131072
DEFAULT_API_MAX_RETRIES = 4
DEFAULT_API_RETRY_POLICY = "http_rate_limit_transient_max_4"
SUPPORTED_API_PROVIDERS = frozenset({"openai", "dashscope", "deepseek", "zhipu", "google"})
_MODEL_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_RESERVED_EXTRA_BODY_KEYS = frozenset(
    {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "stream",
        "temperature",
        "seed",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "top_p",
        "stop",
        "parallel_tool_calls",
    }
)
_ALLOWED_CONFIG_TOP_KEYS = frozenset({"schema_version", "endpoints", "models"})
_ALLOWED_ENDPOINT_KEYS = frozenset({"base_url", "api_key", "proxy"})
_ALLOWED_MODEL_KEYS = frozenset(
    {
        "endpoint",
        "provider",
        "model_name",
        "thinking_effort",
        "context_length",
        "revision",
        "aliases",
        "temperature",
        "top_p",
        "seed",
        "presence_penalty",
        "parallel_tool_calls",
        "stream",
        "api_mode",
        "extra_body",
        "thinking_budget",
        "prices",
        "max_retries",
    }
)
_OPENAI_EFFORT_VALUES = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})
_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_WARNED_PERMISSIONS: set[Path] = set()


@dataclass(frozen=True)
class ApiRuntimeConfig:
    """In-memory runtime details for one configured API model (never serialized to disk)."""

    model_key: str
    endpoint_name: str
    provider: str
    served_model_name: str
    revision: str
    base_url: str
    api_key: str
    proxy: str | None
    context_length: int
    stream: bool
    max_retries: int
    retry_policy: str
    supports_named_tool_choice: bool
    thinking_policy: dict[str, Any]
    generation_config: dict[str, Any]
    prices_path: Path | None = None
    adapter: str = "openai-chat-completions"
    transport_version: str = "openai-compatible-chat-v1"

    def build_backend_manifest(self) -> dict[str, Any]:
        """Build a secret-free backend manifest for this API model."""
        # Lazy import avoids loading dci_bench.protocol.contracts during registry import.
        from dci_bench.backends.manifest import build_api_manifest

        return build_api_manifest(
            model_key=self.model_key,
            served_model_name=self.served_model_name,
            provider=self.provider,
            revision=self.revision,
            base_url=self.base_url,
            thinking_policy=self.thinking_policy,
            context_length=self.context_length,
            adapter=self.adapter,
            transport_version=self.transport_version,
            generation_config=self.generation_config,
            stream=self.stream,
            retry_policy=self.retry_policy,
            max_retries=self.max_retries,
            supports_named_tool_choice=self.supports_named_tool_choice,
            unbudgeted=True,
        )


def _sanitize_base_url(value: str) -> str:
    parsed = urlsplit(value.rstrip("/"))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("API endpoint base_url must be an absolute http(s) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("API endpoint base_url must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("API endpoint base_url must not contain a query or fragment")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _validate_proxy_value(value: Any, *, endpoint_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"endpoint {endpoint_name!r} proxy must be null, 'none', or a proxy URL")
    trimmed = value.strip()
    if trimmed.lower() == "none":
        return "none"
    parsed = urlsplit(trimmed)
    if parsed.scheme not in {"http", "https", "socks5", "socks5h"} or not parsed.hostname:
        raise ValueError(
            f"endpoint {endpoint_name!r} proxy must use http/https/socks5/socks5h with a host"
        )
    return trimmed


def _resolve_config_path(config_path: str | Path | None = None) -> tuple[Path, bool]:
    if config_path is not None:
        return Path(config_path).expanduser().resolve(), True
    env_override = os.environ.get("DCI_API_CONFIG", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve(), True
    return DEFAULT_API_CONFIG_PATH, False


def _warn_if_permissive(path: Path) -> None:
    resolved = path.resolve()
    if resolved in _WARNED_PERMISSIONS:
        return
    try:
        mode = stat.S_IMODE(resolved.stat().st_mode)
    except OSError:
        return
    if mode & 0o077:
        _WARNED_PERMISSIONS.add(resolved)
        print(
            f"[dci-api] warning: {resolved} has permissive mode {oct(mode)}; "
            "run `chmod 600` to protect API credentials.",
            file=sys.stderr,
        )


def _read_raw_config(config_path: str | Path | None = None) -> tuple[Path, dict[str, Any]] | None:
    path, explicit = _resolve_config_path(config_path)
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"Configured API config file does not exist: {path}")
        return None
    if not path.is_file():
        raise ValueError(f"API config path must be a regular JSON file: {path}")
    _warn_if_permissive(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in API config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"API config {path} must contain a JSON object")
    unknown = set(payload) - _ALLOWED_CONFIG_TOP_KEYS
    if unknown:
        raise ValueError(f"API config {path} contains unsupported keys: {', '.join(sorted(unknown))}")
    if payload.get("schema_version") != "dci-api-config-v1":
        raise ValueError(
            f"Unsupported API config schema_version {payload.get('schema_version')!r}; "
            "expected 'dci-api-config-v1'"
        )
    if not isinstance(payload.get("endpoints"), dict) or not isinstance(payload.get("models"), dict):
        raise ValueError(f"API config {path} must define 'endpoints' and 'models' objects")
    return path, payload


def _validate_extra_body(extra_body: Any, *, model_key: str) -> dict[str, Any]:
    if extra_body is None:
        return {}
    if not isinstance(extra_body, dict):
        raise ValueError(f"model {model_key!r} extra_body must be a JSON object")
    overlap = _RESERVED_EXTRA_BODY_KEYS.intersection(extra_body)
    if overlap:
        raise ValueError(
            f"model {model_key!r} extra_body cannot override reserved controls: {', '.join(sorted(overlap))}"
        )
    json.dumps(extra_body, allow_nan=False)
    return dict(extra_body)


def _is_openai_o_series(model_name: str) -> bool:
    lowered = model_name.lower().rsplit("/", 1)[-1]
    return bool(re.match(r"^o\d+", lowered))


def translate_provider_settings(
    *,
    model_key: str,
    provider: str,
    model_name: str,
    thinking_effort: str,
    base_url: str = "",
    api_mode: str | None = None,
    user_extra_body: dict[str, Any] | None = None,
    thinking_budget: int | None = None,
    explicit_stream: bool | None = None,
    explicit_parallel_tool_calls: bool | None = None,
) -> dict[str, Any]:
    """Translate high-level provider + thinking_effort into backend settings."""
    if provider not in SUPPORTED_API_PROVIDERS:
        raise ValueError(
            f"model {model_key!r}: unsupported provider {provider!r}; "
            f"expected one of {sorted(SUPPORTED_API_PROVIDERS)}"
        )
    if api_mode is not None:
        if not isinstance(api_mode, str) or not api_mode.strip():
            raise ValueError(f"model {model_key!r}: api_mode must be a non-empty string")
        normalized_api_mode = api_mode.strip().lower()
        if provider != "openai":
            raise ValueError(f"model {model_key!r}: api_mode is only supported for openai")
        if normalized_api_mode not in {"chat", "responses"}:
            raise ValueError(
                f"model {model_key!r}: OpenAI api_mode must be 'chat' or 'responses', got {api_mode!r}"
            )
    else:
        normalized_api_mode = None
    if not isinstance(thinking_effort, str) or not thinking_effort.strip():
        raise ValueError(f"model {model_key!r}: thinking_effort must be a non-empty string")
    effort = thinking_effort.strip().lower()
    extra = dict(user_extra_body or {})

    adapter = "openai-chat-completions"
    transport_version = "openai-compatible-chat-v1"

    if provider == "openai":
        if thinking_budget is not None:
            raise ValueError(f"model {model_key!r}: thinking_budget is only supported for dashscope")
        resolved_mode = normalized_api_mode or (
            "responses"
            if urlsplit(base_url).hostname == "api.openai.com" and effort not in {"off", "none"}
            else "chat"
        )
        if resolved_mode == "responses":
            adapter = "openai-responses"
            transport_version = "openai-responses-v1"
        if effort in _OPENAI_EFFORT_VALUES:
            body = {**extra, "reasoning_effort": effort}
            evidence = (
                f"OpenAI Responses API reasoning.effort={effort}"
                if resolved_mode == "responses"
                else f"OpenAI Chat Completions reasoning_effort={effort}"
            )
            thinking_policy = {
                "mode": "enabled",
                "evidence": evidence,
                "extra_body": body,
            }
        elif effort in {"off", "none"}:
            evidence = (
                "OpenAI Responses API with reasoning disabled"
                if resolved_mode == "responses"
                else "OpenAI Chat Completions with reasoning disabled"
            )
            thinking_policy = {
                "mode": "disabled" if extra else "not_supported",
                "evidence": evidence,
                "extra_body": extra,
            }
        else:
            raise ValueError(
                f"model {model_key!r}: OpenAI thinking_effort must be minimal/low/medium/high/xhigh/max/off/none, "
                f"got {thinking_effort!r}"
            )
        default_stream = False
        default_parallel = None if _is_openai_o_series(model_name) else False
        supports_named_tool_choice = True

    elif (provider == "dashscope" and model_name == "qwen/qwen4-max"
          and urlsplit(base_url).hostname == "api.tokenplus.cn"):
        # TokenPlus rejects the DashScope-native enable_thinking field.
        if effort not in {"low", "high", "xhigh"} or thinking_budget is not None:
            raise ValueError(f"model {model_key!r}: use low/high/xhigh without thinking_budget")
        thinking_policy = {
            "mode": "enabled",
            "evidence": f"TokenPlus Qwen4-Max reasoning_effort={effort}",
            "extra_body": {**extra, "reasoning_effort": effort},
        }
        default_stream = False
        default_parallel = False
        supports_named_tool_choice = True

    elif provider == "dashscope":
        if effort == "on":
            body: dict[str, Any] = {**extra, "enable_thinking": True}
            if thinking_budget is not None:
                if isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int) or thinking_budget <= 0:
                    raise ValueError(f"model {model_key!r}: thinking_budget must be a positive integer")
                body["thinking_budget"] = thinking_budget
            thinking_policy = {
                "mode": "enabled",
                "evidence": "DashScope OpenAI-compatible enable_thinking=True",
                "extra_body": body,
            }
            default_stream = True
        elif effort == "off":
            if thinking_budget is not None:
                raise ValueError(f"model {model_key!r}: thinking_budget requires thinking_effort='on'")
            body = {**extra, "enable_thinking": False}
            thinking_policy = {
                "mode": "disabled",
                "evidence": "DashScope OpenAI-compatible enable_thinking=False",
                "extra_body": body,
            }
            default_stream = False
        else:
            raise ValueError(
                f"model {model_key!r}: DashScope thinking_effort must be 'on' or 'off', got {thinking_effort!r}"
            )
        default_parallel = False
        supports_named_tool_choice = True

    elif provider == "google":
        adapter = "google-chat-completions"
        if thinking_budget is not None:
            raise ValueError(f"model {model_key!r}: thinking_budget is only supported for dashscope")
        if effort not in {"minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError(
                f"model {model_key!r}: Google thinking_effort must be minimal/low/medium/high/xhigh, "
                f"got {thinking_effort!r}"
            )
        thinking_policy = {
            "mode": "enabled",
            "evidence": f"Google Gemini OpenAI-compatible reasoning_effort={effort}",
            "extra_body": {**extra, "reasoning_effort": effort},
        }
        default_stream = False
        default_parallel = False
        supports_named_tool_choice = True

    elif provider == "zhipu":
        if thinking_budget is not None:
            raise ValueError(f"model {model_key!r}: thinking_budget is only supported for dashscope")
        if effort not in {"on", "off"}:
            raise ValueError(
                f"model {model_key!r}: Zhipu thinking_effort must be 'on' or 'off', got {thinking_effort!r}"
            )
        thinking_type = "enabled" if effort == "on" else "disabled"
        thinking_policy = {
            "mode": thinking_type,
            "evidence": f"Zhipu Chat Completions thinking.type={thinking_type}",
            "extra_body": {**extra, "thinking": {"type": thinking_type}},
        }
        default_stream = False
        default_parallel = False
        # The Zhipu API documents only tool_choice='auto'.
        supports_named_tool_choice = False

    else:  # deepseek
        if thinking_budget is not None:
            raise ValueError(f"model {model_key!r}: thinking_budget is only supported for dashscope")
        is_reasoner = "reasoner" in model_name.lower()
        if effort == "on":
            if is_reasoner:
                thinking_policy = {
                    "mode": "native_enabled",
                    "evidence": "DeepSeek native thinking model (deepseek-reasoner)",
                    "extra_body": extra,
                }
            else:
                thinking_policy = {
                    "mode": "enabled",
                    "evidence": "DeepSeek Chat Completions thinking enabled",
                    "extra_body": {**extra, "thinking": {"type": "enabled"}},
                }
            supports_named_tool_choice = False
        elif effort == "off":
            if is_reasoner:
                raise ValueError(
                    f"model {model_key!r}: deepseek-reasoner is always-on thinking and does not support "
                    "thinking_effort='off'; use deepseek-chat instead"
                )
            thinking_policy = {
                "mode": "disabled",
                "evidence": "DeepSeek Chat Completions thinking disabled",
                "extra_body": {**extra, "thinking": {"type": "disabled"}},
            }
            supports_named_tool_choice = True
        else:
            raise ValueError(
                f"model {model_key!r}: DeepSeek thinking_effort must be 'on' or 'off', got {thinking_effort!r}"
            )
        default_stream = False
        default_parallel = False

    stream = default_stream if explicit_stream is None else explicit_stream
    parallel_tool_calls = (
        default_parallel if explicit_parallel_tool_calls is None else explicit_parallel_tool_calls
    )
    return {
        "adapter": adapter,
        "transport_version": transport_version,
        "thinking_policy": thinking_policy,
        "stream": stream,
        "parallel_tool_calls": parallel_tool_calls,
        "supports_named_tool_choice": supports_named_tool_choice,
    }


def _parse_optional_number(
    raw: Any,
    *,
    field: str,
    model_key: str,
    low: float | None = None,
    high: float | None = None,
    strict_low: bool = False,
    integer_only: bool = False,
) -> int | float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"model {model_key!r} {field} must not be a boolean")
    if integer_only:
        if not isinstance(raw, int):
            raise ValueError(f"model {model_key!r} {field} must be an integer")
    elif not isinstance(raw, (int, float)):
        raise ValueError(f"model {model_key!r} {field} must be a number")
    if low is not None and (raw <= low if strict_low else raw < low):
        op = ">" if strict_low else ">="
        raise ValueError(f"model {model_key!r} {field} must be {op} {low}")
    if high is not None and raw > high:
        raise ValueError(f"model {model_key!r} {field} must be <= {high}")
    return raw


def _parse_entry(
    *,
    config_file: Path,
    model_key: str,
    row: Any,
    endpoints: Mapping[str, Any],
) -> tuple[dict[str, Any], str, str | None]:
    if not _MODEL_KEY_RE.fullmatch(model_key):
        raise ValueError(
            f"API model key {model_key!r} must contain only letters, digits, '.', '_' or '-'"
        )
    if not isinstance(row, dict):
        raise ValueError(f"API model {model_key!r} must be a JSON object")
    unknown = set(row) - _ALLOWED_MODEL_KEYS
    if unknown:
        raise ValueError(f"model {model_key!r} has unsupported keys: {', '.join(sorted(unknown))}")

    endpoint_name = row.get("endpoint")
    if not isinstance(endpoint_name, str) or endpoint_name not in endpoints:
        raise ValueError(f"model {model_key!r} references unknown endpoint {endpoint_name!r}")
    ep_raw = endpoints[endpoint_name]
    if not isinstance(ep_raw, dict):
        raise ValueError(f"endpoint {endpoint_name!r} must be a JSON object")
    ep_unknown = set(ep_raw) - _ALLOWED_ENDPOINT_KEYS
    if ep_unknown:
        raise ValueError(
            f"endpoint {endpoint_name!r} has unsupported keys: {', '.join(sorted(ep_unknown))}"
        )
    raw_url = ep_raw.get("base_url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError(f"endpoint {endpoint_name!r} requires a non-empty base_url")
    base_url = _sanitize_base_url(raw_url.strip())
    proxy = _validate_proxy_value(ep_raw.get("proxy"), endpoint_name=endpoint_name)
    raw_api_key = ep_raw.get("api_key")
    if raw_api_key is None:
        raw_api_key = ""
    if not isinstance(raw_api_key, str):
        raise ValueError(f"endpoint {endpoint_name!r} api_key must be a string")

    provider = row.get("provider")
    if not isinstance(provider, str):
        raise ValueError(f"model {model_key!r} requires a string provider")
    provider = provider.strip().lower()

    model_name = row.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"model {model_key!r} requires a non-empty model_name")
    model_name = model_name.strip()

    thinking_effort = row.get("thinking_effort")
    if not isinstance(thinking_effort, str) or not thinking_effort.strip():
        raise ValueError(f"model {model_key!r} requires thinking_effort")

    context_length = row.get("context_length", DEFAULT_API_CONTEXT_LENGTH)
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length <= 0:
        raise ValueError(f"model {model_key!r} context_length must be a positive integer")

    revision = row.get("revision") or model_name
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError(f"model {model_key!r} revision must be a non-empty string")
    revision = revision.strip()

    raw_aliases = row.get("aliases", [])
    if not isinstance(raw_aliases, list) or any(not isinstance(a, str) or not a.strip() for a in raw_aliases):
        raise ValueError(f"model {model_key!r} aliases must be a list of non-empty strings")
    aliases = tuple(a.strip() for a in raw_aliases)

    explicit_stream = row.get("stream")
    if explicit_stream is not None and not isinstance(explicit_stream, bool):
        raise ValueError(f"model {model_key!r} stream must be a boolean")

    explicit_parallel = row.get("parallel_tool_calls")
    if explicit_parallel is not None and not isinstance(explicit_parallel, bool):
        raise ValueError(f"model {model_key!r} parallel_tool_calls must be a boolean")

    max_retries = row.get("max_retries", DEFAULT_API_MAX_RETRIES)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"model {model_key!r} max_retries must be a non-negative integer")

    user_extra = _validate_extra_body(row.get("extra_body"), model_key=model_key)
    translated = translate_provider_settings(
        model_key=model_key,
        provider=provider,
        model_name=model_name,
        thinking_effort=thinking_effort,
        base_url=base_url,
        api_mode=row.get("api_mode"),
        user_extra_body=user_extra,
        thinking_budget=row.get("thinking_budget"),
        explicit_stream=explicit_stream,
        explicit_parallel_tool_calls=explicit_parallel,
    )

    temperature = _parse_optional_number(
        row.get("temperature"), field="temperature", model_key=model_key, low=0, high=2
    )
    top_p = _parse_optional_number(
        row.get("top_p"), field="top_p", model_key=model_key, low=0, high=1, strict_low=True
    )
    seed = _parse_optional_number(
        row.get("seed"), field="seed", model_key=model_key, low=0, integer_only=True
    )
    presence_penalty = _parse_optional_number(
        row.get("presence_penalty"), field="presence_penalty", model_key=model_key, low=-2, high=2
    )

    generation_config: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": None,
        "seed": seed,
        "enable_thinking": translated["thinking_policy"]["mode"] in {"enabled", "native_enabled"},
        "parallel_tool_calls": translated["parallel_tool_calls"],
    }
    if top_p is not None:
        generation_config["top_p"] = top_p
    if presence_penalty is not None:
        generation_config["presence_penalty"] = presence_penalty

    prices_raw = row.get("prices")
    prices_path: str | None = None
    if prices_raw is not None:
        if not isinstance(prices_raw, str) or not prices_raw.strip():
            raise ValueError(f"model {model_key!r} prices must be a file path string")
        candidate = Path(prices_raw.strip()).expanduser()
        if not candidate.is_absolute():
            from_config = (config_file.parent / candidate).resolve()
            from_repo = (REPO_ROOT / candidate).resolve()
            candidate = from_config if from_config.exists() else from_repo
        prices_path = str(candidate)

    retry_policy = (
        DEFAULT_API_RETRY_POLICY if max_retries > 0 else "no_implicit_retries"
    )
    # Note: never include keys matching protocol._SECRET_KEY_PARTS here.
    metadata = {
        "model_key": model_key,
        "endpoint": endpoint_name,
        "provider": provider,
        "model_name": model_name,
        "revision": revision,
        "base_url": base_url,
        "proxy": proxy,
        "thinking_effort": thinking_effort.strip().lower(),
        "context_length": context_length,
        "adapter": translated["adapter"],
        "transport_version": translated["transport_version"],
        "stream": translated["stream"],
        "max_retries": max_retries,
        "retry_policy": retry_policy,
        "supports_named_tool_choice": translated["supports_named_tool_choice"],
        "thinking_policy": translated["thinking_policy"],
        "generation_config": generation_config,
        "aliases": aliases,
        "prices_path": prices_path,
    }
    return metadata, raw_api_key, proxy


def api_model_endpoints() -> dict[str, str]:
    """Read only the key-to-endpoint mapping for offline reports, without resolving credentials."""
    config = _read_raw_config()
    if config is None:
        return {}
    return {key: row["endpoint"] for key, row in config[1]["models"].items()}


def load_api_model_specs(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load secret-free ModelSpec entries from the configured local API JSON."""
    from dci_bench.models.registry import MODELS, ModelSpec

    loaded = _read_raw_config(config_path)
    if loaded is None:
        return {}
    path, payload = loaded
    endpoints = payload["endpoints"]
    models_section = payload["models"]

    builtin_names = {k.casefold() for k in MODELS}
    for spec in MODELS.values():
        builtin_names.update(a.casefold() for a in spec.aliases)

    specs: dict[str, ModelSpec] = {}
    seen_names: set[str] = set()
    for model_key, row in models_section.items():
        meta, _, _ = _parse_entry(
            config_file=path, model_key=model_key, row=row, endpoints=endpoints
        )
        all_names = (model_key, *meta["aliases"])
        for candidate in all_names:
            folded = candidate.casefold()
            if folded in builtin_names:
                raise ValueError(
                    f"API model name/alias {candidate!r} collides with a built-in model"
                )
            if folded in seen_names:
                raise ValueError(f"Duplicate API model name/alias {candidate!r} in {path}")
            seen_names.add(folded)

        defaults: dict[str, Any] = {
            "source": "api_config",
            "config_path": str(path),
            "endpoint": meta["endpoint"],
            "provider": meta["provider"],
            "model_name": meta["model_name"],
            "revision": meta["revision"],
            "base_url": meta["base_url"],
            "thinking_effort": meta["thinking_effort"],
            "context_length": meta["context_length"],
            "adapter": meta["adapter"],
            "transport_version": meta["transport_version"],
            "stream": meta["stream"],
            "max_retries": meta["max_retries"],
            "retry_policy": meta["retry_policy"],
            "supports_named_tool_choice": meta["supports_named_tool_choice"],
            "thinking_policy": meta["thinking_policy"],
            "generation_config": meta["generation_config"],
        }
        if meta["proxy"] is not None:
            defaults["proxy"] = meta["proxy"]
        if meta["prices_path"] is not None:
            defaults["prices_path"] = meta["prices_path"]

        specs[model_key] = ModelSpec(
            name=model_key,
            kind="api_llm",
            path=None,
            aliases=meta["aliases"],
            python_env=DEFAULT_BENCH_PYTHON,
            defaults=defaults,
        )
    return specs


def _resolve_api_key_value(raw_value: str, *, endpoint_name: str) -> str:
    value = raw_value.strip()
    env_match = _ENV_REF_RE.fullmatch(value)
    if env_match is not None:
        env_var = env_match.group(1)
        resolved = os.environ.get(env_var, "").strip()
        if not resolved:
            raise ValueError(
                f"API endpoint {endpoint_name!r} references ${{{env_var}}}, which is unset or empty"
            )
        value = resolved
    if not value or value.startswith("REPLACE_WITH_"):
        raise ValueError(
            f"API endpoint {endpoint_name!r} has a missing or placeholder credential in local config"
        )
    return value


def resolve_api_runtime(
    model_key: str, *, config_path: str | Path | None = None
) -> ApiRuntimeConfig:
    """Resolve full runtime config (including secret API key) right before execution."""
    loaded = _read_raw_config(config_path)
    if loaded is None:
        raise FileNotFoundError(
            f"No API config found at {DEFAULT_API_CONFIG_PATH}; "
            "copy configs/api/local.example.json to configs/api/local.json and fill your keys."
        )
    path, payload = loaded
    models_section = payload["models"]
    target_key = next(
        (
            name
            for name, row in models_section.items()
            if name.casefold() == model_key.strip().casefold()
            or (
                isinstance(row, dict)
                and any(
                    isinstance(alias, str) and alias.strip().casefold() == model_key.strip().casefold()
                    for alias in row.get("aliases", [])
                )
            )
        ),
        None,
    )
    if target_key is None:
        raise ValueError(f"API model {model_key!r} not found in {path}")
    meta, raw_api_key, proxy = _parse_entry(
        config_file=path,
        model_key=target_key,
        row=models_section[target_key],
        endpoints=payload["endpoints"],
    )
    override_key = os.environ.get("DCI_API_KEY", "").strip()
    api_key = override_key or _resolve_api_key_value(raw_api_key, endpoint_name=meta["endpoint"])
    prices_path = Path(meta["prices_path"]) if meta["prices_path"] else None
    return ApiRuntimeConfig(
        model_key=meta["model_key"],
        endpoint_name=meta["endpoint"],
        provider=meta["provider"],
        served_model_name=meta["model_name"],
        revision=meta["revision"],
        base_url=meta["base_url"],
        api_key=api_key,
        proxy=proxy,
        context_length=meta["context_length"],
        stream=meta["stream"],
        max_retries=meta["max_retries"],
        retry_policy=meta["retry_policy"],
        supports_named_tool_choice=meta["supports_named_tool_choice"],
        thinking_policy=meta["thinking_policy"],
        generation_config=meta["generation_config"],
        prices_path=prices_path,
        adapter=meta["adapter"],
        transport_version=meta["transport_version"],
    )


def apply_endpoint_proxy_env(env: Mapping[str, str], proxy: str | None) -> dict[str, str]:
    """Configure proxy environment for a subprocess while always keeping loopback direct."""
    updated = dict(env)
    explicit_proxy = isinstance(proxy, str) and bool(proxy) and proxy != "none"
    if proxy == "none":
        for key in _PROXY_ENV_KEYS:
            updated.pop(key, None)
    elif explicit_proxy:
        for key in _PROXY_ENV_KEYS:
            updated[key] = proxy
    existing = [
        item.strip()
        for raw in (updated.get("NO_PROXY", ""), updated.get("no_proxy", ""))
        for item in raw.split(",")
        if item.strip() and not (explicit_proxy and item.strip() == "*")
    ]
    for loopback in ("localhost", "127.0.0.1", "::1"):
        if loopback not in existing:
            existing.append(loopback)
    no_proxy = ",".join(existing)
    updated["NO_PROXY"] = no_proxy
    updated["no_proxy"] = no_proxy
    return updated
