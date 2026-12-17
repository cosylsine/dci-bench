"""Unit tests for local remote-API configuration, dialect translation, and secret isolation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from dci_bench.backends.adapters.openai_chat import OpenAIChatAdapter
from dci_bench.backends.manifest import inspect_generation_kwargs, load_backend_manifest
from dci_bench.models.api_config import (
    REPO_ROOT,
    apply_endpoint_proxy_env,
    load_api_model_specs,
    resolve_api_runtime,
    translate_provider_settings,
)
from dci_bench.models.registry import get_model, list_models
from dci_bench.results.protocol import validate_no_sensitive_fields


def _sample_config(*, api_key: str = "sk-secret-value-12345") -> dict:
    return {
        "schema_version": "dci-api-config-v1",
        "endpoints": {
            "openai_official": {
                "base_url": "https://api.openai.com/v1/",
                "api_key": api_key,
                "proxy": "http://127.0.0.1:7890",
            },
            "dashscope_official": {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "api_key": "${TEST_DASHSCOPE_KEY}",
                "proxy": "none",
            },
            "deepseek_official": {
                "base_url": "https://api.deepseek.com/v1",
                "api_key": api_key,
                "proxy": "none",
            },
        },
        "models": {
            "gpt-5-test": {
                "endpoint": "openai_official",
                "provider": "openai",
                "model_name": "gpt-5",
                "thinking_effort": "high",
                "aliases": ["gpt5-test"],
            },
            "o3-test": {
                "endpoint": "openai_official",
                "provider": "openai",
                "model_name": "o3",
                "thinking_effort": "medium",
            },
            "qwen3-max-test": {
                "endpoint": "dashscope_official",
                "provider": "dashscope",
                "model_name": "qwen3-max",
                "thinking_effort": "on",
                "thinking_budget": 4096,
            },
            "deepseek-reasoner-test": {
                "endpoint": "deepseek_official",
                "provider": "deepseek",
                "model_name": "deepseek-reasoner",
                "thinking_effort": "on",
            },
            "deepseek-chat-test": {
                "endpoint": "deepseek_official",
                "provider": "deepseek",
                "model_name": "deepseek-chat",
                "thinking_effort": "off",
            },
        },
    }


class ApiConfigTests(unittest.TestCase):
    def test_missing_default_config_is_silent_and_missing_override_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            self.assertEqual(load_api_model_specs(None if missing.exists() else None), load_api_model_specs())
            with patch.dict(os.environ, {"DCI_API_CONFIG": str(missing)}):
                with self.assertRaises(FileNotFoundError):
                    load_api_model_specs()

    def test_example_template_loads_secret_free_and_rejects_placeholder_keys(self):
        example = REPO_ROOT / "configs" / "api" / "local.example.json"
        with patch.dict(os.environ, {"DCI_API_CONFIG": str(example)}):
            specs = load_api_model_specs()
            self.assertIn("gpt-5", specs)
            self.assertIn("qwen3-max", specs)
            self.assertIn("deepseek-reasoner", specs)
            self.assertEqual(specs["gpt-5"].defaults["context_length"], 131072)
            self.assertNotIn("REPLACE_WITH_", json.dumps(specs["gpt-5"].to_dict()))
            self.assertEqual(get_model("deepseek-reasoner").kind, "api_llm")
            self.assertIn("qwen3-max", [s.name for s in list_models(kind="api_llm")])
            with self.assertRaisesRegex(ValueError, "placeholder"):
                resolve_api_runtime("gpt-5")

    def test_config_loading_secret_isolation_and_manifest_validation(self):
        secret = "sk-top-secret-token-xyz"
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "local.json"
            cfg_path.write_text(json.dumps(_sample_config(api_key=secret)), encoding="utf-8")
            cfg_path.chmod(0o600)
            with patch.dict(
                os.environ,
                {"DCI_API_CONFIG": str(cfg_path), "TEST_DASHSCOPE_KEY": "sk-dashscope-env"},
            ):
                os.environ.pop("DCI_API_KEY", None)
                spec = get_model("gpt5-test")
                self.assertEqual(spec.name, "gpt-5-test")
                spec_json = json.dumps(spec.to_dict())
                self.assertNotIn(secret, spec_json)
                validate_no_sensitive_fields(spec.to_dict())

                runtime_o3 = resolve_api_runtime("o3-test")
                self.assertEqual(runtime_o3.api_key, secret)
                self.assertEqual(runtime_o3.base_url, "https://api.openai.com/v1")
                manifest = runtime_o3.build_backend_manifest()
                manifest_text = json.dumps(manifest)
                self.assertNotIn(secret, manifest_text)
                validate_no_sensitive_fields(manifest)
                self.assertEqual(manifest["backend"]["adapter"], "openai-responses")
                self.assertEqual(manifest["backend"]["version"], "openai-responses-v1")
                self.assertEqual(manifest["backend"]["context_length"], 131072)
                self.assertIsNone(manifest["backend"]["generation_config"]["temperature"])
                self.assertIsNone(manifest["backend"]["generation_config"]["seed"])
                self.assertIsNone(manifest["backend"]["generation_config"]["parallel_tool_calls"])
                self.assertEqual(manifest["backend"]["http_max_retries"], 4)

                # Verify unbudgeted subprocess loader validates the written backend.json.
                manifest_path = Path(tmp) / "backend.json"
                manifest_path.write_text(manifest_text, encoding="utf-8")
                env = dict(os.environ, DCI_PROTOCOL_PROFILE="document-pool-v2-lite")
                out = subprocess.check_output(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import json, sys; from pathlib import Path; "
                            "from dci_bench.backends.manifest import load_backend_manifest, inspect_generation_kwargs; "
                            "b = load_backend_manifest(Path(sys.argv[1]))['backend']; "
                            "print(json.dumps(inspect_generation_kwargs(b)))"
                        ),
                        str(manifest_path),
                    ],
                    cwd=REPO_ROOT,
                    env=env,
                    text=True,
                )
                kwargs = json.loads(out)
                self.assertNotIn("temperature", kwargs)
                self.assertNotIn("seed", kwargs)
                self.assertNotIn("parallel_tool_calls", kwargs)
                self.assertNotIn("max_tokens", kwargs)
                self.assertNotIn("extra_body", kwargs)
                self.assertEqual(kwargs["reasoning_effort"], "medium")
                self.assertEqual(kwargs["reasoning_summary"], "none")

                runtime_qwen = resolve_api_runtime("qwen3-max-test")
                self.assertEqual(runtime_qwen.api_key, "sk-dashscope-env")
                self.assertTrue(runtime_qwen.stream)
                self.assertEqual(
                    runtime_qwen.thinking_policy["extra_body"],
                    {"enable_thinking": True, "thinking_budget": 4096},
                )

    def test_dialect_translations_and_invalid_combinations(self):
        luna = translate_provider_settings(
            model_key="gpt-6-luna",
            provider="openai",
            model_name="gpt-6-luna",
            thinking_effort="max",
            base_url="https://api.openai.com/v1",
        )
        self.assertEqual(luna["adapter"], "openai-responses")
        self.assertEqual(luna["transport_version"], "openai-responses-v1")
        self.assertEqual(luna["thinking_policy"]["extra_body"], {"reasoning_effort": "max"})

        explicit_chat = translate_provider_settings(
            model_key="gpt-5-chat-mode",
            provider="openai",
            model_name="gpt-5",
            thinking_effort="high",
            base_url="https://api.openai.com/v1",
            api_mode="chat",
        )
        self.assertEqual(explicit_chat["adapter"], "openai-chat-completions")
        self.assertEqual(explicit_chat["thinking_policy"]["extra_body"], {"reasoning_effort": "high"})

        ds_reasoner = translate_provider_settings(
            model_key="ds-r",
            provider="deepseek",
            model_name="deepseek-reasoner",
            thinking_effort="on",
        )
        self.assertEqual(ds_reasoner["thinking_policy"]["mode"], "native_enabled")
        self.assertFalse(ds_reasoner["supports_named_tool_choice"])
        self.assertEqual(OpenAIChatAdapter().thinking_body({"thinking_policy": ds_reasoner["thinking_policy"]}, {}), {})

        ds_chat_on = translate_provider_settings(
            model_key="ds-c",
            provider="deepseek",
            model_name="deepseek-chat",
            thinking_effort="on",
        )
        self.assertEqual(ds_chat_on["thinking_policy"]["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertFalse(ds_chat_on["supports_named_tool_choice"])

        with self.assertRaisesRegex(ValueError, "does not support thinking_effort='off'"):
            translate_provider_settings(
                model_key="ds-r",
                provider="deepseek",
                model_name="deepseek-reasoner",
                thinking_effort="off",
            )
        with self.assertRaisesRegex(ValueError, "OpenAI thinking_effort"):
            translate_provider_settings(
                model_key="oai",
                provider="openai",
                model_name="gpt-5",
                thinking_effort="on",
            )
        with self.assertRaisesRegex(ValueError, "only supported for openai"):
            translate_provider_settings(
                model_key="ds-bad-mode",
                provider="deepseek",
                model_name="deepseek-chat",
                thinking_effort="off",
                api_mode="responses",
            )
        with self.assertRaisesRegex(ValueError, "api_mode"):
            translate_provider_settings(
                model_key="oai-bad-mode",
                provider="openai",
                model_name="gpt-5",
                thinking_effort="high",
                api_mode="realtime",
            )
        with self.assertRaisesRegex(ValueError, "DashScope thinking_effort"):
            translate_provider_settings(
                model_key="qwen",
                provider="dashscope",
                model_name="qwen3-max",
                thinking_effort="high",
            )

    def test_tokenplus_qwen4_max_uses_effort_without_enable_thinking(self):
        settings = translate_provider_settings(
            model_key="qwen4-max",
            provider="dashscope",
            model_name="qwen/qwen4-max",
            base_url="https://api.tokenplus.cn/v1",
            thinking_effort="high",
        )
        self.assertEqual(settings["thinking_policy"]["extra_body"], {"reasoning_effort": "high"})

    def test_zhipu_gateway_model_preserves_provider_and_thinking_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _sample_config()
            cfg["endpoints"]["wx"] = {
                "base_url": "https://gateway.example/v1",
                "api_key": "sk-mock",
                "proxy": "none",
            }
            cfg["models"]["glm-5.3-flash-wx"] = {
                "endpoint": "wx",
                "provider": "zhipu",
                "model_name": "32478",
                "thinking_effort": "on",
                "extra_body": {"reasoning_effort": "high"},
            }
            cfg_path = Path(tmp) / "local.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            cfg_path.chmod(0o600)
            runtime = resolve_api_runtime("glm-5.3-flash-wx", config_path=cfg_path)
            self.assertEqual(runtime.provider, "zhipu")
            self.assertEqual(runtime.served_model_name, "32478")
            self.assertEqual(runtime.adapter, "openai-chat-completions")
            self.assertFalse(runtime.supports_named_tool_choice)
            self.assertEqual(runtime.thinking_policy["mode"], "enabled")
            self.assertEqual(runtime.thinking_policy["extra_body"], {
                "reasoning_effort": "high", "thinking": {"type": "enabled"},
            })
            self.assertIn("Zhipu", runtime.thinking_policy["evidence"])
            manifest = runtime.build_backend_manifest()
            self.assertEqual(manifest["backend"]["openai_service"], "zhipu")
            self.assertIn("glm-5.3-flash-wx", load_api_model_specs(cfg_path))

        with self.assertRaisesRegex(ValueError, "Zhipu thinking_effort"):
            translate_provider_settings(
                model_key="glm", provider="zhipu", model_name="32478", thinking_effort="high",
            )

    def test_google_uses_signature_adapter_with_explicit_reasoning_effort(self):
        translated = translate_provider_settings(
            model_key="gemini-4-hydrogen", provider="google",
            model_name="gemini-4-hydrogen", thinking_effort="high",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        )
        self.assertEqual(translated["adapter"], "google-chat-completions")
        self.assertEqual(translated["transport_version"], "openai-compatible-chat-v1")
        self.assertEqual(translated["thinking_policy"]["extra_body"], {"reasoning_effort": "high"})
        self.assertFalse(translated["stream"])
        self.assertTrue(translated["supports_named_tool_choice"])
        with self.assertRaisesRegex(ValueError, "Google thinking_effort"):
            translate_provider_settings(
                model_key="gemini", provider="google", model_name="gemini-4-hydrogen",
                thinking_effort="off",
            )

    def test_google_manifest_rejects_explicit_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _sample_config()
            cfg["models"]["gemini-seed-test"] = {
                "endpoint": "deepseek_official", "provider": "google",
                "model_name": "gemini-4-hydrogen", "thinking_effort": "high", "seed": 0,
            }
            cfg_path = Path(tmp) / "local.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            cfg_path.chmod(0o600)
            runtime = resolve_api_runtime("gemini-seed-test", config_path=cfg_path)
            with self.assertRaisesRegex(ValueError, "does not support seed"):
                runtime.build_backend_manifest()

    def test_builtin_model_collision_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _sample_config()
            cfg["models"]["BM25"] = cfg["models"].pop("gpt-5-test")
            cfg_path = Path(tmp) / "local.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            cfg_path.chmod(0o600)
            with patch.dict(os.environ, {"DCI_API_CONFIG": str(cfg_path)}):
                with self.assertRaisesRegex(ValueError, "collides"):
                    load_api_model_specs()

    def test_proxy_env_helper_preserves_loopback(self):
        base = {"HTTPS_PROXY": "http://old:3128", "https_proxy": "http://old:3128", "NO_PROXY": "corp.local"}
        direct = apply_endpoint_proxy_env(base, "none")
        self.assertNotIn("HTTPS_PROXY", direct)
        self.assertNotIn("https_proxy", direct)
        self.assertIn("127.0.0.1", direct["NO_PROXY"])
        self.assertIn("localhost", direct["no_proxy"])

        proxied = apply_endpoint_proxy_env({}, "http://127.0.0.1:7890")
        self.assertEqual(proxied["HTTPS_PROXY"], "http://127.0.0.1:7890")
        self.assertEqual(proxied["http_proxy"], "http://127.0.0.1:7890")
        self.assertIn("::1", proxied["NO_PROXY"])

        override_star = apply_endpoint_proxy_env(
            {"NO_PROXY": "*", "no_proxy": "*"}, "http://127.0.0.1:7890"
        )
        self.assertEqual(override_star["HTTP_PROXY"], "http://127.0.0.1:7890")
        self.assertEqual(override_star["HTTPS_PROXY"], "http://127.0.0.1:7890")
        self.assertEqual(override_star["NO_PROXY"], "localhost,127.0.0.1,::1")
        self.assertEqual(override_star["no_proxy"], "localhost,127.0.0.1,::1")

    def test_inspect_generation_kwargs_preserves_local_defaults(self):
        kwargs = inspect_generation_kwargs()
        self.assertEqual(kwargs["temperature"], 0)
        self.assertEqual(kwargs["seed"], 0)
        self.assertFalse(kwargs["parallel_tool_calls"])


if __name__ == "__main__":
    unittest.main()
