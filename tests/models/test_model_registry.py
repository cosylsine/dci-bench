"""Tests for the unified ModelSpec registry."""

import unittest

from dci_bench.models.registry import MODELS, ModelSpec, get_model, list_models, register_model


class ModelRegistryTest(unittest.TestCase):
    def test_thirteen_builtin_models_and_aliases(self):
        self.assertEqual(len(MODELS), 13)
        self.assertEqual(get_model("bm25").kind, "bm25")
        self.assertEqual(get_model("lychee-reranker-V1-large-r2").name, "KaLM-Reranker-V1-Large-R2")
        self.assertEqual(get_model("Nemotron-3.5-Embed-8B-BF16").name, "Nemotron-3.5-Embed-8B")
        self.assertEqual(get_model("Nemotron-3.5-Rerank-8B-BF16").name, "Nemotron-3.5-Rerank-8B")
        self.assertEqual(get_model("jina-v5-small").name, "jina-embeddings-v5-text-small")
        self.assertEqual(get_model("gemma4-e4b-it").name, "gemma-4-E4B-it")
        self.assertEqual(get_model("gemma4-31b-it").name, "gemma-4-31B-it")
        self.assertEqual(get_model("qwen4-35b-a3b").name, "Qwen4-35B-A3B")
        self.assertEqual(get_model("minicpm5-15b-a2.5b").name, "MiniCPM5-15B-A2.5B")
        self.assertEqual(len(list_models(kind="embedding")), 3)
        self.assertEqual(len(list_models(kind="reranker")), 3)
        self.assertEqual(len(list_models(kind="local_llm")), 6)

    def test_new_local_models_use_vendor_thinking_defaults(self):
        qwen = get_model("Qwen4-35B-A3B")
        minicpm = get_model("MiniCPM5-15B-A2.5B")
        for spec in (qwen, minicpm):
            self.assertEqual(spec.kind, "local_llm")
            self.assertTrue(spec.path.endswith('/' + spec.name))
            self.assertTrue(spec.defaults["enable_thinking"])
            self.assertEqual(spec.defaults["temperature"], 1.0)
            self.assertEqual(spec.defaults["top_p"], 0.95)
            self.assertEqual(spec.defaults["min_p"], 0.0)
            self.assertEqual(spec.defaults["repetition_penalty"], 1.0)
        self.assertEqual(qwen.defaults["tool_call_parser"], "qwen4")
        self.assertTrue(qwen.defaults["trust_remote_code"])
        self.assertTrue(qwen.defaults["vllm_use_rust_frontend"])
        self.assertEqual(qwen.defaults["top_k"], 20)
        self.assertEqual(qwen.defaults["reasoning_effort"], "high")
        self.assertTrue(qwen.defaults["preserve_thinking"])
        self.assertEqual(minicpm.defaults["tool_call_parser"], "minicpm5")
        self.assertEqual(minicpm.defaults["reasoning_parser"], "qwen3")
        self.assertEqual(minicpm.defaults["top_k"], -1)

    def test_gemma4_defaults_match_replay_smoke(self):
        for name in ("gemma-4-31B-it", "gemma-4-E4B-it"):
            with self.subTest(model=name):
                defaults = get_model(name).defaults
                self.assertIs(defaults["enable_thinking"], True)
                self.assertIs(defaults["preserve_thinking"], False)
                self.assertIs(defaults["parallel_tool_calls"], False)
                self.assertEqual(defaults["temperature"], 1.0)
                self.assertEqual(defaults["top_p"], 0.95)
                self.assertEqual(defaults["top_k"], 64)

    def test_qwen38_and_qwen36_use_explicit_vendor_thinking_defaults(self):
        qwen38 = get_model("Qwen3.8-27B")
        qwen36 = get_model("Qwen3.6-35B-A3B")
        for spec in (qwen38, qwen36):
            self.assertEqual(spec.kind, "local_llm")
            self.assertEqual(spec.defaults["serving_family"], "qwen3")
            self.assertEqual(spec.defaults["tool_call_parser"], "qwen3_coder")
            self.assertEqual(spec.defaults["reasoning_parser"], "qwen3")
            self.assertTrue(spec.defaults["language_model_only"])
            self.assertTrue(spec.defaults["enable_thinking"])
            self.assertTrue(spec.defaults["preserve_thinking"])
            self.assertIs(spec.defaults["parallel_tool_calls"], False)
            self.assertEqual(spec.defaults["temperature"], 1.0)
            self.assertEqual(spec.defaults["top_p"], 0.95)
            self.assertEqual(spec.defaults["top_k"], 20)
            self.assertEqual(spec.defaults["min_p"], 0.0)
            self.assertEqual(spec.defaults["repetition_penalty"], 1.0)
        self.assertEqual(qwen38.defaults["reasoning_effort"], "xhigh")
        self.assertEqual(qwen38.defaults["presence_penalty"], 0.0)
        self.assertNotIn("reasoning_effort", qwen36.defaults)
        self.assertEqual(qwen36.defaults["presence_penalty"], 1.5)

    def test_unlisted_model_allowed_with_backend_manifest_and_register_model(self):
        with self.assertRaises(ValueError):
            get_model("gpt-5-demo")
        api = get_model("gpt-5-demo", backend_manifest="/tmp/backend.json")
        self.assertEqual(api.kind, "api_llm")
        spec = ModelSpec(name="custom-api-test", kind="api_llm")
        try:
            register_model(spec)
            self.assertEqual(get_model("custom-api-test").kind, "api_llm")
        finally:
            MODELS.pop("custom-api-test", None)
