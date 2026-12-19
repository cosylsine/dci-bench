"""Unified model registry for DCI-Bench (lexical, neural baselines, local LLMs, API LLMs)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any


DEFAULT_BENCH_PYTHON = os.environ.get(
    "DCI_BENCH_PYTHON",
    "/mnt/afs/250010100/miniconda/envs/dci-bench/bin/python",
)
DEFAULT_NEURAL_PYTHON = os.environ.get(
    "DCI_NEURAL_PYTHON",
    "/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090_nemotron35/bin/python",
)
DEFAULT_KALM_PYTHON = os.environ.get(
    "DCI_KALM_PYTHON",
    "/mnt/afs/250010100/miniconda/envs/lychee_reranker_5090/bin/python",
)
DEFAULT_VLLM_ENV = os.environ.get(
    "DCI_SERVING_ENV",
    "/mnt/afs/250010100/miniconda/envs/dci-vllm-minicpm5",
)
DEFAULT_QWEN4_VLLM_ENV = os.environ.get(
    "DCI_SERVING_ENV",
    "/mnt/afs/250010100/miniconda/envs/dci-vllm-qwen4-20261204",
)
DEFAULT_MINICPM5_MOE_VLLM_ENV = os.environ.get(
    "DCI_SERVING_ENV",
    "/mnt/afs/250010100/miniconda/envs/dci-vllm-minicpm5-moe-20261204",
)

MODEL_KINDS = ("bm25", "embedding", "reranker", "local_llm", "api_llm")


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and execution defaults for one evaluable system."""

    name: str
    kind: str
    path: str | None = None
    aliases: tuple[str, ...] = ()
    python_env: str | None = None
    serving_env: str | None = None
    defaults: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "path": self.path,
            "aliases": list(self.aliases),
            "python_env": self.python_env,
            "serving_env": self.serving_env,
            "defaults": dict(self.defaults),
        }


MODELS: dict[str, ModelSpec] = {
    "BM25": ModelSpec(
        name="BM25",
        kind="bm25",
        path=None,
        aliases=("bm25",),
        python_env=DEFAULT_BENCH_PYTHON,
        defaults={
            "k1": 1.2,
            "b": 0.75,
            "workers": 8,
            "top_k": 10,
        },
    ),
    # --- Embedding baselines ---
    "Qwen3-Embedding-8B": ModelSpec(
        name="Qwen3-Embedding-8B",
        kind="embedding",
        path="/mnt/afs/share/embedding_models/Qwen3-Embedding-8B",
        aliases=("qwen3-embedding-8b", "qwen3-emb-8b"),
        python_env=DEFAULT_NEURAL_PYTHON,
        defaults={
            "backend_class": "QwenEmbedding",
            "max_length": 8192,
            "batch_size": 1,
            "query_batch_size": 1,
            "attention": "sdpa",
            "default_instruction": "Given a web search query, retrieve relevant passages that answer the query",
        },
    ),
    "jina-embeddings-v5-text-small": ModelSpec(
        name="jina-embeddings-v5-text-small",
        kind="embedding",
        path="/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/jina-embeddings-v5-text-small",
        aliases=("jina-v5-text-small", "jina-v5-small"),
        python_env=DEFAULT_NEURAL_PYTHON,
        defaults={
            "backend_class": "JinaV5Embedding",
            "max_length": 8192,
            "batch_size": 8,
            "query_batch_size": 1,
            "adapter": "retrieval",
        },
    ),
    "Nemotron-3.5-Embed-8B": ModelSpec(
        name="Nemotron-3.5-Embed-8B",
        kind="embedding",
        path="/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Nemotron-3.5-Embed-8B-BF16",
        aliases=("nemotron-3.5-embed-8b", "Nemotron-3.5-Embed-8B-BF16", "nemotron-3.5-embedding-8b"),
        python_env=DEFAULT_NEURAL_PYTHON,
        defaults={
            "backend_class": "NemotronEmbed",
            "max_length": 8192,
            "batch_size": 1,
            "query_batch_size": 1,
            "attention": "sdpa",
        },
    ),
    # --- Reranker baselines ---
    "KaLM-Reranker-V1-Large-R2": ModelSpec(
        name="KaLM-Reranker-V1-Large-R2",
        kind="reranker",
        path="/mnt/afs2/202611/embedding_models/lychee_reranker/hf/KaLM-Reranker-V1-Large-R2",
        aliases=("lychee-reranker-v1-large-r2", "lychee-reranker-V1-large-r2", "kalm-reranker-v1-large-r2"),
        python_env=DEFAULT_KALM_PYTHON,
        defaults={
            "backend_class": "KaLMReranker",
            "max_length": 1024,
            "query_max_length": 512,
            "batch_size": 8,
            "chunk_size": 4,
            "score_batch_size": 8,
            "attention": "sdpa",
            "default_instruction": "Given a query, retrieve documents that answer the query.",
        },
    ),
    "Qwen3-Reranker-8B": ModelSpec(
        name="Qwen3-Reranker-8B",
        kind="reranker",
        path="/mnt/afs/share/embedding_models/lychee_reranker/rerank_models/Qwen3-Reranker-8B",
        aliases=("qwen3-reranker-8b",),
        python_env=DEFAULT_NEURAL_PYTHON,
        defaults={
            "backend_class": "Qwen3Reranker",
            "max_length": 8192,
            "score_batch_size": 4,
            "attention": "sdpa",
            "default_instruction": "Given a web search query, retrieve relevant passages that answer the query",
        },
    ),
    "Nemotron-3.5-Rerank-8B": ModelSpec(
        name="Nemotron-3.5-Rerank-8B",
        kind="reranker",
        path="/mnt/afs2/202611/embedding_models/lychee_reranker/third_party_rerankers/Nemotron-3.5-Rerank-8B-BF16",
        aliases=("nemotron-3.5-rerank-8b", "Nemotron-3.5-Rerank-8B-BF16", "nemotron3.5-reranker-8b"),
        python_env=DEFAULT_NEURAL_PYTHON,
        defaults={
            "backend_class": "NemotronReranker",
            "max_length": 8192,
            "score_batch_size": 4,
            "attention": "sdpa",
        },
    ),
    # --- Local LLMs ---
    "gemma-4-E4B-it": ModelSpec(
        name="gemma-4-E4B-it",
        kind="local_llm",
        path="/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/gemma-4-E4B-it",
        aliases=("gemma4-e4b-it",),
        python_env=DEFAULT_BENCH_PYTHON,
        serving_env=DEFAULT_VLLM_ENV,
        defaults={
            "serving_family": "gemma4",
            "tool_call_parser": "gemma4",
            "reasoning_parser": "gemma4",
            "language_model_only": True,
            "enable_thinking": True,
            "preserve_thinking": False,
            "parallel_tool_calls": False,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
        },
    ),
    "gemma-4-31B-it": ModelSpec(
        name="gemma-4-31B-it",
        kind="local_llm",
        path="/mnt/afs/share/gemma-4-31B-it",
        aliases=("gemma4-31b-it", "gemma4-31B-it"),
        python_env=DEFAULT_BENCH_PYTHON,
        serving_env=DEFAULT_VLLM_ENV,
        defaults={
            "serving_family": "gemma4",
            "tool_call_parser": "gemma4",
            "reasoning_parser": "gemma4",
            "language_model_only": True,
            "enable_thinking": True,
            "preserve_thinking": False,
            "parallel_tool_calls": False,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
        },
    ),
    "Qwen3.8-27B": ModelSpec(
        name="Qwen3.8-27B",
        kind="local_llm",
        path="/mnt/afs2/202610/Qwen3.8-27B",
        aliases=("qwen3.8-27b",),
        python_env=DEFAULT_BENCH_PYTHON,
        serving_env=DEFAULT_VLLM_ENV,
        # https://huggingface.co/Qwen/Qwen3.8-27B#api-usage
        defaults={
            "serving_family": "qwen3",
            "tool_call_parser": "qwen3_coder",
            "reasoning_parser": "qwen3",
            "language_model_only": True,
            "vllm_worker_cls": "dci_bench.backends.vllm_gdn_worker.GDNWarmupWorker",
            "enable_thinking": True,
            "reasoning_effort": "xhigh",
            "preserve_thinking": True,
            "parallel_tool_calls": False,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
    ),
    "Qwen3.6-35B-A3B": ModelSpec(
        name="Qwen3.6-35B-A3B",
        kind="local_llm",
        path="/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Qwen3.6-35B-A3B",
        aliases=("qwen3.6-35b-a3b",),
        python_env=DEFAULT_BENCH_PYTHON,
        serving_env=DEFAULT_VLLM_ENV,
        # https://huggingface.co/Qwen/Qwen3.6-35B-A3B#using-qwen36-via-the-chat-completions-api
        defaults={
            "serving_family": "qwen3",
            "tool_call_parser": "qwen3_coder",
            "reasoning_parser": "qwen3",
            "language_model_only": True,
            "vllm_worker_cls": "dci_bench.backends.vllm_gdn_worker.GDNWarmupWorker",
            "enable_thinking": True,
            "preserve_thinking": True,
            "parallel_tool_calls": False,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        },
    ),
    "Qwen4-35B-A3B": ModelSpec(
        name="Qwen4-35B-A3B",
        kind="local_llm",
        path="/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/Qwen4-35B-A3B",
        aliases=("qwen4-35b-a3b",),
        python_env=DEFAULT_BENCH_PYTHON,
        serving_env=DEFAULT_QWEN4_VLLM_ENV,
        # https://huggingface.co/Qwen/Qwen4-35B-A3B#api-usage
        defaults={
            "serving_family": "qwen4",
            "tool_call_parser": "qwen4",
            "reasoning_parser": "qwen4",
            "language_model_only": True,
            "trust_remote_code": True,
            "vllm_use_rust_frontend": True,
            # This Qwen4 wheel omits numa_wrapper.sh, so automatic binding
            # exits before EngineCore can start on a multi-NUMA GPU node.
            "vllm_extra_args": "--no-numa-bind",
            "enable_thinking": True,
            "reasoning_effort": "high",
            "preserve_thinking": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
    ),
    "MiniCPM5-15B-A2.5B": ModelSpec(
        name="MiniCPM5-15B-A2.5B",
        kind="local_llm",
        path="/mnt/afs2/202611/embedding_models/dci-bench/pretrained_models/MiniCPM5-15B-A2.5B",
        aliases=("minicpm5-15b-a2.5b",),
        python_env=DEFAULT_BENCH_PYTHON,
        serving_env=DEFAULT_MINICPM5_MOE_VLLM_ENV,
        # https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B#quickstart
        defaults={
            "serving_family": "minicpm5",
            "tool_call_parser": "minicpm5",
            "reasoning_parser": "qwen3",
            # The pinned nightly's FA2 PTX fails on the RTX 5090/R580 host.
            # Triton compiles attention for the GPU instead of loading FA2.
            "vllm_extra_args": "--attention-backend TRITON_ATTN",
            "enable_thinking": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": -1,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            # The model card suggests 1.05 only if repetition is observed.
            "repetition_penalty": 1.0,
        },
    ),
}

_ALIAS_INDEX: dict[str, str] = {}


def _rebuild_alias_index() -> None:
    _ALIAS_INDEX.clear()
    for canonical, spec in MODELS.items():
        _ALIAS_INDEX[canonical.casefold()] = canonical
        for alias in spec.aliases:
            _ALIAS_INDEX[alias.casefold()] = canonical


_rebuild_alias_index()


def register_model(spec: ModelSpec) -> None:
    """Register a built-in, local, or remote API model specification."""
    if spec.kind not in MODEL_KINDS:
        raise ValueError(f"Unsupported model kind {spec.kind!r}; expected {MODEL_KINDS}")
    if not spec.name:
        raise ValueError("Model name must be non-empty")
    MODELS[spec.name] = spec
    _rebuild_alias_index()


def _api_specs() -> dict[str, ModelSpec]:
    from dci_bench.models.api_config import load_api_model_specs

    return load_api_model_specs()


def get_model(name: str, *, backend_manifest: str | Path | None = None) -> ModelSpec:
    """Resolve a model by canonical name or case-insensitive alias.

    When ``backend_manifest`` is supplied for an unlisted model, returns an
    ``api_llm`` spec so remote APIs and custom servers work without editing code.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Model name must be a non-empty string")
    key = name.strip()
    folded = key.casefold()
    canonical = _ALIAS_INDEX.get(folded)
    if canonical is not None:
        return MODELS[canonical]
    api_specs = _api_specs()
    for spec in api_specs.values():
        if spec.name.casefold() == folded or any(alias.casefold() == folded for alias in spec.aliases):
            return spec
    if backend_manifest is not None:
        return ModelSpec(
            name=key,
            kind="api_llm",
            path=None,
            python_env=DEFAULT_BENCH_PYTHON,
            defaults={"backend_manifest": str(Path(backend_manifest).resolve())},
        )
    available = ", ".join((*MODELS, *api_specs))
    raise ValueError(f"Unknown model {name!r}; available models: {available}")


def list_models(*, kind: str | None = None) -> list[ModelSpec]:
    specs = [*MODELS.values(), *_api_specs().values()]
    if kind is not None:
        if kind not in MODEL_KINDS:
            raise ValueError(f"Unknown model kind {kind!r}")
        specs = [s for s in specs if s.kind == kind]
    return specs
