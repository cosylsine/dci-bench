"""Compatibility shim re-exporting neural baseline backends."""

from dci_bench.models.neural import (
    BACKEND_CLASSES,
    JinaV5Embedding,
    KaLMReranker,
    NemotronEmbed,
    NemotronReranker,
    Qwen3Reranker,
    QwenEmbedding,
)

__all__ = [
    "BACKEND_CLASSES",
    "JinaV5Embedding",
    "KaLMReranker",
    "NemotronEmbed",
    "NemotronReranker",
    "Qwen3Reranker",
    "QwenEmbedding",
]
