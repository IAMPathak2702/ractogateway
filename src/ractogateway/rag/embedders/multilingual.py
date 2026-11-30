"""Curated multilingual embedding presets and a one-line factory.

Example
-------
>>> from ractogateway.rag.embedders import get_multilingual_embedder
>>> embedder = get_multilingual_embedder("local-small")  # offline, 100+ languages
>>> doc_vecs = embedder.embed(["Bonjour le monde", "Hallo Welt"])
>>> query_vec = embedder.embed_query("greeting")

Local presets download weights from the Hugging Face Hub on first use (or
load them from disk -- pass ``model="/path/to/dir", local_files_only=True``).
"""

from __future__ import annotations

import importlib
from typing import Any

from ractogateway.rag.embedders.base import BaseEmbedder

_PKG = "ractogateway.rag.embedders"

#: Recommended multilingual embedding models, keyed by preset name.
#:
#: Each entry describes: ``class`` (``"module:Class"`` inside
#: :mod:`ractogateway.rag.embedders`), ``provider``, ``model``, ``dims``,
#: ``local`` (runs on your hardware), ``languages`` note, ``extra`` (pip
#: extra) and default constructor ``kwargs``.
MULTILINGUAL_EMBEDDERS: dict[str, dict[str, Any]] = {
    # ---------------------------------------------------------------- local
    "local-small": {
        "class": "sentence_transformer_embedder:SentenceTransformerEmbedder",
        "provider": "sentence-transformers",
        "model": "intfloat/multilingual-e5-small",
        "dims": 384,
        "local": True,
        "languages": "~100 languages (XLM-R based); fast on CPU",
        "extra": "rag-local-embed",
        "kwargs": {},
    },
    "local-base": {
        "class": "sentence_transformer_embedder:SentenceTransformerEmbedder",
        "provider": "sentence-transformers",
        "model": "intfloat/multilingual-e5-base",
        "dims": 768,
        "local": True,
        "languages": "~100 languages (XLM-R based)",
        "extra": "rag-local-embed",
        "kwargs": {},
    },
    "local-large": {
        "class": "sentence_transformer_embedder:SentenceTransformerEmbedder",
        "provider": "sentence-transformers",
        "model": "BAAI/bge-m3",
        "dims": 1024,
        "local": True,
        "languages": "100+ languages, 8192-token inputs; no query/passage prefixes",
        "extra": "rag-local-embed",
        "kwargs": {},
    },
    "local-minilm": {
        "class": "sentence_transformer_embedder:SentenceTransformerEmbedder",
        "provider": "sentence-transformers",
        "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "dims": 384,
        "local": True,
        "languages": "50+ languages; smallest / fastest, symmetric (paraphrase) model",
        "extra": "rag-local-embed",
        "kwargs": {},
    },
    "local-gte": {
        "class": "sentence_transformer_embedder:SentenceTransformerEmbedder",
        "provider": "sentence-transformers",
        "model": "Alibaba-NLP/gte-multilingual-base",
        "dims": 768,
        "local": True,
        "languages": "70+ languages, 8192-token inputs (needs trust_remote_code)",
        "extra": "rag-local-embed",
        "kwargs": {"trust_remote_code": True},
    },
    "local-qwen3": {
        "class": "hf_local_embedder:HuggingFaceLocalEmbedder",
        "provider": "transformers",
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "dims": 1024,
        "local": True,
        "languages": "100+ languages incl. code; instruct-style queries, last-token pooling",
        "extra": "rag-hf-embed",
        "kwargs": {"pooling": "last_token", "max_length": 8192},
    },
    "local-transformers": {
        "class": "hf_local_embedder:HuggingFaceLocalEmbedder",
        "provider": "transformers",
        "model": "BAAI/bge-m3",
        "dims": 1024,
        "local": True,
        "languages": "100+ languages; plain transformers (no sentence-transformers)",
        "extra": "rag-hf-embed",
        "kwargs": {"pooling": "cls", "max_length": 8192},
    },
    "onnx": {
        "class": "fastembed_embedder:FastEmbedEmbedder",
        "provider": "fastembed",
        "model": "intfloat/multilingual-e5-large",
        "dims": 1024,
        "local": True,
        "languages": "~100 languages; ONNX Runtime on CPU, no PyTorch",
        "extra": "rag-fastembed",
        "kwargs": {},
    },
    "ollama": {
        "class": "ollama_embedder:OllamaEmbedder",
        "provider": "ollama",
        "model": "bge-m3",
        "dims": 1024,
        "local": True,
        "languages": "100+ languages (run `ollama pull bge-m3` first)",
        "extra": "ollama",
        "kwargs": {},
    },
    "hf-inference": {
        "class": "huggingface_embedder:HuggingFaceInferenceEmbedder",
        "provider": "huggingface-inference",
        "model": "BAAI/bge-m3",
        "dims": 1024,
        "local": False,
        "languages": "100+ languages; HF Inference / Endpoints / self-hosted TEI",
        "extra": "huggingface",
        "kwargs": {},
    },
    # ---------------------------------------------------------------- cloud
    "openai": {
        "class": "openai_embedder:OpenAIEmbedder",
        "provider": "openai",
        "model": "text-embedding-3-large",
        "dims": 3072,
        "local": False,
        "languages": "strong multilingual (MIRACL); Matryoshka `dimensions`",
        "extra": "openai",
        "kwargs": {},
    },
    "cohere": {
        "class": "cohere_embedder:CohereEmbedder",
        "provider": "cohere",
        "model": "embed-multilingual-v3.0",
        "dims": 1024,
        "local": False,
        "languages": "100+ languages",
        "extra": "rag-cohere",
        "kwargs": {},
    },
    "cohere-v4": {
        "class": "cohere_embedder:CohereEmbedder",
        "provider": "cohere",
        "model": "embed-v4.0",
        "dims": 1536,
        "local": False,
        "languages": "100+ languages; Matryoshka 256/512/1024/1536",
        "extra": "rag-cohere",
        "kwargs": {},
    },
    "jina": {
        "class": "jina_embedder:JinaEmbedder",
        "provider": "jina",
        "model": "jina-embeddings-v3",
        "dims": 1024,
        "local": False,
        "languages": "89 languages; task-specific LoRA adapters, Matryoshka",
        "extra": "rag-http-embed",
        "kwargs": {},
    },
    "voyage": {
        "class": "voyage_embedder:VoyageEmbedder",
        "provider": "voyage",
        "model": "voyage-3.5",
        "dims": 1024,
        "local": False,
        "languages": "multilingual general-purpose; Matryoshka 256-2048",
        "extra": "rag-voyage",
        "kwargs": {},
    },
    "voyage-multilingual": {
        "class": "voyage_embedder:VoyageEmbedder",
        "provider": "voyage",
        "model": "voyage-multilingual-2",
        "dims": 1024,
        "local": False,
        "languages": "multilingual-specialised (older generation)",
        "extra": "rag-voyage",
        "kwargs": {},
    },
    "google": {
        "class": "google_embedder:GoogleEmbedder",
        "provider": "google",
        "model": "gemini-embedding-001",
        "dims": 3072,
        "local": False,
        "languages": "100+ languages; Matryoshka 768/1536/3072",
        "extra": "google",
        "kwargs": {"task_type": "RETRIEVAL_DOCUMENT"},
    },
    "bedrock": {
        "class": "bedrock_embedder:BedrockEmbedder",
        "provider": "aws-bedrock",
        "model": "amazon.titan-embed-text-v2:0",
        "dims": 1024,
        "local": False,
        "languages": "100+ languages (preview quality outside English); 256/512/1024",
        "extra": "bedrock",
        "kwargs": {},
    },
    "bedrock-cohere": {
        "class": "bedrock_embedder:BedrockEmbedder",
        "provider": "aws-bedrock",
        "model": "cohere.embed-multilingual-v3",
        "dims": 1024,
        "local": False,
        "languages": "100+ languages (Cohere on Bedrock)",
        "extra": "bedrock",
        "kwargs": {},
    },
    "mistral": {
        "class": "mistral_embedder:MistralEmbedder",
        "provider": "mistral",
        "model": "mistral-embed",
        "dims": 1024,
        "local": False,
        "languages": "best on English + major European languages",
        "extra": "rag-http-embed",
        "kwargs": {},
    },
}


def list_multilingual_embedders(*, local: bool | None = None) -> list[str]:
    """Return preset names, optionally filtered to local (``True``) or cloud (``False``)."""
    return [
        name
        for name, spec in MULTILINGUAL_EMBEDDERS.items()
        if local is None or bool(spec["local"]) is local
    ]


def get_multilingual_embedder(name: str = "local-small", **kwargs: Any) -> BaseEmbedder:
    """Build a recommended multilingual embedder from a preset name.

    Parameters
    ----------
    name:
        A key of :data:`MULTILINGUAL_EMBEDDERS` (e.g. ``"local-small"``,
        ``"local-large"``, ``"local-qwen3"``, ``"onnx"``, ``"ollama"``,
        ``"openai"``, ``"cohere"``, ``"jina"``, ``"voyage"``, ``"google"``,
        ``"bedrock"``, ``"mistral"``).
    **kwargs:
        Constructor overrides (``model=``, ``device=``, ``api_key=``,
        ``dimensions=``...).  They take precedence over the preset defaults.

    Raises
    ------
    ValueError
        If *name* is not a known preset.
    """
    spec = MULTILINGUAL_EMBEDDERS.get(name)
    if spec is None:
        known = ", ".join(sorted(MULTILINGUAL_EMBEDDERS))
        raise ValueError(f"Unknown multilingual embedder preset {name!r}. Known: {known}")
    module_name, _, class_name = str(spec["class"]).partition(":")
    cls = getattr(importlib.import_module(f"{_PKG}.{module_name}"), class_name)
    params: dict[str, Any] = {"model": spec["model"], **spec["kwargs"], **kwargs}
    embedder = cls(**params)
    if not isinstance(embedder, BaseEmbedder):  # pragma: no cover - defensive
        raise TypeError(f"{class_name} is not a BaseEmbedder")
    return embedder
