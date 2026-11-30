"""RAG embedding providers.

Every provider SDK is imported lazily, so importing this package never
requires optional dependencies.

Local (run on your own hardware):
    :class:`SentenceTransformerEmbedder`, :class:`HuggingFaceLocalEmbedder`,
    :class:`FastEmbedEmbedder`, :class:`OllamaEmbedder`
    (+ :func:`download_embedding_model` for offline / air-gapped hosts)

Hosted / production APIs:
    :class:`OpenAIEmbedder`, :class:`GoogleEmbedder`, :class:`VoyageEmbedder`,
    :class:`CohereEmbedder`, :class:`JinaEmbedder`, :class:`MistralEmbedder`,
    :class:`BedrockEmbedder`, :class:`HuggingFaceInferenceEmbedder`

Presets: :func:`get_multilingual_embedder` / :data:`MULTILINGUAL_EMBEDDERS`.
"""

from ractogateway.rag.embedders.base import BaseEmbedder
from ractogateway.rag.embedders.bedrock_embedder import BedrockEmbedder
from ractogateway.rag.embedders.cohere_embedder import CohereEmbedder
from ractogateway.rag.embedders.download import download_embedding_model
from ractogateway.rag.embedders.fastembed_embedder import FastEmbedEmbedder
from ractogateway.rag.embedders.google_embedder import GoogleEmbedder
from ractogateway.rag.embedders.hf_local_embedder import HuggingFaceLocalEmbedder
from ractogateway.rag.embedders.huggingface_embedder import HuggingFaceInferenceEmbedder
from ractogateway.rag.embedders.jina_embedder import JinaEmbedder
from ractogateway.rag.embedders.mistral_embedder import MistralEmbedder
from ractogateway.rag.embedders.multilingual import (
    MULTILINGUAL_EMBEDDERS,
    get_multilingual_embedder,
    list_multilingual_embedders,
)
from ractogateway.rag.embedders.ollama_embedder import OllamaEmbedder
from ractogateway.rag.embedders.openai_embedder import OpenAIEmbedder
from ractogateway.rag.embedders.sentence_transformer_embedder import (
    SentenceTransformerEmbedder,
)
from ractogateway.rag.embedders.voyage_embedder import VoyageEmbedder

__all__ = [
    "MULTILINGUAL_EMBEDDERS",
    "BaseEmbedder",
    "BedrockEmbedder",
    "CohereEmbedder",
    "FastEmbedEmbedder",
    "GoogleEmbedder",
    "HuggingFaceInferenceEmbedder",
    "HuggingFaceLocalEmbedder",
    "JinaEmbedder",
    "MistralEmbedder",
    "OllamaEmbedder",
    "OpenAIEmbedder",
    "SentenceTransformerEmbedder",
    "VoyageEmbedder",
    "download_embedding_model",
    "get_multilingual_embedder",
    "list_multilingual_embedders",
]
