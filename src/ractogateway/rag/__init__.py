"""RactoGateway RAG — production-grade Retrieval-Augmented Generation.

Quick start::

    from ractogateway.rag.pipeline import RactoRAG
    from ractogateway.rag.embedders.openai_embedder import OpenAIEmbedder
    from ractogateway.rag.stores.chroma_store import ChromaStore

    rag = RactoRAG(
        vector_store=ChromaStore(collection="my_docs"),
        embedder=OpenAIEmbedder(),
        llm_kit=my_kit,
    )
    rag.ingest("docs/report.pdf")
    response = rag.query("What was the Q3 revenue?")

Components
----------
- **Readers**:   :mod:`ractogateway.rag.readers`
- **Chunkers**:  :mod:`ractogateway.rag.chunkers`
- **Processors**: :mod:`ractogateway.rag.processors`
- **Embedders**: :mod:`ractogateway.rag.embedders`
- **Stores**:    :mod:`ractogateway.rag.stores`
- **Pipeline**:  :class:`~ractogateway.rag.pipeline.RactoRAG`
"""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.rag import chunkers, embedders, processors, readers, stores
    from ractogateway.rag._models.document import Chunk, ChunkMetadata, Document
    from ractogateway.rag._models.retrieval import RAGResponse, RetrievalConfig, RetrievalResult
    from ractogateway.rag.chunkers.fixed_chunker import FixedChunker
    from ractogateway.rag.chunkers.recursive_chunker import RecursiveChunker
    from ractogateway.rag.chunkers.semantic_chunker import SemanticChunker
    from ractogateway.rag.chunkers.sentence_chunker import SentenceChunker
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
    )
    from ractogateway.rag.embedders.ollama_embedder import OllamaEmbedder
    from ractogateway.rag.embedders.openai_embedder import OpenAIEmbedder
    from ractogateway.rag.embedders.sentence_transformer_embedder import (
        SentenceTransformerEmbedder,
    )
    from ractogateway.rag.embedders.voyage_embedder import VoyageEmbedder
    from ractogateway.rag.page_index import PageIndexRAG
    from ractogateway.rag.page_index._models import PageEntry, PageIndexResponse, PageIndexResult
    from ractogateway.rag.pipeline import RactoRAG
    from ractogateway.rag.processors.cleaner import TextCleaner
    from ractogateway.rag.processors.lemmatizer import Lemmatizer
    from ractogateway.rag.processors.pipeline import ProcessingPipeline
    from ractogateway.rag.readers.registry import FileReaderRegistry
    from ractogateway.rag.stores.chroma_store import ChromaStore
    from ractogateway.rag.stores.faiss_store import FAISSStore
    from ractogateway.rag.stores.in_memory_store import InMemoryVectorStore
    from ractogateway.rag.stores.milvus_store import MilvusStore
    from ractogateway.rag.stores.pgvector_store import PGVectorStore
    from ractogateway.rag.stores.pinecone_store import PineconeStore
    from ractogateway.rag.stores.qdrant_store import QdrantStore
    from ractogateway.rag.stores.weaviate_store import WeaviateStore
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.rag._models.document": ("Chunk", "ChunkMetadata", "Document"),
            "ractogateway.rag._models.retrieval": (
                "RAGResponse",
                "RetrievalConfig",
                "RetrievalResult",
            ),
            "ractogateway.rag.chunkers.fixed_chunker": ("FixedChunker",),
            "ractogateway.rag.chunkers.recursive_chunker": ("RecursiveChunker",),
            "ractogateway.rag.chunkers.semantic_chunker": ("SemanticChunker",),
            "ractogateway.rag.chunkers.sentence_chunker": ("SentenceChunker",),
            "ractogateway.rag.embedders.bedrock_embedder": ("BedrockEmbedder",),
            "ractogateway.rag.embedders.cohere_embedder": ("CohereEmbedder",),
            "ractogateway.rag.embedders.download": ("download_embedding_model",),
            "ractogateway.rag.embedders.fastembed_embedder": ("FastEmbedEmbedder",),
            "ractogateway.rag.embedders.google_embedder": ("GoogleEmbedder",),
            "ractogateway.rag.embedders.hf_local_embedder": ("HuggingFaceLocalEmbedder",),
            "ractogateway.rag.embedders.huggingface_embedder": ("HuggingFaceInferenceEmbedder",),
            "ractogateway.rag.embedders.jina_embedder": ("JinaEmbedder",),
            "ractogateway.rag.embedders.mistral_embedder": ("MistralEmbedder",),
            "ractogateway.rag.embedders.multilingual": (
                "MULTILINGUAL_EMBEDDERS",
                "get_multilingual_embedder",
            ),
            "ractogateway.rag.embedders.ollama_embedder": ("OllamaEmbedder",),
            "ractogateway.rag.embedders.openai_embedder": ("OpenAIEmbedder",),
            "ractogateway.rag.embedders.sentence_transformer_embedder": (
                "SentenceTransformerEmbedder",
            ),
            "ractogateway.rag.embedders.voyage_embedder": ("VoyageEmbedder",),
            "ractogateway.rag.page_index": ("PageIndexRAG",),
            "ractogateway.rag.page_index._models": (
                "PageEntry",
                "PageIndexResponse",
                "PageIndexResult",
            ),
            "ractogateway.rag.pipeline": ("RactoRAG",),
            "ractogateway.rag.processors.cleaner": ("TextCleaner",),
            "ractogateway.rag.processors.lemmatizer": ("Lemmatizer",),
            "ractogateway.rag.processors.pipeline": ("ProcessingPipeline",),
            "ractogateway.rag.readers.registry": ("FileReaderRegistry",),
            "ractogateway.rag.stores.chroma_store": ("ChromaStore",),
            "ractogateway.rag.stores.faiss_store": ("FAISSStore",),
            "ractogateway.rag.stores.in_memory_store": ("InMemoryVectorStore",),
            "ractogateway.rag.stores.milvus_store": ("MilvusStore",),
            "ractogateway.rag.stores.pgvector_store": ("PGVectorStore",),
            "ractogateway.rag.stores.pinecone_store": ("PineconeStore",),
            "ractogateway.rag.stores.qdrant_store": ("QdrantStore",),
            "ractogateway.rag.stores.weaviate_store": ("WeaviateStore",),
        },
        modules={
            "chunkers": "ractogateway.rag.chunkers",
            "embedders": "ractogateway.rag.embedders",
            "processors": "ractogateway.rag.processors",
            "readers": "ractogateway.rag.readers",
            "stores": "ractogateway.rag.stores",
        },
    )


__all__ = [
    # Pipelines
    "RactoRAG",
    "PageIndexRAG",
    # PageIndex models
    "PageEntry",
    "PageIndexResult",
    "PageIndexResponse",
    # Models
    "Chunk",
    "ChunkMetadata",
    "Document",
    "RAGResponse",
    "RetrievalConfig",
    "RetrievalResult",
    # Chunkers
    "FixedChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "SentenceChunker",
    # Embedders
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
    "MULTILINGUAL_EMBEDDERS",
    "download_embedding_model",
    "get_multilingual_embedder",
    # Processors
    "Lemmatizer",
    "ProcessingPipeline",
    "TextCleaner",
    # Readers
    "FileReaderRegistry",
    # Stores
    "ChromaStore",
    "FAISSStore",
    "InMemoryVectorStore",
    "MilvusStore",
    "PGVectorStore",
    "PineconeStore",
    "QdrantStore",
    "WeaviateStore",
    # Sub-packages
    "chunkers",
    "embedders",
    "processors",
    "readers",
    "stores",
]
