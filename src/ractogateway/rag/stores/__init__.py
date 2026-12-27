"""RAG vector stores."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.rag.stores.base import BaseVectorStore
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
            "ractogateway.rag.stores.base": ("BaseVectorStore",),
            "ractogateway.rag.stores.chroma_store": ("ChromaStore",),
            "ractogateway.rag.stores.faiss_store": ("FAISSStore",),
            "ractogateway.rag.stores.in_memory_store": ("InMemoryVectorStore",),
            "ractogateway.rag.stores.milvus_store": ("MilvusStore",),
            "ractogateway.rag.stores.pgvector_store": ("PGVectorStore",),
            "ractogateway.rag.stores.pinecone_store": ("PineconeStore",),
            "ractogateway.rag.stores.qdrant_store": ("QdrantStore",),
            "ractogateway.rag.stores.weaviate_store": ("WeaviateStore",),
        },
    )


__all__ = [
    "BaseVectorStore",
    "ChromaStore",
    "FAISSStore",
    "InMemoryVectorStore",
    "MilvusStore",
    "PGVectorStore",
    "PineconeStore",
    "QdrantStore",
    "WeaviateStore",
]
