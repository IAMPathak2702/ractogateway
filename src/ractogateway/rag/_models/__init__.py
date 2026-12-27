"""RAG Pydantic models."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.rag._models.document import Chunk, ChunkMetadata, Document
    from ractogateway.rag._models.retrieval import RAGResponse, RetrievalConfig, RetrievalResult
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
        },
    )


__all__ = [
    "Chunk",
    "ChunkMetadata",
    "Document",
    "RAGResponse",
    "RetrievalConfig",
    "RetrievalResult",
]
