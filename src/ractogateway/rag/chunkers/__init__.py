"""RAG text chunkers."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.rag.chunkers.base import BaseChunker
    from ractogateway.rag.chunkers.fixed_chunker import FixedChunker
    from ractogateway.rag.chunkers.recursive_chunker import RecursiveChunker
    from ractogateway.rag.chunkers.semantic_chunker import SemanticChunker
    from ractogateway.rag.chunkers.sentence_chunker import SentenceChunker
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.rag.chunkers.base": ("BaseChunker",),
            "ractogateway.rag.chunkers.fixed_chunker": ("FixedChunker",),
            "ractogateway.rag.chunkers.recursive_chunker": ("RecursiveChunker",),
            "ractogateway.rag.chunkers.semantic_chunker": ("SemanticChunker",),
            "ractogateway.rag.chunkers.sentence_chunker": ("SentenceChunker",),
        },
    )


__all__ = [
    "BaseChunker",
    "FixedChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "SentenceChunker",
]
