"""RAG text processors."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.rag.processors.base import BaseProcessor
    from ractogateway.rag.processors.cleaner import TextCleaner
    from ractogateway.rag.processors.lemmatizer import Lemmatizer
    from ractogateway.rag.processors.pipeline import ProcessingPipeline
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.rag.processors.base": ("BaseProcessor",),
            "ractogateway.rag.processors.cleaner": ("TextCleaner",),
            "ractogateway.rag.processors.lemmatizer": ("Lemmatizer",),
            "ractogateway.rag.processors.pipeline": ("ProcessingPipeline",),
        },
    )


__all__ = [
    "BaseProcessor",
    "Lemmatizer",
    "ProcessingPipeline",
    "TextCleaner",
]
