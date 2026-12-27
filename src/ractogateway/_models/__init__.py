"""Shared Pydantic models used across all developer kits."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway._models.chat import ChatConfig, Message, MessageRole
    from ractogateway._models.embedding import (
        EmbeddingConfig,
        EmbeddingResponse,
        EmbeddingVector,
    )
    from ractogateway._models.stream import StreamChunk, StreamDelta
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway._models.chat": ("ChatConfig", "Message", "MessageRole"),
            "ractogateway._models.embedding": (
                "EmbeddingConfig",
                "EmbeddingResponse",
                "EmbeddingVector",
            ),
            "ractogateway._models.stream": ("StreamChunk", "StreamDelta"),
        },
    )


__all__ = [
    "ChatConfig",
    "EmbeddingConfig",
    "EmbeddingResponse",
    "EmbeddingVector",
    "Message",
    "MessageRole",
    "StreamChunk",
    "StreamDelta",
]
