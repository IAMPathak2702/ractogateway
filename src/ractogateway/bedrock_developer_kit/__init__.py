"""Amazon Bedrock Developer Kit — ``from ractogateway import bedrock_developer_kit as bedrock``.

Short usage::

    from ractogateway import bedrock_developer_kit as bedrock

    kit = bedrock.Chat(model="amazon.nova-pro-v1:0", region_name="us-east-1")
    kit = bedrock.BedrockDeveloperKit(...)  # full name (same class)

Install with ``pip install ractogateway[bedrock]``.
"""

from ractogateway._models.chat import ChatConfig, Message, MessageRole
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse, EmbeddingVector
from ractogateway._models.stream import StreamChunk, StreamDelta
from ractogateway.adapters.base import FinishReason, LLMResponse, ToolCallResult
from ractogateway.adapters.bedrock_kit import DEFAULT_BEDROCK_MODEL, BedrockLLMKit
from ractogateway.bedrock_developer_kit._models import (
    BedrockModelInfo,
    ImageGenerationConfig,
    ImageGenerationResponse,
    RerankConfig,
    RerankResponse,
    RerankResult,
)
from ractogateway.bedrock_developer_kit.kit import (
    DEFAULT_BEDROCK_EMBEDDING_MODEL,
    DEFAULT_BEDROCK_IMAGE_MODEL,
    DEFAULT_BEDROCK_RERANK_MODEL,
    BedrockDeveloperKit,
)
from ractogateway.cache.exact_cache import ExactMatchCache
from ractogateway.cache.semantic_cache import SemanticCache
from ractogateway.routing._models import RoutingTier
from ractogateway.routing.router import CostAwareRouter
from ractogateway.truncation._models import TruncationConfig
from ractogateway.truncation.truncator import TokenTruncator

#: Short alias — ``bedrock.Chat(...)`` is identical to ``bedrock.BedrockDeveloperKit(...)``.
Chat = BedrockDeveloperKit

__all__ = [
    "DEFAULT_BEDROCK_EMBEDDING_MODEL",
    "DEFAULT_BEDROCK_IMAGE_MODEL",
    "DEFAULT_BEDROCK_MODEL",
    "DEFAULT_BEDROCK_RERANK_MODEL",
    "BedrockModelInfo",
    "ImageGenerationConfig",
    "ImageGenerationResponse",
    "RerankConfig",
    "RerankResponse",
    "RerankResult",
    "BedrockDeveloperKit",
    "BedrockLLMKit",
    "Chat",
    "ChatConfig",
    "CostAwareRouter",
    "EmbeddingConfig",
    "EmbeddingResponse",
    "EmbeddingVector",
    "ExactMatchCache",
    "FinishReason",
    "LLMResponse",
    "Message",
    "MessageRole",
    "RoutingTier",
    "SemanticCache",
    "StreamChunk",
    "StreamDelta",
    "TokenTruncator",
    "ToolCallResult",
    "TruncationConfig",
]
