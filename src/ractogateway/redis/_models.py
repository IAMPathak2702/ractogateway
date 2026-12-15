"""Pydantic configuration models for the Redis infrastructure layer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RateLimitConfig(BaseModel):
    """Configuration for :class:`RedisRateLimiter`.

    Parameters
    ----------
    max_tokens_per_minute:
        Maximum LLM tokens a single ``user_id`` may consume in any window of
        ``window_seconds`` (the name keeps its historical one-minute meaning).
    window_seconds:
        Window length (default 60).
    algorithm:
        ``"sliding"`` (default): the last ``window_seconds`` at any instant,
        no boundary bursts.  ``"fixed"``: calendar windows, cheaper, but up to
        2x the limit across a window boundary.
    key_prefix:
        Redis key namespace.
    """

    max_tokens_per_minute: int = Field(default=10_000, gt=0)
    window_seconds: float = Field(default=60.0, gt=0)
    algorithm: Literal["sliding", "fixed"] = "sliding"
    key_prefix: str = Field(default="ractogateway:ratelimit")


class ChatMemoryConfig(BaseModel):
    """Configuration for :class:`RedisChatMemory`.

    Parameters
    ----------
    max_turns:
        Maximum number of *conversation turns* to retain.  Each turn consists of
        one user message and one assistant message, so up to ``max_turns * 2``
        raw messages are stored per conversation.
    ttl_seconds:
        Optional TTL.  Every ``append()`` call refreshes the expiry on the
        underlying Redis list.  ``None`` disables expiry.
    key_prefix:
        Redis key namespace.  Each conversation is stored at
        ``"{key_prefix}:{conversation_id}"``.
    """

    max_turns: int = Field(default=10, gt=0)
    ttl_seconds: float | None = Field(default=None, gt=0)
    key_prefix: str = Field(default="ractogateway:memory")
