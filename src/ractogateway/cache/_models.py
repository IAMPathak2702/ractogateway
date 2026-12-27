"""Shared data models for caching subsystem."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ractogateway.adapters.base import LLMResponse


def stored_copy(response: LLMResponse) -> LLMResponse:
    """Detached copy for storage: callers mutating their object cannot poison the cache.

    ``raw`` (the provider SDK object) is dropped; it is not safely copyable and
    is meaningless on a replay.
    """
    return response.model_copy(update={"raw": None}, deep=True)


def hit_copy(response: LLMResponse) -> LLMResponse:
    """Fresh copy handed out on a cache hit.

    The provider was not called, so ``cost_usd`` is ``0.0`` (budgets must not be
    charged again) and ``provider_calls`` is ``0``.
    """
    return response.model_copy(
        update={"cost_usd": 0.0, "cache_hit": True, "provider_calls": 0}, deep=True
    )


class CacheConfig(BaseModel):
    """Configuration for cache instances.

    Parameters
    ----------
    max_size:
        Maximum number of entries to hold.  When full, the least-recently-used
        entry is evicted (LRU policy).  ``0`` means unlimited.
    ttl_seconds:
        Time-to-live in seconds.  Entries older than this are treated as
        misses and evicted lazily.  ``None`` disables TTL.
    """

    max_size: int = Field(default=1024, ge=0)
    ttl_seconds: float | None = Field(default=None, gt=0)


class CacheEntry(BaseModel):
    """A single cached LLM response."""

    response: LLMResponse
    created_at: float = Field(description="Monotonic timestamp of insertion (time.monotonic()).")
    hit_count: int = Field(default=0, ge=0)

    model_config = {"arbitrary_types_allowed": True}


class CacheStats(BaseModel):
    """Snapshot of cache performance counters."""

    hits: int = Field(default=0, ge=0, description="Requests served from cache.")
    misses: int = Field(default=0, ge=0, description="Requests that bypassed the cache.")
    size: int = Field(default=0, ge=0, description="Current number of stored entries.")

    @property
    def total(self) -> int:
        """Total requests seen by the cache."""
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction of requests that were cache hits (0.0-1.0)."""
        return self.hits / self.total if self.total else 0.0

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"CacheStats(hits={self.hits}, misses={self.misses}, "
            f"size={self.size}, hit_rate={self.hit_rate:.1%})"
        )


class SemanticCacheConfig(BaseModel):
    """Configuration for the semantic similarity cache.

    Parameters
    ----------
    threshold:
        Minimum cosine similarity (0.0-1.0) required to declare a cache hit.
        Defaults to ``0.95`` (very strict — avoids false positives).
    max_size:
        Maximum entries before LRU eviction.  ``0`` means unlimited.
    ttl_seconds:
        Optional TTL; ``None`` disables expiry.
    """

    threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    max_size: int = Field(default=512, ge=0)
    ttl_seconds: float | None = Field(default=None, gt=0)


class SemanticCacheEntry(BaseModel):
    """One entry in the semantic cache, pairing an embedding with a response."""

    vector: list[float] = Field(description="Embedding of the original query.")
    response: LLMResponse
    created_at: float
    hit_count: int = Field(default=0, ge=0)
    scope: str = Field(
        default="",
        description="Request scope (namespace, model, prompt, history...). Only "
        "entries with the same scope are compared.",
    )
    norm: float = Field(default=0.0, ge=0.0, description="Cached L2 norm of ``vector``.")

    model_config = {"arbitrary_types_allowed": True}

    def model_post_init(self, context: Any, /) -> None:
        # Store vector as plain list for easy serialisation / comparison.
        self.vector = list(self.vector)
        if not self.norm:
            self.norm = sum(x * x for x in self.vector) ** 0.5
