"""Parts shared by the caches: hit counters and the legacy positional API."""

from __future__ import annotations

import hashlib
import threading

from ractogateway.adapters.base import LLMResponse
from ractogateway.cache._models import CacheStats


def _make_key(
    user_message: str,
    system_prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Legacy 5-field key used by the positional :meth:`ExactMatchCache.get` API.

    Kits do not use it: it ignores history, tools and namespace.  Kept so code
    that calls ``cache.get(user_message, system_prompt, ...)`` directly works.
    """
    raw = "\x00".join([user_message, system_prompt, model, str(temperature), str(max_tokens)])
    return hashlib.sha256(raw.encode()).hexdigest()


class CountingCache:
    """Hit and miss counters, guarded by ``_lock``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _size(self) -> int:  # pragma: no cover - caches override
        """Number of entries (the caller holds the lock)."""
        raise NotImplementedError

    @property
    def stats(self) -> CacheStats:
        """Return a snapshot of hit/miss/size counters."""
        with self._lock:
            return CacheStats(hits=self._hits, misses=self._misses, size=self._size())

    def __len__(self) -> int:
        with self._lock:
            return self._size()


class KeyedCache(CountingCache):
    """Exact-match cache: subclasses store by key, this adds the 5-field API."""

    def get_key(self, key: str) -> LLMResponse | None:  # pragma: no cover
        """Return a copy of the cached response for *key*, or ``None``."""
        raise NotImplementedError

    def put_key(self, key: str, response: LLMResponse) -> None:  # pragma: no cover
        """Store a detached copy of *response* under *key*."""
        raise NotImplementedError

    def invalidate_key(self, key: str) -> bool:  # pragma: no cover
        """Remove the entry for *key*.  Returns ``True`` if it was present."""
        raise NotImplementedError

    def get(
        self,
        user_message: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse | None:
        """Legacy lookup by 5 fields.  Prefer :meth:`get_key` with a full fingerprint."""
        return self.get_key(_make_key(user_message, system_prompt, model, temperature, max_tokens))

    def put(
        self,
        user_message: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        response: LLMResponse,
    ) -> None:
        """Legacy store by 5 fields.  Prefer :meth:`put_key`."""
        self.put_key(
            _make_key(user_message, system_prompt, model, temperature, max_tokens), response
        )

    def invalidate(
        self,
        user_message: str,
        system_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> bool:
        """Remove a specific legacy-keyed entry.  Returns ``True`` if it was present."""
        return self.invalidate_key(
            _make_key(user_message, system_prompt, model, temperature, max_tokens)
        )
