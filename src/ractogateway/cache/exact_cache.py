"""Exact-match key-value cache with LRU eviction and optional TTL.

Uses ``collections.OrderedDict`` for O(1) get / put / evict — a standard
least-recently-used (LRU) cache pattern.  No external dependencies.

Thread-safety is provided by a ``threading.Lock`` so the cache is safe to
share across threads without any external synchronisation.

Keys
----
Developer kits call :meth:`ExactMatchCache.get_key` / :meth:`put_key` with a
fingerprint of the **whole request** (see
:func:`ractogateway.cache._keys.request_fingerprint`): namespace, model,
system prompt, history, tools, attachments, response model and every
generation parameter.  Set ``ChatConfig.cache_namespace`` to a tenant / user /
conversation id whenever answers depend on who is asking.

Every hit returns a **copy** with ``cost_usd=0.0`` and ``cache_hit=True``, so
callers cannot mutate the stored entry and budgets are not charged again.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict

from ractogateway.adapters.base import LLMResponse
from ractogateway.cache._models import CacheConfig, CacheEntry, CacheStats, hit_copy, stored_copy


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


class ExactMatchCache:
    """Ultra-low-latency key-value cache for identical LLM requests.

    Parameters
    ----------
    max_size:
        LRU capacity.  ``0`` = unlimited (no eviction).
    ttl_seconds:
        Entries older than *ttl_seconds* are treated as misses and
        transparently evicted.  ``None`` disables expiry.

    Example::

        from ractogateway.cache import ExactMatchCache

        cache = ExactMatchCache(max_size=512, ttl_seconds=3600)
        kit = OpenAIDeveloperKit(model="gpt-4o", exact_cache=cache)
        kit.chat(ChatConfig(user_message="...", cache_namespace=f"user:{user_id}"))
    """

    def __init__(
        self,
        max_size: int = 1024,
        ttl_seconds: float | None = None,
    ) -> None:
        self._config = CacheConfig(max_size=max_size, ttl_seconds=ttl_seconds)
        # OrderedDict: insertion order = LRU order; move_to_end(key) on hit.
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------
    # Key-based API (used by the developer kits)
    # ------------------------------------------------------------------

    def get_key(self, key: str) -> LLMResponse | None:
        """Return a copy of the cached response for *key*, or ``None``."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            if self._config.ttl_seconds is not None:
                age = time.monotonic() - entry.created_at
                if age > self._config.ttl_seconds:
                    del self._store[key]
                    self._misses += 1
                    return None
            self._store.move_to_end(key)
            entry.hit_count += 1
            self._hits += 1
            response = entry.response
        return hit_copy(response)

    def put_key(self, key: str, response: LLMResponse) -> None:
        """Store a detached copy of *response* under *key*; evicts LRU at capacity."""
        snapshot = stored_copy(response)
        with self._lock:
            if key in self._store:
                self._store[key].response = snapshot
                self._store[key].created_at = time.monotonic()
                self._store.move_to_end(key)
                return
            self._store[key] = CacheEntry(response=snapshot, created_at=time.monotonic())
            self._store.move_to_end(key)
            cap = self._config.max_size
            if cap > 0:
                while len(self._store) > cap:
                    self._store.popitem(last=False)

    def invalidate_key(self, key: str) -> bool:
        """Remove the entry for *key*.  Returns ``True`` if it was present."""
        with self._lock:
            return self._store.pop(key, None) is not None

    # ------------------------------------------------------------------
    # Legacy positional API
    # ------------------------------------------------------------------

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

    def clear(self) -> None:
        """Evict all cached entries and reset counters."""
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    @property
    def stats(self) -> CacheStats:
        """Return a snapshot of hit/miss/size counters."""
        with self._lock:
            return CacheStats(hits=self._hits, misses=self._misses, size=len(self._store))

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def __repr__(self) -> str:  # pragma: no cover
        s = self.stats
        return (
            f"ExactMatchCache(max_size={self._config.max_size}, "
            f"ttl={self._config.ttl_seconds}s, "
            f"size={s.size}, hit_rate={s.hit_rate:.1%})"
        )
