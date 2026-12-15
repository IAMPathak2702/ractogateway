"""Semantic similarity cache backed by any embedding function.

Caches LLM responses by semantic meaning rather than exact string match.
When a new query arrives, it is embedded and compared (cosine similarity)
against all stored query embeddings.  If the best match exceeds the
configured threshold, the cached response is returned without making a new
API call — saving cost and latency.

**Embedding protocol:** The cache accepts *any* callable
``(text: str) -> list[float]``.  Wire in the kit's own embed method, a RAG
embedder, or any other embedding service::

    from ractogateway.cache import SemanticCache

    def my_embedder(text: str) -> list[float]:
        # call your embedding API here
        return [0.1, 0.2, ...]

    cache = SemanticCache(embed_fn=my_embedder, similarity_threshold=0.95)

**Scoping:** entries are partitioned by a *scope* string.  Developer kits pass a
hash of the cache namespace, model, system prompt, history, tools and
generation parameters, so a cached answer is only reused for a similar
question asked under the same conditions (same tenant, persona, language...).

**Async:** kits call :meth:`SemanticCache.alookup` / :meth:`aput` from
``achat()``, which run the embedding and the scan in a worker thread so the
event loop is never blocked.

**Vector index:** entries are indexed per scope and vector size
(:mod:`ractogateway.cache._index`).  A lookup is one matrix-vector product
over the entries of *its own scope* — numpy by default, FAISS with
``index="faiss"``, pure Python without numpy, or your own index via
``index=factory``.  Earlier versions scanned every entry in interpreted Python.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from ractogateway.adapters.base import LLMResponse
from ractogateway.cache._index import IndexKind, VectorIndex, index_factory
from ractogateway.cache._models import (
    CacheStats,
    SemanticCacheConfig,
    SemanticCacheEntry,
    hit_copy,
    stored_copy,
)

# Type alias for the embedding callable protocol.
EmbedFn = Callable[[str], list[float]]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors in O(d) time.

    Returns a value in [-1.0, 1.0].  Returns 0.0 for zero-magnitude vectors
    to avoid division by zero.
    """
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    denom = mag_a * mag_b
    return dot / denom if denom > 0.0 else 0.0


class SemanticCache:
    """Vector-similarity cache — returns cached answers for semantically
    similar queries, costing $0 in API calls.

    Parameters
    ----------
    embed_fn:
        Any callable ``(text: str) -> list[float]``.  Called once per *new*
        query (cache miss) and once at ``put()`` time.
    similarity_threshold:
        Minimum cosine similarity to declare a hit.  Default ``0.95`` is
        intentionally strict to avoid incorrect responses.
    max_size:
        Maximum number of entries (LRU eviction).  ``0`` = unlimited.
    ttl_seconds:
        Optional per-entry TTL.  ``None`` disables expiry.
    index:
        ``"auto"`` (numpy when installed, else pure Python), ``"numpy"``,
        ``"faiss"``, ``"python"``, or a factory ``dim -> VectorIndex``.

    Examples
    --------
    ::

        import ractogateway.openai_developer_kit as gpt

        kit = gpt.OpenAIDeveloperKit(model="gpt-4o")

        def embed(text: str) -> list[float]:
            import openai
            r = openai.OpenAI().embeddings.create(
                model="text-embedding-3-small", input=text
            )
            return r.data[0].embedding

        cache = SemanticCache(embed_fn=embed, similarity_threshold=0.95)
    """

    def __init__(
        self,
        embed_fn: EmbedFn,
        similarity_threshold: float = 0.95,
        max_size: int = 512,
        ttl_seconds: float | None = None,
        index: IndexKind | Callable[[int], VectorIndex] = "auto",
    ) -> None:
        self._embedder = embed_fn
        self._index_factory = index_factory(index)
        # (scope, dim) -> index over that partition's entries.
        self._indexes: dict[tuple[str, int], VectorIndex] = {}
        self._config = SemanticCacheConfig(
            threshold=similarity_threshold,
            max_size=max_size,
            ttl_seconds=ttl_seconds,
        )
        # OrderedDict maps a unique key (insertion-time query text) to entry.
        # We iterate values for similarity search; keys for LRU management.
        self._store: OrderedDict[str, SemanticCacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def _store_key(scope: str, query: str) -> str:
        return f"{scope}|{query}"

    #: Candidates fetched per search; expired ones are skipped.
    _CANDIDATES = 8

    def _index_for(self, scope: str, dim: int, *, create: bool) -> VectorIndex | None:
        key = (scope, dim)
        index = self._indexes.get(key)
        if index is None and create:
            index = self._index_factory(dim)
            self._indexes[key] = index
        return index

    def _drop(self, key: str) -> None:
        """Remove *key* from the store and its index (caller holds the lock)."""
        entry = self._store.pop(key, None)
        if entry is None:
            return
        part = (entry.scope, len(entry.vector))
        index = self._indexes.get(part)
        if index is not None:
            index.remove(key)
            if len(index) == 0:
                del self._indexes[part]

    def _expired(self, entry: SemanticCacheEntry, now: float) -> bool:
        ttl = self._config.ttl_seconds
        return ttl is not None and (now - entry.created_at) > ttl

    def _search(self, query_vec: list[float], scope: str) -> LLMResponse | None:
        """Best match inside *scope* via the partition's vector index."""
        now = time.monotonic()
        with self._lock:
            index = self._index_for(scope, len(query_vec), create=False)
            best_key: str | None = None
            best_sim = -1.0
            if index is not None and len(index) > 0:
                for _ in range(2):  # second pass only if every candidate had expired
                    candidates = index.search(query_vec, self._CANDIDATES)
                    expired = [k for k, _ in candidates if self._expired(self._store[k], now)]
                    for key in expired:
                        self._drop(key)
                    live = [(k, s) for k, s in candidates if k not in expired]
                    if live or not expired or len(index) == 0:
                        if live:
                            best_key, best_sim = live[0]
                        break
            if best_key is None or best_sim < self._config.threshold:
                self._misses += 1
                return None
            entry = self._store[best_key]
            self._store.move_to_end(best_key)
            entry.hit_count += 1
            self._hits += 1
            response = entry.response
        return hit_copy(response)

    def lookup(self, query: str, *, scope: str = "") -> tuple[LLMResponse | None, list[float]]:
        """Embed *query* once and search within *scope*.

        Returns ``(response_or_None, query_vector)``.  Pass the vector to
        :meth:`put` on a miss so the query is not embedded a second time.
        """
        vec = list(self._embedder(query))
        return self._search(vec, scope), vec

    def get(self, query: str, *, scope: str = "") -> LLMResponse | None:
        """Return a copy of a cached response if cosine-sim >= threshold within *scope*.

        *scope* partitions the cache: kits pass a hash of the namespace, model,
        system prompt, history and generation parameters, so a hit can only
        come from a request asked under the same conditions.
        """
        return self.lookup(query, scope=scope)[0]

    def put(
        self,
        query: str,
        response: LLMResponse,
        *,
        scope: str = "",
        vector: list[float] | None = None,
    ) -> None:
        """Store a detached copy of *response*.  Evicts the LRU entry at capacity.

        Pass *vector* (from :meth:`lookup`) to skip re-embedding the query.
        """
        vec = list(vector) if vector is not None else list(self._embedder(query))
        entry = SemanticCacheEntry(
            vector=vec,
            response=stored_copy(response),
            created_at=time.monotonic(),
            scope=scope,
        )
        key = self._store_key(scope, query)
        with self._lock:
            self._drop(key)
            self._store[key] = entry
            index = self._index_for(scope, len(vec), create=True)
            assert index is not None
            index.add(key, vec)
            cap = self._config.max_size
            if cap > 0:
                while len(self._store) > cap:
                    self._drop(next(iter(self._store)))

    async def alookup(
        self, query: str, *, scope: str = ""
    ) -> tuple[LLMResponse | None, list[float]]:
        """Async :meth:`lookup`.  Embedding and search run off the event loop."""
        return await asyncio.to_thread(self.lookup, query, scope=scope)

    async def aput(
        self,
        query: str,
        response: LLMResponse,
        *,
        scope: str = "",
        vector: list[float] | None = None,
    ) -> None:
        """Async :meth:`put` (runs in a worker thread)."""
        await asyncio.to_thread(self.put, query, response, scope=scope, vector=vector)

    def clear(self) -> None:
        """Remove all entries and reset counters."""
        with self._lock:
            self._store.clear()
            self._indexes.clear()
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
            f"SemanticCache(threshold={self._config.threshold}, "
            f"max_size={self._config.max_size}, "
            f"size={s.size}, hit_rate={s.hit_rate:.1%})"
        )
