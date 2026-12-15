"""Vector indexes for :class:`~ractogateway.cache.SemanticCache`.

A lookup used to compare the query with every stored entry in pure Python
(O(n·d) interpreted multiplications).  The cache now keeps one index per
scope and vector size, and searches it with a matrix product:

* :class:`NumpyFlatIndex` — exact cosine search as one BLAS matrix-vector
  product (needs numpy; the default when numpy is installed).
* :class:`FaissFlatIndex` — exact inner-product search in FAISS
  (``faiss-cpu``, from the ``rag-faiss`` extra).  For one query at a time
  numpy is faster (measured: 0.2 ms vs 3 ms per lookup over 5,000 256-d
  entries; the old pure-Python scan took 53 ms); use FAISS when you want its
  memory layout or plan to swap in an approximate FAISS index.
* :class:`PythonFlatIndex` — dependency-free fallback.

All three store unit-normalised vectors, so the inner product *is* the
cosine similarity, and all support removal (needed for LRU eviction and TTL).
Plug in your own index (HNSW, ScaNN ...) with ``SemanticCache(index=factory)``
where ``factory(dim)`` returns an object implementing :class:`VectorIndex`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol

IndexKind = Literal["auto", "numpy", "faiss", "python"]


class VectorIndex(Protocol):
    """Minimal index interface used by the semantic cache."""

    def add(self, key: str, vector: Sequence[float]) -> None:
        """Insert or replace *key*."""

    def remove(self, key: str) -> None:
        """Delete *key* (no error when absent)."""

    def search(self, vector: Sequence[float], k: int = 1) -> list[tuple[str, float]]:
        """Top-*k* ``(key, cosine similarity)``, best first."""

    def __len__(self) -> int:
        """Number of stored vectors."""


def _normalise(vector: Sequence[float]) -> list[float] | None:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm <= 0.0 or not math.isfinite(norm):
        return None
    return [x / norm for x in vector]


class PythonFlatIndex:
    """Exact cosine search in pure Python (no dependencies)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors: dict[str, list[float]] = {}

    def add(self, key: str, vector: Sequence[float]) -> None:
        unit = _normalise(vector)
        if unit is None or len(unit) != self.dim:
            self._vectors.pop(key, None)
            return
        self._vectors[key] = unit

    def remove(self, key: str) -> None:
        self._vectors.pop(key, None)

    def search(self, vector: Sequence[float], k: int = 1) -> list[tuple[str, float]]:
        unit = _normalise(vector)
        if unit is None or len(unit) != self.dim or not self._vectors:
            return []
        scored = [
            (key, sum(a * b for a, b in zip(unit, v, strict=True)))
            for key, v in self._vectors.items()
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._vectors)


class NumpyFlatIndex:
    """Exact cosine search as one numpy matrix-vector product.

    Rows live in a growable matrix; removal swaps the last row into the hole,
    so add / remove are O(d) and search is a single BLAS call.
    """

    def __init__(self, dim: int) -> None:
        import numpy as np

        self._np = np
        self.dim = dim
        self._matrix = np.zeros((16, dim), dtype=np.float32)
        self._keys: list[str] = []
        self._rows: dict[str, int] = {}

    def add(self, key: str, vector: Sequence[float]) -> None:
        np = self._np
        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape != (self.dim,):
            self.remove(key)
            return
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0 or not math.isfinite(norm):
            self.remove(key)
            return
        arr = arr / norm
        row = self._rows.get(key)
        if row is None:
            row = len(self._keys)
            if row >= self._matrix.shape[0]:
                grown = np.zeros((self._matrix.shape[0] * 2, self.dim), dtype=np.float32)
                grown[:row] = self._matrix[:row]
                self._matrix = grown
            self._keys.append(key)
            self._rows[key] = row
        self._matrix[row] = arr

    def remove(self, key: str) -> None:
        row = self._rows.pop(key, None)
        if row is None:
            return
        last = len(self._keys) - 1
        if row != last:
            moved = self._keys[last]
            self._matrix[row] = self._matrix[last]
            self._keys[row] = moved
            self._rows[moved] = row
        self._keys.pop()

    def search(self, vector: Sequence[float], k: int = 1) -> list[tuple[str, float]]:
        np = self._np
        n = len(self._keys)
        if n == 0:
            return []
        q = np.asarray(vector, dtype=np.float32)
        if q.shape != (self.dim,):
            return []
        norm = float(np.linalg.norm(q))
        if norm <= 0.0 or not math.isfinite(norm):
            return []
        sims = self._matrix[:n] @ (q / norm)
        k = min(k, n)
        if k == 1:
            best = int(np.argmax(sims))
            return [(self._keys[best], float(sims[best]))]
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self._keys[int(i)], float(sims[int(i)])) for i in top]

    def __len__(self) -> int:
        return len(self._keys)


class FaissFlatIndex:
    """Exact inner-product search in FAISS over unit vectors (cosine)."""

    def __init__(self, dim: int) -> None:
        import faiss
        import numpy as np

        self._faiss = faiss
        self._np = np
        self.dim = dim
        self._index: Any = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self._ids: dict[str, int] = {}
        self._keys: dict[int, str] = {}
        self._next = 1

    def add(self, key: str, vector: Sequence[float]) -> None:
        np = self._np
        self.remove(key)
        arr = np.asarray([vector], dtype=np.float32)
        if arr.shape != (1, self.dim):
            return
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0 or not math.isfinite(norm):
            return
        ident = self._next
        self._next += 1
        self._index.add_with_ids(arr / norm, np.asarray([ident], dtype=np.int64))
        self._ids[key] = ident
        self._keys[ident] = key

    def remove(self, key: str) -> None:
        ident = self._ids.pop(key, None)
        if ident is None:
            return
        self._keys.pop(ident, None)
        self._index.remove_ids(self._np.asarray([ident], dtype=self._np.int64))

    def search(self, vector: Sequence[float], k: int = 1) -> list[tuple[str, float]]:
        np = self._np
        if not self._ids:
            return []
        q = np.asarray([vector], dtype=np.float32)
        if q.shape != (1, self.dim):
            return []
        norm = float(np.linalg.norm(q))
        if norm <= 0.0 or not math.isfinite(norm):
            return []
        sims, ids = self._index.search(q / norm, min(k, len(self._ids)))
        return [
            (self._keys[int(i)], float(s))
            for s, i in zip(sims[0], ids[0], strict=True)
            if int(i) in self._keys
        ]

    def __len__(self) -> int:
        return len(self._ids)


def _available(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def index_factory(kind: IndexKind | Callable[[int], VectorIndex]) -> Callable[[int], VectorIndex]:
    """Resolve an ``index=`` argument to a ``dim -> VectorIndex`` factory."""
    if callable(kind):
        return kind
    if kind == "auto":
        kind = "numpy" if _available("numpy") else "python"
    if kind == "numpy":
        if not _available("numpy"):
            raise ImportError("index='numpy' needs numpy: pip install numpy")
        return NumpyFlatIndex
    if kind == "faiss":
        if not _available("faiss"):
            raise ImportError("index='faiss' needs faiss-cpu: pip install ractogateway[rag-faiss]")
        return FaissFlatIndex
    if kind == "python":
        return PythonFlatIndex
    raise ValueError(f"unknown index kind {kind!r}; use auto, numpy, faiss or python")


__all__ = [
    "FaissFlatIndex",
    "IndexKind",
    "NumpyFlatIndex",
    "PythonFlatIndex",
    "VectorIndex",
    "index_factory",
]
