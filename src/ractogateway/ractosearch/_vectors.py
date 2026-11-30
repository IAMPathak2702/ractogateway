"""Exact (flat) cosine vector store with filter-first search.

Meilisearch evaluates the filter to a RoaringBitmap first and then runs the
ANN search only over documents in that bitmap.  This store does the same with
an exact scan: the candidate doc set is converted to a row-index array and a
single BLAS matrix-vector product scores every candidate.  Exact search keeps
recall at 100% and is fast to roughly a million vectors per index; above that
an ANN backend is the right tool.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ractogateway.ractosearch._bitset import to_numpy
from ractogateway.ractosearch._models import EmbedderError

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def _require_numpy() -> Any:
    try:
        import numpy
    except ImportError as exc:
        raise ImportError(
            "Vector / hybrid search requires numpy. "
            "Install it with:  pip install ractogateway[search]"
        ) from exc
    return numpy


class VectorStore:
    """L2-normalised float32 vectors keyed by internal document id."""

    def __init__(self, cls: type[Any], dimensions: int | None = None) -> None:
        self._cls = cls
        self.dimensions = dimensions
        self._vecs: dict[int, NDArray[np.float32]] = {}
        self.members: Any = cls()
        self._matrix: NDArray[np.float32] | None = None
        self._row_ids: NDArray[np.intp] | None = None
        self._dirty = True

    def __len__(self) -> int:
        return len(self._vecs)

    def normalise(self, vector: Any) -> NDArray[np.float32]:
        np_ = _require_numpy()
        arr = np_.asarray(vector, dtype=np_.float32).ravel()
        if self.dimensions is None:
            self.dimensions = int(arr.shape[0])
        if arr.shape[0] != self.dimensions:
            raise EmbedderError(
                f"Vector has {arr.shape[0]} dimensions, expected {self.dimensions}"
            )
        if not np_.all(np_.isfinite(arr)):
            raise EmbedderError("Vector contains NaN or infinite values")
        norm = float(np_.linalg.norm(arr))
        if norm == 0.0:
            raise EmbedderError("Zero vector cannot be indexed for cosine similarity")
        return arr / norm  # type: ignore[no-any-return,unused-ignore]

    def set(self, doc: int, vector: Any) -> NDArray[np.float32]:
        arr = self.normalise(vector)
        self._vecs[doc] = arr
        self.members.add(doc)
        self._dirty = True
        return arr

    def get(self, doc: int) -> NDArray[np.float32] | None:
        return self._vecs.get(doc)

    def remove(self, doc: int) -> None:
        if self._vecs.pop(doc, None) is not None:
            self.members.discard(doc)
            self._dirty = True

    def _build(self) -> None:
        np_ = _require_numpy()
        ids = sorted(self._vecs)
        self._row_ids = np_.asarray(ids, dtype=np_.intp)
        if ids:
            self._matrix = np_.stack([self._vecs[i] for i in ids])
        else:
            self._matrix = np_.empty((0, self.dimensions or 0), dtype=np_.float32)
        self._dirty = False

    def search(self, query: Any, candidates: Any | None, k: int) -> list[tuple[int, float]]:
        """Top-*k* ``(doc, cosine)`` among *candidates* (``None`` = all)."""
        if k <= 0 or not self._vecs:
            return []
        np_ = _require_numpy()
        q = self.normalise(query)
        if self._dirty or self._matrix is None or self._row_ids is None:
            self._build()
        assert self._matrix is not None and self._row_ids is not None
        if candidates is None:
            ids, sims = self._row_ids, self._matrix @ q
        else:
            ids = to_numpy(candidates & self.members, np_)
            if ids.size == 0:
                return []
            rows = np_.searchsorted(self._row_ids, ids)
            if rows.size * 3 > self._row_ids.size:
                # Broad filter: one full GEMV, then gather — avoids copying most of the matrix.
                sims = (self._matrix @ q)[rows]
            else:
                sims = self._matrix[rows] @ q
        k = min(k, int(sims.shape[0]))
        top = np_.argpartition(-sims, k - 1)[:k]
        top = top[np_.argsort(-sims[top], kind="stable")]
        return [(int(ids[i]), float(sims[i])) for i in top]
