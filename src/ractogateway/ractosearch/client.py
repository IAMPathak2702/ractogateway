"""``RactoSearch`` — a multi-index client (Meilisearch's client/server API, in-process)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from ractogateway.ractosearch._bitset import BitsetBackend
from ractogateway.ractosearch._models import IndexSettings, SearchError, SearchQuery, SearchResult
from ractogateway.ractosearch.index import SearchIndex


class MultiSearchQuery(SearchQuery):
    """A :class:`SearchQuery` addressed to one index for :meth:`RactoSearch.multi_search`."""

    index_uid: str = Field(min_length=1)


class RactoSearch:
    """Holds named :class:`SearchIndex` instances.

    Example
    -------
    >>> from ractogateway import ractosearch
    >>> client = ractosearch.RactoSearch()
    >>> movies = client.index("movies", settings=ractosearch.IndexSettings(
    ...     filterable_attributes=["genres", "year"], sortable_attributes=["rating"]))
    >>> movies.add_documents([{"id": 1, "title": "Heat", "genres": ["crime"], "year": 1995}])
    >>> movies.search("heta", filter="year < 2000").hits[0].document["title"]
    'Heat'
    """

    def __init__(self, *, bitset_backend: BitsetBackend = "auto") -> None:
        self._backend = bitset_backend
        self._indexes: dict[str, SearchIndex] = {}
        self._lock = threading.Lock()

    def index(
        self,
        uid: str,
        *,
        primary_key: str | None = None,
        settings: IndexSettings | None = None,
    ) -> SearchIndex:
        """Get index *uid*, creating it on first use."""
        with self._lock:
            idx = self._indexes.get(uid)
            if idx is None:
                idx = SearchIndex(
                    uid, primary_key=primary_key, settings=settings, bitset_backend=self._backend
                )
                self._indexes[uid] = idx
            elif settings is not None:
                idx.update_settings(settings)
            return idx

    def get_index(self, uid: str) -> SearchIndex:
        try:
            return self._indexes[uid]
        except KeyError:
            raise SearchError(f"Index {uid!r} not found") from None

    def delete_index(self, uid: str) -> bool:
        with self._lock:
            return self._indexes.pop(uid, None) is not None

    def list_indexes(self) -> list[str]:
        return sorted(self._indexes)

    def multi_search(self, queries: Sequence[MultiSearchQuery]) -> list[SearchResult]:
        """Run several queries (possibly on different indexes) in one call."""
        return [self.get_index(q.index_uid).search(_strip(q)) for q in queries]

    async def amulti_search(self, queries: Sequence[MultiSearchQuery]) -> list[SearchResult]:
        """Async :meth:`multi_search` — queries run concurrently."""
        return list(
            await asyncio.gather(
                *(self.get_index(q.index_uid).asearch(_strip(q)) for q in queries)
            )
        )

    def save(self, directory: str | Path) -> Path:
        """Save every index to ``<directory>/<uid>.json``."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        for uid, idx in self._indexes.items():
            idx.save(root / f"{uid}.json")
        return root

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        embedders: Mapping[str, Mapping[str, Any]] | None = None,
        bitset_backend: BitsetBackend = "auto",
    ) -> RactoSearch:
        """Load indexes saved by :meth:`save`.  ``embedders={uid: {name: obj}}``."""
        client = cls(bitset_backend=bitset_backend)
        for path in sorted(Path(directory).glob("*.json")):
            idx = SearchIndex.load(
                path,
                embedders=(embedders or {}).get(path.stem),
                bitset_backend=bitset_backend,
            )
            client._indexes[idx.uid] = idx
        return client


def _strip(q: MultiSearchQuery) -> SearchQuery:
    return SearchQuery.model_validate(q.model_dump(exclude={"index_uid"}))
