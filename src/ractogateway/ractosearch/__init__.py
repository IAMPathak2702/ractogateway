"""RactoSearch — embedded, Meilisearch-style search for RactoGateway.

Typo-tolerant full-text search, Meilisearch filter syntax, facets, sorting,
geo search and keyword + vector **hybrid** search, running in-process with no
server.  Filters, posting lists and facet values are compressed Roaring
bitmaps (CRoaring, via ``pyroaring``); vector scoring is a single BLAS call.

Install::

    pip install ractogateway[search]

Quick start::

    from ractogateway import ractosearch

    index = ractosearch.SearchIndex(
        "movies",
        settings=ractosearch.IndexSettings(
            filterable_attributes=["genres", "year"],
            sortable_attributes=["rating"],
        ),
    )
    index.add_documents(movies)
    result = index.search("dark knigth", filter="year >= 2000", facets=["genres"])
"""

from __future__ import annotations

from ractogateway.ractosearch._bitset import IntDocSet, roaring_available
from ractogateway.ractosearch._filter import parse_filter
from ractogateway.ractosearch._models import (
    DEFAULT_RANKING_RULES,
    DocumentError,
    EmbedderConfig,
    EmbedderError,
    FacetStats,
    FilterError,
    HybridQuery,
    IndexSettings,
    IndexStats,
    SearchError,
    SearchHit,
    SearchQuery,
    SearchResult,
    TypoTolerance,
)
from ractogateway.ractosearch._text import tokenize
from ractogateway.ractosearch.client import MultiSearchQuery, RactoSearch
from ractogateway.ractosearch.index import SearchIndex

__all__ = [
    "DEFAULT_RANKING_RULES",
    "DocumentError",
    "EmbedderConfig",
    "EmbedderError",
    "FacetStats",
    "FilterError",
    "HybridQuery",
    "IndexSettings",
    "IndexStats",
    "IntDocSet",
    "MultiSearchQuery",
    "RactoSearch",
    "SearchError",
    "SearchHit",
    "SearchIndex",
    "SearchQuery",
    "SearchResult",
    "TypoTolerance",
    "parse_filter",
    "roaring_available",
    "tokenize",
]
