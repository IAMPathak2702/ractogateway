"""``SearchIndex`` — an embedded, Meilisearch-style search engine.

Pipeline for one query::

    filter string ──parse──> AST ──facet sets──> candidate doc set      (C-speed set algebra)
    query words ──typo trie──> word variants ──postings──> term doc sets
    "words" rule: AND of first k terms, k = n..1  ──> buckets
    each bucket ──typo / exactness (set DP)──> sub-buckets
                ──proximity / attribute / sort (per-doc keys)──> ranked ids
    semantic: candidate set ∩ embedded docs ──BLAS dot──> top-k
    hybrid: merge keyword + semantic by ratio-weighted ranking score

Ranking is a lexicographic *bucket sort* exactly like Meilisearch: a rule only
breaks ties left by the rules before it, and work stops as soon as
``offset + limit`` documents are placed.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import math
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from ractogateway.ractosearch._bitset import (
    BitsetBackend,
    intersect_all,
    resolve_backend,
    union_all,
)
from ractogateway.ractosearch._document import EMPTY, flatten, path_matches, render_template
from ractogateway.ractosearch._facets import FacetIndex, facet_label, haversine_m
from ractogateway.ractosearch._filter import parse_filter
from ractogateway.ractosearch._models import (
    DocumentError,
    EmbedderConfig,
    EmbedderError,
    FacetStats,
    IndexSettings,
    IndexStats,
    SearchError,
    SearchHit,
    SearchQuery,
    SearchResult,
)
from ractogateway.ractosearch._text import WordTrie, iter_token_spans, tokenize
from ractogateway.ractosearch._vectors import VectorStore, _require_numpy

_STRIDE = 1024  # positions per attribute: pos = attribute_rank * _STRIDE + word_index
_ARRAY_GAP = 8  # position gap between array items (no false proximity across items)
_MAX_PROXIMITY = 8
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,511}$")
_SORT_RE = re.compile(r"^\s*(.+?)\s*:\s*(asc|desc)\s*$", re.IGNORECASE)
_GEO_SORT_RE = re.compile(
    r"^_geoPoint\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)$", re.IGNORECASE
)
_FORMAT_VERSION = 1
_COMPACT_MIN_DELETED = 1000


@dataclass
class _Prepared:
    key: str
    ext_id: str | int
    doc: dict[str, Any]
    vectors: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Term:
    text: str
    variants: dict[str, int]
    masks: tuple[Any, Any, Any]  # docs whose best match has 0 / 1 / 2 typos
    exact: Any
    docs: Any
    synonym_words: list[str]


_Ranks = list[tuple[str, int, int]]  # (rule, rank, max rank) of a keyword hit
_KeywordHit = tuple[int, float, _Ranks]  # (doc, score, ranks)
_MergedHit = tuple[int, float, _Ranks | None, bool]  # (doc, score, ranks, is semantic)


def _fuse_rrf(
    kw: list[_KeywordHit], sem: list[tuple[int, float]], ratio: float
) -> list[_MergedHit]:
    """Order by reciprocal rank fusion; each document shows its better score."""
    fused: dict[int, float] = defaultdict(float)
    hits: dict[int, _MergedHit] = {}
    for rank, (d, s, ranks) in enumerate(kw, 1):
        fused[d] += (1.0 - ratio) / (60 + rank)
        hits[d] = (d, s, ranks, False)
    for rank, (d, s) in enumerate(sem, 1):
        fused[d] += ratio / (60 + rank)
        old = hits.get(d)
        if old is None or s > old[1]:
            hits[d] = (d, s, old[2] if old else None, True)
    return [hits[d] for d in sorted(fused, key=lambda d: -fused[d])]


def _fuse_weighted(
    kw: list[_KeywordHit], sem: list[tuple[int, float]], ratio: float
) -> list[_MergedHit]:
    """Order by the better of the two scores, weighted by the semantic *ratio*."""
    weights = {d: s * (1.0 - ratio) for d, s, _ in kw}
    hits: dict[int, _MergedHit] = {d: (d, s, ranks, False) for d, s, ranks in kw}
    for d, s in sem:
        old = hits.get(d)
        if old is None or s * ratio > weights[d]:
            weights[d] = s * ratio
            hits[d] = (d, s, old[2] if old else None, True)
    return [hits[d] for d in sorted(weights, key=lambda d: -weights[d])]


@dataclass(frozen=True)
class _SortKey:
    kind: str  # "attr" | "geo"
    attr: str
    asc: bool
    point: tuple[float, float] = (0.0, 0.0)


class _Rev:
    """Inverts ordering for descending sort keys."""

    __slots__ = ("v",)

    def __init__(self, v: Any) -> None:
        self.v = v

    def __lt__(self, other: _Rev) -> bool:
        return bool(other.v < self.v)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Rev) and bool(self.v == other.v)

    def __hash__(self) -> int:
        return hash(self.v)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _min_distance(a: list[int], b: list[int]) -> int:
    """Smallest ordered distance between positions (``b`` after ``a`` is cheaper)."""
    best = _MAX_PROXIMITY
    i = j = 0
    while i < len(a) and j < len(b):
        pa, pb = a[i], b[j]
        d = pb - pa if pb > pa else pa - pb + 1
        best = min(best, d)
        if best <= 1:
            return 1
        if pa < pb:
            i += 1
        else:
            j += 1
    return best


class SearchIndex:
    """In-process full-text + faceted + vector/hybrid search index.

    Parameters
    ----------
    uid:
        Index name.
    primary_key:
        Document id field.  Inferred from the first batch (first field whose
        name ends with ``id``) when omitted.
    settings:
        :class:`IndexSettings`.  Change later with :meth:`update_settings`.
    bitset_backend:
        ``"auto"`` (Roaring when ``pyroaring`` is installed), ``"roaring"`` or
        ``"int"`` (pure-Python dense bitsets for small indexes).

    Thread-safe: writes and reads are serialised with a re-entrant lock.
    Embedding calls run outside the lock.
    """

    def __init__(
        self,
        uid: str = "default",
        *,
        primary_key: str | None = None,
        settings: IndexSettings | None = None,
        bitset_backend: BitsetBackend = "auto",
    ) -> None:
        self.uid = uid
        self._primary_key = primary_key
        self._settings = settings or IndexSettings()
        self._backend_name = bitset_backend
        self._cls = resolve_backend(bitset_backend)
        self._lock = threading.RLock()
        self._embed_cache: dict[str, dict[str, Any]] = defaultdict(dict)
        self._reset()

    # ── state ────────────────────────────────────────────────────────────

    def _reset(self) -> None:
        cls = self._cls
        self._docs: list[dict[str, Any] | None] = []
        self._ext: dict[str, int] = {}
        self._ext_ids: list[str | int] = []
        self._live: Any = cls()
        self._words: dict[str, Any] = {}
        self._postings: dict[str, dict[int, list[int]]] = {}
        self._trie = WordTrie()
        self._facets = FacetIndex(cls)
        self._sort_values: dict[str, dict[int, Any]] = defaultdict(dict)
        self._field_rank: dict[str, int] = {}
        self._vectors: dict[str, VectorStore] = {}
        self._text_hashes: dict[str, dict[int, str]] = defaultdict(dict)
        self._field_counts: Counter[str] = Counter()
        self._deleted = 0
        self._apply_settings()

    def _apply_settings(self) -> None:
        s = self._settings
        self._searchable = list(s.searchable_attributes)
        self._filterable = set(s.filterable_attributes)
        custom_sort = {m.group(1) for r in s.ranking_rules if (m := _SORT_RE.match(r))}
        self._sortable = set(s.sortable_attributes) | custom_sort
        self._stop_words = {w for sw in s.stop_words for w in tokenize(sw)}
        self._synonyms: dict[str, list[str]] = {}
        for word, syns in s.synonyms.items():
            key = " ".join(tokenize(word))
            if key:
                self._synonyms.setdefault(key, []).extend(syns)
        for name, cfg in s.embedders.items():
            store = self._vectors.get(name)
            if store is None:
                self._vectors[name] = VectorStore(self._cls, cfg.dimensions)

    @property
    def settings(self) -> IndexSettings:
        return self._settings

    @property
    def primary_key(self) -> str | None:
        return self._primary_key

    def __len__(self) -> int:
        return len(self._live)

    def _is_filterable(self, attr: str) -> bool:
        return path_matches(attr, self._filterable)

    def _attr_rank(self, path: str) -> int | None:
        if self._searchable == ["*"]:
            rank = self._field_rank.get(path)
            if rank is None:
                rank = len(self._field_rank)
                self._field_rank[path] = rank
            return rank
        for i, pattern in enumerate(self._searchable):
            if path_matches(path, {pattern}):
                return i
        return None

    def _attribute_count(self) -> int:
        return max(
            1, len(self._field_rank) if self._searchable == ["*"] else len(self._searchable)
        )

    # ── document preparation ─────────────────────────────────────────────

    def _infer_primary_key(self, doc: Mapping[str, Any]) -> str:
        for key in doc:
            if str(key).lower().endswith("id"):
                return str(key)
        raise DocumentError(
            "Could not infer the primary key: no field ends with 'id'. "
            "Pass primary_key= explicitly."
        )

    def _prepare(
        self, documents: Iterable[Mapping[str, Any]], primary_key: str | None, *, merge: bool
    ) -> list[_Prepared]:
        docs = list(documents)
        if not docs:
            return []
        if self._primary_key is None:
            self._primary_key = primary_key or self._infer_primary_key(docs[0])
        elif primary_key is not None and primary_key != self._primary_key:
            raise DocumentError(f"Index primary key is {self._primary_key!r}, got {primary_key!r}")
        pk = self._primary_key
        batch: dict[str, _Prepared] = {}
        for raw in docs:
            if not isinstance(raw, Mapping):
                raise DocumentError(f"Documents must be mappings, got {type(raw).__name__}")
            if pk not in raw:
                raise DocumentError(f"Document is missing primary key {pk!r}: {dict(raw)!r}")
            ext_id = raw[pk]
            if isinstance(ext_id, bool) or not isinstance(ext_id, (int, str)):
                raise DocumentError(f"Primary key must be an int or string, got {ext_id!r}")
            if isinstance(ext_id, str) and not _ID_RE.match(ext_id):
                raise DocumentError(
                    f"Invalid document id {ext_id!r}: use 1-511 chars of A-Z a-z 0-9 _ -"
                )
            key = str(ext_id)
            doc = {str(k): v for k, v in raw.items() if k != "_vectors"}
            vectors = self._user_vectors(raw.get("_vectors"))
            if merge:
                base = batch[key].doc if key in batch else self._existing(key)
                if base is not None:
                    doc = {**base, **doc}
                    if key in batch:
                        vectors = {**batch[key].vectors, **vectors}
            batch[key] = _Prepared(key, ext_id, doc, vectors)
        return list(batch.values())

    @staticmethod
    def _user_vectors(raw: Any) -> dict[str, Any]:
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            raise DocumentError("'_vectors' must be an object: {embedder_name: [floats]}")
        out: dict[str, Any] = {}
        for name, value in raw.items():
            vec = value.get("embeddings") if isinstance(value, Mapping) else value
            if vec is not None:
                if isinstance(vec, (list, tuple)) and vec and isinstance(vec[0], (list, tuple)):
                    vec = vec[0]  # Meilisearch accepts a list of vectors; use the first
                out[str(name)] = vec
        return out

    def _existing(self, key: str) -> dict[str, Any] | None:
        idx = self._ext.get(key)
        return None if idx is None else self._docs[idx]

    # ── embedding ────────────────────────────────────────────────────────

    def _embed_plan(
        self, prepared: list[_Prepared]
    ) -> dict[str, tuple[EmbedderConfig, list[tuple[_Prepared, str, str]]]]:
        """For each embedder: docs that need a model call ``(prepared, text, hash)``."""
        plan: dict[str, tuple[EmbedderConfig, list[tuple[_Prepared, str, str]]]] = {}
        for name, cfg in self._settings.embedders.items():
            todo: list[tuple[_Prepared, str, str]] = []
            cache = self._embed_cache[name]
            for p in prepared:
                if name in p.vectors:
                    continue
                if cfg.source == "user_provided":
                    old = self._ext.get(p.key)
                    store = self._vectors.get(name)
                    prev = store.get(old) if (store is not None and old is not None) else None
                    if prev is not None:
                        p.vectors[name] = prev
                    continue
                text = render_template(cfg.document_template, p.doc)
                h = _text_hash(text)
                if h in cache:
                    p.vectors[name] = cache[h]
                else:
                    todo.append((p, text, h))
            if todo:
                if cfg.embedder is None:
                    raise EmbedderError(
                        f"Embedder {name!r} has source='embedder' but no embedder object"
                    )
                plan[name] = (cfg, todo)
        return plan

    @staticmethod
    def _check_vectors(name: str, vectors: Any, expected: int) -> list[Any]:
        out = list(vectors)
        if len(out) != expected:
            raise EmbedderError(
                f"Embedder {name!r} returned {len(out)} vectors for {expected} texts"
            )
        return out

    def _embed_sync(self, prepared: list[_Prepared]) -> None:
        for name, (cfg, todo) in self._embed_plan(prepared).items():
            for start in range(0, len(todo), cfg.batch_size):
                chunk = todo[start : start + cfg.batch_size]
                texts = [t for _, t, _ in chunk]
                vecs = self._check_vectors(name, _call_embed(cfg.embedder, texts), len(texts))
                for (p, _, h), vec in zip(chunk, vecs, strict=True):
                    p.vectors[name] = vec
                    self._embed_cache[name][h] = vec

    async def _embed_async(self, prepared: list[_Prepared]) -> None:
        for name, (cfg, todo) in self._embed_plan(prepared).items():
            chunks = [todo[i : i + cfg.batch_size] for i in range(0, len(todo), cfg.batch_size)]
            results = await asyncio.gather(
                *(_acall_embed(cfg.embedder, [t for _, t, _ in c]) for c in chunks)
            )
            for chunk, vecs in zip(chunks, results, strict=True):
                for (p, _, h), vec in zip(
                    chunk, self._check_vectors(name, vecs, len(chunk)), strict=True
                ):
                    p.vectors[name] = vec
                    self._embed_cache[name][h] = vec

    def _query_embedder(self, name: str) -> EmbedderConfig:
        cfg = self._settings.embedders.get(name)
        if cfg is None:
            raise EmbedderError(
                f"Unknown embedder {name!r}. Configured: {sorted(self._settings.embedders)}"
            )
        if cfg.embedder is None:
            raise EmbedderError(
                f"Embedder {name!r} has no embedder object; pass SearchQuery.vector instead"
            )
        return cfg

    # ── writes ───────────────────────────────────────────────────────────

    def add_documents(
        self, documents: Iterable[Mapping[str, Any]], *, primary_key: str | None = None
    ) -> int:
        """Add or **replace** documents (by primary key).  Returns the count indexed."""
        with self._lock:
            prepared = self._prepare(documents, primary_key, merge=False)
        self._embed_sync(prepared)
        with self._lock:
            self._index(prepared)
        return len(prepared)

    def update_documents(
        self, documents: Iterable[Mapping[str, Any]], *, primary_key: str | None = None
    ) -> int:
        """Add or **partially update** documents: new fields merge into existing ones."""
        with self._lock:
            prepared = self._prepare(documents, primary_key, merge=True)
        self._embed_sync(prepared)
        with self._lock:
            self._index(prepared)
        return len(prepared)

    async def aadd_documents(
        self, documents: Iterable[Mapping[str, Any]], *, primary_key: str | None = None
    ) -> int:
        """Async :meth:`add_documents` — embeds with ``aembed`` concurrently."""
        with self._lock:
            prepared = self._prepare(documents, primary_key, merge=False)
        await self._embed_async(prepared)
        await asyncio.to_thread(self._locked_index, prepared)
        return len(prepared)

    async def aupdate_documents(
        self, documents: Iterable[Mapping[str, Any]], *, primary_key: str | None = None
    ) -> int:
        """Async :meth:`update_documents`."""
        with self._lock:
            prepared = self._prepare(documents, primary_key, merge=True)
        await self._embed_async(prepared)
        await asyncio.to_thread(self._locked_index, prepared)
        return len(prepared)

    def _locked_index(self, prepared: list[_Prepared]) -> None:
        with self._lock:
            self._index(prepared)

    def delete_documents(self, ids: Iterable[str | int]) -> int:
        """Delete documents by primary key.  Returns how many existed."""
        with self._lock:
            n = 0
            for ext in ids:
                idx = self._ext.get(str(ext))
                if idx is not None:
                    self._tombstone(idx)
                    n += 1
            self._maybe_compact()
            return n

    def delete_by_filter(self, filter: str | list[Any]) -> int:
        """Delete every document matching *filter*.  Returns the count deleted."""
        with self._lock:
            node = parse_filter(filter)
            if node is None:
                return 0
            ids = list(self._facets.evaluate(node, self._live, self._is_filterable))
            for idx in ids:
                self._tombstone(idx)
            self._maybe_compact()
            return len(ids)

    def delete_all(self) -> None:
        with self._lock:
            self._reset()

    def _tombstone(self, idx: int) -> None:
        doc = self._docs[idx]
        if doc is None:
            return
        self._live.discard(idx)
        self._ext.pop(str(self._ext_ids[idx]), None)
        self._docs[idx] = None
        for store in self._vectors.values():
            store.remove(idx)
        self._facets.geo.pop(idx, None)
        for values in self._sort_values.values():
            values.pop(idx, None)
        for hashes in self._text_hashes.values():
            hashes.pop(idx, None)
        for key in doc:
            self._field_counts[key] -= 1
            if self._field_counts[key] <= 0:
                del self._field_counts[key]
        self._deleted += 1

    def _maybe_compact(self) -> None:
        if self._deleted > _COMPACT_MIN_DELETED and self._deleted > len(self._live):
            self.compact()

    def compact(self) -> None:
        """Rebuild all structures without tombstoned documents (frees memory)."""
        with self._lock:
            self._rebuild(reembed=False)

    def _snapshot(self) -> list[_Prepared]:
        out = []
        for idx in self._live:
            doc = self._docs[idx]
            assert doc is not None
            vecs = {
                name: v
                for name, store in self._vectors.items()
                if (v := store.get(idx)) is not None
            }
            out.append(_Prepared(str(self._ext_ids[idx]), self._ext_ids[idx], doc, vecs))
        return out

    def _rebuild(self, *, reembed: bool) -> None:
        snapshot = self._snapshot()
        if reembed:
            for p in snapshot:
                for name, cfg in self._settings.embedders.items():
                    if cfg.source == "embedder":
                        p.vectors.pop(name, None)
        live_hashes = {name: set(hashes.values()) for name, hashes in self._text_hashes.items()}
        self._reset()
        for name in list(self._embed_cache):
            keep = live_hashes.get(name, set())
            self._embed_cache[name] = {
                h: v for h, v in self._embed_cache[name].items() if h in keep
            }
        if reembed:
            self._embed_sync(snapshot)
        self._index(snapshot)

    def update_settings(self, settings: IndexSettings | None = None, **changes: Any) -> None:
        """Replace settings (or patch fields via kwargs) and re-index.

        Vectors are regenerated only for documents whose rendered template text
        changed — unchanged texts hit the embedding cache.
        """
        with self._lock:
            if settings is None:
                data = {name: getattr(self._settings, name) for name in IndexSettings.model_fields}
                data.update(changes)
                settings = IndexSettings.model_validate(data)
            self._settings = settings
            self._rebuild(reembed=True)

    async def aupdate_settings(
        self, settings: IndexSettings | None = None, **changes: Any
    ) -> None:
        await asyncio.to_thread(self.update_settings, settings, **changes)

    # ── indexing core ────────────────────────────────────────────────────

    def _index(self, prepared: list[_Prepared]) -> None:  # noqa: PLR0912
        if not prepared:
            return
        new_words: dict[str, list[int]] = defaultdict(list)
        facet_rows: dict[str, list[tuple[int, list[Any]]]] = defaultdict(list)
        new_ids: list[int] = []
        for p in prepared:
            old = self._ext.get(p.key)
            if old is not None:
                self._tombstone(old)
            idx = len(self._docs)
            self._docs.append(p.doc)
            self._ext_ids.append(p.ext_id)
            self._ext[p.key] = idx
            new_ids.append(idx)
            self._field_counts.update(p.doc.keys())

            word_pos: dict[int, int] = defaultdict(int)
            for path, leaves in flatten(p.doc).items():
                self._index_words(idx, path, leaves, word_pos, new_words)
                if path != "_geo" and self._is_filterable(path):
                    facet_rows[path].append((idx, leaves))
                if path_matches(path, self._sortable):
                    for leaf in leaves:
                        if isinstance(leaf, (int, float, str)) and leaf is not EMPTY:
                            self._sort_values[path][idx] = leaf
                            break
            geo = p.doc.get("_geo")
            if geo is not None:
                self._facets.geo[idx] = _parse_geo(geo, p.key)

            self._index_vectors(idx, p)

        for tok, ids in new_words.items():
            current = self._words.get(tok)
            if current is None:
                self._words[tok] = self._cls(ids)
                self._trie.add(tok)
            else:
                current.update(ids)
        for path, rows in facet_rows.items():
            self._facets.attribute(path).add_batch(rows)
        self._live.update(new_ids)
        self._maybe_compact()

    def _index_words(
        self,
        idx: int,
        path: str,
        leaves: list[Any],
        word_pos: dict[int, int],
        new_words: dict[str, list[int]],
    ) -> None:
        """Add the words of one attribute to the postings."""
        rank = self._attr_rank(path)
        if rank is None:
            return
        for leaf in leaves:
            if leaf is None or leaf is EMPTY or isinstance(leaf, bool):
                continue
            pos = word_pos[rank]
            for tok in tokenize(str(leaf)):
                encoded = rank * _STRIDE + min(pos, _STRIDE - 1)
                per_doc = self._postings.setdefault(tok, {})
                plist = per_doc.get(idx)
                if plist is None:
                    per_doc[idx] = [encoded]
                    new_words[tok].append(idx)
                else:
                    plist.append(encoded)
                pos += 1
            word_pos[rank] = pos + _ARRAY_GAP

    def _index_vectors(self, idx: int, p: _Prepared) -> None:
        for name, vec in p.vectors.items():
            store = self._vectors.get(name)
            if store is None:
                continue  # vectors for an unconfigured embedder are ignored
            arr = store.set(idx, vec)
            cfg = self._settings.embedders[name]
            if cfg.source == "embedder":
                h = _text_hash(render_template(cfg.document_template, p.doc))
                self._text_hashes[name][idx] = h
                self._embed_cache[name][h] = arr

    # ── reads ────────────────────────────────────────────────────────────

    def get_document(self, doc_id: str | int) -> dict[str, Any] | None:
        with self._lock:
            doc = self._existing(str(doc_id))
            return None if doc is None else dict(doc)

    def get_documents(
        self, *, offset: int = 0, limit: int = 20, filter: str | list[Any] | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            node = parse_filter(filter)
            ids = (
                self._facets.evaluate(node, self._live, self._is_filterable)
                if node
                else self._live
            )
            out: list[dict[str, Any]] = []
            for i, idx in enumerate(ids):
                if i < offset:
                    continue
                if len(out) >= limit:
                    break
                doc = self._docs[idx]
                if doc is not None:
                    out.append(dict(doc))
            return out

    def stats(self) -> IndexStats:
        with self._lock:
            return IndexStats(
                uid=self.uid,
                primary_key=self._primary_key,
                number_of_documents=len(self._live),
                vocabulary_size=len(self._words),
                field_distribution=dict(self._field_counts),
                embedded_documents={n: len(s) for n, s in self._vectors.items()},
            )

    # ── search ───────────────────────────────────────────────────────────

    def _semantic_params(self, query: SearchQuery) -> tuple[float, str]:
        if query.hybrid is not None:
            return query.hybrid.semantic_ratio, query.hybrid.embedder
        if query.vector is not None:
            names = list(self._settings.embedders)
            name = "default" if "default" in names or not names else names[0]
            return 1.0, name
        return 0.0, ""

    def search(self, q: str | SearchQuery = "", **params: Any) -> SearchResult:
        """Search the index.  Accepts a :class:`SearchQuery` or ``q`` + keyword params.

        Examples
        --------
        >>> idx.search("dark knight", filter="year >= 2000 AND genres = action",
        ...            sort=["rating:desc"], facets=["genres"], limit=10)
        """
        query = q if isinstance(q, SearchQuery) else SearchQuery(q=q, **params)
        started = time.perf_counter()
        ratio, name = self._semantic_params(query)
        qvec: Any = query.vector
        if ratio > 0 and qvec is None and query.q.strip():
            qvec = _call_embed_query(self._query_embedder(name).embedder, query.q)
        with self._lock:
            return self._search(query, ratio, name, qvec, started)

    async def asearch(self, q: str | SearchQuery = "", **params: Any) -> SearchResult:
        """Async :meth:`search` — query embedding uses ``aembed_query``/``aembed``."""
        query = q if isinstance(q, SearchQuery) else SearchQuery(q=q, **params)
        started = time.perf_counter()
        ratio, name = self._semantic_params(query)
        qvec: Any = query.vector
        if ratio > 0 and qvec is None and query.q.strip():
            qvec = await _acall_embed_query(self._query_embedder(name).embedder, query.q)

        def run() -> SearchResult:
            with self._lock:
                return self._search(query, ratio, name, qvec, started)

        return await asyncio.to_thread(run)

    def _semantic(
        self, name: str, qvec: Any, cands: Any | None, needed: int
    ) -> list[tuple[int, float]]:
        store = self._vectors.get(name)
        if store is None:
            raise EmbedderError(f"Unknown embedder {name!r}")
        return [(d, (1.0 + s) / 2.0) for d, s in store.search(qvec, cands, needed)]

    def _search(
        self, query: SearchQuery, ratio: float, name: str, qvec: Any, started: float
    ) -> SearchResult:
        node = parse_filter(query.filter)
        cands = (
            self._facets.evaluate(node, self._live, self._is_filterable) if node else self._live
        )
        sort_keys = self._parse_sort(query.sort)
        max_hits = self._settings.max_total_hits
        needed = min(query.offset + query.limit, max_hits)
        run_semantic = qvec is not None and ratio > 0
        run_keyword = not run_semantic or (ratio < 1.0 and bool(query.q.strip()))

        # total_set: the documents that count as found (for the estimate and the facets)
        terms: list[_Term] = []
        kw: list[_KeywordHit] = []
        total_set = cands
        if run_keyword:
            terms = self._query_terms(query.q)
            total_set, kw = self._keyword(terms, cands, sort_keys, query.matching_strategy, needed)
        sem: list[tuple[int, float]] = []
        if run_semantic:
            sem = self._semantic(name, qvec, cands if node is not None else None, needed)
            if terms:
                total_set = total_set | self._cls([d for d, _ in sem])
        total = len(total_set) if run_keyword else len(sem)

        merged = self._merge(kw, sem, ratio if run_keyword else 1.0, query)
        distribution, facet_stats = self._facet_distribution(query.facets, total_set)
        matched_words = {w for t in terms for w in (*t.variants, *t.synonym_words)}
        page = merged[query.offset : query.offset + query.limit]
        return SearchResult(
            hits=[self._make_hit(*hit, query, matched_words) for hit in page],
            query=query.q,
            limit=query.limit,
            offset=query.offset,
            estimated_total_hits=min(total, max_hits),
            processing_time_ms=round((time.perf_counter() - started) * 1000, 3),
            facet_distribution=distribution,
            facet_stats=facet_stats,
            semantic_hit_count=(sum(1 for m in page if m[3]) if run_semantic else None),
        )

    # ── query terms ──────────────────────────────────────────────────────

    def _query_terms(self, q: str) -> list[_Term]:
        tokens = tokenize(q)
        if not tokens:
            return []
        kept = [t for t in tokens if t not in self._stop_words]
        tokens = kept or tokens
        prefix_last = bool(q) and not q[-1].isspace()
        return [
            self._build_term(tok, prefix=prefix_last and i == len(tokens) - 1)
            for i, tok in enumerate(tokens)
        ]

    def _build_term(self, tok: str, *, prefix: bool) -> _Term:
        cls = self._cls
        budget = self._settings.typo_tolerance.budget(tok)
        variants = self._trie.search(tok, budget, prefix=prefix)
        cap = self._settings.max_prefix_expansions
        if prefix and len(variants) > cap:
            ranked = sorted(
                variants.items(),
                key=lambda kv: (kv[0] != tok, kv[1], -len(self._words[kv[0]])),
            )
            variants = dict(ranked[:cap])
        by_dist: list[list[Any]] = [[], [], []]
        for word, dist in variants.items():
            by_dist[min(dist, 2)].append(self._words[word])
        syn_sets: list[Any] = []
        syn_words: list[str] = []
        for syn in self._synonyms.get(tok, []):
            words = tokenize(syn)
            if words and all(w in self._words for w in words):
                syn_sets.append(intersect_all(cls, [self._words[w] for w in words]))
                syn_words.extend(words)
        d0 = union_all(cls, by_dist[0] + syn_sets)
        d1 = union_all(cls, by_dist[1]) - d0
        d2 = union_all(cls, by_dist[2]) - d0 - d1
        exact_parts = [self._words[tok]] if tok in self._words else []
        exact = union_all(cls, exact_parts + syn_sets)
        return _Term(tok, variants, (d0, d1, d2), exact, d0 | d1 | d2, syn_words)

    # ── keyword ranking (bucket sort) ────────────────────────────────────

    def _keyword(
        self,
        terms: list[_Term],
        cands: Any,
        sort_keys: list[_SortKey],
        strategy: str,
        needed: int,
    ) -> tuple[Any, list[tuple[int, float, list[tuple[str, int, int]]]]]:
        rules = self._rules(sort_keys, placeholder=not terms)
        out: list[tuple[int, list[tuple[str, int, int]]]] = []
        if not terms:
            self._rank(cands, rules, [], 0, [], out, needed)
            return cands, [(d, 1.0, r) for d, r in out]
        n = len(terms)
        seen: Any = self._cls()
        buckets: list[tuple[int, Any]] = []
        for k in [n] if strategy == "all" else range(n, 0, -1):
            bucket = intersect_all(self._cls, [cands] + [t.docs for t in terms[:k]]) - seen
            if bucket:
                buckets.append((k, bucket))
                seen = seen | bucket
        for k, bucket in buckets:
            if len(out) >= needed:
                break
            self._rank(bucket, rules, terms[:k], 0, [("words", n - k, n)], out, needed)
        return seen, [(d, _score(r), r) for d, r in out]

    def _rules(self, sort_keys: list[_SortKey], *, placeholder: bool) -> list[Any]:
        rules: list[Any] = []
        for rule in self._settings.ranking_rules:
            if rule == "words":
                continue
            if rule == "sort":
                rules.extend(sort_keys)
            elif (m := _SORT_RE.match(rule)) is not None:
                rules.append(_SortKey("attr", m.group(1), m.group(2).lower() == "asc"))
            elif not placeholder and rule in ("typo", "proximity", "attribute", "exactness"):
                rules.append(rule)
        if "sort" not in self._settings.ranking_rules:
            rules.extend(sort_keys)
        return rules

    def _rank(
        self,
        bits: Any,
        rules: list[Any],
        terms: list[_Term],
        ri: int,
        ranks: list[tuple[str, int, int]],
        out: list[tuple[int, list[tuple[str, int, int]]]],
        needed: int,
    ) -> None:
        if len(out) >= needed or not bits:
            return
        if ri == len(rules) or len(bits) == 1:
            for d in bits:
                out.append((d, ranks))
                if len(out) >= needed:
                    return
            return
        rule = rules[ri]
        if rule in ("typo", "exactness"):
            for rank, mx, sub in self._set_buckets(rule, bits, terms):
                self._rank(sub, rules, terms, ri + 1, [*ranks, (rule, rank, mx)], out, needed)
                if len(out) >= needed:
                    return
            return
        # Per-document keys for every remaining rule, then one sort.
        remaining = rules[ri:]
        n_attrs = self._attribute_count()
        cache: dict[int, list[list[int]]] = {}
        keyed: list[tuple[tuple[Any, ...], int, list[tuple[str, int, int]]]] = []
        for d in bits:
            key: list[Any] = []
            doc_ranks = list(ranks)
            for r in remaining:
                if isinstance(r, _SortKey):
                    key.append(self._sort_value(d, r))
                    continue
                rank, mx = self._doc_rule(r, d, terms, cache, n_attrs)
                key.append(rank)
                doc_ranks.append((r, rank, mx))
            keyed.append((tuple(key), d, doc_ranks))
        keyed.sort(key=lambda item: item[0])
        for _, d, doc_ranks in keyed:
            out.append((d, doc_ranks))
            if len(out) >= needed:
                return

    def _set_buckets(self, rule: str, bits: Any, terms: list[_Term]) -> list[tuple[int, int, Any]]:
        """Bucket a doc set by total typos / non-exact terms with set algebra only."""
        k = len(terms)
        states: dict[int, Any] = {0: bits}
        for t in terms:
            masks = t.masks if rule == "typo" else (t.exact, t.docs - t.exact, self._cls())
            nxt: dict[int, Any] = {}
            for s, b in states.items():
                for cost, mask in enumerate(masks):
                    sub = b & mask
                    if sub:
                        nxt[s + cost] = nxt[s + cost] | sub if s + cost in nxt else sub
            states = nxt
        mx = 2 * k + 1 if rule == "typo" else k + 1
        return [(s, mx, states[s]) for s in sorted(states)]

    def _positions(self, d: int, t: _Term) -> list[int]:
        pos: list[int] = []
        for w in list(t.variants) + t.synonym_words:
            p = self._postings.get(w, {}).get(d)
            if p:
                pos.extend(p)
        pos.sort()
        return pos

    def _doc_rule(
        self,
        rule: str,
        d: int,
        terms: list[_Term],
        cache: dict[int, list[list[int]]],
        n_attrs: int,
    ) -> tuple[int, int]:
        k = len(terms)
        if rule == "typo":
            total = 0
            for t in terms:
                total += 0 if d in t.masks[0] else (1 if d in t.masks[1] else 2)
            return total, 2 * k + 1
        if rule == "exactness":
            return sum(1 for t in terms if d not in t.exact), k + 1
        positions = cache.get(d)
        if positions is None:
            positions = [self._positions(d, t) for t in terms]
            cache[d] = positions
        if rule == "proximity":
            total = 0
            for a, b in pairwise(positions):
                total += _min_distance(a, b) if a and b else _MAX_PROXIMITY
            return total, _MAX_PROXIMITY * max(0, k - 1) + 1
        # attribute: sum over terms of the most important attribute each term occurs in
        worst = n_attrs - 1
        total = sum(min(p[0] // _STRIDE, worst) if p else worst for p in positions)
        return total, worst * k + 1

    # ── sorting ──────────────────────────────────────────────────────────

    def _parse_sort(self, sort: Sequence[str] | None) -> list[_SortKey]:
        keys: list[_SortKey] = []
        for raw in sort or []:
            m = _SORT_RE.match(raw)
            if m is None:
                raise SearchError(f"Invalid sort {raw!r}: expected 'attribute:asc|desc'")
            target, asc = m.group(1), m.group(2).lower() == "asc"
            geo = _GEO_SORT_RE.match(target)
            if geo is not None:
                keys.append(
                    _SortKey("geo", "_geo", asc, (float(geo.group(1)), float(geo.group(2))))
                )
                continue
            if not path_matches(target, self._sortable):
                raise SearchError(
                    f"Attribute {target!r} is not sortable. "
                    "Add it to settings.sortable_attributes."
                )
            keys.append(_SortKey("attr", target, asc))
        return keys

    def _sort_value(self, d: int, key: _SortKey) -> Any:
        if key.kind == "geo":
            point = self._facets.geo.get(d)
            if point is None:
                return (1, 0.0)
            dist = haversine_m(key.point[0], key.point[1], point[0], point[1])
            return (0, dist if key.asc else -dist)
        v = self._sort_values.get(key.attr, {}).get(d)
        if v is None:
            return (1,)
        typed = (0, float(v)) if isinstance(v, (int, float)) else (1, str(v).casefold())
        return (0, typed if key.asc else _Rev(typed))

    # ── hybrid merge ─────────────────────────────────────────────────────

    @staticmethod
    def _merge(
        kw: list[_KeywordHit], sem: list[tuple[int, float]], ratio: float, query: SearchQuery
    ) -> list[_MergedHit]:
        """One ranked list from both searches, without hits below the score threshold."""
        merged: list[_MergedHit]
        if not sem:
            merged = [(d, s, r, False) for d, s, r in kw]
        elif not kw:
            merged = [(d, s, None, True) for d, s in sem]
        elif query.hybrid is not None and query.hybrid.fusion == "rrf":
            merged = _fuse_rrf(kw, sem, ratio)
        else:
            merged = _fuse_weighted(kw, sem, ratio)
        lowest = query.ranking_score_threshold
        return merged if lowest is None else [m for m in merged if m[1] >= lowest]

    # ── facets ───────────────────────────────────────────────────────────

    def _facet_distribution(
        self, facets: list[str] | None, base: Any
    ) -> tuple[dict[str, dict[str, int]], dict[str, FacetStats]]:
        dist: dict[str, dict[str, int]] = {}
        stats: dict[str, FacetStats] = {}
        for attr in facets or []:
            targets = sorted(self._facets.attrs) if attr == "*" else [attr]
            for name in targets:
                if not self._is_filterable(name):
                    raise SearchError(f"Attribute {name!r} is not filterable; cannot facet on it")
                af = self._facets.attrs.get(name)
                counts: dict[str, int] = {}
                if af is not None:
                    for key, s in af.strings.items():
                        c = _inter_count(s, base)
                        if c:
                            counts[af.labels.get(key, key)] = c
                    for num, s in af.numbers.items():
                        c = _inter_count(s, base)
                        if c:
                            counts[facet_label(num)] = c
                    keys = af.sorted_numbers()
                    lo = next((k for k in keys if _inter_count(af.numbers[k], base)), None)
                    hi = next(
                        (k for k in reversed(keys) if _inter_count(af.numbers[k], base)), None
                    )
                    if lo is not None and hi is not None:
                        stats[name] = FacetStats(min=lo, max=hi)
                top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                dist[name] = dict(top[: self._settings.max_values_per_facet])
        return dist, stats

    # ── hit formatting ───────────────────────────────────────────────────

    def _make_hit(
        self,
        d: int,
        score: float,
        ranks: list[tuple[str, int, int]] | None,
        semantic: bool,
        query: SearchQuery,
        matched: set[str],
    ) -> SearchHit:
        doc = self._docs[d]
        assert doc is not None
        displayed = set(self._settings.displayed_attributes)
        retrieve = set(query.attributes_to_retrieve or ["*"])
        shown = {
            k: v
            for k, v in doc.items()
            if path_matches(k, displayed) and path_matches(k, retrieve)
        }
        formatted = None
        if query.attributes_to_highlight:
            hl = set(query.attributes_to_highlight)
            formatted = {
                k: (
                    _highlight(v, matched, query.highlight_pre_tag, query.highlight_post_tag)
                    if path_matches(k, hl)
                    else v
                )
                for k, v in shown.items()
            }
        details = None
        if query.show_ranking_score_details and ranks is not None:
            details = {
                rule: {"rank": float(rank), "max_rank": float(mx), "score": 1.0 - rank / mx}
                for rule, rank, mx in ranks
            }
        return SearchHit(
            id=self._ext_ids[d],
            document=shown,
            formatted=formatted,
            ranking_score=(
                round(score, 6)
                if (query.show_ranking_score or query.ranking_score_threshold is not None)
                else None
            ),
            ranking_score_details=details,
            semantic=semantic,
        )

    # ── persistence ──────────────────────────────────────────────────────

    def save(self, path: str | Path) -> Path:
        """Write the index (documents, settings, vectors) to one JSON file.

        Vectors are stored as base64 float32 so reloading never re-embeds.
        Embedder *objects* are not serialised; pass them to :meth:`load`.
        """
        np_ = None
        with self._lock:
            vectors: dict[str, dict[str, str]] = {}
            for name, store in self._vectors.items():
                if len(store):
                    np_ = np_ or _require_numpy()
                    vectors[name] = {
                        str(self._ext_ids[d]): base64.b64encode(
                            store.get(d).astype(np_.float32).tobytes()  # type: ignore[union-attr]
                        ).decode("ascii")
                        for d in store.members
                    }
            payload = {
                "format": "ractosearch",
                "version": _FORMAT_VERSION,
                "uid": self.uid,
                "primary_key": self._primary_key,
                "settings": self._settings.model_dump(mode="json"),
                "documents": [self._docs[d] for d in self._live],
                "vectors": vectors,
            }
        target = Path(path)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        embedders: Mapping[str, Any] | None = None,
        bitset_backend: BitsetBackend = "auto",
    ) -> SearchIndex:
        """Load an index written by :meth:`save`; re-attach embedder objects by name."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "ractosearch":
            raise SearchError(f"{path} is not a RactoSearch index file")
        settings = IndexSettings.model_validate(data["settings"])
        for name, obj in (embedders or {}).items():
            if name in settings.embedders:
                settings.embedders[name].embedder = obj
        index = cls(
            data.get("uid", "default"),
            primary_key=data.get("primary_key"),
            settings=settings,
            bitset_backend=bitset_backend,
        )
        raw_vectors: dict[str, dict[str, str]] = data.get("vectors", {})
        np_ = _require_numpy() if raw_vectors else None
        docs = []
        for doc in data.get("documents", []):
            key = str(doc[index._primary_key]) if index._primary_key else ""
            vecs = {
                name: np_.frombuffer(base64.b64decode(by_id[key]), dtype=np_.float32)  # type: ignore[union-attr]
                for name, by_id in raw_vectors.items()
                if key in by_id
            }
            docs.append({**doc, "_vectors": vecs} if vecs else doc)
        if docs:
            index.add_documents(docs)
        return index


# ── module helpers ───────────────────────────────────────────────────────────


def _score(ranks: list[tuple[str, int, int]]) -> float:
    """Mixed-radix ranking score in (0, 1]: earlier rules dominate later ones."""
    value, weight = 0.0, 1.0
    for _, rank, mx in ranks:
        if mx <= 0:
            continue
        value += weight * (rank / mx)
        weight /= mx
    return max(0.0, 1.0 - value)


def _inter_count(a: Any, b: Any) -> int:
    fn = getattr(a, "intersection_cardinality", None)
    return int(fn(b)) if fn is not None else len(a & b)


def _parse_geo(geo: Any, key: str) -> tuple[float, float]:
    try:
        lat, lng = float(geo["lat"]), float(geo["lng"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DocumentError(f"Document {key!r}: _geo must be {{'lat': .., 'lng': ..}}") from exc
    if not (-90 <= lat <= 90 and -180 <= lng <= 180) or math.isnan(lat) or math.isnan(lng):
        raise DocumentError(f"Document {key!r}: _geo out of range ({lat}, {lng})")
    return lat, lng


def _highlight(value: Any, matched: set[str], pre: str, post: str) -> Any:
    if isinstance(value, str):
        spans = [(a, b) for a, b, tok in iter_token_spans(value) if tok in matched]
        if not spans:
            return value
        out, last = [], 0
        for a, b in _merge_spans(spans):
            out.extend([value[last:a], pre, value[a:b], post])
            last = b
        out.append(value[last:])
        return "".join(out)
    if isinstance(value, list):
        return [_highlight(v, matched, pre, post) for v in value]
    if isinstance(value, dict):
        return {k: _highlight(v, matched, pre, post) for k, v in value.items()}
    return value


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _call_embed(embedder: Any, texts: list[str]) -> Any:
    if hasattr(embedder, "embed"):
        return embedder.embed(texts)
    if callable(embedder):
        return embedder(texts)
    raise EmbedderError(f"Embedder {embedder!r} has no embed() method and is not callable")


async def _acall_embed(embedder: Any, texts: list[str]) -> Any:
    if hasattr(embedder, "aembed"):
        return await embedder.aembed(texts)
    if callable(embedder) and not hasattr(embedder, "embed"):
        result = embedder(texts)
        return await result if inspect.isawaitable(result) else result
    return await asyncio.to_thread(_call_embed, embedder, texts)


def _call_embed_query(embedder: Any, text: str) -> Any:
    if hasattr(embedder, "embed_query"):
        return embedder.embed_query(text)
    vecs = list(_call_embed(embedder, [text]))
    if len(vecs) != 1:
        raise EmbedderError("Embedder returned no vector for the query")
    return vecs[0]


async def _acall_embed_query(embedder: Any, text: str) -> Any:
    if hasattr(embedder, "aembed_query"):
        return await embedder.aembed_query(text)
    if hasattr(embedder, "embed_query"):
        return await asyncio.to_thread(embedder.embed_query, text)
    vecs = list(await _acall_embed(embedder, [text]))
    if len(vecs) != 1:
        raise EmbedderError("Embedder returned no vector for the query")
    return vecs[0]
