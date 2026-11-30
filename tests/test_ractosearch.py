"""Tests for ractogateway.ractosearch — run against both bitset backends."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ractogateway import ractosearch as rs
from ractogateway.ractosearch._bitset import IntDocSet, resolve_backend
from ractogateway.ractosearch._filter import And, Compare, Not, Or, parse_filter
from ractogateway.ractosearch._text import WordTrie, tokenize

BACKENDS = ["int"] + (["roaring"] if rs.roaring_available() else [])

MOVIES: list[dict[str, Any]] = [
    {
        "id": 1,
        "title": "The Dark Knight",
        "overview": "Batman fights the Joker in Gotham",
        "genres": ["action", "crime"],
        "year": 2008,
        "rating": 9.0,
        "director": {"name": "Christopher Nolan"},
        "_geo": {"lat": 40.71, "lng": -74.0},
    },
    {
        "id": 2,
        "title": "Knight and Day",
        "overview": "A spy movie with Tom Cruise",
        "genres": ["action", "comedy"],
        "year": 2010,
        "rating": 6.3,
        "director": {"name": "James Mangold"},
    },
    {
        "id": 3,
        "title": "Dark City",
        "overview": "A man wakes up in a dark city of strangers",
        "genres": ["sci-fi"],
        "year": 1998,
        "rating": 7.6,
        "tags": [],
    },
    {
        "id": 4,
        "title": "Amélie",
        "overview": "Une jeune femme timide à Paris",
        "genres": ["comedy", "romance"],
        "year": 2001,
        "rating": 8.3,
        "budget": None,
        "_geo": {"lat": 48.85, "lng": 2.35},
    },
    {
        "id": 5,
        "title": "千と千尋の神隠し",
        "overview": "少女が神々の世界に迷い込む",
        "genres": ["animation"],
        "year": 2001,
        "rating": 8.6,
    },
]


def make_index(backend: str, **settings: Any) -> rs.SearchIndex:
    base: dict[str, Any] = {
        "searchable_attributes": ["title", "overview", "director.name"],
        "filterable_attributes": [
            "genres",
            "year",
            "rating",
            "_geo",
            "tags",
            "budget",
            "director",
        ],
        "sortable_attributes": ["rating", "year", "title"],
    }
    base.update(settings)
    idx = rs.SearchIndex("movies", settings=rs.IndexSettings(**base), bitset_backend=backend)
    idx.add_documents(MOVIES)
    return idx


def ids(result: rs.SearchResult) -> list[Any]:
    return [h.id for h in result.hits]


# ── bitsets ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("backend", BACKENDS)
def test_bitset_algebra(backend: str) -> None:
    cls = resolve_backend(backend)  # type: ignore[arg-type]
    a, b = cls([1, 5, 9, 100_000]), cls([5, 6, 100_000])
    assert list(a | b) == [1, 5, 6, 9, 100_000]
    assert list(a & b) == [5, 100_000]
    assert list(a - b) == [1, 9]
    assert len(a) == 4 and 9 in a and 7 not in a
    c = a.copy()
    c.discard(9)
    c.update([2])
    assert list(c) == [1, 2, 5, 100_000] and 9 in a


def test_int_docset_empty() -> None:
    e = IntDocSet()
    assert not e and len(e) == 0 and list(e) == []
    assert list(IntDocSet([3]) - IntDocSet([3])) == []


# ── text ────────────────────────────────────────────────────────────────────


def test_tokenize_multilingual() -> None:
    assert tokenize("Élan Café naïve Straße") == ["elan", "cafe", "naive", "strasse"]
    assert tokenize("हिन्दी भाषा") == ["हिन्दी", "भाषा"]  # vowel signs kept
    assert tokenize("Привет ёлка") == ["привет", "елка"]
    assert tokenize("Ｆｕｌｌ") == ["full"]
    assert tokenize("東京タワー") == ["東京", "京タ", "タワ", "ワー"]
    thai = tokenize("ง่าย")
    assert all(not t.startswith("่") for t in thai)  # tone mark stays on its base


def test_trie_typos_prefix_and_transposition() -> None:
    trie = WordTrie()
    for w in ["knight", "night", "knightmare", "hello", "help"]:
        trie.add(w)
    assert trie.search("knigth", 1) == {"knight": 1}  # transposition = 1 typo
    assert set(trie.search("kni", 0, prefix=True)) == {"knight", "knightmare"}
    assert trie.search("helo", 1) == {"hello": 1, "help": 1}
    assert trie.search("", 2) == {}


# ── filter parser ───────────────────────────────────────────────────────────


def test_parse_filter_precedence_and_forms() -> None:
    node = parse_filter("a = 1 OR b = 2 AND NOT c = 3")
    assert isinstance(node, Or) and isinstance(node.children[1], And)
    assert isinstance(node.children[1].children[1], Not)
    arr = parse_filter(["a = 1", ["b = 2", "c = 'x y'"]])
    assert isinstance(arr, And) and isinstance(arr.children[1], Or)
    assert parse_filter('title = "it\'s \\"quoted\\""') == Compare("title", "=", 'it\'s "quoted"')
    assert parse_filter("") is None and parse_filter(None) is None


@pytest.mark.parametrize(
    "bad",
    ["year >", "year = ", "(year = 1", "year 1 TO", "title = 'open", "year = 1 year = 2", "NOT"],
)
def test_parse_filter_errors(bad: str) -> None:
    with pytest.raises(rs.FilterError):
        parse_filter(bad)


# ── keyword search ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("backend", BACKENDS)
def test_typo_and_ranking(backend: str) -> None:
    idx = make_index(backend)
    res = idx.search("dark knigth", show_ranking_score=True)
    assert ids(res)[0] == 1  # both words, same attribute, adjacent
    assert res.hits[0].ranking_score is not None and 0 < res.hits[0].ranking_score <= 1
    scores = [h.ranking_score for h in res.hits]
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]


@pytest.mark.parametrize("backend", BACKENDS)
def test_matching_strategy(backend: str) -> None:
    idx = make_index(backend)
    assert ids(idx.search("dark zzzzqx", matching_strategy="all")) == []
    assert set(ids(idx.search("dark zzzzqx", matching_strategy="last"))) == {1, 3}


@pytest.mark.parametrize("backend", BACKENDS)
def test_prefix_diacritics_cjk_nested(backend: str) -> None:
    idx = make_index(backend)
    assert set(ids(idx.search("kni"))) == {1, 2}
    assert ids(idx.search("amelie")) == [4]
    assert ids(idx.search("千尋")) == [5]
    assert ids(idx.search("nolan")) == [1]  # nested searchable attribute


@pytest.mark.parametrize("backend", BACKENDS)
def test_stop_words_and_synonyms(backend: str) -> None:
    idx = make_index(backend, stop_words=["the"], synonyms={"film": ["movie"]})
    assert ids(idx.search("film")) == [2]
    assert ids(idx.search("the gotham")) == [1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_placeholder_sort_pagination(backend: str) -> None:
    idx = make_index(backend)
    assert ids(idx.search("", sort=["rating:desc"])) == [1, 5, 4, 3, 2]
    assert ids(idx.search("", sort=["rating:asc"], limit=2, offset=1)) == [3, 4]
    assert ids(idx.search("", sort=["year:desc", "rating:asc"]))[:3] == [2, 1, 4]
    with pytest.raises(rs.SearchError):
        idx.search("", sort=["overview:asc"])
    with pytest.raises(rs.SearchError):
        idx.search("", sort=["rating"])


# ── filters & facets ────────────────────────────────────────────────────────


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("year 2000 TO 2010", {1, 2, 4, 5}),
        ("year > 2001", {1, 2}),
        ("year >= 2001 AND year < 2010", {1, 4, 5}),
        ("genres = ACTION", {1, 2}),
        ("genres != action", {3, 4, 5}),
        ("genres IN [comedy, animation]", {2, 4, 5}),
        ("genres NOT IN [comedy, animation]", {1, 3}),
        ("NOT (genres = action OR year < 2000)", {4, 5}),
        ("rating = 9", {1}),
        ("tags IS EMPTY", {3}),
        ("budget IS NULL", {4}),
        ("budget IS NOT NULL", {1, 2, 3, 5}),
        ("tags EXISTS", {3}),
        ("tags NOT EXISTS", {1, 2, 4, 5}),
        ("director.name = 'christopher nolan'", {1}),
        ("director.name CONTAINS mang", {2}),
        ("genres STARTS WITH rom", {4}),
        ("_geoRadius(48.8566, 2.3522, 10000)", {4}),
        ("_geoBoundingBox([50, 10], [40, 0])", {4}),
    ],
)
def test_filters(backend: str, expr: str, expected: set[int]) -> None:
    idx = make_index(backend)
    assert set(ids(idx.search("", filter=expr))) == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_filter_errors(backend: str) -> None:
    idx = make_index(backend)
    with pytest.raises(rs.FilterError):
        idx.search("", filter="overview = x")  # not filterable
    with pytest.raises(rs.FilterError):
        idx.search("", filter="year > abc")


@pytest.mark.parametrize("backend", BACKENDS)
def test_numeric_level_tree_matches_bruteforce(backend: str) -> None:
    idx = rs.SearchIndex(
        settings=rs.IndexSettings(filterable_attributes=["v"], max_total_hits=5000),
        bitset_backend=backend,
    )
    idx.add_documents([{"id": i, "v": (i * 37) % 1000} for i in range(3000)])
    for lo, hi in [(0, 999), (5, 6), (123, 877), (998, 999), (500, 500)]:
        got = {h.id for h in idx.search("", filter=f"v {lo} TO {hi}", limit=3000).hits}
        assert got == {i for i in range(3000) if lo <= (i * 37) % 1000 <= hi}


@pytest.mark.parametrize("backend", BACKENDS)
def test_facets(backend: str) -> None:
    idx = make_index(backend)
    res = idx.search("", facets=["genres", "year"], filter="year >= 2001")
    assert res.facet_distribution["genres"]["action"] == 2
    assert res.facet_distribution["genres"]["comedy"] == 2
    assert res.facet_stats["year"].min == 2001 and res.facet_stats["year"].max == 2010
    assert idx.search("dark", facets=["genres"]).facet_distribution["genres"] == {
        "action": 1,
        "crime": 1,
        "sci-fi": 1,
    }


# ── documents lifecycle ─────────────────────────────────────────────────────


@pytest.mark.parametrize("backend", BACKENDS)
def test_update_delete_and_replace(backend: str) -> None:
    idx = make_index(backend)
    idx.update_documents([{"id": 2, "rating": 1.0}])
    doc = idx.get_document(2)
    assert doc is not None and doc["rating"] == 1.0 and doc["title"] == "Knight and Day"
    idx.add_documents([{"id": 2, "title": "Replaced"}])
    assert idx.get_document(2) == {"id": 2, "title": "Replaced"}
    assert ids(idx.search("knight")) == [1]
    assert idx.delete_by_filter("year < 2000") == 1
    assert idx.delete_documents([4, "missing"]) == 1
    assert len(idx) == 3 and idx.get_document(3) is None
    assert set(ids(idx.search("", filter="genres = action"))) == {1}
    idx.compact()
    assert len(idx) == 3 and ids(idx.search("gotham")) == [1]


def test_primary_key_validation() -> None:
    idx = rs.SearchIndex()
    with pytest.raises(rs.DocumentError):
        idx.add_documents([{"title": "no id"}])
    idx.add_documents([{"doc_id": "a-1", "t": "x"}])
    assert idx.primary_key == "doc_id"
    with pytest.raises(rs.DocumentError):
        idx.add_documents([{"doc_id": "bad id!", "t": "x"}])
    with pytest.raises(rs.DocumentError):
        idx.add_documents([{"doc_id": True}])
    with pytest.raises(rs.DocumentError):
        idx.add_documents([{"doc_id": "g", "_geo": {"lat": 200, "lng": 0}}])


def test_batch_dedup_last_wins_and_stats() -> None:
    idx = rs.SearchIndex()
    idx.add_documents([{"id": 1, "t": "a"}, {"id": 1, "t": "b"}])
    assert len(idx) == 1 and idx.get_document(1) == {"id": 1, "t": "b"}
    st = idx.stats()
    assert st.number_of_documents == 1 and st.field_distribution == {"id": 1, "t": 1}


def test_highlight_and_retrieve() -> None:
    idx = make_index("int")
    hit = idx.search(
        "joker gotham",
        attributes_to_highlight=["overview"],
        attributes_to_retrieve=["title", "overview"],
    ).hits[0]
    assert set(hit.document) == {"title", "overview"}
    assert hit.formatted is not None
    assert hit.formatted["overview"] == "Batman fights the <em>Joker</em> in <em>Gotham</em>"


def test_settings_change_reindexes() -> None:
    idx = make_index("int")
    with pytest.raises(rs.FilterError):
        idx.search("", filter="title = x")
    idx.update_settings(filterable_attributes=["title"])
    assert ids(idx.search("", filter="title = 'dark city'")) == [3]


# ── vectors & hybrid ────────────────────────────────────────────────────────

np = pytest.importorskip("numpy")

VOCAB = ["apple", "fruit", "car", "engine", "red", "green", "fast"]


class FakeEmbedder:
    """Bag-of-words embedder with query/doc counters."""

    def __init__(self) -> None:
        self.doc_calls = 0
        self.texts: list[str] = []

    def _vec(self, text: str) -> list[float]:
        words = text.lower().split()
        return [float(words.count(w)) + 0.01 for w in VOCAB]

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        self.texts.extend(texts)
        return [self._vec(t) for t in texts]

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def vec_index(backend: str, emb: FakeEmbedder) -> rs.SearchIndex:
    idx = rs.SearchIndex(
        settings=rs.IndexSettings(
            filterable_attributes=["kind"],
            embedders={"default": rs.EmbedderConfig(embedder=emb, document_template="{{doc.t}}")},
        ),
        bitset_backend=backend,
    )
    idx.add_documents(
        [
            {"id": 1, "t": "red apple fruit", "kind": "food"},
            {"id": 2, "t": "green apple", "kind": "food"},
            {"id": 3, "t": "fast car engine", "kind": "machine"},
        ]
    )
    return idx


@pytest.mark.parametrize("backend", BACKENDS)
def test_semantic_and_filtered_semantic(backend: str) -> None:
    emb = FakeEmbedder()
    idx = vec_index(backend, emb)
    res = idx.search("engine", hybrid=rs.HybridQuery(semantic_ratio=1.0), show_ranking_score=True)
    assert ids(res)[0] == 3 and res.hits[0].semantic
    res = idx.search("engine", hybrid=rs.HybridQuery(semantic_ratio=1.0), filter="kind = food")
    assert set(ids(res)) == {1, 2}
    res = idx.search("", vector=emb._vec("apple fruit"))
    assert ids(res)[0] == 1


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("fusion", ["weighted", "rrf"])
def test_hybrid_merges_both_sources(backend: str, fusion: str) -> None:
    emb = FakeEmbedder()
    idx = vec_index(backend, emb)
    res = idx.search(
        "apple", hybrid=rs.HybridQuery(semantic_ratio=0.5, fusion=fusion), show_ranking_score=True
    )  # type: ignore[arg-type]
    assert set(ids(res)) == {1, 2, 3}
    assert res.semantic_hit_count is not None
    assert ids(res)[-1] == 3


def test_embedding_cache_skips_unchanged_text() -> None:
    emb = FakeEmbedder()
    idx = vec_index("int", emb)
    n = len(emb.texts)
    idx.update_documents([{"id": 1, "kind": "snack"}])  # template text unchanged
    assert len(emb.texts) == n
    idx.update_documents([{"id": 1, "t": "red apple"}])
    assert len(emb.texts) == n + 1
    idx.update_settings(filterable_attributes=["kind", "t"])  # reindex, no re-embedding
    assert len(emb.texts) == n + 1


def test_user_provided_vectors_and_errors() -> None:
    idx = rs.SearchIndex(
        settings=rs.IndexSettings(embedders={"own": rs.EmbedderConfig(source="user_provided")})
    )
    idx.add_documents(
        [
            {"id": 1, "_vectors": {"own": [1.0, 0.0]}},
            {"id": 2, "_vectors": {"own": {"embeddings": [[0.0, 1.0]]}}},
        ]
    )
    assert "_vectors" not in (idx.get_document(1) or {})
    res = idx.search("", hybrid=rs.HybridQuery(embedder="own", semantic_ratio=1.0), vector=[0, 1])
    assert ids(res)[0] == 2
    with pytest.raises(rs.EmbedderError):
        idx.add_documents([{"id": 3, "_vectors": {"own": [1.0, 0.0, 0.0]}}])
    with pytest.raises(rs.EmbedderError):
        idx.add_documents([{"id": 4, "_vectors": {"own": [0.0, 0.0]}}])
    with pytest.raises(rs.EmbedderError):
        idx.search("hello", hybrid=rs.HybridQuery(embedder="own"))  # no embedder object


def test_save_load_roundtrip(tmp_path: Path) -> None:
    emb = FakeEmbedder()
    idx = vec_index("int", emb)
    path = idx.save(tmp_path / "idx.json")
    calls = emb.doc_calls
    loaded = rs.SearchIndex.load(path, embedders={"default": emb})
    assert emb.doc_calls == calls  # vectors restored, nothing re-embedded
    assert len(loaded) == 3
    assert ids(loaded.search("engine", hybrid=rs.HybridQuery(semantic_ratio=1.0)))[0] == 3
    assert ids(loaded.search("", filter="kind = machine")) == [3]


def test_async_parity() -> None:
    emb = FakeEmbedder()
    idx = vec_index("int", emb)

    async def go() -> list[Any]:
        await idx.aadd_documents([{"id": 9, "t": "red car", "kind": "machine"}])
        res = await idx.asearch("car", hybrid=rs.HybridQuery(semantic_ratio=0.3))
        return ids(res)

    assert set(asyncio.run(go())) >= {3, 9}


def test_client_multi_search_and_persistence(tmp_path: Path) -> None:
    client = rs.RactoSearch(bitset_backend="int")
    a = client.index("a", settings=rs.IndexSettings(filterable_attributes=["k"]))
    a.add_documents([{"id": 1, "t": "alpha", "k": "x"}])
    client.index("b").add_documents([{"id": 1, "t": "beta"}])
    results = client.multi_search(
        [
            rs.MultiSearchQuery(index_uid="a", q="alpah"),
            rs.MultiSearchQuery(index_uid="b", q="beta"),
        ]
    )
    assert [ids(r) for r in results] == [[1], [1]]
    assert asyncio.run(client.amulti_search([rs.MultiSearchQuery(index_uid="b", q="bet")]))[0].hits
    client.save(tmp_path)
    again = rs.RactoSearch.load(tmp_path, bitset_backend="int")
    assert again.list_indexes() == ["a", "b"]
    assert ids(again.get_index("a").search("", filter="k = x")) == [1]
    assert client.delete_index("b") and not client.delete_index("b")
    with pytest.raises(rs.SearchError):
        client.get_index("b")


def test_top_level_import() -> None:
    from ractogateway import ractosearch

    assert ractosearch.SearchIndex is rs.SearchIndex
