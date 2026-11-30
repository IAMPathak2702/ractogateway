# RactoSearch — embedded Meilisearch-style search

`ractogateway.ractosearch` is an in-process search engine modelled on
[Meilisearch](https://www.meilisearch.com/). It gives you typo-tolerant full-text
search, Meilisearch filter syntax, facets, sorting, geo search, and keyword + vector
**hybrid** search. There is no server to run.

```bash
pip install "ractogateway[search]"   # pyroaring (CRoaring bitmaps) + numpy
```

Keyword search, filters and facets also work without the extra. In that case they
use a pure-Python bitset fallback, which suits indexes up to about 100k documents.
Vector and hybrid search need numpy.

## Quick start

```python
from ractogateway import ractosearch as rs

index = rs.SearchIndex(
    "movies",
    settings=rs.IndexSettings(
        searchable_attributes=["title", "overview"],      # order = attribute priority
        filterable_attributes=["genres", "year", "_geo"],
        sortable_attributes=["rating"],
        synonyms={"film": ["movie"]},
        stop_words=["the", "a"],
    ),
)
index.add_documents([
    {"id": 1, "title": "The Dark Knight", "overview": "Batman fights the Joker",
     "genres": ["action", "crime"], "year": 2008, "rating": 9.0},
    {"id": 2, "title": "Amélie", "overview": "Une jeune femme à Paris",
     "genres": ["comedy"], "year": 2001, "rating": 8.3},
])

result = index.search(
    "dark knigth",                                     # typo + transposition tolerant
    filter="year >= 2000 AND genres IN [action, crime]",
    sort=["rating:desc"],
    facets=["genres"],
    attributes_to_highlight=["title"],
    show_ranking_score=True,
    limit=10,
)
for hit in result.hits:
    print(hit.id, hit.ranking_score, hit.formatted["title"])
print(result.facet_distribution, result.estimated_total_hits, result.processing_time_ms)
```

`search()` accepts a {class}`SearchQuery` or `q` + keyword arguments. Every
method has an async twin: `asearch`, `aadd_documents`, `aupdate_documents` and
`aupdate_settings`.

## How it works (and why it is fast)

RactoSearch follows Meilisearch's architecture:

| Stage | Meilisearch | RactoSearch |
|---|---|---|
| Posting lists, facet values, filter results | RoaringBitmap (roaring-rs) | RoaringBitmap via `pyroaring` (CRoaring, C/SIMD) |
| Filter evaluation | AST → bitmap `AND`/`OR`/`NOT` | same |
| Numeric range filters | leveled facet tree | leveled facet tree: unions `O(group × levels)` sets per range |
| Typo tolerance | FST + Levenshtein automaton | trie + Damerau DP rows with subtree pruning |
| Ranking | bucket sort: `words → typo → proximity → attribute → sort → exactness` | same rules, same lexicographic bucket sort, stops once `offset+limit` docs are placed |
| Vector search | filter bitmap first, then ANN (Hannoy HNSW) over the matching documents | filter bitmap first, then an exact BLAS scan over the matching documents |
| Hybrid | `semanticRatio`-weighted score merge | weighted merge (default) or RRF |

The ``typo`` and ``exactness`` rules are computed with set algebra alone: a
dynamic program over each term's typo-class bitmaps. Proximity and attribute
scores are computed per document, and only for the buckets that are actually
needed.

Measured on a laptop with 100,000 documents, 384-d vectors, `[search]` installed, and 30 runs:

| Query | p50 |
|---|---|
| `category = electronics AND price 100 TO 500` | 0.15 ms |
| complex boolean filter + facet distribution | 0.21 ms |
| 2-word keyword query with typos | 1.3 ms |
| keyword + filter + `sort=["price:asc"]` | 0.6 ms |
| semantic top-20 over all docs | 6.6 ms |
| semantic top-20 with filter | 11.8 ms |
| hybrid (ratio 0.5) + filter | 14.3 ms |

Indexing runs at roughly 4–5k documents/s, bound by pure-Python tokenisation.

## Multilingual text

* Words keep their combining marks, so Hindi, Bengali, Tamil and Thai words are not
  split at vowel signs.
* Scripts written without spaces (Chinese, Japanese, Thai, Lao, Khmer, Myanmar) are
  indexed as **character bigrams** over grapheme clusters, the standard
  dictionary-free scheme. Queries are segmented the same way.
* Normalisation casefolds, applies NFKD (full-width → ASCII) and strips diacritics
  only where search folding is standard: Latin, Greek, Cyrillic, Arabic harakat and
  Hebrew niqqud. `"Amelie"` finds `"Amélie"`, and `"ёлка"` matches `"елка"`.

For multilingual **semantic** search, pair the index with a multilingual embedder.
See [Embeddings](embeddings.md): `get_multilingual_embedder("local-small")` runs
`intfloat/multilingual-e5-small` locally from Hugging Face.

## Filters

The syntax is the same as Meilisearch's:

```text
genres = action                      genres != action
year > 2000   year >= 2000   year < 2010   year <= 2010
year 1990 TO 2000                    genres IN [comedy, drama]
genres NOT IN [horror]               NOT (a = 1 OR b = 2)
director.name = "Christopher Nolan"  tags EXISTS / tags NOT EXISTS
budget IS NULL / IS NOT NULL         tags IS EMPTY / IS NOT EMPTY
title CONTAINS knight                title STARTS WITH dark
_geoRadius(48.8566, 2.3522, 5000)    _geoBoundingBox([top_lat, right_lng], [bottom_lat, left_lng])
```

The array form `["a = 1", ["b = 2", "c = 3"]]` means `a = 1 AND (b = 2 OR c = 3)`.
String comparisons ignore case and accents. Nested objects are flattened to dotted
paths, and making `director` filterable also makes `director.name` filterable.
Filtering on an attribute that is not filterable raises {class}`FilterError`.

## Hybrid and vector search

```python
from ractogateway.rag.embedders import get_multilingual_embedder

emb = get_multilingual_embedder("local-small")      # downloads once, then runs offline
index = rs.SearchIndex(settings=rs.IndexSettings(
    filterable_attributes=["lang"],
    embedders={"default": rs.EmbedderConfig(
        embedder=emb,
        document_template="{{doc.title}}. {{doc.overview}}",   # Liquid-style subset
    )},
))
index.add_documents(docs)                              # embeds in batches

index.search("película de superhéroes",
             hybrid=rs.HybridQuery(semantic_ratio=0.6),   # 0 = keyword, 1 = semantic
             filter="lang = es")
index.search("", vector=my_query_vector)                # pure vector search
```

* `embedder` can be any `BaseEmbedder` (anything with `embed` / `aembed` and
  optionally `embed_query`), or a plain callable `list[str] -> list[list[float]]`.
* `source="user_provided"` reads vectors from each document's
  `_vectors: {"<embedder>": [...]}` field.
* **Embedding cache:** vectors are keyed by the SHA-256 of the rendered template
  text. Partial updates and settings changes only re-embed documents whose text
  actually changed.
* `HybridQuery(fusion="rrf")` switches score merging to reciprocal-rank fusion.

## Documents, settings, persistence

```python
index.update_documents([{"id": 1, "rating": 9.1}])   # partial merge
index.add_documents([{"id": 1, "title": "..."}])      # full replace
index.delete_documents([1, 2]); index.delete_by_filter("year < 1950")
index.update_settings(filterable_attributes=["genres", "lang"])   # re-indexes
index.save("movies.json")                              # docs + settings + vectors (base64 float32)
index = rs.SearchIndex.load("movies.json", embedders={"default": emb})  # no re-embedding
```

`rs.RactoSearch()` is a multi-index client. It provides `index(uid)`,
`multi_search([...])`, `amulti_search`, and `save(dir)` / `load(dir)`.

## Ranking rules

The default is `["words", "typo", "proximity", "attribute", "sort", "exactness"]`.
Custom rules such as `"release_date:desc"` can be added to the list. `words` is
always applied first: with `matching_strategy="last"`, documents matching all query
words rank above documents matching the first *n-1*, and so on. `"all"` requires
every word. Pass `show_ranking_score_details=True` to see each rule's rank.

Typo budget, as in Meilisearch: words of 5 or more characters allow 1 typo, and 9 or
more allow 2. A transposition counts as one typo. The last query word is also
prefix-matched (search-as-you-type), capped by `max_prefix_expansions`.

## Limitations

* Vector search is exact: a BLAS scan over the matching documents. That is ideal up
  to about 1M vectors per index; beyond that, use a dedicated ANN store from
  [RAG](rag.md) (FAISS, Qdrant, Milvus, …).
* There is no phrase search (`"exact phrase"`), `distinct` attribute or facet search
  yet.
* The index lives in memory. `save()` / `load()` persist it as JSON.
