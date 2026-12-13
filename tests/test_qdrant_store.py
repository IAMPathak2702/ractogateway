"""QdrantStore end to end against the real client's in-memory mode (no server).

Guards against SDK API removals: qdrant-client dropped ``QdrantClient.search``
(the store now uses ``query_points``), which broke ``QdrantStore.search`` for
every fresh install without any test noticing.
"""

from __future__ import annotations

import uuid

import pytest

pytest.importorskip("qdrant_client")

from ractogateway.rag._models.document import Chunk, ChunkMetadata
from ractogateway.rag.stores.qdrant_store import QdrantStore


def _chunk(text: str, vector: list[float], source: str, index: int) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid4()),
        doc_id="d1",
        content=text,
        embedding=vector,
        metadata=ChunkMetadata(
            source=source,
            chunk_index=index,
            total_chunks=3,
            start_char=0,
            end_char=len(text),
            doc_id="d1",
        ),
    )


@pytest.fixture
def store_and_chunks() -> tuple[QdrantStore, list[Chunk]]:
    store = QdrantStore("test")  # url=None -> in-memory
    chunks = [
        _chunk("cats purr", [1.0, 0.0, 0.0], "a.txt", 0),
        _chunk("dogs bark", [0.0, 1.0, 0.0], "a.txt", 1),
        _chunk("fish swim", [0.0, 0.0, 1.0], "b.txt", 0),
    ]
    store.add(chunks)
    return store, chunks


def test_search_returns_nearest_with_payload(
    store_and_chunks: tuple[QdrantStore, list[Chunk]],
) -> None:
    store, chunks = store_and_chunks
    results = store.search([0.9, 0.1, 0.0], top_k=2)

    assert [r.chunk.content for r in results] == ["cats purr", "dogs bark"]
    assert results[0].rank == 1
    assert results[0].chunk.chunk_id == chunks[0].chunk_id
    assert results[0].chunk.metadata.source == "a.txt"
    assert results[0].chunk.embedding is not None
    assert results[0].score > results[1].score


def test_search_applies_filters(store_and_chunks: tuple[QdrantStore, list[Chunk]]) -> None:
    store, _ = store_and_chunks
    results = store.search([1.0, 0.0, 0.0], top_k=5, filters={"source": "b.txt"})
    assert [r.chunk.content for r in results] == ["fish swim"]


def test_delete_count_and_clear(store_and_chunks: tuple[QdrantStore, list[Chunk]]) -> None:
    store, chunks = store_and_chunks
    assert store.count() == 3
    store.delete([chunks[0].chunk_id])
    assert store.count() == 2
    store.clear()
    store.add([_chunk("new", [1.0, 1.0, 0.0], "c.txt", 0)])
    assert store.count() == 1
