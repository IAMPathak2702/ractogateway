"""PineconeStore: request shapes (fake SDK) and compatibility with the real SDK.

The fake-SDK tests always run and pin down exactly what the store sends. The
last test runs only when the ``pinecone`` package is installed and checks that
those calls still bind to the real SDK's method signatures, so a breaking SDK
release is caught without a Pinecone account.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest

from ractogateway.rag._models.document import Chunk, ChunkMetadata
from ractogateway.rag.stores import pinecone_store
from ractogateway.rag.stores.pinecone_store import PineconeStore


def _chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}",
        doc_id="d1",
        content=f"text {i}",
        embedding=[0.1 * i, 0.2],
        metadata=ChunkMetadata(
            source="a.txt",
            chunk_index=i,
            total_chunks=3,
            start_char=0,
            end_char=6,
            doc_id="d1",
        ),
    )


class _FakeIndex:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def upsert(self, **kw: Any) -> None:
        self.calls.append(("upsert", kw))

    def query(self, **kw: Any) -> Any:
        self.calls.append(("query", kw))
        match = SimpleNamespace(
            id="c1",
            score=0.9,
            values=[0.1, 0.2],
            metadata={"doc_id": "d1", "content": "hello", "source": "a.txt", "chunk_index": 1},
        )
        return SimpleNamespace(matches=[match])

    def delete(self, **kw: Any) -> None:
        self.calls.append(("delete", kw))

    def describe_index_stats(self) -> Any:
        return SimpleNamespace(namespaces={"ns": SimpleNamespace(vector_count=7)})


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"index": _FakeIndex()}

    class _FakePinecone:
        def __init__(self, **kw: Any) -> None:
            state["client_kwargs"] = kw

        def Index(self, name: str) -> _FakeIndex:  # noqa: N802 - SDK spelling
            state["index_name"] = name
            return state["index"]

    monkeypatch.setattr(pinecone_store, "_require_pinecone", lambda: _FakePinecone)
    return state


def test_add_batches_upserts_with_metadata(fake: dict[str, Any]) -> None:
    store = PineconeStore("docs", api_key="k", namespace="ns", batch_size=2)
    store.add([_chunk(0), _chunk(1), _chunk(2)])

    assert fake["client_kwargs"] == {"api_key": "k"}
    assert fake["index_name"] == "docs"
    upserts = [kw for name, kw in fake["index"].calls if name == "upsert"]
    assert [len(kw["vectors"]) for kw in upserts] == [2, 1]
    first = upserts[0]["vectors"][0]
    assert first["id"] == "c0"
    assert first["metadata"] == {
        "doc_id": "d1",
        "content": "text 0",
        "source": "a.txt",
        "chunk_index": 0,
    }
    assert all(kw["namespace"] == "ns" for kw in upserts)


def test_search_maps_matches_to_results(fake: dict[str, Any]) -> None:
    store = PineconeStore("docs", api_key="k", namespace="ns")
    results = store.search([0.1, 0.2], top_k=3, filters={"source": "a.txt"})

    _, kw = fake["index"].calls[-1]
    assert kw == {
        "vector": [0.1, 0.2],
        "top_k": 3,
        "namespace": "ns",
        "include_metadata": True,
        "include_values": True,
        "filter": {"source": "a.txt"},
    }
    assert len(results) == 1
    assert results[0].chunk.content == "hello"
    assert results[0].chunk.metadata.chunk_index == 1
    assert results[0].score == pytest.approx(0.9)
    assert results[0].rank == 1


def test_delete_clear_and_count(fake: dict[str, Any]) -> None:
    store = PineconeStore("docs", api_key="k", namespace="ns")
    store.delete(["c1"])
    store.clear()
    assert fake["index"].calls[-2] == ("delete", {"ids": ["c1"], "namespace": "ns"})
    assert fake["index"].calls[-1] == ("delete", {"delete_all": True, "namespace": "ns"})
    assert store.count() == 7


def test_missing_sdk_names_the_new_package(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _no_pinecone(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pinecone":
            raise ImportError("no pinecone")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_pinecone)
    with pytest.raises(ImportError, match="'pinecone' package"):
        pinecone_store._require_pinecone()


def test_calls_bind_to_the_real_sdk() -> None:
    """The kwargs PineconeStore sends must be accepted by the installed SDK."""
    pinecone = pytest.importorskip("pinecone")
    client = pinecone.Pinecone(api_key="test-key")
    # host= skips the describe_index network call; no request is sent here.
    index = client.Index(host="https://example-index.svc.pinecone.io")

    def binds(method: Any, **kw: Any) -> None:
        inspect.signature(method).bind(**kw)

    binds(index.upsert, vectors=[{"id": "a", "values": [0.1], "metadata": {}}], namespace="ns")
    binds(
        index.query,
        vector=[0.1],
        top_k=1,
        namespace="ns",
        include_metadata=True,
        include_values=True,
        filter={"source": "a.txt"},
    )
    binds(index.delete, ids=["a"], namespace="ns")
    binds(index.delete, delete_all=True, namespace="ns")
    binds(index.describe_index_stats)
    # PineconeStore._init uses Pinecone(api_key=...).Index(<name>) positionally.
    inspect.signature(client.Index).bind("my-index")
