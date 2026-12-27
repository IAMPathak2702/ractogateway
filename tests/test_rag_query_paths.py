"""RAG pipelines: query, directory ingest and storing videos, sync and async."""

from __future__ import annotations

import asyncio
import warnings
from pathlib import Path
from typing import Any

import pytest

from ractogateway.adapters.base import LLMResponse
from ractogateway.pipelines.video_processor._models import (
    TranscriptSegment,
    VideoProcessorResult,
    VideoSection,
)
from ractogateway.pipelines.video_processor._rag import (
    store_result_in_rag,
    store_result_in_rag_async,
)
from ractogateway.prompts.engine import RactoPrompt
from ractogateway.rag import RactoRAG
from ractogateway.rag.embedders.base import BaseEmbedder
from ractogateway.rag.page_index import PageIndexRAG
from ractogateway.rag.stores.in_memory_store import InMemoryVectorStore

BOTH = pytest.mark.parametrize("prefix", ["", "a"])


def _go(target: Any, prefix: str, name: str, *args: Any, **kwargs: Any) -> Any:
    result = getattr(target, prefix + name)(*args, **kwargs)
    return asyncio.run(result) if prefix else result


class Kit:
    def __init__(self) -> None:
        self.configs: list[Any] = []

    def chat(self, config: Any) -> LLMResponse:
        self.configs.append(config)
        return LLMResponse(content="Cats sleep.")

    async def achat(self, config: Any) -> LLMResponse:
        return self.chat(config)


class SyncKit:
    """A custom kit without ``achat``."""

    def chat(self, _config: Any) -> LLMResponse:
        return LLMResponse(content="sync")


class LetterEmbedder(BaseEmbedder):
    """Counts letters: enough to rank texts that share words."""

    @property
    def dimension(self) -> int:
        return 26

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[t.lower().count(chr(97 + i)) + 0.01 for i in range(26)] for t in texts]

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "cats.txt").write_text("# Cats\nCats sleep all day.", encoding="utf-8")
    (tmp_path / "dogs.txt").write_text("Dogs run in the park.", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    return tmp_path


def _rag(kit: Any = None) -> RactoRAG:
    return RactoRAG(embedder=LetterEmbedder(), store=InMemoryVectorStore(), llm_kit=kit)


# -- PageIndexRAG -----------------------------------------------------------


@BOTH
def test_page_index_ingest_dir_and_query(folder: Path, prefix: str, caplog: Any) -> None:
    kit = Kit()
    rag = PageIndexRAG(llm_kit=kit)
    progress: list[tuple[int, int]] = []
    entries = _go(
        rag, prefix, "ingest_dir", str(folder), on_progress=lambda d, t: progress.append((d, t))
    )
    assert len(entries) == rag.document_count == 2
    assert progress[-1] == (3, 3)
    assert "broken.pdf" in caplog.text

    answer = _go(rag, prefix, "query", "Do cats sleep?", top_k=1)
    assert answer.answer.content == "Cats sleep."
    assert [Path(s.entry.source).name for s in answer.sources] == ["cats.txt"]
    assert "Cats sleep all day." in kit.configs[0].user_message
    assert answer.context_used == kit.configs[0].user_message


@BOTH
def test_page_index_without_a_kit(prefix: str) -> None:
    rag = PageIndexRAG()
    rag.ingest_text("Cats sleep.")
    assert _go(rag, prefix, "query", "cats").answer is None
    prompt = RactoPrompt(role="r", aim="a", constraints=["c"], tone="t", output_format="o")
    with pytest.raises(ValueError, match="no llm_kit"):
        _go(rag, prefix, "query", "cats", prompt=prompt)


def test_page_index_kit_without_achat() -> None:
    rag = PageIndexRAG(llm_kit=SyncKit())
    rag.ingest_text("Cats sleep.")
    assert asyncio.run(rag.aquery("cats")).answer.content == "sync"


def test_page_index_save_and_load(folder: Path, tmp_path: Path) -> None:
    rag = PageIndexRAG()
    first = rag.ingest(str(folder / "cats.txt"))
    assert rag.ingest(str(folder / "cats.txt")) == first  # same bytes: not indexed twice
    rag.save(str(tmp_path / "index.json"))
    loaded = PageIndexRAG.load(str(tmp_path / "index.json"))
    assert loaded.retrieve("cats")[0].entry == first[0]
    assert loaded.remove_document(first[0].doc_id) == 1
    assert loaded.entry_count == 0


def test_a_failed_pdf_can_be_ingested_again(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rag = PageIndexRAG()
    pdf = str(folder / "broken.pdf")
    with pytest.raises(Exception, match="Stream has ended"):
        rag.ingest(pdf)
    assert rag.document_count == 0
    monkeypatch.setattr(rag, "_pages_from_pdf", lambda _p: [(1, "Birds fly.", False, None)])
    assert [e.content for e in rag.ingest(pdf)] == ["Birds fly."]
    assert rag.document_count == 1


# -- RactoRAG ---------------------------------------------------------------


@BOTH
def test_ragpipeline_ingest_dir_warns_and_query(folder: Path, prefix: str) -> None:
    kit = Kit()
    rag = _rag(kit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chunks = _go(rag, prefix, "ingest_dir", folder)
    assert {c.metadata.source.split("\\")[-1].split("/")[-1] for c in chunks} == {
        "cats.txt",
        "dogs.txt",
    }
    assert any("broken.pdf" in str(w.message) for w in caught)

    answer = _go(rag, prefix, "query", "cats sleep all day", top_k=1, max_tokens=50)
    assert answer.answer.content == "Cats sleep."
    assert "Cats sleep all day." in answer.context_used
    assert kit.configs[0].max_tokens == 50


@BOTH
def test_video_result_is_stored_in_ractorag(prefix: str) -> None:
    result = VideoProcessorResult(
        video_path="v.mp4",
        sections=[VideoSection(timestamp_start=0, timestamp_end=5, visual_content="a graph")],
        transcript=[
            TranscriptSegment(start=1, end=2, text="covered by the section"),
            TranscriptSegment(start=6, end=7, text="after the section"),
        ],
        summary="About graphs.",
    )
    rag = _rag()
    store = store_result_in_rag_async if prefix else store_result_in_rag
    stored = store(result, rag)
    assert (asyncio.run(stored) if prefix else stored) == rag.count() == 3

    with pytest.raises(TypeError, match="no ingest_text"):
        outcome = store(result, object())
        if prefix:
            asyncio.run(outcome)
