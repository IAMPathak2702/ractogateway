"""Regression: RecursiveChunker chunks must be exact slices of the document.

Found by ``evaluation.ingestion``: the old splitter dropped separators and
re-joined pieces with spaces, so ``start_char``/``end_char`` were wrong for most
chunks and overlaps started mid-word.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from ractogateway.rag._models.document import Document
from ractogateway.rag.chunkers.recursive_chunker import RecursiveChunker

TEXTS = [
    (
        "Solar panels convert sunlight into electricity efficiently. They need little "
        "maintenance.\n\nWind turbines generate power from moving air. Offshore farms "
        "produce more energy.\n"
    )
    * 3,
    "x" * 2000,
    "word " * 500,
    "",
    "   \n\n  ",
    "短文。" * 300,
    "Line one\r\nLine two\r\n\r\nPara two. " * 40,
]


@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize(("size", "overlap"), [(120, 20), (50, 0), (300, 100)])
def test_offsets_exact_bounded_and_lossless(text: str, size: int, overlap: int) -> None:
    chunks = RecursiveChunker(chunk_size=size, overlap=overlap).chunk(
        Document(content=text, source="t.txt")
    )
    covered: set[int] = set()
    for i, c in enumerate(chunks):
        m = c.metadata
        assert text[m.start_char : m.end_char] == c.content
        assert 0 < len(c.content) <= size
        assert c.content == c.content.strip()
        assert m.chunk_index == i and m.total_chunks == len(chunks)
        covered.update(range(m.start_char, m.end_char))
    assert all(ch.isspace() or i in covered for i, ch in enumerate(text))
    starts = [c.metadata.start_char for c in chunks]
    assert starts == sorted(starts)


def test_overlap_respects_word_boundaries() -> None:
    text = " ".join(f"token{i}" for i in range(200))
    chunks = RecursiveChunker(chunk_size=100, overlap=30).chunk(Document(content=text, source="t"))
    assert len(chunks) > 1
    for c in chunks:
        assert c.content.split()[0].startswith("token")  # never starts mid-word
    for a, b in pairwise(chunks):
        assert b.metadata.start_char <= a.metadata.end_char  # overlapping or adjacent
        assert a.metadata.end_char - b.metadata.start_char <= 30
