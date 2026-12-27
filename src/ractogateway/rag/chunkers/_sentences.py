"""Sentence splitting and chunk building shared by the NLTK-based chunkers."""

from __future__ import annotations

from typing import Any

from ractogateway.rag._models.document import Chunk, ChunkMetadata, Document


def require_nltk(chunker: str) -> Any:
    """Import NLTK and download its sentence data if it is missing."""
    try:
        import nltk
    except ImportError as exc:
        raise ImportError(
            f"{chunker} requires the 'nltk' package. "
            "Install it with:  pip install ractogateway[rag-nlp]"
        ) from exc
    for data in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{data}")
        except LookupError:
            nltk.download(data, quiet=True)
    return nltk


def make_chunk(document: Document, text: str, start: int, index: int, total: int) -> Chunk:
    """Chunk number *index* of *total*, starting at character *start*."""
    return Chunk(
        doc_id=document.doc_id,
        content=text,
        metadata=ChunkMetadata(
            source=document.source,
            chunk_index=index,
            total_chunks=total,
            start_char=start,
            end_char=start + len(text),
            doc_id=document.doc_id,
            extra=dict(document.metadata),
        ),
    )


def chunk_groups(document: Document, groups: list[list[str]], *, overlap: int = 0) -> list[Chunk]:
    """One chunk per sentence group; neighbours share *overlap* sentences."""
    chunks: list[Chunk] = []
    cursor = 0
    for index, group in enumerate(groups):
        found = document.content.find(group[0], cursor)
        start = cursor if found == -1 else found
        chunks.append(make_chunk(document, " ".join(group), start, index, len(groups)))
        cursor = start + len(" ".join(group[:overlap]))
    return chunks


__all__ = ["chunk_groups", "make_chunk", "require_nltk"]
