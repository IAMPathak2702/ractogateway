"""Recursive character text splitter (LangChain-style).

Tries progressively finer separators (``"\\n\\n"``, ``"\\n"``, ``". "``,
``" "`` and finally character-by-character) until every piece fits within
``chunk_size``.
"""

from __future__ import annotations

from ractogateway.rag._models.document import Chunk, ChunkMetadata, Document
from ractogateway.rag.chunkers.base import BaseChunker

_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class RecursiveChunker(BaseChunker):
    """Split text recursively using a priority list of separators.

    Parameters
    ----------
    chunk_size:
        Maximum number of characters per chunk.
    overlap:
        Number of characters of overlap between consecutive chunks.
    separators:
        Ordered list of separator strings to try.  The first separator that
        produces pieces within *chunk_size* is used.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError(f"overlap ({overlap}) must be < chunk_size ({chunk_size})")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or _DEFAULT_SEPARATORS

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.content
        spans = self._split(text, 0, len(text), self.separators)
        windows = self._strip(text, self._merge(spans))

        total = len(windows)
        chunks: list[Chunk] = []
        for idx, (start, end) in enumerate(windows):
            chunks.append(
                Chunk(
                    doc_id=document.doc_id,
                    content=text[start:end],
                    metadata=ChunkMetadata(
                        source=document.source,
                        chunk_index=idx,
                        total_chunks=total,
                        start_char=start,
                        end_char=end,
                        doc_id=document.doc_id,
                        extra=dict(document.metadata),
                    ),
                )
            )
        return chunks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    # All helpers work on ``(start, end)`` spans of the original text, so every
    # chunk is an exact slice ``document.content[start:end]`` with true offsets.

    def _split(
        self, text: str, start: int, end: int, separators: list[str]
    ) -> list[tuple[int, int]]:
        """Recursively split ``text[start:end]`` until every span fits chunk_size.

        Separators stay attached to the preceding piece, so spans are contiguous.
        """
        if end - start <= self.chunk_size or not separators:
            return [(start, end)]
        sep, remaining = separators[0], separators[1:]
        if sep == "":
            # Character-level fallback (overlap between windows is applied here,
            # since single pieces are already full-size and cannot be merged).
            step = self.chunk_size - self.overlap
            return [(i, min(i + self.chunk_size, end)) for i in range(start, end, step)]
        pieces: list[tuple[int, int]] = []
        pos = start
        while pos < end:
            idx = text.find(sep, pos, end)
            piece_end = end if idx == -1 else idx + len(sep)
            pieces.append((pos, piece_end))
            pos = piece_end
        if len(pieces) == 1:
            return self._split(text, start, end, remaining)
        out: list[tuple[int, int]] = []
        for a, b in pieces:
            if b - a <= self.chunk_size:
                out.append((a, b))
            else:
                out.extend(self._split(text, a, b, remaining))
        return out

    def _merge(self, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Greedily pack consecutive spans into windows of at most chunk_size.

        The next window restarts at the earliest piece boundary inside the
        previous window that keeps the overlap within ``overlap`` characters, so
        overlaps never cut through a word.
        """
        windows: list[tuple[int, int]] = []
        i, n = 0, len(spans)
        while i < n:
            start, j = spans[i][0], i
            while j + 1 < n and spans[j + 1][1] - start <= self.chunk_size:
                j += 1
            end = max(spans[j][1], spans[i][1])
            windows.append((start, end))
            if j + 1 >= n:
                break
            nxt = j + 1
            for k in range(i + 1, j + 1):
                if end - spans[k][0] <= self.overlap:
                    nxt = k
                    break
            i = nxt
        return windows

    @staticmethod
    def _strip(text: str, windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Trim surrounding whitespace (adjusting offsets) and drop empty windows."""
        out: list[tuple[int, int]] = []
        for start, end in windows:
            seg = text[start:end]
            a = start + len(seg) - len(seg.lstrip())
            b = end - (len(seg) - len(seg.rstrip()))
            if b > a and (not out or (a, b) != out[-1]):
                out.append((a, b))
        return out
