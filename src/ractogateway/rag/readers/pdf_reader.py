"""PDF reader — uses ``pypdf`` (lazy import).

Install with:  pip install ractogateway[rag-pdf]
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any


def _require_pypdf() -> Any:
    try:
        import pypdf
    except ImportError as exc:
        raise ImportError(
            "Reading PDF files requires the 'pypdf' package. "
            "Install it with:  pip install ractogateway[rag-pdf]"
        ) from exc
    return pypdf


from ractogateway.rag._models.document import Document
from ractogateway.rag.readers.base import BaseReader


class PdfReader(BaseReader):
    """Extract text from PDF files using ``pypdf``.

    Accepts a file path (``str`` / ``Path``), raw ``bytes``, or any binary
    file-like object with a ``.read()`` method.

    Parameters
    ----------
    extract_images:
        Reserved for future use — image extraction is not yet supported.
    """

    def __init__(self, extract_images: bool = False) -> None:
        self._extract_images = extract_images

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".pdf"})

    @staticmethod
    def _document(stream: Any, source: str, metadata: dict[str, Any]) -> Document:
        """Extract the text of every page of *stream* (a path or a binary file)."""
        with _require_pypdf().PdfReader(stream) as reader:
            pages = [page.extract_text() or "" for page in reader.pages]
        return Document(
            content="\n\n".join(text for text in pages if text.strip()),
            source=source,
            metadata={
                **metadata,
                "total_pages": len(pages),
                "page_map": list(enumerate(pages, 1)),
            },
        )

    def _read_path(self, path: Path) -> Document:
        metadata = {
            "extension": ".pdf",
            "filename": path.name,
            "size_bytes": path.stat().st_size,
        }
        return self._document(str(path), str(path.resolve()), metadata)

    def _read_bytes(self, data: bytes, *, source_label: str = "<bytes>") -> Document:
        return self._document(io.BytesIO(data), source_label, {"size_bytes": len(data)})
