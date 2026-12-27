"""RAG file readers."""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.rag.readers.base import BaseReader
    from ractogateway.rag.readers.html_reader import HtmlReader
    from ractogateway.rag.readers.image_reader import ImageReader
    from ractogateway.rag.readers.pdf_reader import PdfReader
    from ractogateway.rag.readers.registry import FileReaderRegistry
    from ractogateway.rag.readers.spreadsheet_reader import SpreadsheetReader
    from ractogateway.rag.readers.text_reader import TextReader
    from ractogateway.rag.readers.word_reader import WordReader
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.rag.readers.base": ("BaseReader",),
            "ractogateway.rag.readers.html_reader": ("HtmlReader",),
            "ractogateway.rag.readers.image_reader": ("ImageReader",),
            "ractogateway.rag.readers.pdf_reader": ("PdfReader",),
            "ractogateway.rag.readers.registry": ("FileReaderRegistry",),
            "ractogateway.rag.readers.spreadsheet_reader": ("SpreadsheetReader",),
            "ractogateway.rag.readers.text_reader": ("TextReader",),
            "ractogateway.rag.readers.word_reader": ("WordReader",),
        },
    )


__all__ = [
    "BaseReader",
    "FileReaderRegistry",
    "HtmlReader",
    "ImageReader",
    "PdfReader",
    "SpreadsheetReader",
    "TextReader",
    "WordReader",
]
