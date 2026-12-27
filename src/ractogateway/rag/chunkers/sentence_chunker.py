"""Sentence-aware chunker — uses NLTK ``sent_tokenize`` (lazy import).

Install with:  pip install ractogateway[rag-nlp]
"""

from __future__ import annotations

from ractogateway.rag._models.document import Chunk, Document
from ractogateway.rag.chunkers._sentences import chunk_groups, require_nltk
from ractogateway.rag.chunkers.base import BaseChunker


class SentenceChunker(BaseChunker):
    """Split text into groups of sentences using NLTK.

    Parameters
    ----------
    sentences_per_chunk:
        Number of sentences per chunk.
    overlap_sentences:
        Number of sentences to repeat at the start of the next chunk.
    language:
        Language for the NLTK sentence tokenizer (default: ``"english"``).
    """

    def __init__(
        self,
        sentences_per_chunk: int = 5,
        overlap_sentences: int = 1,
        language: str = "english",
    ) -> None:
        if overlap_sentences >= sentences_per_chunk:
            raise ValueError(
                f"overlap_sentences ({overlap_sentences}) must be "
                f"< sentences_per_chunk ({sentences_per_chunk})"
            )
        self.sentences_per_chunk = sentences_per_chunk
        self.overlap_sentences = overlap_sentences
        self.language = language

    def chunk(self, document: Document) -> list[Chunk]:
        nltk = require_nltk("SentenceChunker")
        sentences: list[str] = nltk.sent_tokenize(document.content, language=self.language)

        step = self.sentences_per_chunk - self.overlap_sentences
        groups: list[list[str]] = []
        i = 0
        while i < len(sentences):
            groups.append(sentences[i : i + self.sentences_per_chunk])
            i += step

        return chunk_groups(document, groups, overlap=self.overlap_sentences)
