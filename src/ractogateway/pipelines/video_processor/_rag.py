"""RactoRAG integration for VideoProcessorPipeline.

Stores extracted video content (visual analyses + transcript segments) into
the existing RactoRAG pipeline for subsequent Q&A retrieval.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from ractogateway._steps import Steps, adrive, drive

from ._models import TranscriptSegment, VideoProcessorResult, VideoSection

# ---------------------------------------------------------------------------
# Lazy import guard
# ---------------------------------------------------------------------------


def _require_ractorag() -> Any:
    try:
        from ractogateway.rag.pipeline import RactoRAG

        return RactoRAG
    except ImportError as exc:
        raise ImportError(
            "RactoRAG is required for RAG storage. Install with: pip install ractogateway[rag]"
        ) from exc


# ---------------------------------------------------------------------------
# Document helpers
# ---------------------------------------------------------------------------


def _section_to_text(section: VideoSection, video_path: str) -> str:
    """Convert a VideoSection into a plain-text document for RAG ingestion."""
    parts: list[str] = [
        f"[Video: {video_path}]",
        f"[Time: {section.timestamp_start:.1f}s - {section.timestamp_end:.1f}s]",
    ]
    if section.visual_content:
        parts.append(f"Visual content:\n{section.visual_content}")
    if section.audio_content:
        parts.append(f"Audio / transcript:\n{section.audio_content}")
    return "\n\n".join(parts)


def _transcript_to_text(seg: TranscriptSegment, video_path: str) -> str:
    """Convert a single TranscriptSegment to a plain-text RAG document."""
    return (
        f"[Video: {video_path}]\n[Time: {seg.start:.1f}s - {seg.end:.1f}s]\nTranscript: {seg.text}"
    )


# ---------------------------------------------------------------------------
# Storage functions
# ---------------------------------------------------------------------------


def _documents(result: VideoProcessorResult) -> Iterator[tuple[str, dict[str, Any]]]:
    """Text and metadata of every section, uncovered transcript segment and the summary."""
    source = result.video_path
    for section in result.sections:  # visual + audio: best for Q&A
        yield (
            _section_to_text(section, source),
            {
                "source": source,
                "type": "video_section",
                "timestamp_start": section.timestamp_start,
                "timestamp_end": section.timestamp_end,
                "frame_ids": section.frame_ids,
            },
        )
    for seg in result.transcript:
        covered = any(
            sec.timestamp_start <= seg.start and sec.timestamp_end >= seg.end
            for sec in result.sections
        )
        if not covered:
            yield (
                _transcript_to_text(seg, source),
                {
                    "source": source,
                    "type": "transcript_segment",
                    "timestamp_start": seg.start,
                    "timestamp_end": seg.end,
                },
            )
    if result.summary:
        yield (
            f"[Video: {source}]\n[Type: summary]\n\n{result.summary}",
            {"source": source, "type": "video_summary"},
        )


def _adder(rag: Any, prefix: str) -> Callable[[str, dict[str, Any]], Any] | None:
    """The method of *rag* that stores one text; *prefix* is ``"a"`` for the async one."""
    for name in ("add_text", "add_document"):
        add = getattr(rag, prefix + name, None)
        if add is not None:
            return lambda text, metadata: add(text, metadata=metadata)
    ingest = getattr(rag, prefix + "ingest_text", None)  # RactoRAG
    if ingest is None:
        return None
    return lambda text, metadata: ingest(text, **metadata)


def _store_steps(
    result: VideoProcessorResult, add: Callable[[str, dict[str, Any]], Any]
) -> Steps[int]:
    """Store every document and count the chunks."""
    stored = 0
    for text, metadata in _documents(result):
        chunks = yield add(text, metadata)
        stored += len(chunks) if isinstance(chunks, list) else 1
    return stored


def store_result_in_rag(
    result: VideoProcessorResult,
    rag_pipeline: Any,
) -> int:
    """Ingest all video sections and transcript segments into *rag_pipeline*.

    Parameters
    ----------
    result:
        The completed :class:`VideoProcessorResult` to store.
    rag_pipeline:
        A :class:`ractogateway.rag.pipeline.RactoRAG` instance, or any object
        with an ``add_text(text, metadata=...)`` method.

    Returns
    -------
    int
        Number of chunks successfully stored.
    """
    _require_ractorag()  # import guard / helpful error

    add = _adder(rag_pipeline, "")
    if add is None:
        raise TypeError(
            f"{type(rag_pipeline).__name__} has no ingest_text() or add_text() method."
        )
    return drive(_store_steps(result, add))


async def store_result_in_rag_async(
    result: VideoProcessorResult,
    rag_pipeline: Any,
) -> int:
    """Async variant of :func:`store_result_in_rag`.

    Falls back to the sync implementation if the rag_pipeline does not
    expose async add methods.
    """
    add = _adder(rag_pipeline, "a")
    if add is None:
        return store_result_in_rag(result, rag_pipeline)
    return await adrive(_store_steps(result, add))
