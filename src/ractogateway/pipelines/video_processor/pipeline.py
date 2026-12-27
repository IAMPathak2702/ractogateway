"""VideoProcessorPipeline — main entry point.

Processes a video through five stages:
  1. Load         — resolve source (path / URL / YouTube / bytes / frame list)
  2. Extract      — sample frames with OpenCV, deduplicate by similarity
  3. Transcribe   — extract audio, transcribe with chosen backend
  4. Analyse      — pass frames to vision LLM (individual or grid mode)
  5. Summarise    — produce comprehensive Markdown summary
  6. RAG store    — optionally index everything via RactoRAG

Usage::

    from ractogateway.openai_developer_kit import Chat
    from ractogateway.pipelines.video_processor import (
        VideoProcessorPipeline,
        DeduplicationMethod,
        TranscriberBackend,
    )

    kit = Chat(api_key="...", model="gpt-4o")

    pipeline = VideoProcessorPipeline(
        kit=kit,
        fps=1.0,
        similarity_threshold=85.0,
        transcriber=TranscriberBackend.FASTER_WHISPER,
        transcriber_model="base",
        analyze_frames=True,
        generate_summary=True,
        safe_mode=True,
    )

    result = pipeline.run("lecture.mp4")
    print(result.summary)
    print(result.get_transcript_text())

    # YouTube / URL / bytes also accepted:
    result = pipeline.run("https://www.youtube.com/watch?v=...")
    result = pipeline.run("https://example.com/video.mp4")
    result = pipeline.run(video_bytes)           # bytes
    result = pipeline.run(["frame1.jpg", ...])   # pre-extracted frames
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import traceback as _tb
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from ractogateway._steps import Steps, adrive, drive
from ractogateway.pipelines._shared import check_rate_limit

from ._models import (
    DeduplicationMethod,
    FrameAnalysisMode,
    StageError,
    TranscriberBackend,
    VideoProcessingMode,
    VideoProcessorResult,
    VideoProcessorUsage,
    VideoRateLimitExceededError,
)

logger = logging.getLogger(__name__)

# Sentinel for "not supplied by caller"
_UNSET = object()


def _make_stage_error(stage: str, exc: BaseException) -> StageError:
    """Capture a stage failure with full traceback into a StageError."""
    return StageError(
        stage=stage,
        error_type=type(exc).__name__,
        message=str(exc),
        traceback=_tb.format_exc(),
    )


class _FatalStageError(Exception):
    """A stage the run cannot continue without failed in safe mode."""

    def __init__(self, error: StageError) -> None:
        super().__init__(str(error))
        self.error = error


class _Stages:
    """Runs the stages of one video and keeps their errors."""

    def __init__(self, safe_mode: bool, errors: list[StageError] | None = None) -> None:
        self._safe_mode = safe_mode
        self.errors = list(errors or [])

    @contextlib.contextmanager
    def stage(self, name: str, *, fatal: bool = False, wrap: bool = True) -> Iterator[None]:
        """Safe mode records a failure (and stops when *fatal*); otherwise it is raised.

        *wrap* raises it as a ``RuntimeError`` that names the stage.
        """
        try:
            yield
        except Exception as exc:  # boundary: recorded in safe mode, otherwise re-raised
            err = _make_stage_error(name, exc)
            self.errors.append(err)
            if self._safe_mode:
                if fatal:
                    raise _FatalStageError(err) from exc
                return
            if not wrap:
                raise
            raise RuntimeError(f"[Stage: {name}] {err.error_type}: {err.message}") from exc

    def apply(self, result: VideoProcessorResult) -> VideoProcessorResult:
        """Copy the collected errors onto *result*."""
        if not self.errors:
            return result
        return result.model_copy(
            update={"stage_errors": self.errors, "error": str(self.errors[0])}
        )


@dataclass
class _Clip:
    """What the frame stages hand to the content stages."""

    video_path: Path | None
    frames: list[Any]
    start: float | None
    end: float | None


@dataclass
class _Calls:
    """How the steps call out: directly for ``run``, awaitables for ``arun``."""

    #: Runs a blocking function.
    call: Callable[..., Any]
    #: Begins a call; the returned function yields its result.
    start: Callable[..., Callable[[], Any]]
    deduplicate: Callable[..., Any]
    analyze: Callable[..., Any]
    summarize: Callable[..., Any]
    store: Callable[..., Any]
    tasks: list[asyncio.Future[Any]] = field(default_factory=list)

    async def close(self) -> None:
        """Cancel what a failed run left behind."""
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


# The stage modules are looked up per call, so optional packages load only when used.


def _sync_calls() -> _Calls:
    from . import _analyzer, _extractor, _rag, _summarizer

    def deduplicate(frames: list[Any], *, max_hash_workers: int, **options: Any) -> Any:
        return _extractor.deduplicate_frames(frames, **options)

    return _Calls(
        call=lambda fn, *args: fn(*args),
        start=partial,
        deduplicate=deduplicate,
        analyze=_analyzer.analyze_frames_sync,
        summarize=_summarizer.generate_summary_sync,
        store=_rag.store_result_in_rag,
    )


def _async_calls() -> _Calls:
    from . import _analyzer, _extractor, _rag, _summarizer

    tasks: list[asyncio.Future[Any]] = []

    def start(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Callable[[], Any]:
        task = asyncio.ensure_future(fn(*args, **kwargs))
        tasks.append(task)
        return lambda: task

    def deduplicate(frames: list[Any], **options: Any) -> Any:
        # Hashes the frames in parallel first.
        return asyncio.to_thread(_extractor.deduplicate_frames_fast, frames, **options)

    return _Calls(
        call=asyncio.to_thread,
        start=start,
        deduplicate=deduplicate,
        analyze=_analyzer.analyze_frames_async,
        summarize=_summarizer.generate_summary_async,
        store=_rag.store_result_in_rag_async,
        tasks=tasks,
    )


class VideoProcessorPipeline:
    """Synchronous + asynchronous video processing pipeline.

    Parameters
    ----------
    kit:
        A RactoGateway developer kit (``Chat``) used for both frame analysis and
        summary generation unless *analysis_kit* or *summary_kit* are provided.
    analysis_kit:
        Optional separate kit for vision/frame analysis (e.g. a vision-specific
        model).  Falls back to *kit* when not supplied.
    summary_kit:
        Optional separate kit for summary generation (e.g. a larger model).
        Falls back to *kit* when not supplied.
    transcriber:
        Which audio transcription backend to use.
    transcriber_model:
        Model name / size for the chosen backend.
    transcriber_api_key:
        API key for cloud transcription backends (or read from env vars).
    transcriber_base_url:
        Base URL for self-hosted endpoints (Ollama etc.).
    fps:
        Video frames to sample per second.
    similarity_threshold:
        Frames with similarity >= this % to the previous kept frame are discarded.
        E.g. ``90.0`` keeps frames that differ by more than 10 %.
    dedup_method:
        :attr:`DeduplicationMethod.PHASH` (fast, default) or
        :attr:`DeduplicationMethod.SSIM` (more accurate).
    max_frames:
        Hard cap on the number of kept frames (``None`` = no cap).
    frame_format:
        ``"JPEG"`` (smaller, lossy) or ``"PNG"`` (lossless).
    frame_analysis_mode:
        :attr:`FrameAnalysisMode.INDIVIDUAL` (one LLM call per frame, default) or
        :attr:`FrameAnalysisMode.GRID` (stitch into a collage).
    grid_size:
        Frames per grid collage (only used in GRID mode).
    batch_size:
        Concurrent LLM calls per batch during frame analysis.
    max_workers:
        Thread-pool size for concurrent LLM calls.
    max_process_workers:
        Process-pool size for CPU-bound frame extraction / hashing.
    language:
        BCP-47 language code for transcription (``None`` = auto-detect).
    transcribe_audio:
        Whether to extract and transcribe the audio track.
    analyze_frames:
        Whether to pass frames to the vision LLM.
    generate_summary:
        Whether to generate a comprehensive summary at the end.
    rag_pipeline:
        An optional :class:`ractogateway.rag.pipeline.RactoRAG` instance.
        When supplied and *store_in_rag* is ``True`` (or per-call), all
        extracted content is indexed for retrieval.
    safe_mode:
        Catch all exceptions and return them in ``result.error`` instead of
        raising.
    tracer:
        Optional :class:`ractogateway.telemetry.RactoTracer` for OTEL tracing.
    metrics:
        Optional :class:`ractogateway.telemetry.GatewayMetricsMiddleware`.
    rate_limiter:
        Duck-typed rate limiter with ``check_and_consume(user_id, tokens)`` and
        ``get_remaining(user_id)`` methods.
    user_id:
        Default user identifier passed to the rate limiter.
    """

    def __init__(
        self,
        kit: Any,
        *,
        analysis_kit: Any = None,
        summary_kit: Any = None,
        # Transcription
        transcriber: TranscriberBackend = TranscriberBackend.FASTER_WHISPER,
        transcriber_model: str = "base",
        transcriber_api_key: str | None = None,
        transcriber_base_url: str | None = None,
        # Frame extraction
        fps: float = 1.0,
        similarity_threshold: float = 90.0,
        dedup_method: DeduplicationMethod = DeduplicationMethod.PHASH,
        max_frames: int | None = None,
        frame_format: str = "JPEG",
        # Analysis
        frame_analysis_mode: FrameAnalysisMode = FrameAnalysisMode.INDIVIDUAL,
        grid_size: int = 4,
        batch_size: int = 10,
        max_workers: int = 4,
        max_process_workers: int = 4,
        language: str | None = None,
        # Feature flags
        transcribe_audio: bool = True,
        analyze_frames: bool = True,
        generate_summary: bool = True,
        # Processing scope
        processing_mode: VideoProcessingMode = VideoProcessingMode.ACTIVE,
        focus_time_seconds: float | None = None,
        window_seconds: float = 5.0,
        # Integrations
        rag_pipeline: Any = None,
        # Safety & observability
        safe_mode: bool = False,
        tracer: Any = None,
        metrics: Any = None,
        rate_limiter: Any = None,
        user_id: str = "default",
    ) -> None:
        self._kit = kit
        self._analysis_kit = analysis_kit or kit
        self._summary_kit = summary_kit or kit

        self._transcriber_backend = TranscriberBackend(transcriber)
        self._transcriber_model = transcriber_model
        self._transcriber_api_key = transcriber_api_key
        self._transcriber_base_url = transcriber_base_url

        self._fps = fps
        self._similarity_threshold = similarity_threshold
        self._dedup_method = DeduplicationMethod(dedup_method)
        self._max_frames = max_frames
        self._frame_format = frame_format

        self._frame_analysis_mode = FrameAnalysisMode(frame_analysis_mode)
        self._grid_size = grid_size
        self._batch_size = batch_size
        self._max_workers = max_workers
        self._max_process_workers = max_process_workers
        self._language = language

        self._transcribe_audio = transcribe_audio
        self._analyze_frames = analyze_frames
        self._generate_summary = generate_summary
        self._processing_mode = VideoProcessingMode(processing_mode)
        self._focus_time_seconds = focus_time_seconds
        self._window_seconds = window_seconds

        self._rag_pipeline = rag_pipeline
        self._safe_mode = safe_mode
        self._tracer = tracer
        self._metrics = metrics
        self._rate_limiter = rate_limiter
        self._user_id = user_id

        # Build transcriber once (loads model lazily)
        from ._transcriber import get_transcriber

        self._transcriber_obj = get_transcriber(
            self._transcriber_backend,
            self._transcriber_model,
            self._transcriber_api_key,
            self._transcriber_base_url,
        )

    # ── Public sync API ──────────────────────────────────────────────────────

    def run(
        self,
        source: str | Path | bytes | list[Any],
        *,
        # Per-call overrides
        fps: Any = _UNSET,
        similarity_threshold: Any = _UNSET,
        dedup_method: Any = _UNSET,
        max_frames: Any = _UNSET,
        analyze_frames: Any = _UNSET,
        frame_analysis_mode: Any = _UNSET,
        grid_size: Any = _UNSET,
        batch_size: Any = _UNSET,
        transcribe_audio: Any = _UNSET,
        language: Any = _UNSET,
        generate_summary: Any = _UNSET,
        processing_mode: Any = _UNSET,
        focus_time_seconds: Any = _UNSET,
        window_seconds: Any = _UNSET,
        store_in_rag: bool = False,
        user_id: Any = _UNSET,
    ) -> VideoProcessorResult:
        """Process *source* and return a :class:`VideoProcessorResult`.

        All keyword arguments override the constructor defaults for this call only.
        In ``safe_mode=True`` fatal stage errors are captured into
        ``result.failed_stage`` / ``result.stage_errors`` and the pipeline
        returns a partial result instead of raising.  Non-fatal stage errors
        (transcription, analysis, summary) are always captured into
        ``result.stage_errors`` so the pipeline continues with whatever data
        is available.
        """
        return drive(self._run_steps(source, locals(), _sync_calls()))

    async def arun(
        self,
        source: str | Path | bytes | list[Any],
        *,
        fps: Any = _UNSET,
        similarity_threshold: Any = _UNSET,
        dedup_method: Any = _UNSET,
        max_frames: Any = _UNSET,
        analyze_frames: Any = _UNSET,
        frame_analysis_mode: Any = _UNSET,
        grid_size: Any = _UNSET,
        batch_size: Any = _UNSET,
        transcribe_audio: Any = _UNSET,
        language: Any = _UNSET,
        generate_summary: Any = _UNSET,
        processing_mode: Any = _UNSET,
        focus_time_seconds: Any = _UNSET,
        window_seconds: Any = _UNSET,
        store_in_rag: bool = False,
        user_id: Any = _UNSET,
    ) -> VideoProcessorResult:
        """Async variant of :meth:`run`."""
        calls = _async_calls()
        try:
            return await adrive(self._run_steps(source, locals(), calls))
        finally:
            await calls.close()

    # ── Config resolution ────────────────────────────────────────────────────

    def _resolve(self, kwargs: dict[str, Any], name: str, default: Any) -> Any:
        val = kwargs.get(name, _UNSET)
        return default if val is _UNSET else val

    def _resolved_config(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {
            "fps": self._resolve(kwargs, "fps", self._fps),
            "similarity_threshold": self._resolve(
                kwargs, "similarity_threshold", self._similarity_threshold
            ),
            "dedup_method": DeduplicationMethod(
                self._resolve(kwargs, "dedup_method", self._dedup_method)
            ),
            "max_frames": self._resolve(kwargs, "max_frames", self._max_frames),
            "analyze_frames": self._resolve(kwargs, "analyze_frames", self._analyze_frames),
            "frame_analysis_mode": FrameAnalysisMode(
                self._resolve(kwargs, "frame_analysis_mode", self._frame_analysis_mode)
            ),
            "grid_size": self._resolve(kwargs, "grid_size", self._grid_size),
            "batch_size": self._resolve(kwargs, "batch_size", self._batch_size),
            "transcribe_audio": self._resolve(kwargs, "transcribe_audio", self._transcribe_audio),
            "language": self._resolve(kwargs, "language", self._language),
            "generate_summary": self._resolve(kwargs, "generate_summary", self._generate_summary),
            "processing_mode": VideoProcessingMode(
                self._resolve(kwargs, "processing_mode", self._processing_mode)
            ),
            "focus_time_seconds": self._resolve(
                kwargs, "focus_time_seconds", self._focus_time_seconds
            ),
            "window_seconds": self._resolve(kwargs, "window_seconds", self._window_seconds),
            "store_in_rag": kwargs.get("store_in_rag", False),
            "user_id": self._resolve(kwargs, "user_id", self._user_id),
        }

    # ── Source label helper ──────────────────────────────────────────────────

    @staticmethod
    def _source_label(source: str | Path | bytes | list[Any]) -> str:
        if isinstance(source, (bytes, bytearray)):
            return "<bytes>"
        if isinstance(source, list):
            return f"<{len(source)} pre-extracted frames>"
        return str(source)

    @staticmethod
    def parse_timestamp(value: float | str) -> float:
        """Parse timestamp values like ``130``, ``"02:10"``, ``"2 mins 10 sec"``."""
        if isinstance(value, (int, float)):
            if float(value) < 0:
                raise ValueError("timestamp must be >= 0.")
            return float(value)

        text = value.strip().lower()
        if not text:
            raise ValueError("timestamp string cannot be empty.")

        # HH:MM:SS or MM:SS
        if ":" in text:
            parts = text.split(":")
            if len(parts) == 2:
                minutes, seconds = parts
                return float(minutes) * 60.0 + float(seconds)
            if len(parts) == 3:
                hours, minutes, seconds = parts
                return float(hours) * 3600.0 + float(minutes) * 60.0 + float(seconds)
            raise ValueError(f"Unsupported timestamp format: {value!r}")

        # Human-readable units: "2 mins 10 sec", "1h 3m", "90s"
        total = 0.0
        for num, unit in re.findall(
            r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes|s|sec|secs|second|seconds)",
            text,
        ):
            val = float(num)
            if unit.startswith("h"):
                total += val * 3600.0
            elif unit.startswith("m"):
                total += val * 60.0
            else:
                total += val
        if total > 0:
            return total

        # Plain numeric string -> seconds
        return float(text)

    def _resolve_window(self, cfg: dict[str, Any]) -> tuple[float | None, float | None]:
        mode = cfg["processing_mode"]
        if mode == VideoProcessingMode.ACTIVE:
            return None, None

        focus = cfg["focus_time_seconds"]
        if focus is None:
            raise ValueError("focus_time_seconds is required when processing_mode='passive'.")
        focus_s = self.parse_timestamp(focus)
        if focus_s < 0:
            raise ValueError("focus_time_seconds must be >= 0.")

        window = float(cfg["window_seconds"])
        if window <= 0:
            raise ValueError("window_seconds must be > 0.")

        start = max(0.0, focus_s - window)
        end = focus_s + window
        return start, end

    @staticmethod
    def _shift_result_timestamps(
        result: VideoProcessorResult,
        *,
        offset_seconds: float,
    ) -> VideoProcessorResult:
        """Shift frame/transcript/section timestamps by an absolute offset."""
        if offset_seconds == 0:
            return result

        frames = [
            f.model_copy(update={"timestamp": f.timestamp + offset_seconds}) for f in result.frames
        ]
        transcript = [
            seg.model_copy(
                update={
                    "start": seg.start + offset_seconds,
                    "end": seg.end + offset_seconds,
                }
            )
            for seg in result.transcript
        ]
        sections = [
            sec.model_copy(
                update={
                    "timestamp_start": sec.timestamp_start + offset_seconds,
                    "timestamp_end": sec.timestamp_end + offset_seconds,
                }
            )
            for sec in result.sections
        ]
        return result.model_copy(
            update={
                "frames": frames,
                "transcript": transcript,
                "sections": sections,
            }
        )

    # ── Pipeline stages ──────────────────────────────────────────────────────

    def _run_steps(
        self,
        source: str | Path | bytes | list[Any],
        call_kwargs: dict[str, Any],
        calls: _Calls,
    ) -> Steps[VideoProcessorResult]:
        """Body of :meth:`run` and :meth:`arun`."""
        cfg = self._resolved_config(call_kwargs)
        label = self._source_label(source)
        usage = VideoProcessorUsage()
        stages = _Stages(self._safe_mode)
        try:
            clip = yield from self._frame_steps(source, cfg, calls, stages, usage)
        except _FatalStageError as stop:
            return VideoProcessorResult(
                video_path=label,
                usage=usage,
                failed_stage=stop.error.stage,
                stage_errors=stages.errors,
                error=str(stop.error),
            )
        return (yield from self._content_steps(label, clip, cfg, calls, stages, usage))

    def _frame_steps(
        self,
        source: str | Path | bytes | list[Any],
        cfg: dict[str, Any],
        calls: _Calls,
        stages: _Stages,
        usage: VideoProcessorUsage,
    ) -> Steps[_Clip]:
        """Load the source and pick its frames.  Every stage here is fatal."""
        from . import _extractor, _loader

        with stages.stage("config", fatal=True, wrap=False):
            start, end = self._resolve_window(cfg)
        with stages.stage("rate_limit", fatal=True, wrap=False):
            check_rate_limit(
                self._rate_limiter,
                cfg["user_id"] or "default",
                1,
                VideoRateLimitExceededError,
                logger,
            )
        with stages.stage("load", fatal=True, wrap=False):
            video_path, frame_paths = yield calls.call(_loader.resolve_video_source, source)
            if frame_paths is not None and cfg["processing_mode"] == VideoProcessingMode.PASSIVE:
                raise ValueError(
                    "processing_mode='passive' does not support pre-extracted frame lists. "
                    "Provide a video file/URL/bytes source."
                )

        def extract() -> list[Any]:
            if frame_paths is not None:
                return _extractor.load_frames_from_paths(
                    frame_paths, frame_format=self._frame_format
                )
            sampling = {
                "fps": cfg["fps"],
                "max_frames": cfg["max_frames"],
                "frame_format": self._frame_format,
            }
            if start is not None:
                return _extractor.extract_frames_window(
                    video_path, start_time_seconds=start, end_time_seconds=end, **sampling
                )
            return _extractor.extract_frames(
                video_path, max_process_workers=self._max_process_workers, **sampling
            )

        with stages.stage("extract", fatal=True):
            raw_frames = yield calls.call(extract)
        usage.frames_extracted = len(raw_frames)

        with stages.stage("deduplicate", fatal=True):
            frames = yield calls.deduplicate(
                raw_frames,
                similarity_threshold=cfg["similarity_threshold"],
                method=cfg["dedup_method"],
                max_hash_workers=self._max_process_workers,
            )
        usage.frames_kept = sum(1 for f in frames if f.kept)
        usage.frames_discarded = len(frames) - usage.frames_kept
        return _Clip(video_path, frames, start, end)

    def _content_steps(
        self,
        label: str,
        clip: _Clip,
        cfg: dict[str, Any],
        calls: _Calls,
        stages: _Stages,
        usage: VideoProcessorUsage,
    ) -> Steps[VideoProcessorResult]:
        """Transcribe, analyse, summarise and index.

        No stage here is fatal: in safe mode the result keeps what did work.
        """
        from . import _summarizer, _transcriber

        frames = clip.frames
        transcript: list[Any] = []
        sections: list[Any] = []
        summary: str | None = None

        # Independent and slow, so async runs overlap them.
        transcribing = analysing = None
        if cfg["transcribe_audio"] and clip.video_path is not None:
            transcribing = calls.start(
                calls.call,
                self._run_transcription,
                clip.video_path,
                cfg["language"],
                usage,
                clip.start,
                clip.end,
                clip.start or 0.0,
            )
        if cfg["analyze_frames"]:
            analysing = calls.start(
                calls.analyze,
                clip.frames,
                self._analysis_kit,
                mode=cfg["frame_analysis_mode"],
                batch_size=cfg["batch_size"],
                max_workers=self._max_workers,
                grid_size=cfg["grid_size"],
                usage=usage,
            )
        if transcribing is not None:
            with stages.stage("transcribe"):
                segments = yield transcribing()
                transcript = _transcriber.align_frames_to_transcript(clip.frames, segments)
        if analysing is not None:
            with stages.stage("analyze"):
                frames = yield analysing()

        with stages.stage("build_sections"):
            sections = _summarizer.build_sections(frames, transcript)
        if cfg["generate_summary"]:
            with stages.stage("summarize"):
                summary = yield calls.summarize(sections, transcript, self._summary_kit, usage)

        result = VideoProcessorResult(
            video_path=label,
            frames=frames,
            transcript=transcript,
            sections=sections,
            summary=summary,
            usage=usage,
            processing_mode=cfg["processing_mode"],
            window_start_seconds=clip.start,
            window_end_seconds=clip.end,
        )
        if cfg["store_in_rag"] and self._rag_pipeline is not None:
            with stages.stage("rag_store"):
                count = yield calls.store(result, self._rag_pipeline)
                result = result.model_copy(update={"rag_stored": True, "rag_chunk_count": count})
        return stages.apply(result)

    def _run_transcription(
        self,
        video_path: Path,
        language: str | None,
        usage: VideoProcessorUsage,
        start_time_seconds: float | None = None,
        end_time_seconds: float | None = None,
        time_offset_seconds: float = 0.0,
    ) -> list[Any]:
        """Run audio extraction + transcription in a thread."""
        from ._transcriber import extract_audio, get_audio_duration

        audio_path = extract_audio(
            video_path,
            start_time_seconds=start_time_seconds,
            end_time_seconds=end_time_seconds,
        )
        with contextlib.suppress(Exception):
            usage.audio_duration_seconds = get_audio_duration(audio_path)
        segments = self._transcriber_obj.transcribe(audio_path, language)
        if time_offset_seconds:
            segments = [
                seg.model_copy(
                    update={
                        "start": seg.start + time_offset_seconds,
                        "end": seg.end + time_offset_seconds,
                    }
                )
                for seg in segments
            ]
        return segments

    # ── Question answering ───────────────────────────────────────────────────

    @staticmethod
    def _build_qa_context(
        result: VideoProcessorResult,
        *,
        max_context_chars: int,
    ) -> str:
        lines: list[str] = []
        if result.sections:
            for sec in result.sections:
                lines.append(f"[{sec.timestamp_start:.1f}s - {sec.timestamp_end:.1f}s]")
                if sec.visual_content:
                    lines.append(f"VISUAL: {sec.visual_content}")
                if sec.audio_content:
                    lines.append(f"AUDIO: {sec.audio_content}")
                lines.append("")
        elif result.transcript:
            for seg in result.transcript:
                lines.append(f"[{seg.start:.1f}s - {seg.end:.1f}s] {seg.text}")
        else:
            for frame in result.frames:
                if frame.kept and frame.analysis:
                    lines.append(f"[{frame.timestamp:.1f}s] {frame.analysis}")

        context = "\n".join(lines).strip()
        if len(context) > max_context_chars:
            context = context[:max_context_chars] + "\n\n[context truncated]"
        return context

    @staticmethod
    def _qa_prompt(context: str) -> Any:
        from ractogateway.prompts.engine import RactoPrompt

        return RactoPrompt(
            role="video question-answering specialist",
            aim=(
                "Answer the user question using only the provided video timeline context. "
                "Always anchor claims to timestamp evidence."
            ),
            constraints=[
                "Do not fabricate details not present in context.",
                "Cite timestamp evidence when available.",
                "If context is insufficient, explicitly say so.",
            ],
            tone="Professional and precise.",
            output_format="Markdown with sections: Answer, Evidence, Confidence",
            context=context,
        )

    def _answer_steps(
        self,
        run: Callable[..., Any],
        chat: str,
        source: str | Path | bytes | list[Any],
        *,
        question: str,
        processing_mode: VideoProcessingMode | str,
        focus_time: float | str | None,
        window_seconds: float,
        max_context_chars: int,
        run_kwargs: dict[str, Any],
    ) -> Steps[VideoProcessorResult]:
        """Body of :meth:`answer_question`; *chat* names the kit method to call."""
        from ractogateway._models.chat import ChatConfig

        if not question.strip():
            raise ValueError("question cannot be empty.")
        run_kwargs = {
            "analyze_frames": True,
            "transcribe_audio": True,
            "generate_summary": False,
            **run_kwargs,
            "processing_mode": VideoProcessingMode(processing_mode),
            "window_seconds": window_seconds,
        }
        if focus_time is not None:
            run_kwargs["focus_time_seconds"] = self.parse_timestamp(focus_time)

        result: VideoProcessorResult = yield run(source, **run_kwargs)
        result = result.model_copy(update={"question": question})
        if result.failed_stage is not None:
            return result
        context = self._build_qa_context(result, max_context_chars=max_context_chars)
        if not context:
            return result.model_copy(
                update={"answer": "No analyzable context was extracted from this video run."}
            )

        stages = _Stages(self._safe_mode, result.stage_errors)
        with stages.stage("answer"):
            prompt = self._qa_prompt(context)
            ask = getattr(self._summary_kit, chat)
            try:
                response = yield ask(
                    ChatConfig(
                        user_message=question, prompt=prompt, temperature=0.0, max_tokens=900
                    )
                )
            except TypeError:  # a custom kit without ChatConfig support
                response = yield ask(prompt=prompt)
            tokens = response.usage or {}
            usage = result.usage.model_copy()
            usage.summary_input_tokens += int(tokens.get("prompt_tokens", 0))
            usage.summary_output_tokens += int(tokens.get("completion_tokens", 0))
            result = result.model_copy(
                update={"answer": (response.content or "").strip(), "usage": usage}
            )
        return stages.apply(result)

    def answer_question(
        self,
        source: str | Path | bytes | list[Any],
        *,
        question: str,
        processing_mode: VideoProcessingMode | str = VideoProcessingMode.ACTIVE,
        focus_time: float | str | None = None,
        window_seconds: float = 5.0,
        max_context_chars: int = 40_000,
        **run_kwargs: Any,
    ) -> VideoProcessorResult:
        """Process video then answer a user question from extracted timeline context."""
        return drive(
            self._answer_steps(
                self.run,
                "chat",
                source,
                question=question,
                processing_mode=processing_mode,
                focus_time=focus_time,
                window_seconds=window_seconds,
                max_context_chars=max_context_chars,
                run_kwargs=run_kwargs,
            )
        )

    async def aanswer_question(
        self,
        source: str | Path | bytes | list[Any],
        *,
        question: str,
        processing_mode: VideoProcessingMode | str = VideoProcessingMode.ACTIVE,
        focus_time: float | str | None = None,
        window_seconds: float = 5.0,
        max_context_chars: int = 40_000,
        **run_kwargs: Any,
    ) -> VideoProcessorResult:
        """Async variant of :meth:`answer_question`."""
        return await adrive(
            self._answer_steps(
                self.arun,
                "achat",
                source,
                question=question,
                processing_mode=processing_mode,
                focus_time=focus_time,
                window_seconds=window_seconds,
                max_context_chars=max_context_chars,
                run_kwargs=run_kwargs,
            )
        )


# ---------------------------------------------------------------------------
# Async-only variant (for FastAPI / async servers)
# ---------------------------------------------------------------------------


class AsyncVideoProcessorPipeline:
    """Async-only variant of :class:`VideoProcessorPipeline`.

    Exposes a single ``async run()`` method — suitable for FastAPI endpoints
    where you do not want a sync ``run()`` in the public API.

    All constructor parameters are identical to :class:`VideoProcessorPipeline`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._inner = VideoProcessorPipeline(*args, **kwargs)

    async def run(
        self,
        source: str | Path | bytes | list[Any],
        **kwargs: Any,
    ) -> VideoProcessorResult:
        """Async-only process entrypoint."""
        return await self._inner.arun(source, **kwargs)

    async def answer_question(
        self,
        source: str | Path | bytes | list[Any],
        *,
        question: str,
        processing_mode: VideoProcessingMode | str = VideoProcessingMode.ACTIVE,
        focus_time: float | str | None = None,
        window_seconds: float = 5.0,
        max_context_chars: int = 40_000,
        **run_kwargs: Any,
    ) -> VideoProcessorResult:
        """Async-only variant of :meth:`VideoProcessorPipeline.aanswer_question`."""
        return await self._inner.aanswer_question(
            source,
            question=question,
            processing_mode=processing_mode,
            focus_time=focus_time,
            window_seconds=window_seconds,
            max_context_chars=max_context_chars,
            **run_kwargs,
        )

    @staticmethod
    def parse_timestamp(value: float | str) -> float:
        """Delegate to :meth:`VideoProcessorPipeline.parse_timestamp`."""
        return VideoProcessorPipeline.parse_timestamp(value)
