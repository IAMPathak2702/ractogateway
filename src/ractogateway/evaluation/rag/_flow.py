"""A tiny step engine so every LLM metric is written once and runs sync *and* async.

A metric implements :meth:`FlowMetric._flow` as a generator.  It yields a
request (:class:`Ask` for a judge JSON verdict, :class:`Embed` for embeddings) or
a ``list`` of requests, and receives the result (or list of results) back.  The
sync driver runs requests one by one; the async driver runs a list concurrently
with :func:`asyncio.gather`.  The generator finally returns a
:class:`MetricResult`.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from abc import abstractmethod
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import DatasetError, JudgeError
from ractogateway.evaluation._judge import LLMJudge, as_embed_fn


@dataclass
class Ask:
    """Ask the judge for a JSON verdict; ``validate`` coerces / rejects the payload.

    With ``optional=True`` a judge failure (after retries) yields ``None`` instead
    of raising.
    """

    prompt: str
    validate: Callable[[Any], Any] | None = None
    optional: bool = False


@dataclass
class Embed:
    """Embed ``texts`` with the metric's embedder; returns ``list[list[float]]``.

    With ``optional=True`` an embedding failure yields ``None`` instead of raising.
    """

    texts: list[str]
    optional: bool = False


Request = Ask | Embed
Step = Request | Sequence[Request]
Flow = Generator[Step, Any, MetricResult]


def set_instance_name(metric: BaseMetric, name: str) -> None:
    """Give one metric instance its own report name (e.g. ``ndcg@10``)."""
    vars(metric)["name"] = name


def as_judge(llm: Any, *, max_retries: int = 2) -> LLMJudge:
    """Wrap a kit / callable in :class:`LLMJudge` (or pass an existing judge through)."""
    if isinstance(llm, LLMJudge):
        return llm
    return LLMJudge(llm, max_retries=max_retries)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity (0.0 for a zero vector)."""
    if len(a) != len(b):
        raise ValueError(f"Embedding dimensions differ: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def need(sample: GoldenSample, field: str) -> Any:
    """Return *field* or raise :class:`DatasetError` if it is absent (``None``).

    Unlike :meth:`GoldenSample.require`, an *empty* value (``""`` / ``[]``) is
    returned so the metric can apply its documented empty-input semantics.
    """
    value = getattr(sample, field, None)
    if value is None:
        raise DatasetError(f"Sample {sample.id!r} is missing required field {field!r}")
    return value


def truncate(text: str, budget: int | None) -> str:
    """Cut *text* to *budget* characters (``None`` / ``<= 0`` = unlimited)."""
    if budget is None or budget <= 0 or len(text) <= budget:
        return text
    return text[:budget].rstrip() + " …[truncated]"


class Embedder:
    """Sync + async embedding facade over a ``BaseEmbedder`` or callable."""

    def __init__(self, embedder: Any) -> None:
        self.raw = embedder
        self._fn = as_embed_fn(embedder)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = self._fn(texts)
        if inspect.isawaitable(out):
            raise JudgeError("Async embedder used from a sync metric; use ascore()")
        return [list(map(float, v)) for v in out]

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        if hasattr(self.raw, "aembed"):
            out: Any = await self.raw.aembed(texts)
        else:
            out = self._fn(texts)
            if inspect.isawaitable(out):
                out = await out
        return [list(map(float, v)) for v in out]


class FlowMetric(BaseMetric):
    """Base for metrics written as a request generator (see module docstring).

    Parameters
    ----------
    llm:
        Judge: any developer kit, a ``prompt -> str`` callable, or an :class:`LLMJudge`.
        Required when ``uses_llm`` is True.
    embedder:
        ``BaseEmbedder`` or ``list[str] -> list[list[float]]`` callable (optional).
    max_context_chars:
        Per-context character budget applied before contexts are sent to the judge.
    """

    uses_llm = True

    def __init__(
        self,
        llm: Any = None,
        *,
        embedder: Any = None,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
    ) -> None:
        super().__init__(threshold=threshold)
        self.judge: LLMJudge | None = (
            as_judge(llm, max_retries=max_retries) if (llm is not None or self.uses_llm) else None
        )
        self.embedder: Embedder | None = Embedder(embedder) if embedder is not None else None
        self.max_context_chars = max_context_chars

    # ── to implement ─────────────────────────────────────────────────────
    @abstractmethod
    def _flow(self, sample: GoldenSample) -> Flow:
        """Yield requests, return the :class:`MetricResult`."""

    # ── helpers ──────────────────────────────────────────────────────────
    def contexts(self, items: Sequence[str] | None) -> list[str]:
        """Truncate each context to ``max_context_chars``."""
        return [truncate(c, self.max_context_chars) for c in (items or [])]

    def _require_judge(self) -> LLMJudge:
        if self.judge is None:
            raise JudgeError(f"{type(self).__name__} needs an LLM judge (llm=...)")
        return self.judge

    def _require_embedder(self) -> Embedder:
        if self.embedder is None:
            raise JudgeError(f"{type(self).__name__} needs an embedder (embedder=...)")
        return self.embedder

    # ── drivers ──────────────────────────────────────────────────────────
    def _run_one(self, req: Request) -> Any:
        if isinstance(req, Embed):
            embedder = self._require_embedder()
            try:
                return embedder.embed(req.texts)
            except Exception:  # boundary: cleaned up / converted, then re-raised
                if req.optional:
                    return None
                raise
        judge = self._require_judge()
        try:
            return judge.ask_json(req.prompt, req.validate)
        except JudgeError:
            if req.optional:
                return None
            raise

    async def _arun_one(self, req: Request) -> Any:
        if isinstance(req, Embed):
            embedder = self._require_embedder()
            try:
                return await embedder.aembed(req.texts)
            except Exception:  # boundary: cleaned up / converted, then re-raised
                if req.optional:
                    return None
                raise
        judge = self._require_judge()
        try:
            return await judge.aask_json(req.prompt, req.validate)
        except JudgeError:
            if req.optional:
                return None
            raise

    def _score(self, sample: GoldenSample) -> MetricResult:
        return drive(self._flow(sample), self._run_one)

    async def _ascore(self, sample: GoldenSample) -> MetricResult:
        return await adrive(self._flow(sample), self._arun_one)


def drive(flow: Flow, run: Callable[[Request], Any]) -> MetricResult:
    """Run *flow* synchronously."""
    try:
        step = next(flow)
        while True:
            reply = run(step) if isinstance(step, (Ask, Embed)) else [run(r) for r in step]
            step = flow.send(reply)
    except StopIteration as stop:
        result: MetricResult = stop.value
        return result


async def adrive(flow: Flow, run: Callable[[Request], Any]) -> MetricResult:
    """Run *flow* asynchronously; list steps run concurrently."""
    try:
        step = next(flow)
        while True:
            if isinstance(step, (Ask, Embed)):
                reply: Any = await run(step)
            else:
                reply = list(await asyncio.gather(*(run(r) for r in step)))
            step = flow.send(reply)
    except StopIteration as stop:
        result: MetricResult = stop.value
        return result
