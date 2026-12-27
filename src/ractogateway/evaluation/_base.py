"""Metric base class and result models shared by every evaluation family."""

from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from ractogateway._steps import Steps, adrive, drive
from ractogateway.evaluation._dataset import GoldenSample


class MetricResult(BaseModel):
    """The score of one metric on one sample.

    ``score`` is normalised to ``[0, 1]`` (higher = better unless the metric's
    ``higher_is_better`` is False).  ``None`` means *undefined* for this sample
    (e.g. faithfulness of an answer with zero claims) and is excluded from
    aggregates instead of being counted as 0.
    """

    name: str
    score: float | None
    passed: bool | None = None
    threshold: float | None = None
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    cost_tokens: int = 0


class BaseMetric(ABC):
    """Subclass and implement :meth:`_score` (and optionally :meth:`_ascore`).

    Class attributes
    ----------------
    name:
        Stable snake_case id used in reports.
    required_fields:
        :class:`GoldenSample` fields that must be present.
    higher_is_better:
        Direction used for ``passed`` and regression checks.
    uses_llm:
        Whether a judge LLM is needed (reports surface judge cost).
    """

    name: str = "metric"  # instances may override (e.g. "ndcg@10")
    required_fields: ClassVar[tuple[str, ...]] = ()
    higher_is_better: bool = True
    uses_llm: ClassVar[bool] = False

    def __init__(self, *, threshold: float | None = 0.5) -> None:
        self.threshold = threshold

    # ── public API ───────────────────────────────────────────────────────
    def score(self, sample: GoldenSample) -> MetricResult:
        sample.require(*self.required_fields)
        return self._finish(self._score(sample))

    async def ascore(self, sample: GoldenSample) -> MetricResult:
        sample.require(*self.required_fields)
        return self._finish(await self._ascore(sample))

    # ── to implement ─────────────────────────────────────────────────────
    @abstractmethod
    def _score(self, sample: GoldenSample) -> MetricResult:
        """Compute the metric synchronously."""

    async def _ascore(self, sample: GoldenSample) -> MetricResult:
        """Async variant; defaults to running :meth:`_score` in a worker thread."""
        return await asyncio.to_thread(self._score, sample)

    # ── helpers ──────────────────────────────────────────────────────────
    def result(
        self,
        score: float | None,
        *,
        reason: str | None = None,
        **details: Any,
    ) -> MetricResult:
        """Convenience constructor used by subclasses."""
        if score is not None and (math.isnan(score) or math.isinf(score)):
            score = None
        if score is not None:
            score = min(1.0, max(0.0, float(score)))
        return MetricResult(name=self.name, score=score, reason=reason, details=details)

    def _finish(self, res: MetricResult) -> MetricResult:
        res.threshold = self.threshold
        if res.score is not None and self.threshold is not None and res.error is None:
            res.passed = (
                res.score >= self.threshold
                if self.higher_is_better
                else res.score <= self.threshold
            )
        return res

    def __repr__(self) -> str:
        return f"{type(self).__name__}(threshold={self.threshold})"


def _score_steps(
    metric: BaseMetric,
    score: Callable[[GoldenSample], Any],
    sample: GoldenSample,
    raise_exceptions: bool,
) -> Steps[MetricResult]:
    try:
        result: MetricResult = yield score(sample)
        return result
    except Exception as exc:  # metric isolation: recorded on its result, or re-raised on request
        if raise_exceptions:
            raise
        return MetricResult(name=metric.name, score=None, error=f"{type(exc).__name__}: {exc}")


def safe_score(
    metric: BaseMetric, sample: GoldenSample, raise_exceptions: bool = False
) -> MetricResult:
    """``metric.score``, with a failure recorded on the result instead of raised."""
    return drive(_score_steps(metric, metric.score, sample, raise_exceptions))


async def asafe_score(
    metric: BaseMetric, sample: GoldenSample, raise_exceptions: bool = False
) -> MetricResult:
    """Async variant of :func:`safe_score`."""
    return await adrive(_score_steps(metric, metric.ascore, sample, raise_exceptions))


async def asafe_scores(
    metrics: Sequence[BaseMetric], sample: GoldenSample, raise_exceptions: bool = False
) -> dict[str, MetricResult]:
    """Score *sample* with every metric concurrently."""
    values = await asyncio.gather(*(asafe_score(m, sample, raise_exceptions) for m in metrics))
    return {m.name: v for m, v in zip(metrics, values, strict=True)}
