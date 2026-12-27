"""``evaluate`` / ``aevaluate`` — run metrics over a golden dataset."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenDataset, GoldenSample
from ractogateway.evaluation._report import EvaluationReport, SampleEvaluation


def _safe(metric: BaseMetric, sample: GoldenSample, raise_exceptions: bool) -> MetricResult:
    try:
        return metric.score(sample)
    except Exception as exc:  # boundary: cleaned up / converted, then re-raised
        if raise_exceptions:
            raise
        return MetricResult(name=metric.name, score=None, error=f"{type(exc).__name__}: {exc}")


async def _asafe(metric: BaseMetric, sample: GoldenSample, raise_exceptions: bool) -> MetricResult:
    try:
        return await metric.ascore(sample)
    except Exception as exc:  # boundary: cleaned up / converted, then re-raised
        if raise_exceptions:
            raise
        return MetricResult(name=metric.name, score=None, error=f"{type(exc).__name__}: {exc}")


def evaluate(
    dataset: Any,
    metrics: Sequence[BaseMetric],
    *,
    max_workers: int = 4,
    raise_exceptions: bool = False,
    name: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    field_map: dict[str, str] | None = None,
) -> EvaluationReport:
    """Score every sample of *dataset* (anything :meth:`GoldenDataset.load` accepts).

    Samples run in a thread pool; a metric that raises records ``error`` on its
    result instead of aborting the run (unless ``raise_exceptions=True``).
    """
    ds = GoldenDataset.load(dataset, field_map=field_map)
    done = 0

    def run(sample: GoldenSample) -> SampleEvaluation:
        nonlocal done
        t0 = time.perf_counter()
        results = {m.name: _safe(m, sample, raise_exceptions) for m in metrics}
        done += 1
        if on_progress is not None:
            on_progress(done, len(ds))
        return SampleEvaluation(
            sample_id=sample.id or "",
            results=results,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        evaluated = list(pool.map(run, ds.samples))
    return EvaluationReport(
        name=name or ds.name,
        samples=evaluated,
        metadata={"metrics": [m.name for m in metrics], "dataset_size": len(ds)},
    )


async def aevaluate(
    dataset: Any,
    metrics: Sequence[BaseMetric],
    *,
    max_concurrency: int = 8,
    raise_exceptions: bool = False,
    name: str | None = None,
    field_map: dict[str, str] | None = None,
) -> EvaluationReport:
    """Async :func:`evaluate`; at most *max_concurrency* samples are in flight."""
    ds = GoldenDataset.load(dataset, field_map=field_map)
    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def run(sample: GoldenSample) -> SampleEvaluation:
        async with sem:
            t0 = time.perf_counter()
            values = await asyncio.gather(*(_asafe(m, sample, raise_exceptions) for m in metrics))
            return SampleEvaluation(
                sample_id=sample.id or "",
                results={m.name: v for m, v in zip(metrics, values, strict=True)},
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

    evaluated = await asyncio.gather(*(run(s) for s in ds.samples))
    return EvaluationReport(
        name=name or ds.name,
        samples=list(evaluated),
        metadata={"metrics": [m.name for m in metrics], "dataset_size": len(ds)},
    )
