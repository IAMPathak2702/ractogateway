"""Run a retriever over a golden dataset and score it at several k."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import (
    GoldenDataset,
    GoldenSample,
    _context_id,
    _context_text,
)
from ractogateway.evaluation._report import EvaluationReport, SampleEvaluation
from ractogateway.evaluation.retrieval._metrics import RETRIEVAL_METRICS, RPrecision

IdField = str | Callable[[Any], Any]


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (``q`` in [0, 100])."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _latency_stats(values: Sequence[float]) -> dict[str, float | None]:
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "mean": sum(values) / len(values) if values else None,
        "max": max(values) if values else None,
        "n": float(len(values)),
    }


# ── retriever adapter ─────────────────────────────────────────────────────
def normalise_hit(item: Any, id_field: IdField = "chunk_id") -> tuple[str, str | None]:
    """``(text, id)`` from a str / dict / ``RetrievalResult`` / ``Chunk`` / ``SearchHit``."""
    ident: Any
    if isinstance(item, str):
        return item, None
    if callable(id_field):
        ident = id_field(item)
        text, _ = normalise_hit(item, "chunk_id")
        return text, None if ident is None else str(ident)
    chunk = getattr(item, "chunk", None)
    if chunk is not None and hasattr(chunk, "content"):  # RetrievalResult
        item = chunk
    if hasattr(item, "content") and (hasattr(item, "chunk_id") or hasattr(item, "doc_id")):
        if id_field == "source":
            meta = getattr(item, "metadata", None)
            ident = getattr(meta, "source", None)
        else:
            ident = getattr(item, id_field, None) or getattr(item, "chunk_id", None)
        return str(item.content), None if ident is None else str(ident)
    if hasattr(item, "document") and hasattr(item, "id"):  # ractosearch SearchHit
        doc = item.document
        text = _context_text(doc) if isinstance(doc, Mapping) else str(doc)
        return text, str(item.id)
    if isinstance(item, Mapping):
        ident = item.get(id_field) if isinstance(id_field, str) else None
        ident = ident if ident is not None else _context_id(item)
        return _context_text(item), None if ident is None else str(ident)
    if isinstance(item, (tuple, list)) and item and isinstance(item[0], str):
        return item[0], None
    raw = getattr(item, "text", None) or getattr(item, "content", None)
    ident = getattr(item, "id", None)
    return str(raw if raw is not None else item), None if ident is None else str(ident)


def _items(out: Any) -> list[Any]:
    if out is None:
        return []
    hits = getattr(out, "hits", None)
    if isinstance(hits, list):
        return hits
    sources = getattr(out, "sources", None)  # RAGResponse
    if isinstance(sources, list):
        return sources
    if isinstance(out, (str, bytes)):
        return [out]
    return list(out)


class _Adapter:
    def __init__(self, retriever: Any, search_kwargs: Mapping[str, Any] | None) -> None:
        self.obj = retriever
        self.kwargs = dict(search_kwargs or {})

    def call(self, query: str, k: int) -> Any:
        obj = self.obj
        if hasattr(obj, "retrieve") and callable(obj.retrieve):
            return obj.retrieve(query, top_k=k, **self.kwargs)
        if hasattr(obj, "search") and callable(obj.search):
            return obj.search(query, limit=k, **self.kwargs)
        if callable(obj):
            out = obj(query, k, **self.kwargs)
            if inspect.isawaitable(out):
                if inspect.iscoroutine(out):
                    out.close()
                raise TypeError("Async retriever used from run(); use arun()")
            return out
        raise TypeError(f"Unsupported retriever {type(obj).__name__}")

    async def acall(self, query: str, k: int) -> Any:
        obj = self.obj
        if hasattr(obj, "aretrieve") and callable(obj.aretrieve):
            return await obj.aretrieve(query, top_k=k, **self.kwargs)
        if hasattr(obj, "asearch") and callable(obj.asearch):
            return await obj.asearch(query, limit=k, **self.kwargs)
        if callable(obj) and not hasattr(obj, "retrieve") and not hasattr(obj, "search"):
            out = obj(query, k, **self.kwargs)
            return await out if inspect.isawaitable(out) else out
        return await asyncio.to_thread(self.call, query, k)


# ── evaluator ─────────────────────────────────────────────────────────────
class RetrieverEvaluator:
    """Run *retriever* for every query of a golden set and score it at each k.

    Parameters
    ----------
    retriever:
        ``fn(query, k) -> list[str | dict | RetrievalResult | ...]`` (sync or async),
        an object with ``.retrieve(query, top_k=k)`` (``RactoRAG``) /
        ``.aretrieve``, or with ``.search(query, limit=k)`` / ``.asearch``
        (``ractosearch.SearchIndex``).
    ks:
        Cut-offs; retrieval runs once per query at ``max(ks)`` and every metric is
        computed on prefixes.
    metrics:
        Names from :data:`RETRIEVAL_METRICS`; ``r_precision`` is added once.
    extra_metrics:
        Any other :class:`BaseMetric` (e.g. ``LLMContextRelevance``) run on the
        filled samples.
    id_field:
        Which id of a ``RetrievalResult`` / ``Chunk`` to compare with gold ids
        (``"chunk_id"``, ``"doc_id"``, ``"source"``) or a callable ``item -> id``.
    """

    def __init__(
        self,
        retriever: Any,
        *,
        ks: Sequence[int] = (1, 3, 5, 10),
        metrics: Sequence[str] = ("hit_rate", "recall", "precision", "mrr", "map", "ndcg"),
        r_precision: bool = True,
        extra_metrics: Sequence[BaseMetric] = (),
        match_mode: str = "auto",
        match_threshold: float = 0.5,
        gain: str = "linear",
        id_field: IdField = "chunk_id",
        search_kwargs: Mapping[str, Any] | None = None,
        max_workers: int = 4,
        max_concurrency: int = 8,
        name: str | None = None,
    ) -> None:
        if not ks or any(k < 1 for k in ks):
            raise ValueError("ks must be a non-empty list of positive integers")
        unknown = [m for m in metrics if m not in RETRIEVAL_METRICS]
        if unknown:
            raise ValueError(
                f"Unknown retrieval metric(s) {unknown}; known: {list(RETRIEVAL_METRICS)}"
            )
        self.adapter = _Adapter(retriever, search_kwargs)
        self.ks = sorted(set(ks))
        self.id_field = id_field
        self.max_workers = max_workers
        self.max_concurrency = max_concurrency
        self.name = name or getattr(retriever, "__name__", None) or type(retriever).__name__
        opts: dict[str, Any] = {"match_mode": match_mode, "match_threshold": match_threshold}
        self.metrics: list[BaseMetric] = []
        for k in self.ks:
            for m in metrics:
                extra: dict[str, Any] = {"gain": gain} if m == "ndcg" else {}
                self.metrics.append(RETRIEVAL_METRICS[m](k, **opts, **extra))
        if r_precision:
            self.metrics.append(RPrecision(**opts))
        self.metrics.extend(extra_metrics)

    # ── per sample ───────────────────────────────────────────────────────
    def _fill(self, sample: GoldenSample, out: Any) -> GoldenSample:
        hits = [normalise_hit(x, self.id_field) for x in _items(out)]
        ids = [i for _, i in hits]
        # ids are usable only when every hit carries one (an empty result is a valid [] list)
        id_list = [str(i) for i in ids] if all(i is not None for i in ids) else None
        return sample.model_copy(
            update={"retrieved_contexts": [t for t, _ in hits], "retrieved_context_ids": id_list}
        )

    @staticmethod
    def _errors(metrics: Sequence[BaseMetric], exc: Exception) -> dict[str, MetricResult]:
        msg = f"RetrievalError: {type(exc).__name__}: {exc}"
        return {m.name: MetricResult(name=m.name, score=None, error=msg) for m in metrics}

    def _score_all(self, sample: GoldenSample) -> dict[str, MetricResult]:
        out: dict[str, MetricResult] = {}
        for m in self.metrics:
            try:
                out[m.name] = m.score(sample)
            except Exception as exc:  # noqa: BLE001 - metric isolation: one failing metric is recorded, not fatal
                out[m.name] = MetricResult(
                    name=m.name, score=None, error=f"{type(exc).__name__}: {exc}"
                )
        return out

    async def _ascore_all(self, sample: GoldenSample) -> dict[str, MetricResult]:
        async def one(m: BaseMetric) -> MetricResult:
            try:
                return await m.ascore(sample)
            except Exception as exc:  # noqa: BLE001 - metric isolation: one failing metric is recorded, not fatal
                return MetricResult(name=m.name, score=None, error=f"{type(exc).__name__}: {exc}")

        values = await asyncio.gather(*(one(m) for m in self.metrics))
        return {m.name: v for m, v in zip(self.metrics, values, strict=True)}

    def _run_sample(self, sample: GoldenSample) -> tuple[SampleEvaluation, GoldenSample | None]:
        if not sample.user_input:
            err = self._errors(self.metrics, ValueError("sample has no user_input"))
            return SampleEvaluation(sample_id=sample.id or "", results=err), None
        t0 = time.perf_counter()
        try:
            out = self.adapter.call(sample.user_input, max(self.ks))
        except Exception as exc:  # noqa: BLE001 - user retriever: failure recorded for this sample
            return SampleEvaluation(
                sample_id=sample.id or "", results=self._errors(self.metrics, exc)
            ), None
        latency = (time.perf_counter() - t0) * 1000
        filled = self._fill(sample, out)
        return (
            SampleEvaluation(
                sample_id=sample.id or "", results=self._score_all(filled), latency_ms=latency
            ),
            filled,
        )

    async def _arun_sample(
        self, sample: GoldenSample, sem: asyncio.Semaphore
    ) -> tuple[SampleEvaluation, GoldenSample | None]:
        if not sample.user_input:
            err = self._errors(self.metrics, ValueError("sample has no user_input"))
            return SampleEvaluation(sample_id=sample.id or "", results=err), None
        async with sem:
            t0 = time.perf_counter()
            try:
                out = await self.adapter.acall(sample.user_input, max(self.ks))
            except Exception as exc:  # noqa: BLE001 - user retriever: failure recorded for this sample
                return SampleEvaluation(
                    sample_id=sample.id or "", results=self._errors(self.metrics, exc)
                ), None
            latency = (time.perf_counter() - t0) * 1000
        filled = self._fill(sample, out)
        return (
            SampleEvaluation(
                sample_id=sample.id or "",
                results=await self._ascore_all(filled),
                latency_ms=latency,
            ),
            filled,
        )

    def _report(
        self,
        ds: GoldenDataset,
        rows: list[tuple[SampleEvaluation, GoldenSample | None]],
        keep_samples: bool,
    ) -> EvaluationReport:
        lat = [r.latency_ms for r, _ in rows if r.latency_ms is not None]
        meta: dict[str, Any] = {
            "retriever": self.name,
            "ks": self.ks,
            "metrics": [m.name for m in self.metrics],
            "dataset_size": len(ds),
            "latency_ms": _latency_stats(lat),
            "retrieval_errors": sum(1 for _, s in rows if s is None),
        }
        if keep_samples:
            meta["retrieved"] = {
                (s.id or ""): {
                    "ids": s.retrieved_context_ids,
                    "contexts": s.retrieved_contexts,
                }
                for _, s in rows
                if s is not None
            }
        return EvaluationReport(
            name=f"retrieval:{self.name}", samples=[r for r, _ in rows], metadata=meta
        )

    # ── public ───────────────────────────────────────────────────────────
    def run(
        self,
        dataset: Any,
        *,
        field_map: dict[str, str] | None = None,
        keep_retrieved: bool = False,
    ) -> EvaluationReport:
        """Retrieve for every query (thread pool) and score; returns an EvaluationReport.

        ``report.metadata["latency_ms"]`` holds p50 / p95 / mean / max retrieval latency.
        """
        ds = GoldenDataset.load(dataset, field_map=field_map)
        with ThreadPoolExecutor(max_workers=max(1, self.max_workers)) as pool:
            rows = list(pool.map(self._run_sample, ds.samples))
        return self._report(ds, rows, keep_retrieved)

    async def arun(
        self,
        dataset: Any,
        *,
        field_map: dict[str, str] | None = None,
        keep_retrieved: bool = False,
    ) -> EvaluationReport:
        """Async :meth:`run`; at most ``max_concurrency`` retrievals in flight."""
        ds = GoldenDataset.load(dataset, field_map=field_map)
        sem = asyncio.Semaphore(max(1, self.max_concurrency))
        rows = await asyncio.gather(*(self._arun_sample(s, sem) for s in ds.samples))
        return self._report(ds, list(rows), keep_retrieved)


# ── comparison ────────────────────────────────────────────────────────────
class RetrieverComparison(BaseModel):
    """Reports of several retrievers + paired comparisons against a baseline."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    baseline: str
    reports: dict[str, EvaluationReport]
    #: name -> metric -> {delta, ci_low, ci_high, p_value, mcnemar_p?, n} (name - baseline)
    comparisons: dict[str, dict[str, dict[str, float]]] = Field(default_factory=dict)

    def means(self) -> dict[str, dict[str, float | None]]:
        """retriever -> metric -> mean score."""
        return {
            name: {m: s.mean for m, s in rep.summary().items()}
            for name, rep in self.reports.items()
        }

    def best(self, metric: str) -> str | None:
        """Retriever with the highest mean on *metric*."""
        scored = [(v[metric], n) for n, v in self.means().items() if v.get(metric) is not None]
        return max(scored, key=lambda t: t[0] or 0.0)[1] if scored else None

    def to_markdown(self) -> str:
        means = self.means()
        names = list(self.reports)
        metrics: list[str] = []
        for rep in self.reports.values():
            metrics += [m for m in rep.metric_names() if m not in metrics]
        lines = [
            "| metric | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names),
        ]
        for m in metrics:
            cells = []
            for n in names:
                v = means[n].get(m)
                cell = "-" if v is None else f"{v:.3f}"
                cmp = self.comparisons.get(n, {}).get(m)
                if cmp is not None and n != self.baseline:
                    cell += f" ({cmp['delta']:+.3f}, p={cmp['p_value']:.3f})"
                cells.append(cell)
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"


def _compare(reports: dict[str, EvaluationReport], baseline: str | None) -> RetrieverComparison:
    if not reports:
        raise ValueError("compare_retrievers needs at least one retriever")
    base = baseline or next(iter(reports))
    if base not in reports:
        raise ValueError(f"baseline {base!r} is not one of {list(reports)}")
    comparisons = {
        name: reports[base].compare(rep) for name, rep in reports.items() if name != base
    }
    return RetrieverComparison(baseline=base, reports=reports, comparisons=comparisons)


def compare_retrievers(
    retrievers: Mapping[str, Any],
    dataset: Any,
    *,
    baseline: str | None = None,
    field_map: dict[str, str] | None = None,
    **evaluator_kwargs: Any,
) -> RetrieverComparison:
    """Evaluate every retriever on the same dataset and compare each to *baseline*
    (default: the first) with :meth:`EvaluationReport.compare` (paired bootstrap +
    McNemar)."""
    ds = GoldenDataset.load(dataset, field_map=field_map)
    reports = {
        name: RetrieverEvaluator(r, name=name, **evaluator_kwargs).run(ds)
        for name, r in retrievers.items()
    }
    return _compare(reports, baseline)


async def acompare_retrievers(
    retrievers: Mapping[str, Any],
    dataset: Any,
    *,
    baseline: str | None = None,
    field_map: dict[str, str] | None = None,
    **evaluator_kwargs: Any,
) -> RetrieverComparison:
    """Async :func:`compare_retrievers` (retrievers run one after another)."""
    ds = GoldenDataset.load(dataset, field_map=field_map)
    reports = {}
    for name, r in retrievers.items():
        reports[name] = await RetrieverEvaluator(r, name=name, **evaluator_kwargs).arun(ds)
    return _compare(reports, baseline)


__all__ = [
    "RetrieverComparison",
    "RetrieverEvaluator",
    "acompare_retrievers",
    "compare_retrievers",
    "normalise_hit",
    "percentile",
]
