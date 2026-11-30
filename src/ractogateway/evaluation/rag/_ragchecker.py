"""RAGChecker (arXiv 2408.08067): every claim-level metric from ONE entailment matrix.

For each sample the judge extracts claims ``C(m)`` from the response and
``C(gt)`` from the reference, then fills ``E[claim, text]`` for
``texts = {gt, m, chunk_1..k}``:

* ``C(m)``  vs ``gt`` and every chunk,
* ``C(gt)`` vs ``m``  and every chunk

(``k + 2`` NLI calls + 2 extraction calls).  All sub-metrics are set algebra on
that matrix, cached per sample so plugging the sub-metrics into
:func:`~ractogateway.evaluation.evaluate` costs one matrix per sample.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._report import EvaluationReport
from ractogateway.evaluation.rag._flow import (
    Flow,
    FlowMetric,
    adrive,
    drive,
    need,
    set_instance_name,
)
from ractogateway.evaluation.rag._generation import extract_claims_many
from ractogateway.evaluation.rag._prompts import nli_ask

#: sub-metric key -> higher_is_better
RAGCHECKER_METRICS: dict[str, bool] = {
    "precision": True,
    "recall": True,
    "f1": True,
    "claim_recall": True,
    "context_precision": True,
    "context_utilization": True,
    "noise_sensitivity_relevant": False,
    "noise_sensitivity_irrelevant": False,
    "hallucination": False,
    "self_knowledge": False,
    "faithfulness": True,
}


@dataclass
class EntailmentMatrix:
    """Claims and their entailment by the reference, the response and each chunk."""

    response_claims: list[str]
    reference_claims: list[str]
    #: response claim i entailed by the reference
    m_in_gt: list[int]
    #: reference claim j entailed by the response
    gt_in_m: list[int]
    #: m_in_chunk[k][i] — response claim i entailed by chunk k
    m_in_chunk: list[list[int]] = field(default_factory=list)
    #: gt_in_chunk[k][j] — reference claim j entailed by chunk k
    gt_in_chunk: list[list[int]] = field(default_factory=list)

    @property
    def n_chunks(self) -> int:
        return len(self.m_in_chunk)

    def metrics(self) -> dict[str, float | None]:
        """Derive every RAGChecker metric (``None`` where the denominator is 0)."""
        cm, cg, k = len(self.response_claims), len(self.reference_claims), self.n_chunks

        def ratio(num: int, den: int) -> float | None:
            return num / den if den else None

        m_in_any = [any(self.m_in_chunk[c][i] for c in range(k)) for i in range(cm)]
        gt_in_any = [any(self.gt_in_chunk[c][j] for c in range(k)) for j in range(cg)]
        r_chunk = [any(self.gt_in_chunk[c]) for c in range(k)]
        m_in_r = [any(r_chunk[c] and self.m_in_chunk[c][i] for c in range(k)) for i in range(cm)]
        m_in_irr = [
            any((not r_chunk[c]) and self.m_in_chunk[c][i] for c in range(k)) for i in range(cm)
        ]
        precision = ratio(sum(self.m_in_gt), cm)
        recall = ratio(sum(self.gt_in_m), cg)
        if precision is None or recall is None:
            f1 = None
        else:
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        wrong = [not v for v in self.m_in_gt]
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "claim_recall": ratio(sum(gt_in_any), cg),
            "context_precision": ratio(sum(r_chunk), k),
            "context_utilization": ratio(
                sum(1 for j in range(cg) if gt_in_any[j] and self.gt_in_m[j]), sum(gt_in_any)
            ),
            "noise_sensitivity_relevant": ratio(
                sum(1 for i in range(cm) if wrong[i] and m_in_r[i]), cm
            ),
            "noise_sensitivity_irrelevant": ratio(
                sum(1 for i in range(cm) if wrong[i] and m_in_irr[i]), cm
            ),
            "hallucination": ratio(sum(1 for i in range(cm) if wrong[i] and not m_in_any[i]), cm),
            "self_knowledge": ratio(
                sum(1 for i in range(cm) if not wrong[i] and not m_in_any[i]), cm
            ),
            "faithfulness": ratio(sum(m_in_any), cm),
        }


class _MatrixBuilder(FlowMetric):
    """Internal flow that builds the matrix (wrapped in a MetricResult)."""

    name = "ragchecker_matrix"

    def _flow(self, sample: GoldenSample) -> Flow:
        response: str = need(sample, "response")
        reference: str = need(sample, "reference")
        chunks = self.contexts(need(sample, "retrieved_contexts"))
        cm, cg = yield from extract_claims_many([response, reference], sample.user_input)
        asks = []
        if cm:
            asks.append(nli_ask(reference, cm))
        if cg:
            asks.append(nli_ask(response, cg))
        both = cm + cg
        if both:
            asks.extend(nli_ask(c, both) for c in chunks)
        replies: list[list[int]] = yield asks
        pos = 0
        m_in_gt: list[int] = []
        gt_in_m: list[int] = []
        if cm:
            m_in_gt, pos = replies[pos], pos + 1
        if cg:
            gt_in_m, pos = replies[pos], pos + 1
        per_chunk = replies[pos:] if both else [[] for _ in chunks]
        matrix = EntailmentMatrix(
            response_claims=cm,
            reference_claims=cg,
            m_in_gt=m_in_gt,
            gt_in_m=gt_in_m,
            m_in_chunk=[row[: len(cm)] for row in per_chunk],
            gt_in_chunk=[row[len(cm) :] for row in per_chunk],
        )
        return MetricResult(name=self.name, score=None, details={"matrix": matrix})


def _sample_key(sample: GoldenSample) -> str:
    blob = json.dumps(
        [
            sample.id,
            sample.user_input,
            sample.response,
            sample.reference,
            sample.retrieved_contexts,
        ],
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class RAGCheckerEvaluator:
    """Build one entailment matrix per sample and derive the RAGChecker suite.

    Examples
    --------
    >>> rc = RAGCheckerEvaluator(llm=kit)
    >>> rc.score_sample(sample)["ragchecker_f1"].score       # dict of MetricResults
    >>> report = evaluate(dataset, rc.metrics())             # one matrix per sample
    """

    def __init__(
        self,
        llm: Any,
        *,
        threshold: float | None = 0.5,
        max_context_chars: int | None = 6000,
        max_retries: int = 2,
        cache_size: int = 4096,
        prefix: str = "ragchecker_",
    ) -> None:
        self._builder = _MatrixBuilder(
            llm, threshold=None, max_context_chars=max_context_chars, max_retries=max_retries
        )
        self.threshold = threshold
        self.prefix = prefix
        self.cache_size = cache_size
        self._cache: OrderedDict[str, EntailmentMatrix] = OrderedDict()
        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._inflight: dict[str, asyncio.Future[EntailmentMatrix]] = {}

    @property
    def judge(self) -> Any:
        return self._builder.judge

    # ── matrix (cached) ──────────────────────────────────────────────────
    def _remember(self, key: str, matrix: EntailmentMatrix) -> None:
        with self._lock:
            self._cache[key] = matrix
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    def _cached(self, key: str) -> EntailmentMatrix | None:
        with self._lock:
            return self._cache.get(key)

    def matrix(self, sample: GoldenSample) -> EntailmentMatrix:
        key = _sample_key(sample)
        if (hit := self._cached(key)) is not None:
            return hit
        with self._lock:
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        try:
            with key_lock:
                if (hit := self._cached(key)) is not None:
                    return hit
                res = drive(self._builder._flow(sample), self._builder._run_one)
                matrix: EntailmentMatrix = res.details["matrix"]
                self._remember(key, matrix)
                return matrix
        finally:
            with self._lock:
                self._key_locks.pop(key, None)

    async def amatrix(self, sample: GoldenSample) -> EntailmentMatrix:
        key = _sample_key(sample)
        if (hit := self._cached(key)) is not None:
            return hit
        fut = self._inflight.get(key)
        if fut is None or fut.get_loop() is not asyncio.get_running_loop():

            async def build() -> EntailmentMatrix:
                res = await adrive(self._builder._flow(sample), self._builder._arun_one)
                matrix: EntailmentMatrix = res.details["matrix"]
                self._remember(key, matrix)
                return matrix

            fut = asyncio.ensure_future(build())
            self._inflight[key] = fut
            fut.add_done_callback(lambda _f: self._inflight.pop(key, None))
        return await asyncio.shield(fut)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    # ── results ──────────────────────────────────────────────────────────
    def _results(self, matrix: EntailmentMatrix) -> dict[str, MetricResult]:
        values = matrix.metrics()
        out: dict[str, MetricResult] = {}
        for key, score in values.items():
            m = RAGCheckerMetric(self, key)
            out[m.name] = m._finish(m.result(score, **self._details(matrix)))
        return out

    @staticmethod
    def _details(matrix: EntailmentMatrix) -> dict[str, Any]:
        return {
            "response_claims": matrix.response_claims,
            "reference_claims": matrix.reference_claims,
            "n_chunks": matrix.n_chunks,
        }

    def score_sample(self, sample: GoldenSample) -> dict[str, MetricResult]:
        """Every RAGChecker metric for one sample (keyed ``ragchecker_<metric>``)."""
        return self._results(self.matrix(sample))

    async def ascore_sample(self, sample: GoldenSample) -> dict[str, MetricResult]:
        return self._results(await self.amatrix(sample))

    def metrics(self, which: Sequence[str] | None = None) -> list[BaseMetric]:
        """One :class:`BaseMetric` per sub-score, sharing this evaluator's matrix cache."""
        keys = list(which) if which is not None else list(RAGCHECKER_METRICS)
        unknown = [k for k in keys if k not in RAGCHECKER_METRICS]
        if unknown:
            raise ValueError(f"Unknown RAGChecker metric(s): {unknown}")
        return [RAGCheckerMetric(self, k) for k in keys]

    def evaluate(self, dataset: Any, **kwargs: Any) -> EvaluationReport:
        from ractogateway.evaluation._runner import evaluate

        kwargs.setdefault("name", "ragchecker")
        return evaluate(dataset, self.metrics(), **kwargs)

    async def aevaluate(self, dataset: Any, **kwargs: Any) -> EvaluationReport:
        from ractogateway.evaluation._runner import aevaluate

        kwargs.setdefault("name", "ragchecker")
        return await aevaluate(dataset, self.metrics(), **kwargs)


class RAGCheckerMetric(BaseMetric):
    """One RAGChecker sub-score backed by a shared :class:`RAGCheckerEvaluator`."""

    name = "ragchecker"
    uses_llm = True
    required_fields = ()

    def __init__(self, evaluator: RAGCheckerEvaluator, key: str) -> None:
        if key not in RAGCHECKER_METRICS:
            raise ValueError(f"Unknown RAGChecker metric {key!r}")
        super().__init__(threshold=evaluator.threshold)
        self.evaluator = evaluator
        self.key = key
        set_instance_name(self, f"{evaluator.prefix}{key}")
        vars(self)["higher_is_better"] = RAGCHECKER_METRICS[key]

    def _make(self, matrix: EntailmentMatrix) -> MetricResult:
        score = matrix.metrics()[self.key]
        return self.result(score, **RAGCheckerEvaluator._details(matrix))

    def _score(self, sample: GoldenSample) -> MetricResult:
        return self._make(self.evaluator.matrix(sample))

    async def _ascore(self, sample: GoldenSample) -> MetricResult:
        return self._make(await self.evaluator.amatrix(sample))


__all__ = [
    "RAGCHECKER_METRICS",
    "EntailmentMatrix",
    "RAGCheckerEvaluator",
    "RAGCheckerMetric",
]
