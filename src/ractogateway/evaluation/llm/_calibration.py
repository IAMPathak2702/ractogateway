"""Judge calibration: agreement with human labels, ECE and prediction-powered inference."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from statistics import NormalDist
from typing import Any

from pydantic import BaseModel, Field

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenDataset, GoldenSample
from ractogateway.evaluation._errors import DatasetError
from ractogateway.evaluation._stats import cohen_kappa


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / math.sqrt(sxx * syy)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rho (Pearson correlation of average ranks)."""
    return _pearson(_ranks(x), _ranks(y))


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], *, n_bins: int = 10
) -> float | None:
    """ECE ``Σ_b (n_b / N) |acc_b - conf_b|`` with equal-width confidence bins."""
    if len(confidences) != len(correct) or not confidences:
        return None
    bins: list[list[int]] = [[] for _ in range(n_bins)]
    for i, c in enumerate(confidences):
        bins[min(n_bins - 1, max(0, int(c * n_bins)))].append(i)
    n = len(confidences)
    ece = 0.0
    for members in bins:
        if members:
            acc = sum(correct[i] for i in members) / len(members)
            conf = sum(confidences[i] for i in members) / len(members)
            ece += len(members) / n * abs(acc - conf)
    return ece


def ppi_mean_ci(
    judge_unlabeled: Sequence[float],
    judge_labeled: Sequence[float],
    human_labeled: Sequence[float],
    *,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Prediction-powered mean (ARES / Angelopoulos et al. 2023).

    ``θ̂ = mean_N(f(x)) - mean_n(f(x) - y)`` with CI ``θ̂ ± z·sqrt(σ²_f/N + σ²_rect/n)``.
    Returns ``(estimate, ci_low, ci_high)``.
    """
    if len(judge_labeled) != len(human_labeled) or len(human_labeled) < 2:
        raise ValueError("Need >= 2 paired (judge, human) labels")
    if len(judge_unlabeled) < 2:
        raise ValueError("Need >= 2 judge-only labels")
    big_n, n = len(judge_unlabeled), len(human_labeled)
    mean_f = sum(judge_unlabeled) / big_n
    rect = [f - y for f, y in zip(judge_labeled, human_labeled, strict=True)]
    mean_rect = sum(rect) / n
    var_f = sum((f - mean_f) ** 2 for f in judge_unlabeled) / (big_n - 1)
    var_r = sum((r - mean_rect) ** 2 for r in rect) / (n - 1)
    theta = mean_f - mean_rect
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    half = z * math.sqrt(var_f / big_n + var_r / n)
    return theta, theta - half, theta + half


class AgreementReport(BaseModel):
    """How well a judge agrees with human labels."""

    n: int
    accuracy: float | None
    cohen_kappa: float | None
    weighted_kappa: float | None = None  # quadratic, ordinal (numeric) labels only
    spearman: float | None = None
    labels: list[str] = Field(default_factory=list)
    confusion: dict[str, dict[str, int]] = Field(default_factory=dict)  # human -> judge -> n
    per_label: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    ece: float | None = None
    ppi: tuple[float, float, float] | None = None

    @property
    def interpretation(self) -> str | None:
        """Landis & Koch band for Cohen's κ."""
        k = self.cohen_kappa
        if k is None:
            return None
        for bound, label in (
            (0.0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
            (0.8, "substantial"),
        ):  # fmt: skip
            if k <= bound:
                return label
        return "almost perfect"


def _numeric(values: Sequence[Any]) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)


def _per_label(
    judge: Sequence[str], human: Sequence[str], labels: Sequence[str]
) -> dict[str, dict[str, float | None]]:
    """Precision, recall, F1 and support of every label."""
    judged, support = Counter(judge), Counter(human)
    agreed = Counter(h for h, j in zip(human, judge, strict=True) if h == j)
    out: dict[str, dict[str, float | None]] = {}
    for lab in labels:
        p = agreed[lab] / judged[lab] if judged[lab] else None
        r = agreed[lab] / support[lab] if support[lab] else None
        f1 = 2 * p * r / (p + r) if p and r else None
        out[lab] = {"precision": p, "recall": r, "f1": f1, "support": float(support[lab])}
    return out


def _quadratic_kappa(judge: Sequence[Any], human: Sequence[Any]) -> float | None:
    # zero-padded ranks: core cohen_kappa orders labels by str()
    rank = {v: f"{i:06d}" for i, v in enumerate(sorted({*judge, *human}))}
    return cohen_kappa([rank[v] for v in judge], [rank[v] for v in human], weights="quadratic")


def judge_agreement(
    judge_labels: Sequence[Any],
    human_labels: Sequence[Any],
    *,
    judge_confidences: Sequence[float] | None = None,
    n_bins: int = 10,
) -> AgreementReport:
    """Accuracy, Cohen's κ, quadratic weighted κ, confusion matrix, per-label P/R/F1,
    Spearman rho (numeric labels) and ECE (when the judge's confidences are given)."""
    if len(judge_labels) != len(human_labels):
        raise ValueError("judge_labels and human_labels must have equal length")
    n = len(human_labels)
    if n == 0:
        return AgreementReport(n=0, accuracy=None, cohen_kappa=None)
    j_s, h_s = [str(v) for v in judge_labels], [str(v) for v in human_labels]
    labels = sorted({*j_s, *h_s})
    confusion = {h: dict.fromkeys(labels, 0) for h in labels}
    for h, j in zip(h_s, j_s, strict=True):
        confusion[h][j] += 1
    correct = [a == b for a, b in zip(j_s, h_s, strict=True)]
    report = AgreementReport(
        n=n,
        accuracy=sum(correct) / n,
        cohen_kappa=cohen_kappa(j_s, h_s),
        labels=labels,
        confusion=confusion,
        per_label=_per_label(j_s, h_s, labels),
    )
    if _numeric(judge_labels) and _numeric(human_labels):
        report.weighted_kappa = _quadratic_kappa(judge_labels, human_labels)
        report.spearman = spearman(
            [float(v) for v in judge_labels], [float(v) for v in human_labels]
        )
    if judge_confidences is not None:
        report.ece = expected_calibration_error(judge_confidences, correct, n_bins=n_bins)
    return report


class JudgeCalibration:
    """Run a (judged) metric on human-labelled samples and measure agreement.

    Human labels are read from ``sample.metadata[human_field]``.  ``label_fn`` maps a
    :class:`MetricResult` to a judge label (default: ``int(passed)`` when the human
    labels are binary, else the raw score).  Samples without a human label are used
    as the unlabeled pool for the prediction-powered mean (:func:`ppi_mean_ci`).
    """

    def __init__(
        self,
        metric: BaseMetric,
        *,
        human_field: str = "human_label",
        label_fn: Callable[[MetricResult], Any] | None = None,
    ) -> None:
        self.metric = metric
        self.human_field = human_field
        self.label_fn = label_fn

    def _label(self, res: MetricResult, binary: bool) -> Any:
        if self.label_fn is not None:
            return self.label_fn(res)
        if binary:
            if res.passed is not None:
                return int(res.passed)
            return int((res.score or 0.0) >= 0.5)
        return res.score

    def run(self, dataset: Any) -> AgreementReport:
        ds = GoldenDataset.load(dataset)
        results = [(s, self.metric.score(s)) for s in ds.samples]
        return self._report(results)

    async def arun(self, dataset: Any) -> AgreementReport:
        import asyncio

        ds = GoldenDataset.load(dataset)
        scored = await asyncio.gather(*(self.metric.ascore(s) for s in ds.samples))
        return self._report(list(zip(ds.samples, scored, strict=True)))

    def _human_label(self, sample: GoldenSample) -> Any:
        return sample.metadata.get(self.human_field)

    def _report(self, results: Sequence[tuple[GoldenSample, MetricResult]]) -> AgreementReport:
        labelled = [(h, r) for s, r in results if (h := self._human_label(s)) is not None]
        if not labelled:
            raise DatasetError(f"No sample has metadata[{self.human_field!r}]")
        if all(isinstance(h, bool) for h, _ in labelled):
            labelled = [(int(h), r) for h, r in labelled]
        binary = {h for h, _ in labelled} <= {0, 1}
        pairs = [(j, h) for h, r in labelled if (j := self._label(r, binary)) is not None]
        judged, humans = [j for j, _ in pairs], [h for _, h in pairs]
        report = judge_agreement(judged, humans)
        unlabelled = [self._label(r, binary) for s, r in results if self._human_label(s) is None]
        pool = [float(label) for label in unlabelled if label is not None]
        if min(len(pool), len(pairs)) >= 2 and _numeric(humans):
            report.ppi = ppi_mean_ci(pool, [float(j) for j in judged], [float(h) for h in humans])
        return report
