"""Evaluation run results, aggregation and export."""

from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ractogateway.evaluation._base import MetricResult
from ractogateway.evaluation._stats import (
    bootstrap_ci,
    mcnemar,
    mean,
    median,
    paired_bootstrap,
    stdev,
    wilson_interval,
)


class SampleEvaluation(BaseModel):
    sample_id: str
    results: dict[str, MetricResult]
    latency_ms: float | None = None

    @property
    def passed(self) -> bool:
        return all(r.passed is not False and r.error is None for r in self.results.values())


class MetricSummary(BaseModel):
    name: str
    count: int
    undefined: int
    errors: int
    mean: float | None
    median: float | None
    stdev: float | None
    min: float | None
    max: float | None
    ci95: tuple[float, float] | None
    pass_rate: float | None
    pass_rate_ci95: tuple[float, float] | None
    threshold: float | None


class EvaluationReport(BaseModel):
    """Per-sample results + aggregates.  Export with ``to_json`` / ``to_csv`` /
    ``to_markdown`` / ``to_html``; compare runs with :meth:`compare`."""

    name: str = "evaluation"
    samples: list[SampleEvaluation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    # ── aggregates ───────────────────────────────────────────────────────
    def metric_names(self) -> list[str]:
        names: list[str] = []
        for s in self.samples:
            for n in s.results:
                if n not in names:
                    names.append(n)
        return names

    def scores(self, metric: str) -> list[float]:
        return [
            r.score
            for s in self.samples
            if (r := s.results.get(metric)) is not None and r.score is not None
        ]

    def summary(self) -> dict[str, MetricSummary]:
        out: dict[str, MetricSummary] = {}
        for name in self.metric_names():
            results = [s.results[name] for s in self.samples if name in s.results]
            vals = [r.score for r in results if r.score is not None]
            judged = [r.passed for r in results if r.passed is not None]
            passes = sum(1 for p in judged if p)
            out[name] = MetricSummary(
                name=name,
                count=len(results),
                undefined=sum(1 for r in results if r.score is None and r.error is None),
                errors=sum(1 for r in results if r.error is not None),
                mean=mean(vals),
                median=median(vals),
                stdev=stdev(vals),
                min=min(vals) if vals else None,
                max=max(vals) if vals else None,
                ci95=bootstrap_ci(vals),
                pass_rate=(passes / len(judged)) if judged else None,
                pass_rate_ci95=wilson_interval(passes, len(judged)),
                threshold=next((r.threshold for r in results if r.threshold is not None), None),
            )
        return out

    def failures(self, metric: str | None = None) -> list[SampleEvaluation]:
        return [
            s
            for s in self.samples
            if any(
                (r.passed is False or r.error is not None)
                for n, r in s.results.items()
                if metric is None or n == metric
            )
        ]

    def compare(self, other: EvaluationReport) -> dict[str, dict[str, float]]:
        """Paired comparison ``other - self`` on shared samples, per metric."""
        mine = {s.sample_id: s for s in self.samples}
        theirs = {s.sample_id: s for s in other.samples}
        shared = [sid for sid in mine if sid in theirs]
        out: dict[str, dict[str, float]] = {}
        for name in self.metric_names():
            a, b, pa, pb = [], [], [], []
            for sid in shared:
                ra, rb = mine[sid].results.get(name), theirs[sid].results.get(name)
                if ra and rb and ra.score is not None and rb.score is not None:
                    a.append(ra.score)
                    b.append(rb.score)
                    if ra.passed is not None and rb.passed is not None:
                        pa.append(ra.passed)
                        pb.append(rb.passed)
            if a:
                stats = paired_bootstrap(a, b)
                if pa:
                    stats["mcnemar_p"] = mcnemar(pa, pb)["p_value"]
                stats["n"] = float(len(a))
                out[name] = stats
        return out

    # ── export ───────────────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metadata": self.metadata,
            "summary": {k: v.model_dump() for k, v in self.summary().items()},
            "samples": [s.model_dump() for s in self.samples],
        }

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_csv(self, path: str | Path | None = None) -> str:
        names = self.metric_names()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["sample_id", *names, *(f"{n}_reason" for n in names)])
        for s in self.samples:
            row: list[Any] = [s.sample_id]
            row += [s.results[n].score if n in s.results else "" for n in names]
            row += [
                (s.results[n].reason or s.results[n].error or "") if n in s.results else ""
                for n in names
            ]
            writer.writerow(row)
        text = buf.getvalue()
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_markdown(self) -> str:
        lines = [
            f"# {self.name}",
            "",
            f"Samples: {len(self.samples)}",
            "",
            "| metric | mean | 95% CI | pass rate | n | undefined | errors |",
            "|---|---|---|---|---|---|---|",
        ]
        for m in self.summary().values():
            ci = f"[{m.ci95[0]:.3f}, {m.ci95[1]:.3f}]" if m.ci95 else "-"
            mean_s = f"{m.mean:.3f}" if m.mean is not None else "-"
            pr = f"{m.pass_rate:.1%}" if m.pass_rate is not None else "-"
            lines.append(
                f"| {m.name} | {mean_s} | {ci} | {pr} | {m.count} | {m.undefined} | {m.errors} |"
            )
        return "\n".join(lines) + "\n"

    def to_html(self, path: str | Path | None = None) -> str:
        def fmt(v: float | None, spec: str) -> str:
            return "" if v is None else format(v, spec)

        rows = "".join(
            f"<tr><td>{html.escape(m.name)}</td><td>{fmt(m.mean, '.3f')}</td>"
            f"<td>{fmt(m.pass_rate, '.1%')}</td><td>{m.count}</td></tr>"
            for m in self.summary().values()
        )
        text = (
            "<!doctype html><meta charset='utf-8'><title>"
            f"{html.escape(self.name)}</title><h1>{html.escape(self.name)}</h1>"
            "<table border='1' cellpadding='4'><tr><th>metric</th><th>mean</th>"
            f"<th>pass rate</th><th>n</th></tr>{rows}</table>"
        )
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text
