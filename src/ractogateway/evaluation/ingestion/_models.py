"""Result models for ingestion evaluation: issues, checks, thresholds and the report."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ractogateway.evaluation._base import MetricResult
from ractogateway.evaluation._report import EvaluationReport, SampleEvaluation

Severity = Literal["info", "warning", "error"]
_SEVERITY_RANK: dict[str, int] = {"info": 0, "warning": 1, "error": 2}


class IssueLocation(BaseModel):
    """Where an issue was found.  Every field is optional."""

    doc_id: str | None = None
    chunk_id: str | None = None
    page: int | None = None
    start_char: int | None = None
    end_char: int | None = None
    source: str | None = None

    def describe(self) -> str:
        parts: list[str] = []
        if self.source:
            parts.append(f"source={self.source}")
        if self.doc_id:
            parts.append(f"doc={self.doc_id}")
        if self.page is not None:
            parts.append(f"page={self.page}")
        if self.chunk_id:
            parts.append(f"chunk={self.chunk_id}")
        if self.start_char is not None:
            end = "" if self.end_char is None else str(self.end_char)
            parts.append(f"chars={self.start_char}:{end}")
        return ", ".join(parts) or "-"


class IngestionIssue(BaseModel):
    """One concrete problem found by an ingestion check."""

    check: str
    code: str
    severity: Severity
    message: str
    location: IssueLocation = Field(default_factory=IssueLocation)
    suggestion: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self.severity]


class CheckResult(BaseModel):
    """The outcome of one ingestion check.

    ``score`` is in ``[0, 1]`` (higher = healthier) or ``None`` when the check
    could not run (missing inputs, optional dependency absent) — never a silent 0.
    """

    name: str
    score: float | None
    passed: bool | None = None
    threshold: float | None = None
    reason: str | None = None
    skipped: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    issue_counts: dict[str, int] = Field(default_factory=dict)

    def to_metric_result(self) -> MetricResult:
        return MetricResult(
            name=self.name,
            score=self.score,
            passed=self.passed,
            threshold=self.threshold,
            reason=self.reason,
            details={**self.details, "issue_counts": self.issue_counts},
        )


class IngestionThresholds(BaseModel):
    """Pass/fail thresholds.  Defaults follow the research spec (section 3)."""

    # parsing / extraction
    min_text_coverage: float = 0.95
    min_char_ratio: float = 0.9
    max_char_ratio: float = 1.1
    max_cer: float = 0.02
    min_nonempty_chars: int = 20
    max_mojibake_ratio: float = 0.001
    min_ocr_confidence: float = 0.80
    min_plausible_word_ratio: float = 0.70
    max_glued_word_ratio: float = 0.01
    min_table_recall: float = 0.9
    min_heading_recall: float = 0.9
    boilerplate_page_fraction: float = 0.5
    max_boilerplate_chunk_rate: float = 0.05
    min_language_confidence: float = 0.8
    document_near_duplicate_threshold: float = 0.9
    # chunking
    min_chunk_tokens: int = 20
    max_chunk_tokens: int = 2048
    embedding_max_tokens: int = 8191
    min_chunk_chars: int | None = None
    max_chunk_chars: int | None = None
    max_mid_sentence_rate: float = 0.10
    max_mid_word_splits: int = 0
    min_chunk_coverage: float = 0.99
    max_duplicate_rate: float = 0.02
    near_duplicate_threshold: float = 0.8
    min_metadata_completeness: float = 1.0
    min_evidence_recall: float = 0.95
    # embeddings
    min_vector_norm: float = 1e-6
    unit_norm_tolerance: float = 1e-3
    duplicate_vector_cosine: float = 0.9999
    max_mean_cosine: float = 0.75
    min_effective_rank_ratio: float = 0.05
    max_top_pc_variance: float = 0.5
    min_reembed_cosine: float = 0.999
    # end-to-end
    min_hit_rate: float = 0.8
    min_mrr: float = 0.5
    # overall
    min_health_score: float = 0.8
    fail_on_error_issues: bool = True


_CHECK_WEIGHTS: dict[str, float] = {
    "text_coverage": 2.0,
    "empty_content": 2.0,
    "encoding": 1.5,
    "chunk_coverage": 2.0,
    "chunk_offsets": 1.5,
    "chunk_size": 1.5,
    "embedding_validity": 2.0,
    "self_retrieval": 2.0,
}


class IngestionReport(BaseModel):
    """Every check's score plus the concrete issues, with export helpers."""

    name: str = "ingestion"
    checks: dict[str, CheckResult] = Field(default_factory=dict)
    issues: list[IngestionIssue] = Field(default_factory=list)
    thresholds: IngestionThresholds = Field(default_factory=IngestionThresholds)
    stats: dict[str, Any] = Field(default_factory=dict)

    # ── aggregates ───────────────────────────────────────────────────────
    @property
    def health_score(self) -> float | None:
        """Weighted mean of every defined check score (``None`` if nothing ran)."""
        num = den = 0.0
        for name, check in self.checks.items():
            if check.score is None:
                continue
            w = _CHECK_WEIGHTS.get(name, 1.0)
            num += w * check.score
            den += w
        return num / den if den else None

    @property
    def passed(self) -> bool:
        if any(c.passed is False for c in self.checks.values()):
            return False
        if self.thresholds.fail_on_error_issues and any(
            i.severity == "error" for i in self.issues
        ):
            return False
        health = self.health_score
        return health is None or health >= self.thresholds.min_health_score

    def failed_checks(self) -> list[str]:
        return [n for n, c in self.checks.items() if c.passed is False]

    def filter_issues(
        self,
        *,
        severity: Severity | None = None,
        min_severity: Severity | None = None,
        code: str | None = None,
        check: str | None = None,
        doc_id: str | None = None,
        chunk_id: str | None = None,
    ) -> list[IngestionIssue]:
        """Issues matching every given filter."""
        floor = _SEVERITY_RANK[min_severity] if min_severity else -1
        return [
            i
            for i in self.issues
            if (severity is None or i.severity == severity)
            and i.rank >= floor
            and (code is None or i.code == code)
            and (check is None or i.check == check)
            and (doc_id is None or i.location.doc_id == doc_id)
            and (chunk_id is None or i.location.chunk_id == chunk_id)
        ]

    def issue_counts(
        self, by: Literal["severity", "code", "check"] = "severity"
    ) -> dict[str, int]:
        return dict(Counter(getattr(i, by) for i in self.issues))

    @property
    def errors(self) -> list[IngestionIssue]:
        return self.filter_issues(severity="error")

    @property
    def warnings(self) -> list[IngestionIssue]:
        return self.filter_issues(severity="warning")

    def merge(self, other: IngestionReport) -> IngestionReport:
        """Combine two reports (``other`` wins on duplicate check names)."""
        stats = {**self.stats, **other.stats}
        return IngestionReport(
            name=self.name,
            checks={**self.checks, **other.checks},
            issues=[*self.issues, *other.issues],
            thresholds=self.thresholds,
            stats=stats,
        )

    # ── export ───────────────────────────────────────────────────────────
    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "health_score": self.health_score,
            "failed_checks": self.failed_checks(),
            "scores": {n: c.score for n, c in self.checks.items()},
            "issue_counts": self.issue_counts(),
            "stats": self.stats,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "checks": {n: c.model_dump() for n, c in self.checks.items()},
            "issues": [i.model_dump() for i in self.issues],
            "thresholds": self.thresholds.model_dump(),
        }

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_markdown(self, *, max_issues: int = 50, min_severity: Severity = "info") -> str:
        health = self.health_score
        lines = [
            f"# {self.name}",
            "",
            f"**Status:** {'PASSED' if self.passed else 'FAILED'}  ",
            f"**Health score:** {'-' if health is None else f'{health:.3f}'}  ",
        ]
        if self.stats:
            stats = ", ".join(f"{k}={v}" for k, v in self.stats.items())
            lines.append(f"**Inputs:** {stats}")
        counts = self.issue_counts()
        lines += [
            (
                f"**Issues:** {counts.get('error', 0)} error(s), "
                f"{counts.get('warning', 0)} warning(s), {counts.get('info', 0)} info"
            ),
            "",
            "| check | score | threshold | passed | issues | note |",
            "|---|---|---|---|---|---|",
        ]
        for c in self.checks.values():
            score = "-" if c.score is None else f"{c.score:.3f}"
            thr = "-" if c.threshold is None else f"{c.threshold:g}"
            ok = {True: "yes", False: "**no**", None: "-"}[c.passed]
            n = sum(c.issue_counts.values())
            note = (c.reason or ("skipped" if c.skipped else "")).replace("|", "/")
            lines.append(f"| {c.name} | {score} | {thr} | {ok} | {n} | {note} |")
        shown = sorted(self.filter_issues(min_severity=min_severity), key=lambda i: -i.rank)[
            :max_issues
        ]
        if shown:
            lines += [
                "",
                "## Issues",
                "",
                "| severity | check | code | location | message | fix |",
                "|---|---|---|---|---|---|",
            ]
            for i in shown:
                msg = i.message.replace("|", "/").replace("\n", " ")
                fix = (i.suggestion or "").replace("|", "/")
                lines.append(
                    f"| {i.severity} | {i.check} | {i.code} | {i.location.describe()} "
                    f"| {msg} | {fix} |"
                )
            total = len(self.filter_issues(min_severity=min_severity))
            if total > len(shown):
                lines.append(f"\n_{total - len(shown)} more issue(s) not shown._")
        return "\n".join(lines) + "\n"

    def to_evaluation_report(self) -> EvaluationReport:
        """One sample (``sample_id=name``) holding every check as a ``MetricResult``."""
        results = {n: c.to_metric_result() for n, c in self.checks.items()}
        return EvaluationReport(
            name=self.name,
            samples=[SampleEvaluation(sample_id=self.name, results=results)],
            metadata={
                "family": "ingestion",
                "health_score": self.health_score,
                "passed": self.passed,
                "issue_counts": self.issue_counts(),
                **self.stats,
            },
        )
