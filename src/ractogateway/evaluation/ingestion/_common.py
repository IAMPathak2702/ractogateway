"""Shared plumbing: evaluator configuration and the per-check issue collector."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ractogateway.evaluation.ingestion._models import (
    CheckResult,
    IngestionIssue,
    IngestionThresholds,
    IssueLocation,
    Severity,
)
from ractogateway.evaluation.ingestion._textlib import LanguageDetector, TokenCounter

CheckOutcome = tuple[CheckResult, list[IngestionIssue]]

DEFAULT_REQUIRED_METADATA: tuple[str, ...] = ("source", "chunk_index", "total_chunks")


@dataclass
class EvalConfig:
    thresholds: IngestionThresholds = field(default_factory=IngestionThresholds)
    token_counter: TokenCounter | None = None
    required_metadata: tuple[str, ...] = DEFAULT_REQUIRED_METADATA
    expected_overlap: int | None = None
    language_backend: str | LanguageDetector = "auto"
    fasttext_model: Any = None
    near_duplicate_method: str = "minhash"
    pii_policy: str = "flag"
    pii_kinds: frozenset[str] | None = None
    vocabulary: frozenset[str] | None = None
    max_issues_per_code: int = 200
    seed: int = 0
    min_language_chars: int = 40

    def count_tokens(self, text: str) -> int:
        if self.token_counter is None:
            raise RuntimeError("EvalConfig.token_counter is not set")
        return self.token_counter(text)


class IssueCollector:
    """Collects issues for one check, capping each code at *max_per_code*."""

    def __init__(self, check: str, max_per_code: int = 200) -> None:
        self.check = check
        self.max_per_code = max_per_code
        self.issues: list[IngestionIssue] = []
        self.counts: Counter[str] = Counter()
        self._suppressed: Counter[tuple[str, str]] = Counter()
        self._listed: Counter[str] = Counter()

    def add(
        self,
        code: str,
        severity: Severity,
        message: str,
        *,
        doc_id: str | None = None,
        chunk_id: str | None = None,
        page: int | None = None,
        start: int | None = None,
        end: int | None = None,
        source: str | None = None,
        suggestion: str | None = None,
        **details: Any,
    ) -> None:
        self.counts[severity] += 1
        if self._listed[code] >= self.max_per_code:
            self._suppressed[(code, severity)] += 1
            return
        self._listed[code] += 1
        self.issues.append(
            IngestionIssue(
                check=self.check,
                code=code,
                severity=severity,
                message=message,
                location=IssueLocation(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    page=page,
                    start_char=start,
                    end_char=end,
                    source=source,
                ),
                suggestion=suggestion,
                details=details,
            )
        )

    def has(self, severity: Severity) -> bool:
        return self.counts[severity] > 0

    def finish(
        self,
        score: float | None,
        *,
        threshold: float | None = None,
        passed: bool | None = None,
        higher_is_better: bool = True,
        reason: str | None = None,
        skipped: bool = False,
        **details: Any,
    ) -> CheckOutcome:
        if score is not None and (math.isnan(score) or math.isinf(score)):
            score = None
        if score is not None:
            score = min(1.0, max(0.0, float(score)))
        if passed is None and score is not None and threshold is not None:
            passed = score >= threshold if higher_is_better else score <= threshold
        for (code, severity), n in self._suppressed.items():
            self.issues.append(
                IngestionIssue(
                    check=self.check,
                    code=f"{code}_suppressed",
                    severity="info",
                    message=f"{n} more '{code}' ({severity}) issue(s) not listed individually.",
                    details={"suppressed": n, "severity": severity},
                )
            )
        result = CheckResult(
            name=self.check,
            score=score,
            passed=passed,
            threshold=threshold,
            reason=reason,
            skipped=skipped,
            details=details,
            issue_counts=dict(self.counts),
        )
        return result, self.issues


def skipped(check: str, reason: str) -> CheckOutcome:
    return CheckResult(name=check, score=None, skipped=True, reason=reason), []


def safe_ratio(num: float, den: float) -> float | None:
    return num / den if den else None


ProgressFn = Callable[[str], None]
