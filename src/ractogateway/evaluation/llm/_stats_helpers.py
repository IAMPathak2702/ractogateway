"""Statistics helpers surfaced for general AI evaluation."""

from __future__ import annotations

from collections.abc import Mapping

from ractogateway.evaluation._report import EvaluationReport


def holm_bonferroni(p_values: Mapping[str, float], *, alpha: float = 0.05) -> dict[str, bool]:
    """Holm-Bonferroni step-down: ``{name: significant}`` controlling FWER at *alpha*."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, bool] = {}
    still = True
    for i, (name, p) in enumerate(ordered):
        still = still and p <= alpha / (m - i)
        out[name] = still
    return out


def compare_runs(
    report_a: EvaluationReport, report_b: EvaluationReport, *, alpha: float = 0.05
) -> dict[str, dict[str, float]]:
    """Paired comparison ``b - a`` per metric (delta, 95% CI, bootstrap p-value, McNemar
    p when pass/fail is available, n) plus Holm-corrected ``significant`` (1.0 / 0.0)."""
    stats = report_a.compare(report_b)
    sig = holm_bonferroni({k: v["p_value"] for k, v in stats.items()}, alpha=alpha)
    for name, row in stats.items():
        row["significant"] = 1.0 if sig.get(name) else 0.0
    return stats
