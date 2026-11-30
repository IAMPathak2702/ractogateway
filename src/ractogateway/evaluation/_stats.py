"""Statistics for honest evaluation numbers (pure Python, deterministic seeds)."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def stdev(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def bootstrap_ci(
    values: Sequence[float], *, confidence: float = 0.95, n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """Percentile bootstrap confidence interval for the mean."""
    if not values:
        return None
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    lo = means[int((1 - confidence) / 2 * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 + confidence) / 2 * n_resamples))]
    return (lo, hi)


def wilson_interval(successes: int, n: int, *, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for a pass rate — well-behaved near 0 and 1."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, n_resamples: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Compare two runs on the same samples: mean delta (b - a), CI and p-value."""
    if len(a) != len(b) or not a:
        raise ValueError("paired_bootstrap needs two equal-length, non-empty score lists")
    deltas = [y - x for x, y in zip(a, b, strict=True)]
    observed = sum(deltas) / len(deltas)
    rng = random.Random(seed)
    n = len(deltas)
    boots = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(n_resamples))
    # two-sided p-value: how often the resampled delta crosses zero
    below = sum(1 for d in boots if d <= 0)
    above = n_resamples - below
    p_value = min(1.0, 2 * min(below, above) / n_resamples)
    return {
        "delta": observed,
        "ci_low": boots[int(0.025 * n_resamples)],
        "ci_high": boots[int(0.975 * n_resamples) - 1],
        "p_value": p_value,
    }


def mcnemar(a_pass: Sequence[bool], b_pass: Sequence[bool]) -> dict[str, float]:
    """McNemar's exact test for paired pass/fail outcomes."""
    if len(a_pass) != len(b_pass):
        raise ValueError("mcnemar needs equal-length sequences")
    b_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if not x and y)
    a_only = sum(1 for x, y in zip(a_pass, b_pass, strict=True) if x and not y)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"a_only": a_only, "b_only": b_only, "p_value": min(1.0, 2 * tail)}


def cohen_kappa(
    rater_a: Sequence[object], rater_b: Sequence[object], *, weights: str | None = None
) -> float | None:
    """Cohen's kappa (``weights="linear"|"quadratic"`` for ordinal labels)."""
    if len(rater_a) != len(rater_b) or not rater_a:
        return None
    raw = set(rater_a) | set(rater_b)
    numeric = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw)
    labels = sorted(raw, key=float if numeric else str)  # type: ignore[arg-type]
    k = len(labels)
    if k == 1:
        return 1.0
    pos = {lab: i for i, lab in enumerate(labels)}
    n = len(rater_a)

    def w(i: int, j: int) -> float:
        if weights == "linear":
            return abs(i - j) / (k - 1)
        if weights == "quadratic":
            return ((i - j) / (k - 1)) ** 2
        return 0.0 if i == j else 1.0

    ca, cb = Counter(rater_a), Counter(rater_b)
    observed = sum(w(pos[x], pos[y]) for x, y in zip(rater_a, rater_b, strict=True)) / n
    expected = sum(w(pos[x], pos[y]) * ca[x] * cb[y] / (n * n) for x in labels for y in labels)
    if expected == 0:
        return 1.0
    return 1 - observed / expected


def pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that at least one of *k* draws (of *n*, *c* correct) succeeds."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """tau-bench ``pass^k``: probability that *all* k i.i.d. trials succeed."""
    if k > n:
        raise ValueError("k cannot exceed n")
    return math.comb(c, k) / math.comb(n, k)
