"""Tool-call matching primitives: value canonicalisation, argument modes, alignment.

Argument match modes follow agentevals ``tool_args_match_mode``:

* ``"exact"`` — same keys, equal values (after canonicalisation)
* ``"ignore"`` — arguments are not compared
* ``"subset"`` — the *actual* arguments are a subset of the reference's
* ``"superset"`` — the actual arguments include every reference argument

Per-tool overrides (``tool_args_match_overrides``) may be one of those strings, a list
of keys that must match, or a callable ``(actual_args, reference_args) -> bool``.
"""

from __future__ import annotations

import json
import math
import re
import string
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ractogateway.evaluation.agent._trajectory import ToolCall

ArgsMode = Literal["exact", "ignore", "subset", "superset"]
ArgsComparator = Callable[[Mapping[str, Any], Mapping[str, Any]], bool]
ArgsOverride = str | Sequence[str] | ArgsComparator

_NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_PUNCT = str.maketrans("", "", string.punctuation)


@dataclass(frozen=True)
class ValueNormalizer:
    """Type-tolerant canonicalisation used before comparing argument values.

    * numbers and numeric strings compare as floats with ``numeric_tolerance``
      (``"5" == 5 == 5.0``); ``"true"``/``"false"`` strings compare equal to bools
    * strings are NFKC-normalised, whitespace-collapsed and (by default) case-folded;
      ``strip_punctuation`` additionally drops ASCII punctuation (BFCL style)
    * JSON-looking strings (``"{...}"`` / ``"[...]"``) are decoded first
    * dicts compare key-wise; lists are order-sensitive unless ``unordered_lists``
    """

    case_sensitive: bool = False
    strip_punctuation: bool = False
    numeric_tolerance: float = 1e-6
    unordered_lists: bool = False
    coerce_types: bool = True

    def canonical(self, value: Any) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            text = value.strip()
            if self.coerce_types:
                if _NUM_RE.match(text):
                    return float(text)
                if text.lower() in ("true", "false"):
                    return text.lower() == "true"
                if text[:1] in "[{" and text[-1:] in "]}":
                    try:
                        return self.canonical(json.loads(text))
                    except json.JSONDecodeError:
                        pass
            text = " ".join(unicodedata.normalize("NFKC", text).split())
            if not self.case_sensitive:
                text = text.casefold()
            if self.strip_punctuation:
                text = " ".join(text.translate(_PUNCT).split())
            return text
        if isinstance(value, Mapping):
            return {str(k): self.canonical(v) for k, v in sorted(value.items(), key=str)}
        if isinstance(value, (set, frozenset)):
            return sorted((self.canonical(v) for v in value), key=repr)
        if isinstance(value, (list, tuple)):
            return [self.canonical(v) for v in value]
        if hasattr(value, "model_dump"):
            return self.canonical(value.model_dump())
        return value

    def equal(self, a: Any, b: Any) -> bool:
        return self._eq(self.canonical(a), self.canonical(b))

    def _eq(self, a: Any, b: Any) -> bool:
        if isinstance(a, bool) or isinstance(b, bool):
            return isinstance(a, bool) and isinstance(b, bool) and a == b
        if isinstance(a, float) and isinstance(b, float):
            tol = self.numeric_tolerance
            return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(self._eq(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return False
            if not self.unordered_lists:
                return all(self._eq(x, y) for x, y in zip(a, b, strict=True))
            return len(max_matching(a, b, self._eq)) == len(a)
        return bool(a == b)

    def key(self, args: Mapping[str, Any]) -> str:
        """A hashable canonical form of an argument dict (for duplicate detection)."""
        return json.dumps(self.canonical(dict(args)), sort_keys=True, default=str)


DEFAULT_NORMALIZER = ValueNormalizer()


def args_match(
    actual: Mapping[str, Any],
    reference: Mapping[str, Any],
    mode: ArgsOverride = "exact",
    normalizer: ValueNormalizer = DEFAULT_NORMALIZER,
) -> bool:
    """Compare two argument dicts under an agentevals-style match *mode*."""
    if callable(mode) and not isinstance(mode, str):
        return bool(mode(actual, reference))
    if isinstance(mode, str):
        if mode == "ignore":
            return True
        if mode == "exact":
            return actual.keys() == reference.keys() and all(
                normalizer.equal(actual[k], reference[k]) for k in actual
            )
        if mode == "subset":
            return all(
                k in reference and normalizer.equal(v, reference[k]) for k, v in actual.items()
            )
        if mode == "superset":
            return all(
                k in actual and normalizer.equal(actual[k], v) for k, v in reference.items()
            )
        raise ValueError(f"Unknown args match mode {mode!r}")
    # a list of keys that must match (missing on both sides counts as equal)
    return all(
        (k not in actual and k not in reference)
        or (k in actual and k in reference and normalizer.equal(actual[k], reference[k]))
        for k in mode
    )


@dataclass
class CallMatcher:
    """Decides whether an actual :class:`ToolCall` matches a reference call."""

    args_mode: ArgsOverride = "exact"
    overrides: Mapping[str, ArgsOverride] | None = None
    normalizer: ValueNormalizer = DEFAULT_NORMALIZER
    name_match: Callable[[str, str], bool] | None = None

    def names_equal(self, a: str, b: str) -> bool:
        if self.name_match is not None:
            return bool(self.name_match(a, b))
        return a == b

    def __call__(self, actual: ToolCall, reference: ToolCall) -> bool:
        if not self.names_equal(actual.name, reference.name):
            return False
        mode = (self.overrides or {}).get(reference.name, self.args_mode)
        return args_match(actual.args, reference.args, mode, self.normalizer)


def max_matching(
    left: Sequence[Any], right: Sequence[Any], pred: Callable[[Any, Any], bool]
) -> list[tuple[int, int]]:
    """Maximum bipartite matching (Kuhn) — pairs ``(i, j)`` with ``pred(left[i], right[j])``."""
    adj = [[j for j, r in enumerate(right) if pred(lft, r)] for lft in left]
    owner: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(left)):
        augment(i, set())
    return sorted((i, j) for j, i in owner.items())


def lcs_pairs(
    a: Sequence[Any], b: Sequence[Any], pred: Callable[[Any, Any], bool]
) -> list[tuple[int, int]]:
    """Index pairs of a longest common subsequence of *a* and *b* under *pred*."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = (
                dp[i + 1][j + 1] + 1 if pred(a[i], b[j]) else max(dp[i + 1][j], dp[i][j + 1])
            )
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < n and j < m:
        if pred(a[i], b[j]) and dp[i][j] == dp[i + 1][j + 1] + 1:
            pairs.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def match_trajectory(
    actual: Sequence[ToolCall],
    reference: Sequence[ToolCall],
    mode: str,
    matcher: CallMatcher,
) -> tuple[bool, dict[str, Any]]:
    """agentevals trajectory match: ``strict`` / ``unordered`` / ``subset`` / ``superset``."""
    details: dict[str, Any] = {"n_actual": len(actual), "n_reference": len(reference)}
    if mode == "strict":
        ok = len(actual) == len(reference) and all(
            matcher(a, r) for a, r in zip(actual, reference, strict=False)
        )
        pairs = lcs_pairs(actual, reference, matcher)
        details["order_score"] = len(pairs) / len(reference) if reference else float(not actual)
        return ok, details
    pairs = max_matching(actual, reference, matcher)
    details["matched"] = len(pairs)
    matched_actual = {i for i, _ in pairs}
    matched_ref = {j for _, j in pairs}
    details["unmatched_actual"] = [
        actual[i].name for i in range(len(actual)) if i not in matched_actual
    ]
    details["unmatched_reference"] = [
        reference[j].name for j in range(len(reference)) if j not in matched_ref
    ]
    if mode == "unordered":
        ok = len(pairs) == len(actual) == len(reference)
    elif mode == "subset":
        ok = len(pairs) == len(actual)
    elif mode == "superset":
        ok = len(pairs) == len(reference)
    else:
        raise ValueError(f"Unknown trajectory match mode {mode!r}")
    return ok, details
