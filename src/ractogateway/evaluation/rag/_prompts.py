"""Judge prompts and output validators shared by the RAG metrics.

Every prompt asks for a ``reason`` *before* the verdict (CoT-before-verdict).
Validators coerce loosely formatted judge output and raise ``ValueError`` on
anything unusable, which makes :class:`LLMJudge` retry.  Out-of-range numbers
are clamped rather than rejected.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation.rag._flow import Ask

_TRUE = {"1", "yes", "y", "true", "supported", "entailed", "relevant", "attributed", "useful"}
_FALSE = {"0", "no", "n", "false", "unsupported", "not supported", "irrelevant", "contradicted"}
_IDK = {"idk", "unknown", "unsure", "not_enough_info", "not enough info", "neutral", "maybe"}

_LIST_KEYS = (
    "statements",
    "claims",
    "facts",
    "items",
    "sentences",
    "questions",
    "entities",
    "sub_requests",
    "verdicts",
    "results",
    "classifications",
    "scores",
    "output",
)


# ── coercion ──────────────────────────────────────────────────────────────
def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return min(hi, max(lo, value))


def to_number(value: Any) -> float:
    """Parse a judge number (``2``, ``"2"``, ``"2/3"``, ``True``)."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE:
            return 1.0
        if text in _FALSE:
            return 0.0
        m = re.match(r"^\s*(-?\d+(?:\.\d+)?)", text)
        if m:
            return float(m.group(1))
    raise ValueError(f"Not a number: {value!r}")


def to_binary(value: Any) -> int:
    """``0`` / ``1`` from bools, yes/no strings or numbers (clamped, >= 0.5 is 1)."""
    if isinstance(value, str) and value.strip().lower() in _IDK:
        return 0
    return int(clamp(to_number(value)) >= 0.5)


def to_ternary(value: Any) -> str:
    """``"yes"`` / ``"no"`` / ``"idk"`` (DeepEval-style verdicts)."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _IDK:
            return "idk"
        if text in _TRUE:
            return "yes"
        if text in _FALSE:
            return "no"
    return "yes" if to_binary(value) else "no"


def _as_list(data: Any) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, Mapping):
        for key in _LIST_KEYS:
            if isinstance(data.get(key), list):
                return list(data[key])
        lists = [v for v in data.values() if isinstance(v, list)]
        if len(lists) == 1:
            return list(lists[0])
    raise ValueError(f"Expected a JSON list, got {type(data).__name__}")


def _item_text(item: Any, keys: Sequence[str]) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        for key in keys:
            if isinstance(item.get(key), str):
                return str(item[key])
    raise ValueError(f"Cannot read text from {item!r}")


def _item_value(item: Any, keys: Sequence[str]) -> Any:
    if isinstance(item, Mapping):
        for key in keys:
            if key in item:
                return item[key]
        raise ValueError(f"None of {list(keys)} in {item!r}")
    return item


# ── validators ────────────────────────────────────────────────────────────
def v_strings(data: Any) -> list[str]:
    """A list of non-empty strings (statements, claims, questions, entities...)."""
    out = [
        _item_text(x, ("statement", "claim", "text", "fact", "entity", "name", "question"))
        for x in _as_list(data)
    ]
    return [s.strip() for s in out if s and s.strip()]


def v_verdicts(
    n: int,
    keys: Sequence[str] = ("verdict", "attributed", "supported", "score", "label"),
    coerce: Callable[[Any], Any] = to_binary,
) -> Callable[[Any], list[Any]]:
    """Exactly *n* per-item verdicts, coerced with *coerce*."""

    def check(data: Any) -> list[Any]:
        if (
            isinstance(data, Mapping)
            and n == 1
            and not any(isinstance(v, list) for v in data.values())
        ):
            items = [data]
        else:
            items = _as_list(data)
        if len(items) != n:
            raise ValueError(f"Expected {n} verdicts, got {len(items)}")
        return [coerce(_item_value(x, keys)) for x in items]

    return check


def v_scores(n: int, lo: float, hi: float, keys: Sequence[str] = ("score",)) -> Any:
    """Exactly *n* numeric scores clamped to ``[lo, hi]``."""
    return v_verdicts(n, (*keys, "verdict", "rating"), lambda x: clamp(to_number(x), lo, hi))


def v_single(keys: Sequence[str], coerce: Callable[[Any], Any] = to_binary) -> Any:
    """One verdict object ``{"reason": ..., "<key>": ...}``."""

    def check(data: Any) -> Any:
        if isinstance(data, list):
            if len(data) != 1:
                raise ValueError("Expected a single verdict")
            data = data[0]
        return coerce(_item_value(data, keys))

    return check


# ── reusable asks ─────────────────────────────────────────────────────────
def statements_ask(text: str, question: str | None = None, *, atomicity: str = "high") -> Ask:
    """Decompose *text* into atomic, self-contained statements."""
    detail = (
        "Split compound sentences so that every statement holds exactly one fact."
        if atomicity == "high"
        else "Keep each sentence's main fact together; do not over-split."
    )
    payload: dict[str, Any] = {}
    if question:
        payload["Question"] = question
    payload["Text"] = text
    prompt = LLMJudge.build_prompt(
        "Break the text below into a list of atomic, standalone factual statements. "
        "Resolve pronouns and references so each statement can be understood without the "
        f"others. {detail} Do not add information that is not in the text. Skip greetings, "
        "filler and questions. Keep the original language of the text.",
        payload,
        '{"statements": ["<statement 1>", "<statement 2>", ...]}',
    )
    return Ask(prompt, v_strings)


def nli_ask(premise: str, statements: Sequence[str], *, lenient: bool = False) -> Ask:
    """One verdict per statement: can it be directly inferred from *premise*?"""
    numbered = [f"{i + 1}. {s}" for i, s in enumerate(statements)]
    if lenient:
        rule = (
            'Answer "yes" if the context supports the statement, "no" if the context '
            'contradicts it, and "idk" if the context neither supports nor contradicts it.'
        )
        spec = '{"verdicts": [{"statement": "...", "reason": "...", "verdict": "yes|no|idk"}]}'
        coerce: Callable[[Any], Any] = to_ternary
    else:
        rule = (
            "Return verdict 1 only if the statement can be directly inferred from the "
            "context; return 0 if it cannot, if it is only partially supported, or if the "
            "context is silent about it."
        )
        spec = '{"verdicts": [{"statement": "...", "reason": "...", "verdict": 0 or 1}]}'
        coerce = to_binary
    prompt = LLMJudge.build_prompt(
        "Your task is natural-language inference. For each numbered statement decide "
        f"whether it is entailed by the context. {rule} Give a short reason before each "
        f"verdict. Return exactly {len(statements)} verdicts, in the same order.",
        {"Context": premise, "Statements": "\n".join(numbered)},
        spec,
    )
    return Ask(prompt, v_verdicts(len(statements), coerce=coerce))


def join_contexts(contexts: Sequence[str]) -> str:
    if not contexts:
        return "(no context)"
    return "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
