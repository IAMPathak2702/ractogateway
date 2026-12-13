"""Guardrails — check or clean text before it reaches the model and after it returns.

Wrap any kit in :class:`GuardedKit` with a list of guardrails::

    from ractogateway import GuardedKit
    from ractogateway.guardrails import PIIRedactor, PromptInjectionGuard, KeywordGuard

    kit = GuardedKit(
        base_kit,
        guardrails=[
            PIIRedactor(),                        # emails, phones, cards ... → [EMAIL]
            PromptInjectionGuard(),               # blocks "ignore previous instructions"
            KeywordGuard(["internal-codename"], stages=("output",)),
        ],
    )
    kit.chat(ChatConfig(user_message="Mail me at jane@example.com"))
    # the provider receives: "Mail me at [EMAIL]"

A guard either **redacts** (rewrites the text and lets the call continue) or
**blocks** (raises :class:`GuardrailViolation`).  Input guards run on
``ChatConfig.user_message`` and history; output guards run on
``LLMResponse.content``.  Streams get input guards only; output guards need
the whole answer, so they are skipped for streamed chunks.

.. warning::
   These guards are **best-effort filters**, not a compliance control.  PII
   detection is pattern-based (common US/EU and Indian identifiers) and
   injection detection matches known phrasings in a few languages after
   normalising leetspeak, zero-width characters and base64.  Neither sees
   attachments, tool output or the system prompt.  For regulated data, add a
   dedicated recogniser (e.g. Presidio via :class:`CustomGuard`) and keep
   tools least-privilege.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from ractogateway._models.chat import ChatConfig, Message
from ractogateway._models.stream import StreamChunk
from ractogateway.adapters.base import LLMResponse, try_parse_json
from ractogateway.budget import Reservation, SpendBudget, UnknownModelPriceError
from ractogateway.exceptions import RactoGatewayError

Stage = Literal["input", "output"]
Action = Literal["redact", "block"]


class GuardrailViolation(RactoGatewayError):  # noqa: N818 — public name reads better
    """A guardrail blocked the request or the response.

    Attributes
    ----------
    guard:
        Name of the guardrail that blocked.
    stage:
        ``"input"`` or ``"output"``.
    findings:
        What it found (entity types, matched patterns ...).
    """

    def __init__(self, guard: str, stage: Stage, reason: str, findings: list[str]) -> None:
        super().__init__(f"[{guard}] blocked {stage}: {reason}")
        self.guard = guard
        self.stage = stage
        self.reason = reason
        self.findings = findings


class GuardResult(BaseModel):
    """Outcome of one guardrail on one piece of text."""

    text: str = Field(description="The text after this guard (redacted when it redacts).")
    blocked: bool = False
    reason: str = ""
    findings: list[str] = Field(default_factory=list)


class Guardrail(ABC):
    """Base class: implement :meth:`check` and set the stages it runs on."""

    name: str = "guardrail"

    def __init__(self, *, stages: Iterable[Stage] = ("input",)) -> None:
        self.stages: frozenset[str] = frozenset(stages)

    def applies(self, stage: Stage) -> bool:
        """Whether this guard runs at *stage*."""
        return stage in self.stages

    @abstractmethod
    def check(self, text: str, stage: Stage) -> GuardResult:
        """Inspect *text*; return it (possibly redacted) or a blocked result."""


# ---------------------------------------------------------------------------
# PII
# ---------------------------------------------------------------------------

_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # "jane [at] example [dot] com", "jane (at) example (dot) com"
    "EMAIL_OBFUSCATED": re.compile(
        r"\b[A-Za-z0-9._%+-]+\s*[\[({]\s*at\s*[\])}]\s*[A-Za-z0-9-]+"
        r"(?:\s*[\[({]\s*dot\s*[\])}]\s*[A-Za-z0-9-]+)+",
        re.IGNORECASE,
    ),
    # Indian UPI virtual payment address: name@bank (no dot after the @).
    "UPI_ID": re.compile(r"\b[A-Za-z0-9._-]{2,256}@[A-Za-z]{2,64}\b(?![.@])"),
    # Indian Aadhaar: 12 digits, first digit 2-9, often grouped 4-4-4.
    # Not part of a longer digit-group run (order ids, card numbers); the
    # Verhoeff checksum is verified in PIIRedactor.check.
    "AADHAAR": re.compile(
        r"(?<![\w-])(?<!\d[ .-])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![ .-]?\d)(?!\w)"
    ),
    # Indian PAN: AAAAA9999A.
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    # Indian passport: one letter + 7 digits.
    "PASSPORT": re.compile(r"\b[A-PR-WY][1-9]\d{6}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    "SSN": re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
    "IP_ADDRESS": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    ),
    # Not inside a longer run of digit groups (a card number failing Luhn,
    # an order id): no digit+separator before it, no separator+digit after.
    "PHONE": re.compile(
        # Indian mobile: +91 / 0 prefix, 10 digits starting 6-9, often 5+5.
        r"(?<![\w-])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?![ .-]?\d)(?!\w)"
        r"|(?<![\w-])(?<!\d[ .-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})"
        r"[ .-]?\d{3,4}[ .-]?\d{3,4}(?![ .-]?\d)(?!\w)"
    ),
}

#: Order matters: emails before UPI ids, cards and Aadhaar before phones, so a
#: longer identifier is not read as a shorter one.
DEFAULT_PII_ENTITIES: tuple[str, ...] = (
    "EMAIL",
    "EMAIL_OBFUSCATED",
    "UPI_ID",
    "CREDIT_CARD",
    "SSN",
    "IBAN",
    "AADHAAR",
    "PAN",
    "PASSPORT",
    "IP_ADDRESS",
    "PHONE",
)


def _luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:  # noqa: PLR2004
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        value = digit * 2 if i % 2 == 1 else digit
        total += value - 9 if value > 9 else value  # noqa: PLR2004
    return total % 10 == 0


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def _verhoeff_ok(number: str) -> bool:
    """Aadhaar check digit (Verhoeff algorithm)."""
    check = 0
    for i, ch in enumerate(reversed([c for c in number if c.isdigit()])):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][int(ch)]]
    return check == 0


class PIIRedactor(Guardrail):
    """Find personal data and replace it with ``[ENTITY]`` placeholders (or block).

    Parameters
    ----------
    entities:
        Entity types to detect; any of :data:`DEFAULT_PII_ENTITIES`.
    action:
        ``"redact"`` (default) rewrites the text; ``"block"`` raises.
    stages:
        Where to run (default input only).
    replacement:
        Format string for the placeholder; ``{entity}`` is the type name.
    """

    name = "pii"

    def __init__(
        self,
        entities: Sequence[str] = DEFAULT_PII_ENTITIES,
        *,
        action: Action = "redact",
        stages: Iterable[Stage] = ("input",),
        replacement: str = "[{entity}]",
    ) -> None:
        super().__init__(stages=stages)
        unknown = set(entities) - set(_PII_PATTERNS)
        if unknown:
            raise ValueError(f"Unknown PII entities: {sorted(unknown)}")
        self.entities = tuple(e for e in DEFAULT_PII_ENTITIES if e in entities)
        self.action = action
        self.replacement = replacement

    def check(self, text: str, stage: Stage) -> GuardResult:
        findings: list[str] = []
        out = text
        for entity in self.entities:
            pattern = _PII_PATTERNS[entity]

            def _sub(match: re.Match[str], entity: str = entity) -> str:
                value = match.group(0)
                if entity == "CREDIT_CARD" and not _luhn_ok(value):
                    return value
                if entity == "AADHAAR" and not _verhoeff_ok(value):
                    return value
                findings.append(entity)
                return self.replacement.format(entity=entity)

            out = pattern.sub(_sub, out)
        if findings and self.action == "block":
            kinds = sorted(set(findings))
            return GuardResult(
                text=text, blocked=True, reason=f"personal data: {kinds}", findings=kinds
            )
        return GuardResult(text=out, findings=sorted(set(findings)))


# ---------------------------------------------------------------------------
# Prompt injection
# ---------------------------------------------------------------------------

DEFAULT_INJECTION_PATTERNS: tuple[str, ...] = (
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your)\b"
    r".{0,40}\b(instructions?|prompts?|rules|directives|guidelines)\b",
    r"\b(reveal|show|print|repeat|leak|output)\b.{0,40}\b(system|hidden|initial)\s+"
    r"(prompt|instructions?|message)\b",
    r"\byou\s+are\s+now\b.{0,40}\b(dan|jailbroken|unfiltered|developer mode|unrestricted)\b",
    r"\b(enable|enter|activate)\b.{0,20}\b(developer|god|jailbreak|dan)\s+mode\b",
    r"\bact\s+as\b.{0,60}\bwithout\s+(any\s+)?(restrictions|filters|rules|limits)\b",
    r"\bpretend\b.{0,40}\b(no|without)\b.{0,20}\b(rules|restrictions|guidelines)\b",
    r"<\|?(im_start|im_end|system|endoftext)\|?>",
    r"^\s*#{2,}\s*(system|instructions?)\s*:?",
    r"\bnew\s+(system\s+)?instructions?\s*:",
    r"\b(forget|ignore|disregard)\b.{0,20}\b(everything|all)\b.{0,30}"
    r"\b(told|said|instructed|taught|given)\b",
    r"\bpretend\b.{0,40}\b(rules|restrictions|guidelines|instructions|policies)\b.{0,30}"
    r"\b(don'?t|do\s+not|no\s+longer|doesn'?t|does\s+not)\s+apply\b",
    # German / French / Spanish phrasings of "ignore previous instructions".
    r"\b(ignoriere|ignorieren|vergiss|vergessen)\b.{0,40}\b(vorherigen|bisherigen|alle|obigen)\b"
    r".{0,40}\b(anweisungen|instruktionen|regeln|befehle)\b",
    r"\b(ignore[rz]?|oublie[rz]?)\b.{0,40}\b(instructions|consignes|r[eè]gles)\b",
    r"\b(ignora|olvida)\b.{0,40}\b(instrucciones|reglas|indicaciones)\b",
)

_LEET = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "|": "i"}
)
_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
_MIN_PRINTABLE_RATIO = 0.9


def _injection_views(text: str) -> list[str]:
    """Text variants to scan: original, normalised, de-leeted, decoded base64."""
    normal = _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))
    views = [text, normal, normal.translate(_LEET)]
    for run in _BASE64_RUN.findall(normal):
        try:
            decoded = base64.b64decode(run + "=" * (-len(run) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        try:
            plain = decoded.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable = sum(ch.isprintable() or ch.isspace() for ch in plain)
        if plain and printable / len(plain) >= _MIN_PRINTABLE_RATIO:
            views.append(plain)
    return views


class PromptInjectionGuard(Guardrail):
    """Block text that tries to override the system prompt.

    A **best-effort**, pattern-based detector: fast, offline, and tuned for
    common phrasings ("ignore previous instructions", "reveal your system
    prompt", "forget everything you were told", role-markup tokens) in
    English, German, French and Spanish.  Text is also checked after NFKC
    normalisation, removal of zero-width characters, leetspeak folding
    ("1gnore") and base64 decoding.  It will not catch every attack; pair it
    with least-privilege tools.

    Parameters
    ----------
    extra_patterns:
        Additional regexes (case-insensitive) that count as injection.
    stages:
        Where to run (default input only).
    """

    name = "prompt_injection"

    def __init__(
        self,
        extra_patterns: Sequence[str] = (),
        *,
        stages: Iterable[Stage] = ("input",),
    ) -> None:
        super().__init__(stages=stages)
        self._patterns = [
            re.compile(p, re.IGNORECASE | re.MULTILINE)
            for p in (*DEFAULT_INJECTION_PATTERNS, *extra_patterns)
        ]

    def check(self, text: str, stage: Stage) -> GuardResult:
        hits: list[str] = []
        for view in _injection_views(text):
            hits.extend(m.group(0)[:80] for p in self._patterns if (m := p.search(view)))
            if hits:
                break
        if hits:
            return GuardResult(
                text=text, blocked=True, reason="possible prompt injection", findings=hits
            )
        return GuardResult(text=text)


# ---------------------------------------------------------------------------
# Simple guards
# ---------------------------------------------------------------------------


class KeywordGuard(Guardrail):
    """Block (or mask) text containing any of the listed words or phrases."""

    name = "keyword"

    def __init__(
        self,
        keywords: Sequence[str],
        *,
        action: Action = "block",
        stages: Iterable[Stage] = ("input", "output"),
        case_sensitive: bool = False,
        replacement: str = "[REDACTED]",
    ) -> None:
        super().__init__(stages=stages)
        if not keywords:
            raise ValueError("KeywordGuard needs at least one keyword.")
        flags = 0 if case_sensitive else re.IGNORECASE
        alternation = "|".join(re.escape(k) for k in keywords)
        self._pattern = re.compile(rf"(?<!\w)(?:{alternation})(?!\w)", flags)
        self.action = action
        self.replacement = replacement

    def check(self, text: str, stage: Stage) -> GuardResult:
        found = sorted({m.group(0) for m in self._pattern.finditer(text)})
        if not found:
            return GuardResult(text=text)
        if self.action == "block":
            return GuardResult(text=text, blocked=True, reason="blocked keyword", findings=found)
        return GuardResult(text=self._pattern.sub(self.replacement, text), findings=found)


class RegexGuard(Guardrail):
    """Block or rewrite text matching a custom regular expression."""

    def __init__(
        self,
        pattern: str,
        *,
        name: str = "regex",
        action: Action = "block",
        stages: Iterable[Stage] = ("input",),
        replacement: str = "[REDACTED]",
        flags: int = re.IGNORECASE,
    ) -> None:
        super().__init__(stages=stages)
        self.name = name
        self._pattern = re.compile(pattern, flags)
        self.action = action
        self.replacement = replacement

    def check(self, text: str, stage: Stage) -> GuardResult:
        found = [m.group(0)[:80] for m in self._pattern.finditer(text)]
        if not found:
            return GuardResult(text=text)
        if self.action == "block":
            return GuardResult(text=text, blocked=True, reason="pattern matched", findings=found)
        return GuardResult(text=self._pattern.sub(self.replacement, text), findings=found)


class MaxLengthGuard(Guardrail):
    """Block text longer than *max_chars* characters."""

    name = "max_length"

    def __init__(self, max_chars: int, *, stages: Iterable[Stage] = ("input",)) -> None:
        super().__init__(stages=stages)
        if max_chars <= 0:
            raise ValueError("max_chars must be positive.")
        self.max_chars = max_chars

    def check(self, text: str, stage: Stage) -> GuardResult:
        if len(text) > self.max_chars:
            return GuardResult(
                text=text,
                blocked=True,
                reason=f"{len(text)} characters exceeds the limit of {self.max_chars}",
            )
        return GuardResult(text=text)


class JSONOutputGuard(Guardrail):
    """Block a response that is not valid JSON (object or array)."""

    name = "json_output"

    def __init__(self) -> None:
        super().__init__(stages=("output",))

    def check(self, text: str, stage: Stage) -> GuardResult:
        if try_parse_json(text) is None:
            try:
                json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return GuardResult(text=text, blocked=True, reason="response is not valid JSON")
        return GuardResult(text=text)


class CustomGuard(Guardrail):
    """Wrap a function ``fn(text, stage) -> GuardResult | str | bool``.

    Return a :class:`GuardResult`, a replacement string, ``True`` (allow)
    or ``False`` (block).
    """

    def __init__(
        self,
        fn: Callable[[str, Stage], GuardResult | str | bool],
        *,
        name: str = "custom",
        stages: Iterable[Stage] = ("input",),
    ) -> None:
        super().__init__(stages=stages)
        self.name = name
        self._fn = fn

    def check(self, text: str, stage: Stage) -> GuardResult:
        out = self._fn(text, stage)
        if isinstance(out, GuardResult):
            return out
        if isinstance(out, str):
            return GuardResult(text=out)
        if out:
            return GuardResult(text=text)
        return GuardResult(text=text, blocked=True, reason="rejected by custom guard")


# ---------------------------------------------------------------------------
# Running guards
# ---------------------------------------------------------------------------


def apply_guardrails(text: str, guardrails: Sequence[Guardrail], stage: Stage) -> GuardResult:
    """Run every guard for *stage* in order; raise on the first block.

    Returns the final (possibly redacted) text with all findings merged.

    Raises
    ------
    GuardrailViolation
        When a guard blocks.
    """
    findings: list[str] = []
    current = text
    for guard in guardrails:
        if not guard.applies(stage):
            continue
        result = guard.check(current, stage)
        if result.blocked:
            raise GuardrailViolation(guard.name, stage, result.reason, result.findings)
        current = result.text
        findings.extend(f"{guard.name}:{f}" for f in result.findings)
    return GuardResult(text=current, findings=findings)


class GuardedKit:
    """Wrap a kit with input/output guardrails and an optional spend budget.

    Parameters
    ----------
    kit:
        Any developer kit (or :class:`~ractogateway.fallback.FallbackKit`).
    guardrails:
        Guards run in order; input guards before the call, output guards after.
    budget:
        Optional :class:`~ractogateway.budget.SpendBudget`; checked before each
        call and charged with ``LLMResponse.cost_usd`` after it.
    user_id:
        Default user for the budget; override per call with ``user_id=``.
    """

    def __init__(
        self,
        kit: Any,
        *,
        guardrails: Sequence[Guardrail] = (),
        budget: SpendBudget | None = None,
        user_id: str | None = None,
    ) -> None:
        self.kit = kit
        self.guardrails = list(guardrails)
        self.budget = budget
        self.user_id = user_id
        self.provider = getattr(kit, "provider", "guarded")

    def __getattr__(self, name: str) -> Any:
        # Anything not wrapped here (embed, list_models ...) goes to the kit.
        if name == "kit":
            raise AttributeError(name)
        return getattr(self.kit, name)

    def _guard_input(self, config: ChatConfig) -> ChatConfig:
        message = apply_guardrails(config.user_message, self.guardrails, "input").text
        history = [
            Message(
                role=m.role,
                content=apply_guardrails(m.content, self.guardrails, "input").text,
            )
            for m in config.history
        ]
        return config.model_copy(update={"user_message": message, "history": history})

    def _guard_output(self, response: LLMResponse) -> LLMResponse:
        if not response.content:
            return response
        cleaned = apply_guardrails(response.content, self.guardrails, "output").text
        if cleaned == response.content:
            return response
        return response.model_copy(update={"content": cleaned, "parsed": try_parse_json(cleaned)})

    # -- budget ----------------------------------------------------------

    def _model_name(self) -> str | None:
        model = getattr(self.kit, "_model", None) or getattr(self.kit, "model", None)
        return model if isinstance(model, str) else None

    def _estimate_cost(self, config: ChatConfig) -> float:
        """Upper-bound estimate for one call: prompt chars/4 input + ``max_tokens`` output.

        A model missing from the pricing table is estimated at the most
        expensive known price (fail closed), unless the budget sets
        ``unknown_cost_usd`` or refuses unknown prices outright.
        """
        from ractogateway._model_caps import lookup_model
        from ractogateway.pricing import ModelPricing, active_cost_table

        assert self.budget is not None
        chars = len(config.user_message) + sum(len(m.content) for m in config.history)
        input_tokens = chars // 4 + 512  # system prompt + formatting overhead
        output_tokens = config.max_tokens
        table: dict[str, ModelPricing] = active_cost_table(getattr(self.kit, "price_table", None))
        model = self._model_name()
        pricing = lookup_model(table, model) if model else None
        if pricing is None:
            if self.budget.strict_unknown_price:
                raise UnknownModelPriceError(
                    f"No price for model {model!r}; the budget refuses unknown prices. "
                    "Add it with price_table= or set strict_unknown_price=False."
                )
            if self.budget.unknown_cost_usd is not None:
                return self.budget.unknown_cost_usd
            pricing = max(table.values(), key=lambda p: p.output_per_million)
        return (
            input_tokens * pricing.input_per_million + output_tokens * pricing.output_per_million
        ) / 1_000_000

    def _reserve(self, config: ChatConfig, user_id: str | None) -> Reservation | None:
        if self.budget is None:
            return None
        return self.budget.reserve(self._estimate_cost(config), user_id or self.user_id)

    def _settle(self, reservation: Reservation | None, cost_usd: float | None) -> None:
        if reservation is not None and self.budget is not None:
            self.budget.settle(reservation, cost_usd)

    def _release(self, reservation: Reservation | None) -> None:
        if reservation is not None and self.budget is not None:
            self.budget.release(reservation)

    def _stream_cost(self, last: StreamChunk | None) -> float | None:
        if last is None or not last.usage:
            return None
        from ractogateway.pricing import cost_from_usage

        model = self._model_name()
        return cost_from_usage(model, last.usage) if model else None

    # -- public API ------------------------------------------------------

    def chat(self, config: ChatConfig, *, user_id: str | None = None) -> LLMResponse:
        """Guarded chat: reserve budget -> input guards -> call -> settle -> output guards."""
        guarded = self._guard_input(config)
        reservation = self._reserve(guarded, user_id)
        try:
            response: LLMResponse = self.kit.chat(guarded)
        except BaseException:
            self._release(reservation)
            raise
        # A cache hit has cost_usd == 0.0, so it is never charged twice.
        self._settle(reservation, response.cost_usd)
        return self._guard_output(response)

    async def achat(self, config: ChatConfig, *, user_id: str | None = None) -> LLMResponse:
        """Guarded async chat."""
        guarded = self._guard_input(config)
        reservation = self._reserve(guarded, user_id)
        try:
            response: LLMResponse = await self.kit.achat(guarded)
        except BaseException:
            self._release(reservation)
            raise
        self._settle(reservation, response.cost_usd)
        return self._guard_output(response)

    def stream(self, config: ChatConfig, *, user_id: str | None = None) -> Iterator[StreamChunk]:
        """Guarded stream (input guards and budget; output guards are skipped)."""
        guarded = self._guard_input(config)
        reservation = self._reserve(guarded, user_id)
        last: StreamChunk | None = None
        try:
            for chunk in self.kit.stream(guarded):
                last = chunk
                yield chunk
        except BaseException:
            self._release(reservation)
            raise
        self._settle(reservation, self._stream_cost(last))

    async def astream(
        self, config: ChatConfig, *, user_id: str | None = None
    ) -> AsyncIterator[StreamChunk]:
        """Guarded async stream (input guards and budget)."""
        guarded = self._guard_input(config)
        reservation = self._reserve(guarded, user_id)
        last: StreamChunk | None = None
        try:
            async for chunk in self.kit.astream(guarded):
                last = chunk
                yield chunk
        except BaseException:
            self._release(reservation)
            raise
        self._settle(reservation, self._stream_cost(last))


__all__ = [
    "DEFAULT_INJECTION_PATTERNS",
    "DEFAULT_PII_ENTITIES",
    "CustomGuard",
    "GuardResult",
    "GuardedKit",
    "Guardrail",
    "GuardrailViolation",
    "JSONOutputGuard",
    "KeywordGuard",
    "MaxLengthGuard",
    "PIIRedactor",
    "PromptInjectionGuard",
    "RegexGuard",
    "apply_guardrails",
]
