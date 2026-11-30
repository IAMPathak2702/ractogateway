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
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from ractogateway._models.chat import ChatConfig, Message
from ractogateway._models.stream import StreamChunk
from ractogateway.adapters.base import LLMResponse, try_parse_json
from ractogateway.budget import SpendBudget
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
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    "SSN": re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
    "IP_ADDRESS": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    ),
    # Not inside a longer run of digit groups (a card number failing Luhn,
    # an order id): no digit+separator before it, no separator+digit after.
    "PHONE": re.compile(
        r"(?<![\w-])(?<!\d[ .-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})"
        r"[ .-]?\d{3,4}[ .-]?\d{3,4}(?![ .-]?\d)(?!\w)"
    ),
}

#: Order matters: cards before phones so a card number is not read as a phone.
DEFAULT_PII_ENTITIES: tuple[str, ...] = (
    "EMAIL",
    "CREDIT_CARD",
    "SSN",
    "IBAN",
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
)


class PromptInjectionGuard(Guardrail):
    """Block text that tries to override the system prompt.

    A pattern-based detector: fast, offline, and tuned for the common
    phrasings ("ignore previous instructions", "reveal your system prompt",
    role-markup tokens).  It will not catch every attack; pair it with
    least-privilege tools.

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
        hits = [m.group(0)[:80] for p in self._patterns if (m := p.search(text))]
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

    def _before(self, config: ChatConfig, user_id: str | None) -> ChatConfig:
        if self.budget is not None:
            self.budget.check(user_id or self.user_id)
        return self._guard_input(config)

    def _after(self, response: LLMResponse, user_id: str | None) -> LLMResponse:
        if self.budget is not None:
            self.budget.record(response.cost_usd, user_id or self.user_id)
        return self._guard_output(response)

    def chat(self, config: ChatConfig, *, user_id: str | None = None) -> LLMResponse:
        """Guarded chat."""
        response: LLMResponse = self.kit.chat(self._before(config, user_id))
        return self._after(response, user_id)

    async def achat(self, config: ChatConfig, *, user_id: str | None = None) -> LLMResponse:
        """Guarded async chat."""
        response: LLMResponse = await self.kit.achat(self._before(config, user_id))
        return self._after(response, user_id)

    def stream(self, config: ChatConfig, *, user_id: str | None = None) -> Iterator[StreamChunk]:
        """Guarded stream (input guards and budget check; output guards are skipped)."""
        yield from self.kit.stream(self._before(config, user_id))

    async def astream(
        self, config: ChatConfig, *, user_id: str | None = None
    ) -> AsyncIterator[StreamChunk]:
        """Guarded async stream (input guards and budget check)."""
        async for chunk in self.kit.astream(self._before(config, user_id)):
            yield chunk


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
