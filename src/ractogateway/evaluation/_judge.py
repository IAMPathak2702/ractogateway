"""LLM-as-judge adapter over any RactoGateway developer kit (or a plain callable).

``LLMJudge`` turns an instruction + payload into a parsed JSON object, with
retries on malformed output.  It accepts:

* any kit exposing ``chat(ChatConfig)`` / ``achat(ChatConfig)`` (OpenAI, Google,
  Anthropic, Bedrock, Ollama, HuggingFace, local kits), or
* a callable ``fn(prompt: str) -> str`` (sync or async) — handy for tests and
  for wiring any other client.

Judges run at temperature 0 and must answer with JSON only.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from ractogateway.evaluation._errors import JudgeError

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

_SYSTEM = (
    "You are a meticulous, impartial evaluator of AI system outputs. "
    "Follow the evaluation steps exactly, judge only from the material provided, "
    "never reward length or style unless asked, and answer with a single JSON value "
    "and nothing else."
)


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in *text* (tolerates code fences / prose)."""
    candidates = [m.group(1) for m in _JSON_BLOCK.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start, end = cand.find(opener), cand.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(cand[start : end + 1])
                except json.JSONDecodeError:
                    continue
    raise JudgeError(f"Judge output is not valid JSON: {text[:300]!r}")


class LLMJudge:
    """Ask an LLM for a JSON verdict.

    Parameters
    ----------
    llm:
        A developer kit (``chat``/``achat``) or ``Callable[[str], str | Awaitable[str]]``.
    max_retries:
        Extra attempts when the output is not valid JSON or fails *validate*.
    max_tokens:
        Response budget per judge call.
    """

    def __init__(self, llm: Any, *, max_retries: int = 2, max_tokens: int = 2048) -> None:
        if llm is None:
            raise JudgeError("An LLM (developer kit or callable) is required for this metric")
        self.llm = llm
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.calls = 0
        self.tokens = 0

    @staticmethod
    def build_prompt(instructions: str, payload: Mapping[str, Any], output_spec: str) -> str:
        parts = [instructions.strip(), ""]
        for key, value in payload.items():
            rendered = (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False, indent=1)
            )
            parts.append(f"### {key}\n{rendered}\n")
        parts.append(f"### Output format\n{output_spec.strip()}\nRespond with JSON only.")
        return "\n".join(parts)

    # ── raw calls ────────────────────────────────────────────────────────
    def _config(self, prompt: str) -> Any:
        from ractogateway._models.chat import ChatConfig
        from ractogateway.prompts.engine import RactoPrompt

        racto = RactoPrompt(
            role="You are an impartial evaluation judge.",
            aim=_SYSTEM,
            constraints=["Output a single valid JSON value only, with no surrounding prose."],
            tone="Precise and neutral.",
            output_format="JSON",
            anti_hallucination=False,
        )
        return ChatConfig(
            user_message=prompt, prompt=racto, temperature=0.0, max_tokens=self.max_tokens
        )

    def _track(self, response: Any) -> str:
        self.calls += 1
        usage = getattr(response, "usage", None) or {}
        if isinstance(usage, Mapping):
            self.tokens += int(usage.get("total_tokens") or 0) or int(
                (usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                + (usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            )
        content = getattr(response, "content", response)
        return "" if content is None else str(content)

    def complete(self, prompt: str) -> str:
        if hasattr(self.llm, "chat"):
            return self._track(self.llm.chat(self._config(prompt)))
        if callable(self.llm):
            out = self.llm(prompt)
            if inspect.isawaitable(out):
                close = getattr(out, "close", None)
                if callable(close):
                    close()  # avoid "coroutine was never awaited"
                raise JudgeError("Async judge callable used from a sync metric; use ascore()")
            return self._track(out)
        raise JudgeError(f"Unsupported judge object {type(self.llm).__name__}")

    async def acomplete(self, prompt: str) -> str:
        if hasattr(self.llm, "achat"):
            return self._track(await self.llm.achat(self._config(prompt)))
        if hasattr(self.llm, "chat"):
            return self._track(await asyncio.to_thread(self.llm.chat, self._config(prompt)))
        if callable(self.llm):
            out = self.llm(prompt)
            return self._track(await out if inspect.isawaitable(out) else out)
        raise JudgeError(f"Unsupported judge object {type(self.llm).__name__}")

    # ── JSON verdicts ────────────────────────────────────────────────────
    def ask_json(self, prompt: str, validate: Callable[[Any], Any] | None = None) -> Any:
        last: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                data = extract_json(self.complete(prompt))
                return validate(data) if validate else data
            except (JudgeError, ValueError, KeyError, TypeError) as exc:
                last = exc
        raise JudgeError(f"Judge failed after {self.max_retries + 1} attempts: {last}")

    async def aask_json(self, prompt: str, validate: Callable[[Any], Any] | None = None) -> Any:
        last: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                data = extract_json(await self.acomplete(prompt))
                return validate(data) if validate else data
            except (JudgeError, ValueError, KeyError, TypeError) as exc:
                last = exc
        raise JudgeError(f"Judge failed after {self.max_retries + 1} attempts: {last}")


EmbedFn = Callable[[list[str]], list[list[float]]]


def as_embed_fn(embedder: Any) -> EmbedFn:
    """Accept a ``BaseEmbedder`` (``.embed``) or a plain callable."""
    if embedder is None:
        raise JudgeError("An embedder is required for this metric")
    if hasattr(embedder, "embed"):
        return embedder.embed  # type: ignore[no-any-return]
    if callable(embedder):
        return embedder  # type: ignore[no-any-return]
    raise JudgeError(f"Unsupported embedder {type(embedder).__name__}")
