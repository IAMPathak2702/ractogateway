"""Normalised agent traces: :class:`ToolCall` + :class:`Trajectory` and converters.

Every agent metric works on a :class:`Trajectory`, whatever produced it:

* RactoGateway :class:`~ractogateway.pipelines.agent.AgentResult` / ``AgentStep``
  (``from_agent_result``) and ``LLMResponse`` (``from_llm_response``, e.g. MCPAgent)
* OpenAI chat messages — assistant ``tool_calls`` (arguments as JSON strings) + ``tool``
  messages, and the legacy ``function_call`` form (``from_openai_messages``)
* Anthropic ``tool_use`` / ``tool_result`` content blocks (``from_anthropic_messages``)
* LangChain / LangGraph / agentevals message lists and graph trajectories
  (``from_langgraph``)
* plain call dicts as stored in ``GoldenSample.tool_calls`` (``from_tool_calls``)

:meth:`Trajectory.coerce` auto-detects all of the above.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from ractogateway.evaluation._dataset import GoldenSample

_ERROR_PREFIXES = ("error", "exception", "traceback")


def _as_dict(obj: Any) -> dict[str, Any]:
    """Best-effort conversion of SDK objects / pydantic models / dicts to a plain dict."""
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        dumped = obj.model_dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return {"value": obj}


def parse_args(raw: Any) -> dict[str, Any]:
    """Tool arguments as a dict — JSON strings are decoded, scalars wrapped as ``input``."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        text = raw.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"input": raw}
        return parse_args(parsed) if isinstance(parsed, Mapping) else {"input": parsed}
    if hasattr(raw, "model_dump"):
        return parse_args(raw.model_dump())
    return {"input": raw}


def looks_like_error(result: Any) -> str | None:
    """Return an error message when a tool *result* signals failure, else ``None``."""
    if result is None:
        return None
    if isinstance(result, Mapping):
        if result.get("is_error") is True or result.get("isError") is True:
            return str(result.get("content") or result.get("error") or "tool error")
        if result.get("error"):
            return str(result["error"])
        for key in ("status", "status_code", "statusCode"):
            status = result.get(key)
            if isinstance(status, int) and not isinstance(status, bool) and status >= 400:
                return f"HTTP {status}"
            if isinstance(status, str) and status.lower() in ("error", "failed", "failure"):
                return str(result.get("message") or status)
        return None
    if isinstance(result, BaseException):
        return f"{type(result).__name__}: {result}"
    text = str(result).lstrip()
    if text.lower().startswith(_ERROR_PREFIXES):
        return text[:500]
    return None


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for block in content:
            b = _as_dict(block) if not isinstance(block, str) else {"text": block}
            if b.get("type") in (None, "text", "output_text") and "text" in b:
                parts.append(str(b["text"]))
            elif "content" in b:
                parts.append(_content_text(b["content"]))
        return "\n".join(p for p in parts if p)
    if isinstance(content, Mapping):
        return str(content.get("text") or content.get("content") or json.dumps(content))
    return str(content)


class ToolCall(BaseModel):
    """One tool invocation, normalised across agent frameworks."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None
    latency_ms: float | None = None
    step: int | None = None
    id: str | None = None
    agent: str | None = None
    thought: str | None = None

    @property
    def failed(self) -> bool:
        return self.error is not None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | Any, *, step: int | None = None) -> ToolCall:
        """Parse any common call-dict shape (OpenAI, Anthropic, LangChain, AgentStep, ...)."""
        if isinstance(data, ToolCall):
            return data
        d = _as_dict(data)
        fn = d.get("function")
        if isinstance(fn, Mapping) or hasattr(fn, "name"):
            fd = _as_dict(fn)
            name = str(fd.get("name") or "")
            args = parse_args(fd.get("arguments", fd.get("args")))
        else:
            name = str(
                next(
                    (
                        d[k]
                        for k in ("name", "tool_name", "tool", "function_name", "action")
                        if d.get(k)
                    ),
                    "",
                )
            )
            raw_args = next(
                (
                    d[k]
                    for k in (
                        "args", "arguments", "input", "tool_input", "parameters", "params",
                        "kwargs", "action_input",
                    )
                    if k in d
                ),
                None,
            )  # fmt: skip
            args = parse_args(raw_args)
        result = next(
            (
                d[k]
                for k in ("result", "output", "observation", "response", "return", "content")
                if k in d and d[k] is not None
            ),
            None,
        )
        error = d.get("error")
        error_text = str(error) if error not in (None, "", False) else looks_like_error(result)
        if d.get("is_error") is True and error_text is None:
            error_text = _content_text(result) or "tool error"
        latency = next(
            (d[k] for k in ("latency_ms", "duration_ms", "elapsed_ms") if d.get(k) is not None),
            None,
        )
        step_val = next(
            (d[k] for k in ("step", "step_num", "index") if isinstance(d.get(k), int)), step
        )
        call_id = d.get("id") or d.get("tool_call_id") or d.get("call_id")
        agent = d.get("agent") or d.get("agent_name") or d.get("sender")
        thought = d.get("thought") or d.get("reasoning")
        return cls(
            name=name,
            args=args,
            result=result,
            error=error_text,
            latency_ms=float(latency) if latency is not None else None,
            step=step_val,
            id=str(call_id) if call_id else None,
            agent=str(agent) if agent else None,
            thought=str(thought) if thought else None,
        )


class Trajectory(BaseModel):
    """A full agent run: ordered tool calls + outcome + accounting."""

    calls: list[ToolCall] = Field(default_factory=list)
    final_answer: str | None = None
    stop_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None
    latency_ms: float | None = None
    n_llm_calls: int | None = None
    thoughts: list[str] = Field(default_factory=list)
    messages: list[dict[str, Any]] | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    # ── derived ──────────────────────────────────────────────────────────
    @property
    def names(self) -> list[str]:
        return [c.name for c in self.calls]

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def finished(self) -> bool | None:
        """``True`` when the run completed normally, ``None`` when unknown."""
        if self.stop_reason is not None:
            return self.stop_reason.lower() in ("finished", "stop", "end_turn", "completed")
        if self.error is not None:
            return False
        if self.final_answer:
            return True
        return None

    @property
    def tokens(self) -> int | None:
        if self.total_tokens is not None:
            return self.total_tokens
        if self.input_tokens is None and self.output_tokens is None:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)

    def to_tool_call_dicts(self) -> list[dict[str, Any]]:
        return [c.model_dump(exclude_none=True) for c in self.calls]

    # ── converters ───────────────────────────────────────────────────────
    @classmethod
    def from_tool_calls(cls, calls: Sequence[Any], **fields: Any) -> Trajectory:
        """Plain call dicts / ``ToolCall`` objects / ``AgentStep`` dicts."""
        out: list[ToolCall] = []
        thoughts: list[str] = []
        for i, raw in enumerate(calls):
            d = raw if isinstance(raw, ToolCall) else _as_dict(raw)
            if isinstance(d, Mapping) and d.get("is_finish"):
                if d.get("thought"):
                    thoughts.append(str(d["thought"]))
                if "final_answer" not in fields:
                    args = parse_args(d.get("tool_input"))
                    answer = args.get("answer") or args.get("final_answer")
                    if answer is not None:
                        fields["final_answer"] = str(answer)
                continue
            call = ToolCall.from_dict(d, step=i + 1)
            if call.thought:
                thoughts.append(call.thought)
            out.append(call)
        fields.setdefault("thoughts", thoughts)
        return cls(calls=out, **fields)

    @classmethod
    def from_agent_result(cls, result: Any) -> Trajectory:
        """Convert a RactoGateway ``AgentResult`` (``AgentPipeline.run``)."""
        steps = list(getattr(result, "steps", []) or [])
        usage = getattr(result, "usage", None)
        stop = getattr(result, "stop_reason", None)
        stop_text = getattr(stop, "value", stop)
        calls: list[ToolCall] = []
        thoughts: list[str] = []
        for s in steps:
            if getattr(s, "thought", None):
                thoughts.append(str(s.thought))
            if getattr(s, "is_finish", False):
                continue
            obs = getattr(s, "observation", "")
            calls.append(
                ToolCall(
                    name=str(s.tool_name),
                    args=dict(getattr(s, "tool_input", {}) or {}),
                    result=obs,
                    error=looks_like_error(obs),
                    latency_ms=float(getattr(s, "duration_ms", 0.0) or 0.0),
                    step=int(getattr(s, "step_num", len(calls) + 1)),
                    thought=getattr(s, "thought", None),
                )
            )
        return cls(
            calls=calls,
            final_answer=getattr(result, "final_answer", None),
            stop_reason=str(stop_text) if stop_text is not None else None,
            input_tokens=getattr(usage, "total_input_tokens", None),
            output_tokens=getattr(usage, "total_output_tokens", None),
            n_llm_calls=getattr(usage, "steps_taken", None),
            thoughts=thoughts,
            error=getattr(result, "error", None),
            metadata={"goal": getattr(result, "goal", None)},
        )

    @classmethod
    def from_llm_response(cls, response: Any) -> Trajectory:
        """Convert an ``LLMResponse`` (requested tool calls + final content)."""
        calls = [
            ToolCall(
                name=str(tc.name), args=dict(tc.arguments), id=getattr(tc, "id", None) or None
            )
            for tc in (getattr(response, "tool_calls", None) or [])
        ]
        usage = getattr(response, "usage", None) or {}
        finish = getattr(response, "finish_reason", None)
        finish_text = getattr(finish, "value", finish)
        stop = "finished" if finish_text in ("stop", None) else str(finish_text)
        return cls(
            calls=calls,
            final_answer=getattr(response, "content", None),
            stop_reason=stop,
            input_tokens=usage.get("prompt_tokens") or usage.get("input_tokens"),
            output_tokens=usage.get("completion_tokens") or usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
            thoughts=[t] if (t := getattr(response, "thinking", None)) else [],
        )

    @classmethod
    def from_openai_messages(cls, messages: Sequence[Any], **fields: Any) -> Trajectory:
        """OpenAI / LangChain-dict / agentevals message lists."""
        msgs = [_normalise_message(m) for m in messages]
        calls: list[ToolCall] = []
        by_id: dict[str, ToolCall] = {}
        thoughts: list[str] = []
        final: str | None = None
        pending_legacy: ToolCall | None = None
        for m in msgs:
            role = m.get("role")
            if role == "assistant":
                text = _content_text(m.get("content"))
                raw_calls = list(m.get("tool_calls") or [])
                if m.get("function_call"):
                    raw_calls.append({"function": m["function_call"]})
                if raw_calls:
                    if text:
                        thoughts.append(text)
                    for raw in raw_calls:
                        call = ToolCall.from_dict(raw, step=len(calls) + 1)
                        call.agent = call.agent or m.get("name")
                        call.thought = text or None
                        calls.append(call)
                        if call.id:
                            by_id[call.id] = call
                        pending_legacy = call
                    final = None
                elif text:
                    final = text
            elif role in ("tool", "function"):
                target = by_id.get(str(m.get("tool_call_id") or "")) or pending_legacy
                if target is not None:
                    content = m.get("content")
                    target.result = content
                    err = (
                        _content_text(content) or "tool error"
                        if m.get("status") == "error" or m.get("is_error")
                        else looks_like_error(_content_text(content))
                    )
                    target.error = err
        fields.setdefault("final_answer", final)
        fields.setdefault("thoughts", thoughts)
        return cls(calls=calls, messages=msgs, **fields)

    @classmethod
    def from_anthropic_messages(cls, messages: Sequence[Any], **fields: Any) -> Trajectory:
        """Anthropic Messages API turns with ``tool_use`` / ``tool_result`` blocks."""
        msgs = [_as_dict(m) for m in messages]
        calls: list[ToolCall] = []
        by_id: dict[str, ToolCall] = {}
        thoughts: list[str] = []
        final: str | None = None
        for m in msgs:
            content = m.get("content")
            blocks = (
                [{"type": "text", "text": content}]
                if isinstance(content, str)
                else [_as_dict(b) for b in (content or [])]
            )
            if m.get("role") == "assistant":
                texts = [str(b.get("text", "")) for b in blocks if b.get("type") == "text"]
                uses = [b for b in blocks if b.get("type") in ("tool_use", "server_tool_use")]
                thoughts.extend(
                    str(b.get("thinking")) for b in blocks if b.get("type") == "thinking"
                )
                text = "\n".join(t for t in texts if t)
                if uses:
                    if text:
                        thoughts.append(text)
                    for b in uses:
                        call = ToolCall(
                            name=str(b.get("name")),
                            args=parse_args(b.get("input")),
                            id=str(b.get("id")) if b.get("id") else None,
                            step=len(calls) + 1,
                            thought=text or None,
                        )
                        calls.append(call)
                        if call.id:
                            by_id[call.id] = call
                    final = None
                elif text:
                    final = text
            else:
                for b in blocks:
                    if b.get("type") != "tool_result":
                        continue
                    target = by_id.get(str(b.get("tool_use_id")))
                    if target is None:
                        continue
                    target.result = _content_text(b.get("content"))
                    target.error = (
                        (target.result or "tool error")
                        if b.get("is_error")
                        else looks_like_error(target.result)
                    )
        fields.setdefault("final_answer", final)
        fields.setdefault("thoughts", thoughts)
        return cls(calls=calls, messages=msgs, **fields)

    @classmethod
    def from_langgraph(cls, data: Any, **fields: Any) -> Trajectory:
        """LangGraph / agentevals: a message list, ``{"messages": [...]}`` or a graph
        trajectory ``{"inputs": [...], "results": [...], "steps": [[node, ...], ...]}``
        (each visited node becomes a call named after the node)."""
        if isinstance(data, Mapping) and "steps" in data and "messages" not in data:
            calls: list[ToolCall] = []
            for turn in data.get("steps") or []:
                for node in turn if isinstance(turn, (list, tuple)) else [turn]:
                    calls.append(ToolCall(name=str(node), agent=str(node), step=len(calls) + 1))
            results = list(data.get("results") or [])
            if results and "final_answer" not in fields:
                last = results[-1]
                fields["final_answer"] = _content_text(
                    last.get("content") if isinstance(last, Mapping) else last
                ) or json.dumps(last, default=str)
            return cls(calls=calls, **fields)
        msgs = data.get("messages") if isinstance(data, Mapping) else data
        return cls.from_messages(list(msgs or []), **fields)

    @classmethod
    def from_messages(cls, messages: Sequence[Any], **fields: Any) -> Trajectory:
        """Auto-detect OpenAI-style vs Anthropic-style message lists."""
        dicts = [_as_dict(m) for m in messages]
        anthropic = any(
            isinstance(m.get("content"), list)
            and any(_as_dict(b).get("type") in ("tool_use", "tool_result") for b in m["content"])
            for m in dicts
        )
        if anthropic:
            return cls.from_anthropic_messages(dicts, **fields)
        return cls.from_openai_messages(list(messages), **fields)

    @classmethod
    def coerce(cls, obj: Any) -> Trajectory:
        """Turn whatever an agent returned into a :class:`Trajectory`."""
        if isinstance(obj, Trajectory):
            return obj
        if obj is None:
            return cls()
        if isinstance(obj, str):
            return cls(final_answer=obj, stop_reason="finished")
        if hasattr(obj, "steps") and hasattr(obj, "stop_reason") and hasattr(obj, "goal"):
            return cls.from_agent_result(obj)
        if hasattr(obj, "finish_reason") and hasattr(obj, "tool_calls"):
            return cls.from_llm_response(obj)
        if isinstance(obj, Mapping):
            if "calls" in obj and isinstance(obj["calls"], list):
                data = dict(obj)
                data["calls"] = [ToolCall.from_dict(c) for c in data["calls"]]
                return cls.model_validate(data)
            if "messages" in obj or ("steps" in obj and "results" in obj):
                return cls.from_langgraph(obj)
            if "tool_calls" in obj and "role" not in obj:
                rest = {
                    k: v for k, v in obj.items() if k in cls.model_fields and k != "tool_calls"
                }
                return cls.from_tool_calls(list(obj["tool_calls"] or []), **rest)
            return cls.from_tool_calls([obj])
        if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
            items = list(obj)
            if items and all(_is_message(x) for x in items):
                return cls.from_messages(items)
            return cls.from_tool_calls(items)
        raise TypeError(f"Cannot build a Trajectory from {type(obj).__name__}")


def _is_message(obj: Any) -> bool:
    d = obj if isinstance(obj, Mapping) else None
    if d is None:
        msg_type = getattr(obj, "type", None)
        return msg_type in ("ai", "human", "tool", "system", "function")
    return "role" in d or d.get("type") in ("ai", "human", "tool", "system")


_LC_ROLES = {"ai": "assistant", "human": "user", "tool": "tool", "system": "system"}


def _normalise_message(msg: Any) -> dict[str, Any]:
    d = _as_dict(msg)
    if "role" not in d and d.get("type") in _LC_ROLES:
        d["role"] = _LC_ROLES[str(d["type"])]
    return d


_META_KEYS = {
    "stop_reason": "stop_reason",
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "total_tokens": "total_tokens",
    "tokens": "total_tokens",
    "cost": "cost",
    "latency_ms": "latency_ms",
    "n_llm_calls": "n_llm_calls",
}


def trajectory_from_sample(sample: GoldenSample) -> Trajectory:
    """The *actual* trajectory of a golden sample.

    Looks, in order, at ``sample.metadata["trajectory"]`` (set by
    :class:`~ractogateway.evaluation.agent.AgentRunner`), ``sample.tool_calls`` and
    tool-bearing ``sample.conversation`` messages; fills ``final_answer`` from
    ``sample.response`` and accounting fields from ``sample.metadata``.
    """
    stored = sample.metadata.get("trajectory")
    if stored is not None:
        traj = Trajectory.coerce(stored)
    elif sample.tool_calls:
        traj = Trajectory.coerce(sample.tool_calls)
    elif sample.conversation and any(
        _as_dict(m).get("role") in ("tool", "function")
        or isinstance(_as_dict(m).get("content"), list)
        or _as_dict(m).get("tool_calls")
        for m in sample.conversation
    ):
        traj = Trajectory.from_messages(sample.conversation)
    else:
        traj = Trajectory()
    updates: dict[str, Any] = {}
    if traj.final_answer is None and sample.response is not None:
        updates["final_answer"] = sample.response
    for key, field_name in _META_KEYS.items():
        if getattr(traj, field_name) is None and sample.metadata.get(key) is not None:
            updates[field_name] = sample.metadata[key]
    return traj.model_copy(update=updates) if updates else traj


def reference_trajectory(sample: GoldenSample) -> Trajectory | None:
    """The *expected* trajectory (``sample.reference_tool_calls``) or ``None``."""
    ref = sample.metadata.get("reference_trajectory")
    if ref is not None:
        return Trajectory.coerce(ref)
    if sample.reference_tool_calls is None:
        return None
    return Trajectory.coerce(sample.reference_tool_calls)
