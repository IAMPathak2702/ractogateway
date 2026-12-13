"""Behaviour of ``stream()`` / ``astream()`` on the five SDK-based developer kits.

Fake SDK clients replay realistic provider events; no network, no API keys.
These pin the public streaming contract (text, final chunk, usage, structured
output validation, telemetry, error wrapping, request shape) so the shared
streaming pipeline cannot drift from it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace as NS  # noqa: N814 - compact event fixtures
from typing import Any

import pytest
from pydantic import BaseModel

from ractogateway._models.chat import ChatConfig
from ractogateway.exceptions import RactoGatewayError, ResponseModelValidationError


class APIConnectionError(Exception):
    """Stands in for an SDK transport error (non-builtin, so kits wrap it)."""


class FakeStream:
    """Iterable / async-iterable / (async) context manager / awaitable event stream."""

    def __init__(self, events: list[Any], fail_after: int | None = None) -> None:
        self.events = events
        self.fail_after = fail_after

    def _gen(self) -> Any:
        for i, event in enumerate(self.events):
            if self.fail_after is not None and i == self.fail_after:
                raise APIConnectionError("socket closed by peer")
            yield event

    def __iter__(self) -> Any:
        return self._gen()

    def __aiter__(self) -> Any:
        async def agen() -> Any:
            for event in self._gen():
                yield event

        return agen()

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    def __await__(self) -> Any:
        async def _self() -> FakeStream:
            return self

        return _self().__await__()


class Recorder:
    def __init__(self, events: list[Any], fail_after: int | None = None) -> None:
        self.events = events
        self.fail_after = fail_after
        self.requests: list[dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> FakeStream:
        self.requests.append(kwargs)
        return FakeStream(self.events, self.fail_after)


class Telemetry:
    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []

    def record_chat_span(self, **kw: Any) -> None:
        self.spans.append(kw)

    def record_request(self, **kw: Any) -> None:
        self.requests.append(kw)

    def record_cache_hit(self, *_: Any) -> None: ...

    def record_cache_miss(self, *_: Any) -> None: ...


# ---------------------------------------------------------------------------
# Provider event fixtures
# ---------------------------------------------------------------------------


def _openai_events(texts: list[str]) -> list[Any]:
    out = [
        NS(choices=[NS(delta=NS(content=t, tool_calls=None), finish_reason=None)], usage=None)
        for t in texts[:-1]
    ]
    out.append(
        NS(
            choices=[NS(delta=NS(content=texts[-1], tool_calls=None), finish_reason="stop")],
            usage=None,
        )
    )
    out.append(
        NS(
            choices=[],
            usage=NS(
                prompt_tokens=3,
                completion_tokens=2,
                total_tokens=5,
                completion_tokens_details=None,
            ),
        )
    )
    return out


def _hf_events(texts: list[str]) -> list[Any]:
    return [
        NS(
            choices=[
                NS(
                    delta=NS(content=t, tool_calls=None),
                    finish_reason="stop" if i == len(texts) - 1 else None,
                )
            ]
        )
        for i, t in enumerate(texts)
    ]


def _anthropic_events(texts: list[str]) -> list[Any]:
    out: list[Any] = [
        NS(type="message_start", message=NS(usage=NS(input_tokens=3))),
        NS(type="content_block_start", index=0, content_block=NS(type="text")),
    ]
    out += [
        NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text=t)) for t in texts
    ]
    out += [
        NS(type="content_block_stop", index=0),
        NS(
            type="message_delta",
            delta=NS(stop_reason="end_turn"),
            usage=NS(input_tokens=3, output_tokens=2),
        ),
        NS(type="message_stop"),
    ]
    return out


def _gemini_events(texts: list[str]) -> list[Any]:
    out = []
    for i, t in enumerate(texts):
        last = i == len(texts) - 1
        out.append(
            NS(
                candidates=[
                    NS(
                        content=NS(parts=[NS(text=t, thought=False, function_call=None)]),
                        finish_reason="STOP" if last else None,
                    )
                ],
                usage_metadata=NS(
                    prompt_token_count=3, candidates_token_count=2, total_token_count=5
                )
                if last
                else None,
            )
        )
    return out


def _ollama_events(texts: list[str]) -> list[Any]:
    out = [NS(message=NS(content=t, tool_calls=None), done=False) for t in texts[:-1]]
    out.append(
        NS(
            message=NS(content=texts[-1], tool_calls=None),
            done=True,
            prompt_eval_count=3,
            eval_count=2,
            done_reason="stop",
        )
    )
    return out


# ---------------------------------------------------------------------------
# Kit factories: (kit, recorder) with SDK clients replaced by fakes
# ---------------------------------------------------------------------------


def _openai(events: list[Any], fail: int | None, tel: Telemetry) -> tuple[Any, Recorder]:
    pytest.importorskip("openai")
    from ractogateway import openai_developer_kit as m

    kit = m.OpenAIDeveloperKit(model="gpt-4o", api_key="x", tracer=tel, metrics=tel)
    rec = Recorder(events, fail)
    client = NS(chat=NS(completions=NS(create=rec)))
    kit._sync_client = lambda: client
    kit._async_client = lambda: client
    return kit, rec


def _anthropic(events: list[Any], fail: int | None, tel: Telemetry) -> tuple[Any, Recorder]:
    pytest.importorskip("anthropic")
    from ractogateway import anthropic_developer_kit as m

    kit = m.AnthropicDeveloperKit(model="claude-sonnet-4-6", api_key="x", tracer=tel, metrics=tel)
    rec = Recorder(events, fail)
    client = NS(messages=NS(stream=rec))
    kit._sync_client = lambda: client
    kit._async_client = lambda: client
    return kit, rec


def _google(events: list[Any], fail: int | None, tel: Telemetry) -> tuple[Any, Recorder]:
    pytest.importorskip("google.genai")
    from ractogateway import google_developer_kit as m

    kit = m.GoogleDeveloperKit(model="gemini-2.5-flash", api_key="x", tracer=tel, metrics=tel)
    rec = Recorder(events, fail)
    client = NS(
        models=NS(generate_content_stream=rec), aio=NS(models=NS(generate_content_stream=rec))
    )
    kit._client = lambda: client
    return kit, rec


def _ollama(events: list[Any], fail: int | None, tel: Telemetry) -> tuple[Any, Recorder]:
    pytest.importorskip("ollama")
    from ractogateway import ollama_developer_kit as m

    kit = m.OllamaDeveloperKit(model="llama3.2", tracer=tel, metrics=tel)
    rec = Recorder(events, fail)
    client = NS(chat=rec)
    kit._sync_client = lambda: client
    kit._async_client = lambda: client
    return kit, rec


def _hf(events: list[Any], fail: int | None, tel: Telemetry) -> tuple[Any, Recorder]:
    pytest.importorskip("huggingface_hub")
    from ractogateway import huggingface_developer_kit as m

    kit = m.HuggingFaceDeveloperKit(
        model="meta-llama/Llama-3.2-3B-Instruct", api_key="x", tracer=tel, metrics=tel
    )
    rec = Recorder(events, fail)
    client = NS(chat_completion=rec)
    kit._sync_client = lambda: client
    kit._async_client = lambda: client
    return kit, rec


KITS: dict[str, tuple[Callable[..., Any], Callable[[list[str]], list[Any]]]] = {
    "openai": (_openai, _openai_events),
    "anthropic": (_anthropic, _anthropic_events),
    "google": (_google, _gemini_events),
    "ollama": (_ollama, _ollama_events),
    "huggingface": (_hf, _hf_events),
}


def _collect(kit: Any, config: ChatConfig, mode: str) -> list[Any]:
    if mode == "sync":
        return list(kit.stream(config))

    async def run() -> list[Any]:
        return [c async for c in kit.astream(config)]

    return asyncio.run(run())


class Answer(BaseModel):
    text: str


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("name", list(KITS))
class TestKitStreams:
    def test_text_final_usage_and_telemetry(self, name: str, mode: str) -> None:
        factory, events = KITS[name]
        tel = Telemetry()
        kit, rec = factory(events(["Hello ", "world"]), None, tel)
        chunks = _collect(kit, ChatConfig(user_message="hi"), mode)

        text = "".join(c.delta.text for c in chunks)
        assert text == "Hello world"
        finals = [c for c in chunks if c.is_final]
        assert finals and finals[0].accumulated_text == "Hello world"
        if name != "huggingface":  # HF streams carry no usage block
            assert any(c.usage.get("completion_tokens") == 2 for c in finals)
        # Exactly one OK span/metric per stream, tagged as a stream.
        assert len(tel.spans) == 1 and tel.spans[0].get("status", "ok") != "error"
        assert len(tel.requests) == 1
        assert tel.requests[0]["operation"] == "stream"
        assert tel.requests[0]["status"] == "ok"
        assert len(rec.requests) == 1

    def test_structured_output_validated_on_final_chunk(self, name: str, mode: str) -> None:
        factory, events = KITS[name]
        kit, _ = factory(events(['{"text": ', '"hi"}']), None, Telemetry())
        chunks = _collect(kit, ChatConfig(user_message="hi", response_model=Answer), mode)
        assert next(c for c in chunks if c.is_final).parsed == {"text": "hi"}

    def test_invalid_structured_output_raises(self, name: str, mode: str) -> None:
        factory, events = KITS[name]
        kit, _ = factory(events(['{"nope": ', "1}"]), None, Telemetry())
        with pytest.raises(ResponseModelValidationError):
            _collect(kit, ChatConfig(user_message="hi", response_model=Answer), mode)

    def test_transport_error_is_wrapped_and_recorded(self, name: str, mode: str) -> None:
        factory, events = KITS[name]
        tel = Telemetry()
        kit, _ = factory(events(["a", "b", "c"]), 1, tel)
        with pytest.raises(RactoGatewayError):
            _collect(kit, ChatConfig(user_message="hi"), mode)
        assert tel.requests and tel.requests[-1]["status"] == "error"
        assert tel.requests[-1]["operation"] == "stream"

    def test_request_carries_messages_and_options(self, name: str, mode: str) -> None:
        factory, events = KITS[name]
        kit, rec = factory(events(["x"]), None, Telemetry())
        _collect(kit, ChatConfig(user_message="ping", temperature=0.3, max_tokens=77), mode)
        req = rec.requests[0]
        flat = repr(req)
        assert "ping" in flat
        if name == "openai":
            assert req["stream"] is True and req["stream_options"] == {"include_usage": True}
        if name in ("ollama", "huggingface"):
            assert req["stream"] is True
        if name == "anthropic":
            assert req["max_tokens"] == 77
