"""Contract tests: every developer kit honours the same ChatConfig behaviour.

The provider adapter's ``run`` / ``arun`` are replaced with a scripted fake, so
these tests exercise each kit's own flow — prompt resolution, history,
response_model validation and re-ask, the auto tool loop, the exact cache and
retry wiring — without network access or API keys.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest
from pydantic import BaseModel

from ractogateway._models.chat import ChatConfig, Message, MessageRole
from ractogateway.adapters.base import FinishReason, LLMResponse, ToolCallResult
from ractogateway.cache import ExactMatchCache
from ractogateway.resilience import RetryPolicy
from ractogateway.tools.registry import ToolRegistry

KITS: list[tuple[str, str, str, str, dict[str, Any]]] = [
    # (kit module, kit class, adapter module, adapter class, constructor kwargs)
    (
        "ractogateway.openai_developer_kit",
        "OpenAIDeveloperKit",
        "ractogateway.adapters.openai_kit",
        "OpenAILLMKit",
        {"model": "gpt-4o", "api_key": "sk-test"},
    ),
    (
        "ractogateway.anthropic_developer_kit",
        "AnthropicDeveloperKit",
        "ractogateway.adapters.anthropic_kit",
        "AnthropicLLMKit",
        {"model": "claude-sonnet-4-6", "api_key": "sk-test"},
    ),
    (
        "ractogateway.google_developer_kit",
        "GoogleDeveloperKit",
        "ractogateway.adapters.google_kit",
        "GoogleLLMKit",
        {"model": "gemini-2.5-pro", "api_key": "test"},
    ),
    (
        "ractogateway.ollama_developer_kit",
        "OllamaDeveloperKit",
        "ractogateway.adapters.ollama_kit",
        "OllamaLLMKit",
        {"model": "llama3.2"},
    ),
    (
        "ractogateway.huggingface_developer_kit",
        "HuggingFaceDeveloperKit",
        "ractogateway.adapters.huggingface_kit",
        "HuggingFaceLLMKit",
        {"model": "meta-llama/Llama-3.2-3B-Instruct", "api_key": "hf_test"},
    ),
    (
        "ractogateway.bedrock_developer_kit",
        "BedrockDeveloperKit",
        "ractogateway.adapters.bedrock_kit",
        "BedrockLLMKit",
        {"model": "amazon.nova-pro-v1:0", "client": object(), "region_name": "us-east-1"},
    ),
]
IDS = [k[1] for k in KITS]


class Script:
    """Scripted adapter replies; records every call's user message and kwargs."""

    def __init__(self, replies: list[LLMResponse]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def next(self, user_message: str, kwargs: dict[str, Any]) -> LLMResponse:
        self.calls.append((user_message, kwargs))
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]


def _text(content: str) -> LLMResponse:
    return LLMResponse(content=content, usage={"prompt_tokens": 3, "completion_tokens": 2})


@pytest.fixture(params=KITS, ids=IDS)
def make_kit(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    kit_mod, kit_cls, adapter_mod, adapter_cls, kwargs = request.param

    def factory(replies: list[LLMResponse], **extra: Any) -> tuple[Any, Script]:
        script = Script(replies)
        adapter_type = getattr(importlib.import_module(adapter_mod), adapter_cls)

        def run(self: Any, prompt: Any, user_message: str, **kw: Any) -> LLMResponse:
            return script.next(user_message, kw)

        async def arun(self: Any, prompt: Any, user_message: str, **kw: Any) -> LLMResponse:
            return script.next(user_message, kw)

        monkeypatch.setattr(adapter_type, "run", run)
        monkeypatch.setattr(adapter_type, "arun", arun)
        kit_type = getattr(importlib.import_module(kit_mod), kit_cls)
        return kit_type(**kwargs, **extra), script

    return factory


class Verdict(BaseModel):
    label: str
    score: float


def test_chat_returns_adapter_content(make_kit: Any) -> None:
    kit, script = make_kit([_text("hello")])
    response = kit.chat(ChatConfig(user_message="hi"))
    assert response.content == "hello"
    assert script.calls[0][0] == "hi"


async def test_achat_returns_adapter_content(make_kit: Any) -> None:
    kit, _ = make_kit([_text("async hello")])
    response = await kit.achat(ChatConfig(user_message="hi"))
    assert response.content == "async hello"


def test_history_is_passed_to_adapter(make_kit: Any) -> None:
    kit, script = make_kit([_text("ok")])
    kit.chat(
        ChatConfig(
            user_message="and now?",
            history=[
                Message(role=MessageRole.USER, content="first"),
                Message(role=MessageRole.ASSISTANT, content="reply"),
            ],
        )
    )
    history = script.calls[0][1]["history"]
    assert [(t["role"], t["content"]) for t in history] == [
        ("user", "first"),
        ("assistant", "reply"),
    ]


def test_response_model_reasks_until_valid(make_kit: Any) -> None:
    from ractogateway.adapters.base import try_parse_json

    bad = '{"label": "pos"}'
    good = '{"label": "pos", "score": 0.9}'
    kit, script = make_kit(
        [
            LLMResponse(content=bad, parsed=try_parse_json(bad)),
            LLMResponse(content=good, parsed=try_parse_json(good)),
        ]
    )
    response = kit.chat(
        ChatConfig(user_message="rate it", response_model=Verdict, max_validation_retries=2)
    )
    assert Verdict.model_validate(response.parsed).score == 0.9
    assert len(script.calls) == 2


def test_auto_tool_loop(make_kit: Any) -> None:
    executed: list[str] = []
    registry = ToolRegistry()

    @registry.register
    def get_weather(city: str) -> str:
        """Weather for a city."""
        executed.append(city)
        return "sunny"

    kit, script = make_kit(
        [
            LLMResponse(
                finish_reason=FinishReason.TOOL_CALL,
                tool_calls=[
                    ToolCallResult(id="1", name="get_weather", arguments={"city": "Pune"})
                ],
            ),
            _text("It is sunny in Pune."),
        ]
    )
    response = kit.chat(
        ChatConfig(user_message="Weather in Pune?", tools=registry, auto_execute_tools=True)
    )
    assert executed == ["Pune"]
    assert response.content == "It is sunny in Pune."
    assert len(script.calls) == 2


def test_exact_cache_serves_repeat(make_kit: Any) -> None:
    kit, script = make_kit([_text("cached")], exact_cache=ExactMatchCache())
    first = kit.chat(ChatConfig(user_message="same"))
    second = kit.chat(ChatConfig(user_message="same"))
    assert first.content == second.content == "cached"
    assert len(script.calls) == 1


def test_retry_policy_reaches_adapter(make_kit: Any) -> None:
    policy = RetryPolicy(max_attempts=4)
    kit, _ = make_kit([_text("x")], retry=policy)
    kit.chat(ChatConfig(user_message="hi"))
    assert all(a.retry_policy is policy for a in kit._adapters.values())


def test_rejects_non_config(make_kit: Any) -> None:
    kit, _ = make_kit([_text("x")])
    with pytest.raises((TypeError, AttributeError)):
        kit.chat("hi")
