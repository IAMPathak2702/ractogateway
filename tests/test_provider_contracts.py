"""Provider contract tests: our requests against the *real* installed SDKs.

Unit tests elsewhere replace the SDK client with a fake that accepts any
keyword.  That hides breaking SDK releases: Anthropic SDK 2.x removed
``temperature`` from ``messages.create`` and every faked test still passed.

Here the genuine SDK client does the work, with only the network replaced:

* OpenAI / Anthropic — a real client over an ``httpx.MockTransport``: the SDK
  validates our keyword arguments, serialises the HTTP request (inspected
  below) and parses a canned provider response into its own types, which our
  adapter then normalises.
* Bedrock — a real boto3 client with botocore's ``Stubber``, which validates
  the Converse request against the AWS service model.
* Google GenAI — the real ``GenerateContentConfig`` pydantic model (it rejects
  unknown fields) and the real ``generate_content`` signature.
* Ollama / Hugging Face — the real client method signatures.

Each test skips when its SDK is not installed; CI's "SDK majors" job runs the
file against the newest major of every SDK.
"""

from __future__ import annotations

import inspect
import json
from typing import Any

import pytest

from ractogateway import RactoPrompt
from ractogateway.tools.registry import ToolRegistry

httpx = pytest.importorskip("httpx")


def _prompt() -> RactoPrompt:
    return RactoPrompt(
        role="You are a test assistant.",
        aim="Answer briefly.",
        constraints=["Be brief."],
        tone="Neutral",
        output_format="text",
    )


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    def get_weather(city: str, unit: str = "c") -> str:
        """Return the weather for a city."""
        return f"sunny in {city}"

    registry.register(get_weather)
    return registry


#: Request variants every adapter must turn into an SDK-valid call.
VARIANTS: list[dict[str, Any]] = [
    {},
    {"temperature": 0.7, "max_tokens": 256},
    {"tools": "registry"},
    {"native_thinking": True, "thinking_budget": 2048, "max_tokens": 8192},
    {"reasoning_effort": "high"},
]


def _kwargs(variant: dict[str, Any]) -> dict[str, Any]:
    kw = dict(variant)
    if kw.get("tools") == "registry":
        kw["tools"] = _registry()
    return kw


class _Recorder:
    """Transport handler that records requests and replies with *body*."""

    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.requests: list[Any] = []
        self.http: Any = httpx

    def __call__(self, request: Any) -> Any:
        self.requests.append(request)
        return self.http.Response(200, json=self.body)

    @property
    def last_json(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.requests[-1].content)
        return data


def _sdk_client(cls: Any, recorder: _Recorder, *, async_: bool = False) -> Any:
    """A real SDK client whose HTTP layer is a mock transport.

    Newer Stainless SDKs (Anthropic 2.x) use ``httpx2`` instead of ``httpx``;
    use whichever the SDK accepts.
    """
    modules: list[Any] = [httpx]
    try:
        import httpx2  # type: ignore[import-not-found]

        modules.append(httpx2)
    except ImportError:
        pass
    last: Exception | None = None
    for module in modules:
        recorder.http = module
        transport = module.MockTransport(recorder)
        client_cls = module.AsyncClient if async_ else module.Client
        http_client = client_cls(transport=transport)
        try:
            return cls(api_key="test-key", max_retries=0, http_client=http_client)
        except TypeError as exc:  # wrong HTTP package for this SDK version
            last = exc
    raise AssertionError(f"could not build a mocked {cls.__name__}: {last}")


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

_ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-x",
    "content": [{"type": "text", "text": "hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 11, "output_tokens": 3},
}


@pytest.mark.parametrize("model", ["claude-haiku-4-5", "claude-sonnet-5-5"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_anthropic_request_is_accepted_by_the_sdk(model: str, variant: dict[str, Any]) -> None:
    anthropic = pytest.importorskip("anthropic")
    from ractogateway.adapters.anthropic_kit import AnthropicLLMKit

    recorder = _Recorder(_ANTHROPIC_REPLY)
    client = _sdk_client(anthropic.Anthropic, recorder)
    adapter = AnthropicLLMKit(model=model, api_key="test-key")
    adapter._shared_client = lambda *, async_=False: client  # type: ignore[method-assign]

    response = adapter.run(_prompt(), "Hi", **_kwargs(variant))

    assert response.content == "hello"
    assert response.usage["prompt_tokens"] == 11
    body = recorder.last_json
    assert body["model"] == model
    assert body["messages"][-1]["role"] == "user"
    # Whatever the SDK version accepts as keywords, sampling settings still
    # reach the API for models that take them (via extra_body on SDK 2.x).
    if "temperature" in variant and model.startswith("claude-3"):
        assert body["temperature"] == variant["temperature"]
    if model == "claude-sonnet-5-5":
        assert "temperature" not in body  # rejected by current models


async def test_anthropic_async_request_is_accepted_by_the_sdk() -> None:
    anthropic = pytest.importorskip("anthropic")
    from ractogateway.adapters.anthropic_kit import AnthropicLLMKit

    recorder = _Recorder(_ANTHROPIC_REPLY)
    client = _sdk_client(anthropic.AsyncAnthropic, recorder, async_=True)
    adapter = AnthropicLLMKit(model="claude-haiku-4-5", api_key="test-key")
    adapter._shared_client = lambda *, async_=False: client  # type: ignore[method-assign]
    response = await adapter.arun(_prompt(), "Hi", temperature=0.2)
    assert response.content == "hello"
    assert recorder.last_json["temperature"] == 0.2


def test_anthropic_stream_request_binds_to_the_sdk() -> None:
    anthropic = pytest.importorskip("anthropic")
    from ractogateway.adapters._sdk_compat import fit_to_signature
    from ractogateway.adapters.anthropic_kit import AnthropicLLMKit

    client = anthropic.Anthropic(api_key="test-key")
    adapter = AnthropicLLMKit(model="claude-haiku-4-5", api_key="test-key")
    request = adapter._build_request(_prompt(), "Hi", temperature=0.5, tools=_registry())
    stream = client.messages.stream
    inspect.signature(stream).bind(**fit_to_signature(stream, request))


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

_OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
}


@pytest.mark.parametrize("model", ["gpt-4o", "o3-mini", "gpt-5.5"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_openai_request_is_accepted_by_the_sdk(model: str, variant: dict[str, Any]) -> None:
    openai = pytest.importorskip("openai")
    from ractogateway.adapters.openai_kit import OpenAILLMKit

    recorder = _Recorder(_OPENAI_REPLY)
    client = _sdk_client(openai.OpenAI, recorder)
    adapter = OpenAILLMKit(model=model, api_key="test-key")
    adapter._shared_client = lambda *, async_=False: client  # type: ignore[method-assign]

    response = adapter.run(_prompt(), "Hi", **_kwargs(variant))

    assert response.content == "hello"
    assert response.usage["prompt_tokens"] == 9
    body = recorder.last_json
    assert body["model"] == model
    assert body["messages"][0]["role"] in {"system", "developer"}
    if variant.get("tools"):
        assert body["tools"][0]["function"]["name"] == "get_weather"


def test_openai_embedding_request_is_accepted_by_the_sdk() -> None:
    openai = pytest.importorskip("openai")
    from ractogateway._models.embedding import EmbeddingConfig
    from ractogateway.openai_developer_kit import OpenAIDeveloperKit

    recorder = _Recorder(
        {
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
    )
    client = _sdk_client(openai.OpenAI, recorder)
    kit = OpenAIDeveloperKit(api_key="test-key")
    kit._sync_client = lambda: client  # type: ignore[method-assign]
    result = kit.embed(EmbeddingConfig(texts=["a"], dimensions=2))
    assert result.vectors[0].embedding == [0.1, 0.2]
    assert recorder.last_json["dimensions"] == 2


# ---------------------------------------------------------------------------
# Google GenAI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", ["gemini-2.5-pro", "gemini-3-pro"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_google_config_is_accepted_by_the_sdk(model: str, variant: dict[str, Any]) -> None:
    pytest.importorskip("google.genai")
    from google.genai import types

    from ractogateway.adapters.google_kit import GoogleLLMKit

    adapter = GoogleLLMKit(model=model, api_key="test-key")
    kw = _kwargs(variant)
    kw.pop("attachments", None)
    config = adapter._build_config(**kw)
    # GenerateContentConfig is a strict pydantic model: unknown or mistyped
    # fields raise here, exactly as they would inside generate_content.
    validated = types.GenerateContentConfig(system_instruction="sys", **config)
    assert validated.max_output_tokens == kw.get("max_tokens", 4096)
    client_cls = pytest.importorskip("google.genai").Client
    method = client_cls(api_key="test-key").models.generate_content
    inspect.signature(method).bind(model=model, contents=["Hi"], config=validated)


# ---------------------------------------------------------------------------
# Amazon Bedrock (Converse)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_bedrock_converse_request_matches_the_service_model(variant: dict[str, Any]) -> None:
    boto3 = pytest.importorskip("boto3")
    stub_mod = pytest.importorskip("botocore.stub")
    from ractogateway.adapters.bedrock_kit import BedrockLLMKit

    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",  # noqa: S106 - fake credentials for the stub
    )
    stubber = stub_mod.Stubber(client)
    stubber.add_response(
        "converse",
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
            "metrics": {"latencyMs": 1},
        },
    )
    adapter = BedrockLLMKit(model="anthropic.claude-haiku-4-5-v1:0", client=client)
    with stubber:
        # Stubber validates every parameter against the AWS service model.
        response = adapter.run(_prompt(), "Hi", **_kwargs(variant))
    assert response.content == "hello"
    assert response.usage["prompt_tokens"] == 5


# ---------------------------------------------------------------------------
# Ollama / Hugging Face
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_ollama_request_binds_to_the_sdk(variant: dict[str, Any]) -> None:
    ollama = pytest.importorskip("ollama")
    from ractogateway.adapters.ollama_kit import OllamaLLMKit

    adapter = OllamaLLMKit(model="llama3.2")
    request = adapter._build_request(_prompt(), "Hi", **_kwargs(variant))
    inspect.signature(ollama.Client().chat).bind(**request)


@pytest.mark.parametrize("variant", VARIANTS)
def test_huggingface_request_binds_to_the_sdk(variant: dict[str, Any]) -> None:
    hub = pytest.importorskip("huggingface_hub")
    from ractogateway.adapters.huggingface_kit import HuggingFaceLLMKit

    adapter = HuggingFaceLLMKit(model="meta-llama/Llama-3.2-3B-Instruct", api_key="hf_test")
    request = adapter._build_request(_prompt(), "Hi", **_kwargs(variant))
    client = hub.InferenceClient(token="hf_test")  # noqa: S106 - fake token, no network
    inspect.signature(client.chat_completion).bind(**request)


# ---------------------------------------------------------------------------
# The compatibility shim itself
# ---------------------------------------------------------------------------


def test_fit_to_signature_moves_undeclared_keys_into_extra_body() -> None:
    from ractogateway.adapters._sdk_compat import fit_to_signature

    def create(*, model: str, max_tokens: int, extra_body: Any = None) -> None: ...

    fitted = fit_to_signature(create, {"model": "m", "max_tokens": 1, "temperature": 0.3})
    assert fitted == {"model": "m", "max_tokens": 1, "extra_body": {"temperature": 0.3}}

    def loose(**kwargs: Any) -> None: ...

    request = {"model": "m", "temperature": 0.3}
    assert fit_to_signature(loose, request) is request
