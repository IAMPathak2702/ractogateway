"""Kits reach their real SDK clients (other tests replace ``_sync_client``)."""

from __future__ import annotations

import asyncio
import importlib
import json
from types import SimpleNamespace
from typing import Any

import pytest

from ractogateway._models.chat import ChatConfig
from ractogateway._models.embedding import EmbeddingConfig
from ractogateway.rag.embedders.google_embedder import GoogleEmbedder

KITS = [
    ("openai", "openai", "OpenAIDeveloperKit", {"api_key": "x"}),
    ("anthropic", "anthropic", "AnthropicDeveloperKit", {"api_key": "x"}),
    ("google.genai", "google", "GoogleDeveloperKit", {"api_key": "x"}),
    ("ollama", "ollama", "OllamaDeveloperKit", {}),
    ("huggingface_hub", "huggingface", "HuggingFaceDeveloperKit", {"api_key": "x"}),
]


@pytest.mark.parametrize(("sdk", "provider", "cls", "kwargs"), KITS, ids=[k[1] for k in KITS])
def test_kit_builds_and_caches_real_clients(
    sdk: str, provider: str, cls: str, kwargs: dict[str, Any]
) -> None:
    pytest.importorskip(sdk)
    module = importlib.import_module(f"ractogateway.{provider}_developer_kit")
    kit = getattr(module, cls)(model="m", **kwargs)
    client = kit._sync_client()
    assert client is not None
    assert kit._sync_client() is client

    async def build() -> Any:
        return kit._async_client()

    assert asyncio.run(build()) is not None


def _ollama_kit(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], **kw: Any) -> Any:
    ollama = pytest.importorskip("ollama")
    from ractogateway.ollama_developer_kit import OllamaDeveloperKit

    event = SimpleNamespace(
        message=SimpleNamespace(content="hi", tool_calls=None), done=True, done_reason="stop"
    )

    def chat(self: Any, **request: Any) -> Any:
        calls.append(request)
        return iter([event]) if request.get("stream") else event

    async def achat(self: Any, **request: Any) -> Any:
        calls.append(request)

        async def events() -> Any:
            yield event

        return events() if request.get("stream") else event

    monkeypatch.setattr(ollama.Client, "chat", chat)
    monkeypatch.setattr(
        ollama.Client, "embed", lambda self, **r: SimpleNamespace(embeddings=[[1.0]])
    )
    monkeypatch.setattr(ollama.AsyncClient, "chat", achat)
    return OllamaDeveloperKit(model="qwen3:4b", **kw)


def test_ollama_num_ctx_reaches_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    kit = _ollama_kit(monkeypatch, calls, num_ctx=8192)
    config = ChatConfig(user_message="x")

    async def run() -> None:
        await kit.achat(config)
        assert [c.delta.text async for c in kit.astream(config)] == ["hi"]

    kit.chat(config)
    assert [c.delta.text for c in kit.stream(config)] == ["hi"]
    asyncio.run(run())
    assert [c["options"]["num_ctx"] for c in calls] == [8192] * 4
    assert kit.embed(EmbeddingConfig(texts=["a"])).vectors[0].embedding == [1.0]


def test_ollama_request_options_extend_the_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    kit = _ollama_kit(monkeypatch, calls, num_ctx=8192)
    extra = {"options": {"num_ctx": 1024, "top_k": 5}}
    for _ in range(2):  # the caller's dict is not changed
        kit.chat(ChatConfig(user_message="x", temperature=0.5, max_tokens=7, extra=extra))
    expected = {"temperature": 0.5, "num_predict": 7, "num_ctx": 1024, "top_k": 5}
    assert [c["options"] for c in calls] == [expected] * 2


def test_ollama_num_ctx_default_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    _ollama_kit(monkeypatch, calls).chat(ChatConfig(user_message="x"))
    assert "num_ctx" not in calls[0]["options"]
    with pytest.raises(ValueError, match="num_ctx"):
        _ollama_kit(monkeypatch, calls, num_ctx=0)


def test_local_ollama_backend_options() -> None:
    from ractogateway.local._backends import _ollama_options

    assert _ollama_options({"max_tokens": 5, "num_ctx": 2048}) == {
        "num_predict": 5,
        "num_ctx": 2048,
    }


def _patch_genai(monkeypatch: pytest.MonkeyPatch, bodies: list[Any]) -> None:
    """Fake the HTTP layer below google-genai, so the SDK's own conversion runs."""
    pytest.importorskip("google.genai")
    from google.genai import _api_client

    def respond(body: Any) -> Any:
        bodies.append(body)
        vectors = [{"values": [float(i)]} for i, _ in enumerate(body["requests"])]
        return _api_client.SdkHttpResponse(headers={}, body=json.dumps({"embeddings": vectors}))

    async def arequest(self: Any, method: str, path: str, body: Any, *a: Any, **k: Any) -> Any:
        return respond(body)

    monkeypatch.setattr(
        _api_client.BaseApiClient, "request", lambda self, m, p, body, *a, **k: respond(body)
    )
    monkeypatch.setattr(_api_client.BaseApiClient, "async_request", arequest)


def test_gemini_embedding_2_returns_one_vector_per_text(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[Any] = []
    _patch_genai(monkeypatch, bodies)
    embedder = GoogleEmbedder(api_key="k", task_type="RETRIEVAL_DOCUMENT", dimensions=768)
    assert embedder.embed(["a", "b"]) == [[0.0], [1.0]]
    assert asyncio.run(embedder.aembed(["a", "b"])) == [[0.0], [1.0]]
    embedder.embed_query("q")

    def texts(body: Any) -> list[str]:
        return [r["content"]["parts"][0]["text"] for r in body["requests"]]

    assert [texts(b) for b in bodies] == [
        ["title: none | text: a", "title: none | text: b"],
        ["title: none | text: a", "title: none | text: b"],
        ["task: search result | query: q"],
    ]
    assert "taskType" not in str(bodies)
    assert bodies[0]["requests"][0]["outputDimensionality"] == 768


def test_gemini_embedding_2_rejects_unknown_task() -> None:
    with pytest.raises(ValueError, match="Unknown Gemini task type"):
        GoogleEmbedder(api_key="k", task_type="NOPE")._embed_kwargs(["a"], "NOPE")


def test_gemini_embedding_defaults() -> None:
    assert GoogleEmbedder(api_key="k").dimension == 3072
    pytest.importorskip("google.genai")
    from ractogateway.google_developer_kit import GoogleDeveloperKit

    assert GoogleDeveloperKit(api_key="k")._embedding_model == "gemini-embedding-2"
