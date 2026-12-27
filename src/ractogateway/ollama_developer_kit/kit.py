"""Ollama Developer Kit — production-grade local model interface.

Usage::

    from ractogateway import ollama_developer_kit as local

    kit = local.OllamaDeveloperKit(model="llama3.2", default_prompt=my_prompt)
    response = kit.chat(local.ChatConfig(user_message="Hello"))

    for chunk in kit.stream(local.ChatConfig(user_message="Hello")):
        print(chunk.delta.text, end="", flush=True)

No API key is needed. Start the Ollama server and pull a model first::

    ollama serve          # starts server at http://localhost:11434
    ollama pull llama3.2  # download the model
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ractogateway._chat_pipeline import (
    EmbeddingPipelineMixin,
    PlainStreamMixin,
)
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse, EmbeddingVector
from ractogateway._models.stream import StreamChunk, StreamDelta
from ractogateway.adapters.ollama_kit import OllamaLLMKit
from ractogateway.prompts.engine import RactoPrompt

if TYPE_CHECKING:
    from ractogateway.cache.exact_cache import ExactMatchCache
    from ractogateway.cache.semantic_cache import SemanticCache
    from ractogateway.resilience import RetryPolicy
    from ractogateway.routing.router import CostAwareRouter
    from ractogateway.telemetry.metrics import GatewayMetricsMiddleware
    from ractogateway.telemetry.tracer import RactoTracer
    from ractogateway.truncation.truncator import TokenTruncator


class OllamaDeveloperKit(EmbeddingPipelineMixin, PlainStreamMixin):
    """Complete Ollama local-model developer kit — chat, stream, embeddings,
    and optional performance/cost optimisation middleware.

    Connects to a locally-running Ollama server.  No API key required.

    Parameters
    ----------
    model:
        Model name as reported by ``ollama list``
        (e.g. ``"llama3.2"``, ``"mistral"``, ``"qwen2.5"``).
        Use ``"auto"`` when a :class:`~ractogateway.routing.CostAwareRouter`
        is provided — the router will select the model per-request.
    base_url:
        Ollama server base URL.  Defaults to ``http://localhost:11434``.
    num_ctx:
        Context window in tokens for chat and streaming (prompt + answer),
        e.g. ``8192``.  ``None`` keeps the server's default, which can be the
        model's maximum and need far more memory than the model itself.
        Override it per request with
        ``ChatConfig(extra={"options": {"num_ctx": 16384}})``.
    embedding_model:
        Default model for embedding calls.  Defaults to ``"nomic-embed-text"``.
    default_prompt:
        RACTO prompt used when ``ChatConfig.prompt`` is ``None``.
    exact_cache:
        Optional :class:`~ractogateway.cache.ExactMatchCache`.
    semantic_cache:
        Optional :class:`~ractogateway.cache.SemanticCache`.
    router:
        Optional :class:`~ractogateway.routing.CostAwareRouter`.
        **Required** when ``model="auto"``.
    truncator:
        Optional :class:`~ractogateway.truncation.TokenTruncator`.
    tracer:
        Optional :class:`~ractogateway.telemetry.RactoTracer`.
    retry:
        Optional :class:`~ractogateway.resilience.RetryPolicy`.  Retries rate
        limits (429), transient 5xx errors, timeouts and dropped connections
        with exponential backoff on every ``chat`` / ``achat`` call.
    metrics:
        Optional :class:`~ractogateway.telemetry.GatewayMetricsMiddleware`.
    """

    provider: str = "ollama"

    def __init__(
        self,
        model: str = "llama3.2",
        *,
        base_url: str = "http://localhost:11434",
        num_ctx: int | None = None,
        embedding_model: str = "nomic-embed-text",
        default_prompt: RactoPrompt | None = None,
        exact_cache: ExactMatchCache | None = None,
        semantic_cache: SemanticCache | None = None,
        router: CostAwareRouter | None = None,
        truncator: TokenTruncator | None = None,
        tracer: RactoTracer | None = None,
        metrics: GatewayMetricsMiddleware | None = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        self._base_url = base_url
        self._num_ctx = num_ctx
        self._embedding_model = embedding_model
        self._init_pipeline(
            model=model,
            placeholder_model="llama3.2",
            default_prompt=default_prompt,
            exact_cache=exact_cache,
            semantic_cache=semantic_cache,
            router=router,
            truncator=truncator,
            tracer=tracer,
            metrics=metrics,
            retry=retry,
        )

    def _new_adapter(self, model: str) -> OllamaLLMKit:
        return OllamaLLMKit(model=model, base_url=self._base_url, num_ctx=self._num_ctx)

    # ------------------------------------------------------------------
    # Internal — Ollama streaming event processing
    # ------------------------------------------------------------------

    @staticmethod
    def _convert_event(
        event: Any, accumulated: str, tc_acc: dict[int, dict[str, Any]]
    ) -> StreamChunk | None:
        """Process one Ollama streaming event into a ``StreamChunk``."""
        message = getattr(event, "message", None)
        if message is None:
            return None
        text = getattr(message, "content", None) or ""
        chunk = StreamChunk(
            delta=StreamDelta(text=text), accumulated_text=accumulated + text, raw=event
        )
        if getattr(event, "done", False):
            _, chunk.tool_calls, chunk.finish_reason, chunk.usage = OllamaLLMKit._read_reply(event)
            chunk.is_final = True
        return chunk

    # ------------------------------------------------------------------
    # Internal — embeddings
    # ------------------------------------------------------------------

    def _embed_call(self, client: Any, config: EmbeddingConfig, model: str) -> Any:
        """Ollama ``embed()``."""
        return client.embed(model=model, input=config.texts, **config.extra)

    def _embed_response(
        self,
        raw: Any,
        texts: list[str],
        model: str,
    ) -> EmbeddingResponse:
        """Normalise an Ollama EmbedResponse into an EmbeddingResponse."""
        embeddings: list[list[float]] = getattr(raw, "embeddings", []) or []
        vectors = [
            EmbeddingVector(index=i, text=texts[i], embedding=emb)
            for i, emb in enumerate(embeddings)
        ]
        return EmbeddingResponse(vectors=vectors, model=model, usage={}, raw=raw)
