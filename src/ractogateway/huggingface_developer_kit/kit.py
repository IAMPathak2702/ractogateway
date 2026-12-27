"""HuggingFace Developer Kit — production-grade HuggingFace interface.

Usage::

    from ractogateway import huggingface_developer_kit as hf

    kit = hf.HuggingFaceDeveloperKit(
        model="meta-llama/Llama-3.2-3B-Instruct",
        default_prompt=my_prompt,
    )
    response = kit.chat(hf.ChatConfig(user_message="Hello"))

    for chunk in kit.stream(hf.ChatConfig(user_message="Hello")):
        print(chunk.delta.text, end="", flush=True)

Set ``HF_TOKEN`` in the environment for cloud inference, or pass
``base_url`` to point at a self-hosted TGI / vLLM / Llama.cpp server.

Local TGI example::

    # docker run --rm -p 8080:80 ghcr.io/huggingface/text-generation-inference \\
    #     --model-id meta-llama/Llama-3.2-3B-Instruct
    kit = hf.HuggingFaceDeveloperKit(
        model="tgi",
        base_url="http://localhost:8080",
    )
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from ractogateway._chat_pipeline import (
    ChatPipelineMixin,
    EmbeddingPipelineMixin,
    flush_tool_calls,
)
from ractogateway._models.chat import ChatConfig
from ractogateway._models.embedding import EmbeddingConfig, EmbeddingResponse, EmbeddingVector
from ractogateway._models.stream import StreamChunk, StreamDelta
from ractogateway.adapters.huggingface_kit import HuggingFaceLLMKit
from ractogateway.prompts.engine import RactoPrompt

if TYPE_CHECKING:
    from ractogateway.cache.exact_cache import ExactMatchCache
    from ractogateway.cache.semantic_cache import SemanticCache
    from ractogateway.resilience import RetryPolicy
    from ractogateway.routing.router import CostAwareRouter
    from ractogateway.telemetry.metrics import GatewayMetricsMiddleware
    from ractogateway.telemetry.tracer import RactoTracer
    from ractogateway.truncation.truncator import TokenTruncator


def _require_huggingface_hub() -> Any:
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ImportError(
            "The 'huggingface_hub' package is required for HuggingFaceDeveloperKit. "
            "Install it with:  pip install ractogateway[huggingface]"
        ) from exc
    return huggingface_hub


class HuggingFaceDeveloperKit(EmbeddingPipelineMixin, ChatPipelineMixin):
    """Complete HuggingFace developer kit — chat, stream, embeddings, and
    optional performance/cost optimisation middleware.

    Works with both the HuggingFace Inference API (cloud) and local
    deployments (TGI / vLLM / Llama.cpp) via ``base_url``.

    Parameters
    ----------
    model:
        HuggingFace model repo ID
        (e.g. ``"meta-llama/Llama-3.2-3B-Instruct"``).
        For local servers use any identifier the server expects (e.g. ``"tgi"``).
        Use ``"auto"`` when a :class:`~ractogateway.routing.CostAwareRouter`
        is provided — the router will select the model per-request.
    api_key:
        HuggingFace token.  Falls back to ``HF_TOKEN`` then
        ``HUGGINGFACE_TOKEN`` environment variables.
    base_url:
        Custom endpoint URL.  When set, requests go to the local/private server
        instead of the HuggingFace Inference API.
    embedding_model:
        Default model for embedding calls.
        Defaults to ``"sentence-transformers/all-MiniLM-L6-v2"``.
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

    provider: str = "huggingface"

    def __init__(
        self,
        model: str = "meta-llama/Llama-3.2-3B-Instruct",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        default_prompt: RactoPrompt | None = None,
        exact_cache: ExactMatchCache | None = None,
        semantic_cache: SemanticCache | None = None,
        router: CostAwareRouter | None = None,
        truncator: TokenTruncator | None = None,
        tracer: RactoTracer | None = None,
        metrics: GatewayMetricsMiddleware | None = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._embedding_model = embedding_model
        self._init_pipeline(
            model=model,
            placeholder_model="meta-llama/Llama-3.2-3B-Instruct",
            default_prompt=default_prompt,
            exact_cache=exact_cache,
            semantic_cache=semantic_cache,
            router=router,
            truncator=truncator,
            tracer=tracer,
            metrics=metrics,
            retry=retry,
        )

    def _new_adapter(self, model: str) -> HuggingFaceLLMKit:
        return HuggingFaceLLMKit(model=model, api_key=self._api_key, base_url=self._base_url)

    # ------------------------------------------------------------------
    # Client factories
    # ------------------------------------------------------------------

    def _new_sync_client(self) -> Any:
        import os

        hf = _require_huggingface_hub()
        params: dict[str, Any] = {}
        token = self._api_key or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if token:
            params["token"] = token
        if self._base_url:
            params["base_url"] = self._base_url
        return hf.InferenceClient(**params)

    def _new_async_client(self) -> Any:
        import os

        hf = _require_huggingface_hub()
        params: dict[str, Any] = {}
        token = self._api_key or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if token:
            params["token"] = token
        if self._base_url:
            params["base_url"] = self._base_url
        return hf.AsyncInferenceClient(**params)

    # ------------------------------------------------------------------
    # Prompt resolution
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Middleware helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Chat  (sync / async)
    # ------------------------------------------------------------------

    def _chat_run_kwargs(self, config: ChatConfig) -> dict[str, Any]:
        """Hugging Face has no reasoning-effort / thinking-budget controls."""
        return {
            "tools": config.tools,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "attachments": config.attachments,
            **config.extra,
        }

    # ------------------------------------------------------------------
    # Stream  (sync / async)
    # ------------------------------------------------------------------

    def _stream_events(self, request: Any, model: str) -> Iterator[StreamChunk]:
        """Hugging Face ``chat_completion`` stream (OpenAI-compatible events)."""
        request = {**request, "stream": True}
        client = self._sync_client()
        accumulated = ""
        tc_acc: dict[int, dict[str, Any]] = {}
        for event in client.chat_completion(**request):
            chunk = self._process_hf_event(event, accumulated, tc_acc)
            if chunk is not None:
                accumulated = chunk.accumulated_text
                yield chunk

    async def _astream_events(self, request: Any, model: str) -> AsyncIterator[StreamChunk]:
        """Async Hugging Face ``chat_completion`` stream."""
        request = {**request, "stream": True}
        client = self._async_client()
        accumulated = ""
        tc_acc: dict[int, dict[str, Any]] = {}
        async for event in await client.chat_completion(**request):
            chunk = self._process_hf_event(event, accumulated, tc_acc)
            if chunk is not None:
                accumulated = chunk.accumulated_text
                yield chunk

    # ------------------------------------------------------------------
    # Embeddings  (sync / async)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Internal — HuggingFace streaming event processing (OpenAI-compatible)
    # ------------------------------------------------------------------

    def _process_hf_event(
        self,
        event: Any,
        accumulated: str,
        tc_acc: dict[int, dict[str, Any]],
    ) -> StreamChunk | None:
        """Process one HuggingFace streaming event into a ``StreamChunk``."""
        choices = getattr(event, "choices", None)
        if not choices:
            return None

        choice = choices[0]
        delta = getattr(choice, "delta", None)
        if delta is None:
            return None

        text: str = getattr(delta, "content", "") or ""
        accumulated += text
        sd = StreamDelta(text=text)

        # Accumulate tool-call fragments (OpenAI-compatible)
        raw_tcs = getattr(delta, "tool_calls", None)
        if raw_tcs:
            for tc in raw_tcs:
                idx = getattr(tc, "index", 0)
                if idx not in tc_acc:
                    tc_acc[idx] = {"id": str(getattr(tc, "id", "") or ""), "name": "", "args": ""}
                func = getattr(tc, "function", None)
                if func is not None:
                    name = getattr(func, "name", None)
                    args_frag = getattr(func, "arguments", None)
                    if name:
                        tc_acc[idx]["name"] = name
                    if args_frag:
                        tc_acc[idx]["args"] += args_frag
                sd = StreamDelta(
                    text=text,
                    tool_call_id=tc_acc[idx]["id"],
                    tool_call_name=tc_acc[idx]["name"],
                    tool_call_args_fragment=(
                        getattr(getattr(tc, "function", None), "arguments", None)
                    ),
                )

        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason is not None:
            finish = HuggingFaceLLMKit._map_finish_reason(finish_reason)
            return StreamChunk(
                delta=sd,
                accumulated_text=accumulated,
                finish_reason=finish,
                tool_calls=flush_tool_calls(tc_acc),
                is_final=True,
                raw=event,
            )

        return StreamChunk(
            delta=sd,
            accumulated_text=accumulated,
            raw=event,
        )

    # ------------------------------------------------------------------
    # Internal — embeddings
    # ------------------------------------------------------------------

    def _do_embed(self, client: Any, config: EmbeddingConfig) -> EmbeddingResponse:
        """Run a synchronous embedding call via HuggingFace ``feature_extraction``."""
        model = config.model or self._embedding_model
        kw: dict[str, Any] = {}
        kw.update(config.extra)
        raw = client.feature_extraction(config.texts, model=model, **kw)
        return _normalise_hf_embedding(raw, config.texts, model)

    async def _do_aembed(self, client: Any, config: EmbeddingConfig) -> EmbeddingResponse:
        """Run an async embedding call via HuggingFace ``feature_extraction``."""
        model = config.model or self._embedding_model
        kw: dict[str, Any] = {}
        kw.update(config.extra)
        raw = await client.feature_extraction(config.texts, model=model, **kw)
        return _normalise_hf_embedding(raw, config.texts, model)


# ======================================================================
# Module-level helpers
# ======================================================================


def _normalise_hf_embedding(
    raw: Any,
    texts: list[str],
    model: str,
) -> EmbeddingResponse:
    """Normalise HuggingFace feature_extraction output into EmbeddingResponse.

    ``feature_extraction`` returns either:

    * ``list[float]`` — single text was passed  → wrap in a list
    * ``list[list[float]]`` — multiple texts → use directly
    * numpy array or nested array — convert to Python lists
    """
    # Normalise numpy arrays if present
    try:
        import numpy as np

        if isinstance(raw, np.ndarray):
            raw = raw.tolist()
    except ImportError:
        pass

    # Coerce to list[list[float]]
    if raw and isinstance(raw[0], float):
        embeddings: list[list[float]] = [list(raw)]
    else:
        embeddings = [list(row) for row in raw]

    vectors = [
        EmbeddingVector(index=i, text=texts[i], embedding=emb) for i, emb in enumerate(embeddings)
    ]
    return EmbeddingResponse(vectors=vectors, model=model, usage={}, raw=raw)
