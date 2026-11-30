"""Local multilingual embeddings via ``sentence-transformers``.

Install with:  pip install ractogateway[rag-local-embed]
"""

from __future__ import annotations

import asyncio
import importlib
import threading
from typing import Any, Literal

from ractogateway.rag.embedders._utils import (
    format_instruction,
    postprocess,
    require_module,
    resolve_device,
    resolve_prefixes,
    to_matrix,
)
from ractogateway.rag.embedders.base import BaseEmbedder

Precision = Literal["auto", "fp32", "fp16", "bf16"]


def _require_sentence_transformers() -> Any:
    return require_module(
        "sentence_transformers",
        "SentenceTransformerEmbedder",
        "sentence-transformers",
        "rag-local-embed",
    )


_KNOWN_DIMS: dict[str, int] = {
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-base": 768,
    "intfloat/multilingual-e5-large": 1024,
    "intfloat/multilingual-e5-large-instruct": 1024,
    "BAAI/bge-m3": 1024,
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
    "sentence-transformers/LaBSE": 768,
    "Alibaba-NLP/gte-multilingual-base": 768,
    "Qwen/Qwen3-Embedding-0.6B": 1024,
}


def resolve_precision(precision: Precision, device: str | None) -> str:
    """Resolve ``"auto"`` precision: fp16 on CUDA, fp32 elsewhere."""
    if precision != "auto":
        return precision
    return "fp16" if device is not None and device.startswith("cuda") else "fp32"


class SentenceTransformerEmbedder(BaseEmbedder):
    """Embed texts locally with a `sentence-transformers` model.

    Runs fully offline once the weights are on disk (CPU, CUDA or MPS).
    The model is loaded lazily on first use and cached on the instance.
    *model* may be a Hugging Face model id **or** a local directory (for
    example one returned by :func:`download_embedding_model`).

    Parameters
    ----------
    model:
        Model id or local path (default ``"intfloat/multilingual-e5-small"``).
    device:
        ``"auto"`` (default: cuda -> mps -> cpu), ``"cpu"``, ``"cuda:0"``...
        ``None`` lets sentence-transformers decide.
    precision:
        ``"auto"`` (fp16 on CUDA, fp32 elsewhere), ``"fp32"``, ``"fp16"``
        or ``"bf16"``.
    batch_size:
        Texts per forward pass.
    normalize:
        L2-normalise output vectors (recommended for cosine similarity).
    dimensions:
        Truncate vectors to the first *N* dimensions (Matryoshka models).
    query_prefix / document_prefix:
        Text prepended to queries / documents.  ``None`` auto-detects: E5
        models get ``"query: "`` / ``"passage: "``, instruct models
        (Qwen3-Embedding, E5-instruct) get ``"Instruct: ...\\nQuery: "``.
    query_instruction:
        Task description for instruct models; overrides the default
        instruction (ignored when *query_prefix* is given).
    max_length:
        Override the model's ``max_seq_length``.
    cache_folder:
        Where to store downloaded model weights.
    revision:
        Pin a git revision / tag / commit of the model repo.
    local_files_only:
        Never touch the network; only use files already on disk.
    trust_remote_code:
        Allow custom model code from the Hub (needed by e.g. gte-multilingual).
    init_kwargs:
        Extra keyword arguments forwarded to ``SentenceTransformer(...)``.
    """

    def __init__(
        self,
        model: str = "intfloat/multilingual-e5-small",
        *,
        device: str | None = "auto",
        precision: Precision = "auto",
        batch_size: int = 32,
        normalize: bool = True,
        dimensions: int | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        query_instruction: str | None = None,
        max_length: int | None = None,
        cache_folder: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        init_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._model_name = model
        self._device_opt = device
        self._precision: Precision = precision
        self._batch_size = batch_size
        self._normalize = normalize
        self._dimensions = dimensions
        if query_prefix is None and query_instruction is not None:
            query_prefix = format_instruction(query_instruction)
        self._query_prefix, self._document_prefix = resolve_prefixes(
            model, query_prefix, document_prefix
        )
        self._max_length = max_length
        self._cache_folder = cache_folder
        self._revision = revision
        self._local_files_only = local_files_only
        self._trust_remote_code = trust_remote_code
        self._init_kwargs = dict(init_kwargs or {})
        self._model: Any = None
        self._device: str | None = None
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        """The model id / path this embedder was configured with."""
        return self._model_name

    @property
    def query_prefix(self) -> str:
        """Prefix prepended to queries."""
        return self._query_prefix

    @property
    def document_prefix(self) -> str:
        """Prefix prepended to documents."""
        return self._document_prefix

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        if self._model is not None:
            dim = self._model.get_sentence_embedding_dimension()
            if dim:
                return int(dim)
        return _KNOWN_DIMS.get(self._model_name, -1)

    def _load(self) -> Any:
        st = _require_sentence_transformers()
        device = resolve_device(self._device_opt)
        kw: dict[str, Any] = dict(self._init_kwargs)
        if device is not None:
            kw["device"] = device
        if self._cache_folder is not None:
            kw["cache_folder"] = self._cache_folder
        if self._revision is not None:
            kw["revision"] = self._revision
        if self._local_files_only:
            kw["local_files_only"] = True
        if self._trust_remote_code:
            kw["trust_remote_code"] = True
        model = st.SentenceTransformer(self._model_name, **kw)
        precision = resolve_precision(self._precision, device)
        if precision == "fp16":
            model = model.half()
        elif precision == "bf16":
            torch = importlib.import_module("torch")
            model = model.to(torch.bfloat16)
        if self._max_length is not None:
            model.max_seq_length = self._max_length
        self._device = device
        return model

    def _get_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load()
        return self._model

    def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        inputs = [prefix + t for t in texts] if prefix else list(texts)
        raw = model.encode(
            inputs,
            batch_size=self._batch_size,
            normalize_embeddings=False,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return postprocess(to_matrix(raw), dimensions=self._dimensions, normalize=self._normalize)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, self._document_prefix)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], self._query_prefix)[0]

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)
