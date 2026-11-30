"""Local embeddings from any Hugging Face encoder / decoder via plain ``transformers``.

Install with:  pip install ractogateway[rag-hf-embed]
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Literal

from ractogateway.rag.embedders._utils import (
    format_instruction,
    model_basename,
    postprocess,
    require_module,
    resolve_device,
    resolve_prefixes,
    to_matrix,
)
from ractogateway.rag.embedders.base import BaseEmbedder
from ractogateway.rag.embedders.sentence_transformer_embedder import (
    Precision,
    resolve_precision,
)

Pooling = Literal["mean", "cls", "last_token"]


def _require_transformers() -> Any:
    return require_module(
        "transformers", "HuggingFaceLocalEmbedder", "transformers", "rag-hf-embed"
    )


def _require_torch() -> Any:
    return require_module("torch", "HuggingFaceLocalEmbedder", "torch", "rag-hf-embed")


_KNOWN_DIMS: dict[str, int] = {
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-base": 768,
    "intfloat/multilingual-e5-large": 1024,
    "intfloat/multilingual-e5-large-instruct": 1024,
    "BAAI/bge-m3": 1024,
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "Alibaba-NLP/gte-multilingual-base": 768,
    "Qwen/Qwen3-Embedding-0.6B": 1024,
    "Qwen/Qwen3-Embedding-4B": 2560,
    "Qwen/Qwen3-Embedding-8B": 4096,
}

_LAST_TOKEN_MARKERS = ("qwen3-embedding", "e5-mistral", "gte-qwen", "sfr-embedding-mistral")
_CLS_MARKERS = ("bge-", "gte-multilingual", "arctic-embed")


def default_pooling(model: str) -> Pooling:
    """Pick the pooling strategy a model was trained with (best-effort heuristic).

    * ``last_token`` -- decoder embedders (Qwen3-Embedding, E5-Mistral, GTE-Qwen)
    * ``cls`` -- BGE family (incl. BGE-M3), GTE-multilingual, Arctic-Embed
    * ``mean`` -- everything else (E5, MiniLM, MPNet, LaBSE...)
    """
    name = model_basename(model)
    if any(m in name for m in _LAST_TOKEN_MARKERS):
        return "last_token"
    if any(m in name for m in _CLS_MARKERS):
        return "cls"
    return "mean"


def pool_hidden_states(hidden: Any, mask: Any, pooling: Pooling, torch: Any) -> Any:
    """Pool ``(batch, seq, dim)`` hidden states into ``(batch, dim)``."""
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "last_token":
        if int(mask[:, -1].sum()) == int(mask.shape[0]):  # left padded
            return hidden[:, -1]
        lengths = mask.sum(dim=1) - 1
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[rows, lengths]
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class HuggingFaceLocalEmbedder(BaseEmbedder):
    """Embed texts locally with ``AutoTokenizer`` + ``AutoModel`` (PyTorch).

    Works with any Hugging Face encoder (E5, BGE, MiniLM, GTE...) or decoder
    embedding model (Qwen3-Embedding, E5-Mistral) without needing
    sentence-transformers.  *model* may be a Hub id or a local directory.

    Parameters
    ----------
    model:
        Model id or local path (default ``"intfloat/multilingual-e5-small"``).
    pooling:
        ``"mean"``, ``"cls"`` or ``"last_token"``.  ``None`` picks the
        model's native strategy via :func:`default_pooling`.
    device:
        ``"auto"`` (cuda -> mps -> cpu), ``"cpu"``, ``"cuda:0"``...
    precision:
        ``"auto"`` (fp16 on CUDA, fp32 elsewhere), ``"fp32"``, ``"fp16"``,
        ``"bf16"``.
    batch_size:
        Texts per forward pass.
    max_length:
        Tokenizer truncation length.
    normalize:
        L2-normalise output vectors.
    dimensions:
        Truncate vectors to the first *N* dimensions (Matryoshka models).
    query_prefix / document_prefix:
        ``None`` auto-detects (E5: ``"query: "`` / ``"passage: "``; instruct
        models such as Qwen3-Embedding: ``"Instruct: ...\\nQuery: "``).
    query_instruction:
        Task description for instruct models (ignored if *query_prefix*).
    cache_dir / revision / local_files_only / trust_remote_code:
        Forwarded to ``from_pretrained``.
    """

    def __init__(
        self,
        model: str = "intfloat/multilingual-e5-small",
        *,
        pooling: Pooling | None = None,
        device: str | None = "auto",
        precision: Precision = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        normalize: bool = True,
        dimensions: int | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        query_instruction: str | None = None,
        cache_dir: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._model_name = model
        self._pooling: Pooling = pooling or default_pooling(model)
        self._device_opt = device
        self._precision: Precision = precision
        self._batch_size = batch_size
        self._max_length = max_length
        self._normalize = normalize
        self._dimensions = dimensions
        if query_prefix is None and query_instruction is not None:
            query_prefix = format_instruction(query_instruction)
        self._query_prefix, self._document_prefix = resolve_prefixes(
            model, query_prefix, document_prefix
        )
        self._cache_dir = cache_dir
        self._revision = revision
        self._local_files_only = local_files_only
        self._trust_remote_code = trust_remote_code
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        """The model id / path this embedder was configured with."""
        return self._model_name

    @property
    def pooling(self) -> Pooling:
        """The pooling strategy in use."""
        return self._pooling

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
            hidden = getattr(getattr(self._model, "config", None), "hidden_size", None)
            if isinstance(hidden, int):
                return hidden
        return _KNOWN_DIMS.get(self._model_name, -1)

    def _pretrained_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if self._cache_dir is not None:
            kw["cache_dir"] = self._cache_dir
        if self._revision is not None:
            kw["revision"] = self._revision
        if self._local_files_only:
            kw["local_files_only"] = True
        if self._trust_remote_code:
            kw["trust_remote_code"] = True
        return kw

    def _load(self) -> None:
        transformers = _require_transformers()
        torch = _require_torch()
        device = resolve_device(self._device_opt) or "cpu"
        kw = self._pretrained_kwargs()
        tokenizer = transformers.AutoTokenizer.from_pretrained(self._model_name, **kw)
        if self._pooling == "last_token":
            tokenizer.padding_side = "left"
        model = transformers.AutoModel.from_pretrained(self._model_name, **kw)
        dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[resolve_precision(self._precision, device)]
        model = model.to(device=device, dtype=dtype)
        model.eval()
        self._device = device
        self._tokenizer = tokenizer
        self._model = model

    def _ensure_loaded(self) -> None:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._load()

    def _forward(self, batch: list[str], torch: Any) -> list[list[float]]:
        enc = self._tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self._model(**enc)
            hidden = getattr(out, "last_hidden_state", None)
            if hidden is None:
                hidden = out[0]
            pooled = pool_hidden_states(hidden, enc["attention_mask"], self._pooling, torch)
            return to_matrix(pooled.float().cpu())

    def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        torch = _require_torch()
        inputs = [prefix + t for t in texts]
        out: list[list[float]] = []
        for i in range(0, len(inputs), self._batch_size):
            out.extend(self._forward(inputs[i : i + self._batch_size], torch))
        return postprocess(out, dimensions=self._dimensions, normalize=self._normalize)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, self._document_prefix)

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], self._query_prefix)[0]

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)
