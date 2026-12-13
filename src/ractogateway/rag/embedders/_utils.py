"""Shared helpers for embedding providers (pure Python, no optional deps)."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterable, Iterator
from typing import Any

E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "


def require_module(module: str, embedder: str, package: str, extra: str) -> Any:
    """Import *module* lazily, raising a helpful :class:`ImportError`."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"{embedder} requires the '{package}' package. "
            f"Install it with:  pip install ractogateway[{extra}]"
        ) from exc


def model_basename(model: str) -> str:
    """Lower-cased last path component of a model id or local directory."""
    return model.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()


def is_e5_model(model: str) -> bool:
    """Return ``True`` for the E5 family (needs ``query:`` / ``passage:`` prefixes)."""
    name = model_basename(model)
    return name.startswith(("e5-", "multilingual-e5")) and "instruct" not in name


DEFAULT_RETRIEVAL_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

_INSTRUCT_MODEL_MARKERS = (
    "qwen3-embedding",
    "e5-mistral",
    "multilingual-e5-large-instruct",
    "gte-qwen",
)


def is_instruct_model(model: str) -> bool:
    """Return ``True`` for models whose queries use ``"Instruct: ...\\nQuery: "``."""
    name = model_basename(model)
    return any(marker in name for marker in _INSTRUCT_MODEL_MARKERS)


def format_instruction(instruction: str) -> str:
    """Build the instruct-style query prefix used by Qwen3-Embedding / E5-instruct."""
    return f"Instruct: {instruction}\nQuery: "


def resolve_device(device: str | None) -> str | None:
    """Resolve ``"auto"`` to ``cuda`` -> ``mps`` -> ``cpu`` (``None`` if torch is absent)."""
    if device != "auto":
        return device
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_prefixes(
    model: str, query_prefix: str | None, document_prefix: str | None
) -> tuple[str, str]:
    """Resolve query/document prefixes; ``None`` means auto-detect from *model*.

    E5 models get ``"query: "`` / ``"passage: "``; instruct-style models
    (Qwen3-Embedding, E5-instruct, ...) get an ``"Instruct: ...\\nQuery: "``
    query prefix and no document prefix; everything else gets no prefix.
    """
    e5 = is_e5_model(model)
    if query_prefix is not None:
        q = query_prefix
    elif e5:
        q = E5_QUERY_PREFIX
    elif is_instruct_model(model):
        q = format_instruction(DEFAULT_RETRIEVAL_INSTRUCTION)
    else:
        q = ""
    d = document_prefix if document_prefix is not None else (E5_PASSAGE_PREFIX if e5 else "")
    return q, d


def batched(items: list[str], size: int) -> Iterator[list[str]]:
    """Yield consecutive slices of *items* with at most *size* elements."""
    if size < 1:
        raise ValueError("batch_size must be >= 1")
    for i in range(0, len(items), size):
        yield items[i : i + size]


def to_float_list(vec: Any) -> list[float]:
    """Convert a numpy array / sequence of numbers to ``list[float]``."""
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    return [float(x) for x in vec]


def to_matrix(obj: Any) -> list[list[float]]:
    """Convert a 2-D array-like (numpy array, nested lists, generator) to lists."""
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    return [to_float_list(row) for row in obj]


def l2_normalize(vec: list[float]) -> list[float]:
    """Return *vec* scaled to unit L2 norm (zero vectors are returned unchanged)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def mean_pool(tokens: list[list[float]]) -> list[float]:
    """Average token-level vectors into a single sentence vector."""
    if not tokens:
        return []
    n = len(tokens)
    return [sum(col) / n for col in zip(*tokens, strict=False)]


def postprocess(
    vectors: Iterable[list[float]], *, dimensions: int | None, normalize: bool
) -> list[list[float]]:
    """Apply Matryoshka truncation (``dimensions``) then optional L2 normalisation."""
    out: list[list[float]] = []
    for vec in vectors:
        v = vec[:dimensions] if dimensions is not None else vec
        out.append(l2_normalize(v) if normalize else v)
    return out


def get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read *name* from a dict or an attribute-style response object."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)
