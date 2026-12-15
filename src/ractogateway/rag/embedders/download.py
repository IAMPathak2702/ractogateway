"""Pre-fetch Hugging Face embedding models for offline / air-gapped use.

Install with:  pip install ractogateway[huggingface]
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ractogateway.rag.embedders._utils import require_module

# Weights + tokenizer + sentence-transformers config; skips duplicate
# framework formats (TF / Flax / ONNX / OpenVINO) to keep downloads small.
DEFAULT_ALLOW_PATTERNS: list[str] = [
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.model",
    "*.py",
    "*.md",
    "1_Pooling/*",
    "2_Dense/*",
    "2_Normalize/*",
    "3_Normalize/*",
]


def _require_hf_hub() -> Any:
    return require_module(
        "huggingface_hub", "download_embedding_model", "huggingface_hub", "huggingface"
    )


def _has_safetensors(hf: Any, model_id: str, revision: str | None, token: str | None) -> bool:
    """Return ``True`` if the repo ships ``.safetensors`` weights (``False`` if unknown)."""
    try:
        files = hf.list_repo_files(model_id, revision=revision, token=token)
    except (OSError, ValueError):  # offline / permission (requests errors are OSError)
        return False
    return any(str(f).endswith(".safetensors") for f in files)


def download_embedding_model(
    model_id: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    revision: str | None = None,
    local_dir: str | os.PathLike[str] | None = None,
    token: str | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    """Download a Hugging Face embedding model snapshot and return its local path.

    The returned directory can be passed as ``model=`` to
    :class:`SentenceTransformerEmbedder` or :class:`HuggingFaceLocalEmbedder`
    (together with ``local_files_only=True``) on machines with no network.

    Parameters
    ----------
    model_id:
        Hub repository id, e.g. ``"intfloat/multilingual-e5-small"``.
    cache_dir:
        Hugging Face cache directory (defaults to ``HF_HOME``).
    revision:
        Branch, tag or commit hash to pin.
    local_dir:
        Copy files into this plain directory instead of the HF cache layout
        (handy for shipping a model folder to an air-gapped host).
    token:
        HF token for gated / private repos.  Falls back to ``HF_TOKEN``.
    allow_patterns:
        File globs to download (default: :data:`DEFAULT_ALLOW_PATTERNS`,
        plus ``*.bin`` when the repo has no ``.safetensors`` weights).
        Pass ``["*"]`` to fetch everything.

    Returns
    -------
    pathlib.Path
        Local directory containing the model files.
    """
    hf = _require_hf_hub()
    resolved_token = token or os.environ.get("HF_TOKEN")
    patterns = list(allow_patterns) if allow_patterns is not None else None
    if patterns is None:
        patterns = list(DEFAULT_ALLOW_PATTERNS)
        if not _has_safetensors(hf, model_id, revision, resolved_token):
            patterns.append("*.bin")  # legacy PyTorch-only checkpoints
    kw: dict[str, Any] = {"repo_id": model_id, "allow_patterns": patterns}
    if cache_dir is not None:
        kw["cache_dir"] = str(cache_dir)
    if revision is not None:
        kw["revision"] = revision
    if local_dir is not None:
        kw["local_dir"] = str(local_dir)
    if resolved_token:
        kw["token"] = resolved_token
    return Path(hf.snapshot_download(**kw))
