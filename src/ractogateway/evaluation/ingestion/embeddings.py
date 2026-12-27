"""Embedding sanity checks.  numpy is optional: without it the SVD-based
effective-rank check is skipped (info) and the rest runs in pure Python."""

from __future__ import annotations

import importlib
import inspect
import math
import random
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from ractogateway._steps import Steps, adrive, drive
from ractogateway.evaluation._stats import mean, median, stdev
from ractogateway.evaluation.ingestion._common import (
    CheckOutcome,
    EvalConfig,
    IssueCollector,
    skipped,
)
from ractogateway.evaluation.ingestion._inputs import ChunkRecord, to_vector


def _numpy() -> Any | None:
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


@dataclass
class EmbeddingSet:
    ids: list[str]
    vectors: list[list[float] | None]
    texts: list[str | None]
    errors: dict[int, str] = field(default_factory=dict)


def coerce_embeddings(
    embeddings: Any = None,
    *,
    chunks: Sequence[ChunkRecord] | None = None,
    texts: Sequence[str] | None = None,
    ids: Sequence[str] | None = None,
) -> EmbeddingSet:
    """Accept a list of vectors, a 2-D numpy array, ``{id: vector}`` or chunk embeddings."""
    out_ids: list[str] = []
    vecs: list[list[float] | None] = []
    out_texts: list[str | None] = []
    errors: dict[int, str] = {}
    by_id = {c.chunk_id: c for c in chunks or []}
    raw_items: list[tuple[str, Any, str | None]] = []
    if embeddings is None:
        for c in chunks or []:
            raw_items.append((c.chunk_id, c.embedding, c.text))
    elif isinstance(embeddings, dict):
        for k, v in embeddings.items():
            ch = by_id.get(str(k))
            raw_items.append((str(k), v, ch.text if ch else None))
    else:
        tolist = getattr(embeddings, "tolist", None)
        seq = tolist() if callable(tolist) else list(embeddings)
        chunk_list = list(chunks or [])
        for i, v in enumerate(seq):
            vid = (
                str(ids[i])
                if ids is not None and i < len(ids)
                else (chunk_list[i].chunk_id if i < len(chunk_list) else f"vec-{i}")
            )
            text = (
                texts[i]
                if texts is not None and i < len(texts)
                else (chunk_list[i].text if i < len(chunk_list) else None)
            )
            raw_items.append((vid, v, text))
    for i, (vid, raw, text) in enumerate(raw_items):
        out_ids.append(vid)
        out_texts.append(text)
        try:
            vecs.append(to_vector(raw))
        except (TypeError, ValueError) as exc:
            vecs.append(None)
            errors[i] = str(exc)
    return EmbeddingSet(out_ids, vecs, out_texts, errors)


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = _norm(a), _norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb)


def check_validity(es: EmbeddingSet, cfg: EvalConfig, expected_dim: int | None) -> CheckOutcome:
    col = IssueCollector("embedding_validity", cfg.max_issues_per_code)
    th = cfg.thresholds
    n = len(es.vectors)
    if n == 0:
        return skipped("embedding_validity", "no embeddings")
    dims = Counter(len(v) for v in es.vectors if v is not None)
    dim = (
        expected_dim
        if expected_dim and expected_dim > 0
        else (dims.most_common(1)[0][0] if dims else None)
    )
    bad = 0
    for i, (vid, v) in enumerate(zip(es.ids, es.vectors, strict=True)):
        if v is None:
            bad += 1
            col.add(
                "missing_embedding" if i not in es.errors else "invalid_embedding",
                "error",
                es.errors.get(i, "chunk has no embedding vector"),
                chunk_id=vid,
                suggestion="Re-run the embedder for this chunk.",
            )
            continue
        if not v:
            bad += 1
            col.add("empty_vector", "error", "embedding vector has length 0", chunk_id=vid)
            continue
        non_finite = sum(1 for x in v if not math.isfinite(x))
        if non_finite:
            bad += 1
            col.add(
                "non_finite_values",
                "error",
                f"{non_finite} NaN / inf value(s) in the vector",
                chunk_id=vid,
                suggestion="Usually an fp16 overflow or a failed API call cached as a vector.",
            )
            continue
        if dim is not None and len(v) != dim:
            bad += 1
            col.add(
                "dimension_mismatch",
                "error",
                f"dimension {len(v)} != expected {dim}",
                chunk_id=vid,
                suggestion="Mixed embedding models in one index: re-embed with a single model.",
            )
            continue
        if _norm(v) < th.min_vector_norm:
            bad += 1
            col.add(
                "zero_vector",
                "error",
                "vector norm is ~0 (cosine similarity undefined)",
                chunk_id=vid,
                suggestion="Empty input text or a failed embedding call; drop or re-embed.",
            )
    return col.finish(1 - bad / n, threshold=1.0, dimension=dim, dimensions=dict(dims))


def _valid_vectors(es: EmbeddingSet, dim: int | None) -> list[tuple[int, list[float]]]:
    out: list[tuple[int, list[float]]] = []
    for i, v in enumerate(es.vectors):
        if not v or (dim is not None and len(v) != dim):
            continue
        if not all(math.isfinite(x) for x in v):
            continue
        out.append((i, v))
    return out


def check_norms(es: EmbeddingSet, cfg: EvalConfig, dim: int | None) -> CheckOutcome:
    col = IssueCollector("embedding_norms", cfg.max_issues_per_code)
    th = cfg.thresholds
    valid = _valid_vectors(es, dim)
    norms = [(i, _norm(v)) for i, v in valid if _norm(v) >= th.min_vector_norm]
    if not norms:
        return skipped("embedding_norms", "no valid vectors")
    values = [n for _, n in norms]
    m = mean(values) or 0.0
    unit = abs(m - 1.0) <= 0.01
    bad = 0
    if unit:
        for i, n in norms:
            if abs(n - 1.0) > th.unit_norm_tolerance:
                bad += 1
                col.add(
                    "not_unit_normalised",
                    "warning",
                    f"norm {n:.4f} while the set is unit-normalised (tolerance "
                    f"{th.unit_norm_tolerance})",
                    chunk_id=es.ids[i],
                )
    elif len(values) >= 5:
        med = median(values) or 0.0
        mad = median([abs(x - med) for x in values]) or 0.0
        for i, n in norms:
            z = 0.6745 * (n - med) / mad if mad else 0.0
            if abs(z) > 6:
                bad += 1
                col.add(
                    "norm_outlier",
                    "warning",
                    f"norm {n:.4f} is an outlier (robust z {z:.1f}, median {med:.4f})",
                    chunk_id=es.ids[i],
                    suggestion="Outlier norms point to a different model or a corrupted vector.",
                )
    return col.finish(
        1 - bad / len(norms),
        mean_norm=m,
        stdev_norm=stdev(values),
        min_norm=min(values),
        max_norm=max(values),
        unit_normalised=unit,
    )


VectorPair = tuple[int, int, float]  # (first index, second index, cosine)


def _identical_pairs(valid: Sequence[tuple[int, list[float]]]) -> list[VectorPair]:
    pairs: list[VectorPair] = []
    seen: dict[tuple[float, ...], int] = {}
    for i, v in valid:
        first = seen.setdefault(tuple(round(x, 6) for x in v), i)
        if first != i:
            pairs.append((first, i, 1.0))
    return pairs


def _similar_pairs(
    np: Any, valid: Sequence[tuple[int, list[float]]], min_cosine: float
) -> Iterator[VectorPair]:
    """Every pair above *min_cosine*, compared in blocks to bound memory."""
    idx = [i for i, _ in valid]
    mat = np.asarray([v for _, v in valid], dtype=float)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    block = 1024
    for s in range(0, len(idx), block):
        sims = mat[s : s + block] @ mat.T
        rows, cols = np.nonzero(sims > min_cosine)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            if idx[s + r] < idx[c]:
                yield idx[s + r], idx[c], float(sims[r, c])


def _add_duplicate_vectors(
    col: IssueCollector, es: EmbeddingSet, pairs: Sequence[VectorPair]
) -> int:
    """Report each vector that repeats another one although the texts differ."""
    flagged: set[int] = set()
    for a, b, sim in pairs:
        ta, tb = es.texts[a], es.texts[b]
        known = ta is not None and tb is not None
        same_text = ta is not None and tb is not None and ta.strip() == tb.strip()
        if same_text or b in flagged:
            continue
        flagged.add(b)
        col.add(
            "duplicate_vector",
            "error" if known else "warning",
            f"vector is identical (cosine {sim:.5f}) to {es.ids[a]!r}"
            + (" although the texts differ" if known else ""),
            chunk_id=es.ids[b],
            suggestion="A cache / keying bug or a batch offset error assigned one vector to "
            "several texts; re-embed.",
            duplicate_of=es.ids[a],
        )
    return len(flagged)


def check_vector_duplicates(es: EmbeddingSet, cfg: EvalConfig, dim: int | None) -> CheckOutcome:
    col = IssueCollector("embedding_duplicates", cfg.max_issues_per_code)
    valid = _valid_vectors(es, dim)
    if len(valid) < 2:
        return skipped("embedding_duplicates", "fewer than two valid vectors")
    pairs = _identical_pairs(valid)
    np = _numpy() if len(valid) <= 20000 else None
    if np is not None:
        exact = {(a, b) for a, b, _ in pairs}
        similar = _similar_pairs(np, valid, cfg.thresholds.duplicate_vector_cosine)
        pairs.extend(p for p in similar if p[:2] not in exact)
    dup = _add_duplicate_vectors(col, es, pairs)
    if np is None:
        col.add(
            "near_duplicate_scan_skipped",
            "info",
            "numpy unavailable (or > 20k vectors): only bit-identical vectors were compared",
        )
    return col.finish(1 - dup / len(valid), threshold=1.0, duplicates=dup)


def check_isotropy(
    es: EmbeddingSet, cfg: EvalConfig, dim: int | None, *, n_pairs: int = 1000
) -> CheckOutcome:
    col = IssueCollector("embedding_isotropy", cfg.max_issues_per_code)
    th = cfg.thresholds
    valid = [v for _, v in _valid_vectors(es, dim) if _norm(v) >= th.min_vector_norm]
    if len(valid) < 10:
        return skipped("embedding_isotropy", "needs at least 10 valid vectors")
    rng = random.Random(cfg.seed)
    n = len(valid)
    if n * (n - 1) // 2 <= n_pairs:
        pair_idx = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        pair_idx = []
        while len(pair_idx) < n_pairs:
            i, j = rng.randrange(n), rng.randrange(n)
            if i != j:
                pair_idx.append((i, j))
    mean_cos = mean([_cos(valid[i], valid[j]) for i, j in pair_idx]) or 0.0
    details: dict[str, Any] = {"mean_pairwise_cosine": mean_cos, "pairs": len(pair_idx)}
    score = 1.0 - max(0.0, mean_cos)
    if mean_cos > th.max_mean_cosine:
        col.add(
            "anisotropic_space",
            "warning",
            f"mean pairwise cosine {mean_cos:.3f} > {th.max_mean_cosine}: vectors occupy a "
            "narrow cone and discriminate poorly",
            suggestion="Compare against a reference corpus for this model; consider "
            "mean-centering or a different model.",
        )
    np = _numpy()
    if np is None:
        col.add(
            "effective_rank_skipped",
            "info",
            "numpy is not installed: effective-rank / top-PC collapse check skipped",
            suggestion="pip install numpy",
        )
    elif n >= 20:
        sample = valid if n <= 5000 else rng.sample(valid, 5000)
        mat = np.asarray(sample, dtype=float)
        mat = mat - mat.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(mat, compute_uv=False)
        total = float(sv.sum())
        if total > 0:
            p = sv / total
            p = p[p > 0]
            eff_rank = float(np.exp(-(p * np.log(p)).sum()))
            var = sv**2
            top_pc = float(var[0] / var.sum())
            denom = min(len(sample), mat.shape[1])
            ratio = eff_rank / denom
            details.update(effective_rank=eff_rank, effective_rank_ratio=ratio, top_pc=top_pc)
            if ratio < th.min_effective_rank_ratio or top_pc > th.max_top_pc_variance:
                score = min(score, ratio / th.min_effective_rank_ratio, 1 - top_pc)
                col.add(
                    "embedding_collapse",
                    "error",
                    f"representation collapse: effective rank {eff_rank:.1f} "
                    f"({ratio:.1%} of {denom}), top principal component explains "
                    f"{top_pc:.0%} of variance",
                    suggestion="Vectors barely vary — wrong pooling, constant input text "
                    "(e.g. only boilerplate) or a broken model.",
                )
    return col.finish(score, **details)


def _sample_indices(es: EmbeddingSet, cfg: EvalConfig, k: int) -> list[int]:
    cand = [i for i, v in enumerate(es.vectors) if v and es.texts[i]]
    if len(cand) <= k:
        return cand
    return sorted(random.Random(cfg.seed).sample(cand, k))


def _consistency(
    es: EmbeddingSet, idx: list[int], fresh: list[list[float]], cfg: EvalConfig
) -> CheckOutcome:
    col = IssueCollector("embedding_consistency", cfg.max_issues_per_code)
    th = cfg.thresholds
    sims: list[float] = []
    bad = 0
    for i, new in zip(idx, fresh, strict=False):
        old = es.vectors[i]
        if old is None:
            continue
        nv = to_vector(new) or []
        if len(nv) != len(old):
            bad += 1
            col.add(
                "reembed_dimension_changed",
                "error",
                f"re-embedding returned dimension {len(nv)}, stored vector has {len(old)}",
                chunk_id=es.ids[i],
                suggestion="The index was built with a different model; rebuild it.",
            )
            continue
        sim = _cos(old, nv)
        sims.append(sim)
        if sim < th.min_reembed_cosine:
            bad += 1
            col.add(
                "stale_embedding",
                "warning",
                f"stored vector vs fresh embedding cosine {sim:.4f} < {th.min_reembed_cosine}",
                chunk_id=es.ids[i],
                suggestion="Stale index, a model / version change or text edited after "
                "embedding: re-embed.",
                cosine=sim,
            )
    if not idx:
        return skipped("embedding_consistency", "no (text, vector) pairs to re-embed")
    return col.finish(1 - bad / len(idx), threshold=1.0, mean_cosine=mean(sims), sampled=len(idx))


def _sample_size(n: int, fraction: float, minimum: int, maximum: int) -> int:
    return max(min(n, minimum), min(maximum, math.ceil(n * fraction)))


def _consistency_steps(
    es: EmbeddingSet,
    embedder: Any,
    cfg: EvalConfig,
    call: Callable[[Any, list[str]], Any],
    sample: tuple[float, int, int],
) -> Steps[CheckOutcome]:
    if embedder is None:
        return skipped("embedding_consistency", "no embedder given (embedder=...)")
    idx = _sample_indices(es, cfg, _sample_size(len(es.vectors), *sample))
    if not idx:
        return skipped("embedding_consistency", "no (text, vector) pairs to re-embed")
    fresh = yield call(embedder, [es.texts[i] or "" for i in idx])
    return _consistency(es, idx, list(fresh), cfg)


def _embed(embedder: Any, texts: list[str]) -> Any:
    fresh = (embedder.embed if hasattr(embedder, "embed") else embedder)(texts)
    if inspect.isawaitable(fresh):
        raise TypeError("async embedder used from a sync check; call the async variant")
    return fresh


async def _aembed(embedder: Any, texts: list[str]) -> Any:
    if hasattr(embedder, "aembed"):
        return await embedder.aembed(texts)
    fresh = (embedder.embed if hasattr(embedder, "embed") else embedder)(texts)
    return await fresh if inspect.isawaitable(fresh) else fresh


def check_consistency(
    es: EmbeddingSet,
    embedder: Any,
    cfg: EvalConfig,
    *,
    fraction: float = 0.05,
    minimum: int = 5,
    maximum: int = 100,
) -> CheckOutcome:
    return drive(_consistency_steps(es, embedder, cfg, _embed, (fraction, minimum, maximum)))


async def acheck_consistency(
    es: EmbeddingSet,
    embedder: Any,
    cfg: EvalConfig,
    *,
    fraction: float = 0.05,
    minimum: int = 5,
    maximum: int = 100,
) -> CheckOutcome:
    sample = (fraction, minimum, maximum)
    return await adrive(_consistency_steps(es, embedder, cfg, _aembed, sample))
